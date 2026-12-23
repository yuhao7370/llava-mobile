"""Compare resident, streamed, compact and hybrid execution of the same PTEs.

Experimental host harness, not an APK setting. Weight modules are destroyed
after use; in-process planned-memory snapshots retain the exact KV state.
Neither system page caches nor other applications are modified.
"""
import argparse
from dataclasses import asdict, replace
import ctypes as c
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
from llava_mobile.jobs import run_job, write_json
from llava_mobile.resources import ACTIVE, Policy, apply_current_process_limits, collect_snapshot, evaluate


class Native:
    def __init__(self):
        self.dll=c.CDLL(str(ROOT/".cache/native/host/llava_engine.dll"))
        for name in ["llava_module_load","llava_module_load_stream"]:
            fn=getattr(self.dll,name);fn.argtypes=[c.c_char_p];fn.restype=c.c_void_p
        self.dll.llava_module_destroy.argtypes=[c.c_void_p];self.dll.llava_module_destroy.restype=None
        self.dll.llava_engine_error.restype=c.c_char_p
        self.dll.llava_module_forward.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_size_t,c.POINTER(c.c_int64),c.c_size_t,c.c_int64,c.c_void_p,c.c_size_t]
        self.dll.llava_module_forward.restype=c.c_int
        self.dll.llava_module_state_size.argtypes=[c.c_void_p];self.dll.llava_module_state_size.restype=c.c_size_t
        self.dll.llava_module_state_copy.argtypes=[c.c_void_p,c.c_void_p,c.c_size_t,c.c_int];self.dll.llava_module_state_copy.restype=c.c_int
        self.dll.llava_workspace_create.argtypes=[c.POINTER(c.c_size_t),c.c_size_t];self.dll.llava_workspace_create.restype=c.c_void_p
        self.dll.llava_workspace_destroy.argtypes=[c.c_void_p];self.dll.llava_workspace_destroy.restype=None
        self.dll.llava_module_load_shared.argtypes=[c.c_char_p,c.c_void_p];self.dll.llava_module_load_shared.restype=c.c_void_p
        self.dll.llava_module_state_copy_regions.argtypes=[c.c_void_p,c.POINTER(c.c_uint64),c.c_size_t,c.c_void_p,c.c_size_t,c.c_int]
        self.dll.llava_module_state_copy_regions.restype=c.c_int
        self.workspace=None;self.workspace_bytes=0;self.load_profile={}
        self.loads=0;self.opened_bytes=0;self.load_ms=0.;self.copy_ms=0.;self.live=0;self.peak_live=0
    def create_workspace(self,sizes):
        if self.workspace is not None:raise ValueError("workspace already exists")
        values=(c.c_size_t*len(sizes))(*sizes)
        self.workspace=self.dll.llava_workspace_create(values,len(sizes))
        if not self.workspace:raise RuntimeError(self.dll.llava_engine_error().decode())
        self.workspace_bytes=sum(sizes)
    def close_workspace(self):
        if self.workspace:self.dll.llava_workspace_destroy(self.workspace);self.workspace=None
    def check(self, code):
        if code:raise RuntimeError(self.dll.llava_engine_error().decode())
    def load(self,path,stateful=False):
        started=time.perf_counter()
        handle=self.dll.llava_module_load_shared(str(path).encode(),self.workspace) if stateful and self.workspace else (
            self.dll.llava_module_load_stream if stateful else self.dll.llava_module_load)(str(path).encode())
        if not handle:raise RuntimeError(self.dll.llava_engine_error().decode())
        elapsed=(time.perf_counter()-started)*1000;self.load_ms+=elapsed
        profile=self.load_profile.setdefault(path.stem,{"count":0,"milliseconds":0.,"file_bytes":path.stat().st_size})
        profile["count"]+=1;profile["milliseconds"]+=elapsed
        self.loads+=1;self.opened_bytes+=path.stat().st_size;self.live+=1;self.peak_live=max(self.peak_live,self.live)
        return handle
    def close(self,handle):
        self.dll.llava_module_destroy(handle);self.live-=1
    def forward(self,handle,data,output_shape,position=-1):
        import numpy as np
        data=np.ascontiguousarray(data)
        if data.dtype not in [np.dtype('int64'),np.dtype('float32')]:raise ValueError("unexpected_native_dtype")
        result=np.empty(output_shape,dtype=np.float32)
        shape=(c.c_int64*data.ndim)(*data.shape)
        self.check(self.dll.llava_module_forward(handle,0 if data.dtype==np.int64 else 1,data.ctypes.data,data.size,shape,data.ndim,position,result.ctypes.data,result.size))
        return result
    def state(self,handle,buffer=None,restore=False,layout=None):
        import numpy as np
        size=layout["bytes"] if layout else self.dll.llava_module_state_size(handle)
        if buffer is None:buffer=np.empty(size,dtype=np.uint8)
        if size!=buffer.nbytes or not size:raise ValueError("incompatible_state_snapshot")
        started=time.perf_counter()
        if layout:
            regions=layout["regions"]
            values=(c.c_uint64*(3*len(regions)))(*[n for region in regions for n in region])
            self.check(self.dll.llava_module_state_copy_regions(handle,values,len(regions),buffer.ctypes.data,size,int(restore)))
        else:self.check(self.dll.llava_module_state_copy(handle,buffer.ctypes.data,size,int(restore)))
        self.copy_ms+=(time.perf_counter()-started)*1000
        return buffer


def execute(output,parameters):
    import numpy as np
    import torch
    import psutil
    from llava_mobile.inference import image_and_processor
    from llava_mobile.chat_prompt import fit_prompt
    from llava_mobile.native_runtime import validate_bundle, validate_processor, verify_artifact
    torch.set_num_threads(6);torch.set_num_interop_threads(1)
    native=Native();streaming=parameters["mode"]!="resident"
    compact=parameters["mode"] in ["compact","hybrid"]
    keep=set(parameters.get("keep_names",[]));layouts={}
    tiny=parameters["fixture"]=="tiny"
    began=time.perf_counter()
    if tiny:
        directory=ROOT/".dev/mobile-native-test"
        catalog=json.loads((directory/"catalog.json").read_text())
        text=directory/"text";vision=directory/"vision.pte";processor_path=directory/"processor"
        system=catalog["systemPrompt"]
        hidden,layers,vocab,capacity,chunk=catalog["hiddenSize"],catalog["layerCount"],catalog["vocabSize"],catalog["contextLength"],catalog["maxPrefillTokens"]
        identity="tiny random LLaVA fixture; not 7B"
    else:
        pointer=json.loads((ROOT/"models/manifests/llava-text-xnnpack.json").read_text())
        manifest=Path(pointer["bundle_manifest"])
        metadata=validate_bundle(manifest)
        text=manifest.parent;processor_path=text/"processor"
        processor_metadata=json.loads((text/"processor-manifest.json").read_text())
        validate_processor(processor_path,processor_metadata);system=processor_metadata["system_prompt"]
        vision=ROOT/"models/bundles/llava-vision-fp32.pte"
        verify_artifact(vision,json.loads((ROOT/"models/manifests/llava-vision-fp32.json").read_text()))
        hidden,layers,vocab,capacity,chunk=[metadata[k] for k in ["hidden_size","num_layers","vocab_size","context_length","max_prefill_tokens"]]
        identity=metadata["build_id"]
    if compact:
        descriptor=ROOT/f".dev/streaming-{parameters['fixture']}-layouts.json"
        raw=descriptor.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=parameters["layout_sha256"]:raise ValueError("layout_file_changed")
        described=json.loads(raw)
        if described["hidden_size"]!=hidden or described["context_length"]!=capacity or described["layers"]!=layers:
            raise ValueError("layout_model_mismatch")
        layouts=described["layouts"]
        sizes=[]
        for i in range(layers):
            name=f"layer-{i:02}";layout=layouts[name]
            if not tiny and layout["artifact_sha256"]!=metadata["components"][name]["artifact"]["sha256"]:
                raise ValueError("layout_artifact_mismatch")
            if not 8<=layout["program_bytes"]<=16*1024**2:raise ValueError("invalid_layout_header")
            with (text/(name+".pte")).open("rb") as source:
                if hashlib.sha256(source.read(layout["program_bytes"])).hexdigest()!=layout["program_header_sha256"]:
                    raise ValueError("layout_header_mismatch")
            if len(sizes)<len(layout["planned_sizes"]):sizes.extend([0]*(len(layout["planned_sizes"])-len(sizes)))
            for j,size in enumerate(layout["planned_sizes"]):sizes[j]=max(sizes[j],size)
        native.create_workspace(sizes)
    prompt="Describe the image in one short sentence." if parameters["image"] else "Say hello in one short sentence."
    prep={"prompt":prompt}
    if parameters["image"]:prep["image_path"]=str(ROOT/"apps/chat/public/example-pier.png")
    _,_,image,processor,_=image_and_processor(ROOT,prep,prepared_bundle=processor_path,prepared_manifest={},system_prompt=system)
    inputs,rendered,_=fit_prompt(processor,image,prompt,[],parameters["tokens"],capacity)
    ids=inputs["input_ids"][0].numpy();count=len(ids)
    features=None
    if image is not None:
        handle=native.load(vision)
        try:features=native.forward(handle,inputs["pixel_values"].numpy(),(1,576,hidden))
        finally:native.close(handle)
    prepared_at=time.perf_counter()
    resident={};states={};state_sizes={};samples=[]
    def memory(label):
        info=psutil.Process().memory_info()
        samples.append({"phase":label,"rss_mib":info.rss/1024**2,"private_mib":getattr(info,'private',info.vms)/1024**2,
            "state_mib":sum(s.nbytes for s in states.values())/1024**2,"live_modules":native.live})
    def acquire(name):
        if name in resident:
            handle=resident[name]
            if compact and name in states:native.state(handle,states[name],restore=True,layout=layouts[name])
            return handle
        handle=native.load(text/(name+".pte"),stateful=name.startswith("layer-"))
        try:
            if name in states:native.state(handle,states[name],restore=True,layout=layouts.get(name) if compact else None)
        except BaseException:
            native.close(handle);raise
        if not streaming or name in keep:resident[name]=handle
        return handle
    def release(name,handle):
        if streaming:
            try:
                if name.startswith("layer-"):
                    states[name]=native.state(handle,states.get(name),layout=layouts.get(name) if compact else None);state_sizes[name]=states[name].nbytes
            finally:
                if name not in resident:native.close(handle)
    try:
        if not streaming:
            for name in ["embedding",*[f"layer-{i:02}" for i in range(layers)],"output"]:acquire(name)
        memory("loaded")
        # Make the entire prompt's embeddings once. Layer-major prefill lets a
        # streamed layer consume every 32-token chunk during a single load.
        h=np.empty((1,count,hidden),dtype=np.float32)
        handle=acquire("embedding")
        try:
            for start in range(0,count,chunk):
                end=min(count,start+chunk)
                values=ids[start:end].copy();values[values==32000]=0
                h[:,start:end]=native.forward(handle,values[None,:],(1,end-start,hidden))
        finally:release("embedding",handle)
        if features is not None:
            positions=np.flatnonzero(ids==32000)
            if len(positions)!=576 or positions[-1]-positions[0]+1!=576:raise ValueError("invalid_image_span")
            h[:,positions[0]:positions[-1]+1]=features
        del features
        for i in range(layers):
            name=f"layer-{i:02}";handle=acquire(name);following=np.empty_like(h)
            try:
                for start in range(0,count,chunk):
                    end=min(count,start+chunk)
                    following[:,start:end]=native.forward(handle,h[:,start:end],(1,end-start,hidden),start)
                state_sizes[name]=native.dll.llava_module_state_size(handle)
            finally:release(name,handle)
            h=following
            memory(f"prefill-{i}")
            print(f"prefill {i+1}/{layers}; saved state {sum(s.nbytes for s in states.values())/1024**2:.1f} MiB",flush=True)
        handle=acquire("output")
        try:logits=native.forward(handle,h[:,-1:],(1,vocab)).reshape(-1)
        finally:release("output",handle)
        first_at=time.perf_counter();logits.tofile(output/"first-logits.f32")
        generated=[];token_times=[]
        for step in range(parameters["tokens"]):
            token=int(logits.argmax());generated.append(token);token_times.append(time.perf_counter()-began)
            print(f"token {len(generated)}: {processor.tokenizer.decode(generated,skip_special_tokens=True)}",flush=True)
            if token==processor.tokenizer.eos_token_id or step+1==parameters["tokens"]:break
            handle=acquire("embedding")
            try:h=native.forward(handle,np.array([[token]],dtype=np.int64),(1,1,hidden))
            finally:release("embedding",handle)
            for i in range(layers):
                name=f"layer-{i:02}";handle=acquire(name)
                try:h=native.forward(handle,h,h.shape,count+step)
                finally:release(name,handle)
            handle=acquire("output")
            try:logits=native.forward(handle,h,(1,vocab)).reshape(-1)
            finally:release("output",handle)
            memory(f"decode-{step}")
        finished=time.perf_counter();memory("finished")
        return {"mode":parameters["mode"],"fixture":parameters["fixture"],"identity":identity,"prompt":prompt,"rendered_prompt":rendered,
            "image":parameters["image"],"input_tokens":count,"generated_token_ids":generated,
            "answer":processor.tokenizer.decode(generated,skip_special_tokens=True),
            "cold_ttft_ms":(first_at-began)*1000,"vision_and_prepare_ms":(prepared_at-began)*1000,
            "total_ms":(finished-began)*1000,"decode_tokens_per_second":(len(generated)-1)/(finished-first_at) if len(generated)>1 else None,
            "native_loads":native.loads,"native_load_ms":native.load_ms,"state_copy_ms":native.copy_ms,
            "load_profile":native.load_profile,"shared_workspace_bytes":native.workspace_bytes,
            "keep_names":sorted(keep),"residency_pte_budget_mib":parameters.get("resident_mib",0),
            "sum_planned_state_bytes":sum(state_sizes.values()),"state_bytes_by_layer":state_sizes,
            "peak_live_modules":native.peak_live,"scheduled_pte_file_bytes":native.opened_bytes,
            "token_times_seconds":token_times,"memory_samples":samples,
            "cache_conditions":"OS page cache not flushed or constrained. File bytes scheduled are NOT measured flash I/O.",
            "native_threads":4,"model_weights_changed":False,"state_snapshot_scope":"same-process, same verified PTE and runtime; KV-only with shared scratch" if compact else "same-process whole planned arenas"}
    finally:
        for handle in resident.values():native.close(handle)
        native.close_workspace()
        states.clear();gc.collect()


def prepare_layouts(fixture):
    from llava_mobile.state_layout import inspect_kv_layout
    from llava_mobile.resources import apply_current_process_limits
    apply_current_process_limits(Policy.load(ROOT),kind="prepare")
    os.environ['TEMP']=str(ROOT/'.dev');os.environ['TMP']=os.environ['TEMP']
    if fixture=="tiny":
        root=ROOT/".dev/mobile-native-test";config=json.loads((root/"catalog.json").read_text());text=root/"text"
        hidden,capacity,layers=config['hiddenSize'],config['contextLength'],config['layerCount']
        artifacts={}
    else:
        from llava_mobile.native_runtime import validate_bundle
        pointer=json.loads((ROOT/"models/manifests/llava-text-xnnpack.json").read_text())
        text=Path(pointer['bundle_manifest']).parent;config=validate_bundle(text/'manifest.json')
        hidden,capacity,layers=config['hidden_size'],config['context_length'],config['num_layers']
        artifacts=config['components']
    layouts={}
    for i in range(layers):
        name=f'layer-{i:02}';path=text/(name+'.pte')
        digest=artifacts[name]['artifact']['sha256'] if artifacts else hashlib.sha256(path.read_bytes()).hexdigest()
        layouts[name]={**inspect_kv_layout(path,hidden,capacity),'artifact_sha256':digest}
    document={'schema':1,'fixture':fixture,'hidden_size':hidden,'context_length':capacity,'layers':layers,'layouts':layouts}
    write_json(ROOT/f'.dev/streaming-{fixture}-layouts.json',document)
    print(f"Prepared {layers} layouts, compact state {sum(x['bytes'] for x in layouts.values())/1024**2:.2f} MiB")


def tiny_snapshot_test():
    import numpy as np
    native=Native();directory=ROOT/".dev/mobile-native-test"
    sample=json.loads((directory/"expected.json").read_text())
    reference=native.load(directory/"text/layer-00.pte",True);state=None
    try:
        for i,case in enumerate(sample["layers"]):
            data=np.fromfile(directory/f"layer-{i}-input.f32",dtype='<f4').reshape(1,case["length"],128)
            expected=native.forward(reference,data,data.shape,case["position"])
            handle=native.load(directory/"text/layer-00.pte",True)
            try:
                if state is not None:native.state(handle,state,restore=True)
                actual=native.forward(handle,data,data.shape,case["position"])
                np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-5)
                state=native.state(handle,state)
                assert native.dll.llava_module_state_copy(handle,state.ctypes.data,state.nbytes-1,1)!=0
            finally:native.close(handle)
        print(f"PASS: snapshot/reload across prefill, decode and restart; state={state.nbytes} bytes")
    finally:native.close(reference)


def compact_snapshot_test():
    import numpy as np
    native=Native();directory=ROOT/".dev/mobile-native-test"
    layouts=json.loads((ROOT/'.dev/streaming-tiny-layouts.json').read_text())['layouts']
    sizes=[max(layouts[name]['planned_sizes'][i] for name in layouts) for i in range(len(layouts['layer-00']['planned_sizes']))]
    native.create_workspace(sizes)
    references={};shared={};states={}
    try:
        for name in ['layer-00','layer-01']:
            references[name]=native.dll.llava_module_load_stream(str(directory/'text'/(name+'.pte')).encode())
            if not references[name]:raise RuntimeError(native.dll.llava_engine_error().decode())
            shared[name]=native.load(directory/'text'/(name+'.pte'),True)
            states[name]=native.state(shared[name],layout=layouts[name])
        cases=json.loads((directory/'expected.json').read_text())['layers']
        for i,case in enumerate(cases):
            data=np.fromfile(directory/f'layer-{i}-input.f32',dtype='<f4').reshape(1,case['length'],128)
            for name in shared:
                native.state(shared[name],states[name],True,layouts[name])
                expected=native.forward(references[name],data,data.shape,case['position'])
                actual=native.forward(shared[name],data,data.shape,case['position'])
                np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-5)
                states[name]=native.state(shared[name],states[name],layout=layouts[name])
        handle=shared['layer-00'];layout=layouts['layer-00'];before=native.state(handle,layout=layout).copy()
        payload=np.ones_like(before)
        valid=layout['regions']
        for bad in [[valid[0],[valid[1][0],2**63,valid[1][2]]],[valid[0],valid[0]]]:
            regions=(c.c_uint64*6)(*[n for region in bad for n in region])
            assert native.dll.llava_module_state_copy_regions(handle,regions,2,payload.ctypes.data,payload.nbytes,1)!=0
            assert np.array_equal(native.state(handle,layout=layout),before),"invalid restore partially changed state"
        # C++ module ownership must keep buffers alive after the owner handle is dropped.
        native.close_workspace()
        for name in shared:
            native.state(shared[name],states[name],True,layouts[name])
            data=np.zeros((1,1,128),dtype=np.float32)
            np.testing.assert_allclose(native.forward(shared[name],data,data.shape,0),native.forward(references[name],data,data.shape,0),atol=1e-5,rtol=1e-5)
        print('PASS: compact state, interleaved shared workspace, invalid/overlapping region atomicity and owner lifetime')
    finally:
        for handle in shared.values():native.close(handle)
        for handle in references.values():native.dll.llava_module_destroy(handle)
        native.close_workspace()
    native.create_workspace([0,8])
    try:
        assert not native.dll.llava_module_load_shared(str(directory/'text/layer-00.pte').encode(),native.workspace)
        print('PASS: undersized workspace rejected')
    finally:native.close_workspace()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode",choices=["resident","stream","compact","hybrid"],default="compact")
    parser.add_argument("--fixture",choices=["tiny","llava"],default="tiny")
    parser.add_argument("--tokens",type=int,default=6)
    parser.add_argument("--image",action="store_true")
    parser.add_argument("--snapshot-test",action="store_true")
    parser.add_argument("--compact-test",action="store_true")
    parser.add_argument("--prepare-layouts",action="store_true")
    parser.add_argument("--resident-mib",type=int,default=2048)
    parser.add_argument("--worker",action="store_true")
    args=parser.parse_args()
    if args.prepare_layouts:prepare_layouts(args.fixture);return 0
    if args.snapshot_test:tiny_snapshot_test();return 0
    if args.compact_test:compact_snapshot_test();return 0
    if not 1<=args.tokens<=32:raise ValueError("tokens must be in 1..32")
    if args.worker:
        output=Path(os.environ["LLAVA_RUN_DIR"]).resolve()
        if not output.is_relative_to(ROOT/"runs"):raise ValueError("invalid_run_directory")
        request=json.loads((output/"request.json").read_text(encoding="utf-8"))
        policy=Policy(**request["policy"]);limits=apply_current_process_limits(policy,kind="infer-native")
        snapshot=collect_snapshot(ROOT)
        if snapshot.training_status in ACTIVE:policy=replace(policy,block_heavy_while_training=True)
        decision=evaluate(snapshot,"infer-native",policy)
        if not decision.allowed:
            write_json(output/"worker-result.json",{"worker_status":"deferred","reason":decision.reasons,"second_preflight":asdict(snapshot)});return 2
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        result=execute(output,request["parameters"])
        write_json(output/"worker-result.json",{"worker_status":"succeeded","limits":limits,**result});return 0
    base=Policy.load(ROOT);snapshot=collect_snapshot(ROOT)
    if not 0<=args.resident_mib<=4096:raise ValueError("residency budget must be in 0..4096 MiB")
    estimate=2.5 if args.fixture=="tiny" else 9.5 if args.mode=="resident" else 5.+(args.resident_mib/1024 if args.mode=="hybrid" else 0)
    policy=replace(base,allow_gpu=False,block_heavy_while_training=snapshot.training_status!="unknown",
        estimated_memory_gib={**base.estimated_memory_gib,"infer-native":estimate})
    parameters={"experiment":"layer-streaming","mode":args.mode,"fixture":args.fixture,"image":args.image,"tokens":args.tokens,
        "training_policy_reason":"User confirmed training completed; offline old dashboard exception does not override newly observed active training"}
    if args.mode in ['compact','hybrid']:
        descriptor=ROOT/f'.dev/streaming-{args.fixture}-layouts.json'
        parameters['layout_sha256']=hashlib.sha256(descriptor.read_bytes()).hexdigest()
    if args.mode=='hybrid':
        measured=json.loads((ROOT/f'.dev/streaming-{args.fixture}-compact.json').read_text())
        if measured['status']!='succeeded' or measured['parameters']['layout_sha256']!=parameters['layout_sha256']:
            raise ValueError("run a matching compact benchmark before hybrid")
        profile=measured['result']['load_profile'];remaining=args.resident_mib*1024**2;keep=[]
        candidates=sorted((name for name in profile if name.startswith('layer-') or name in ['embedding','output']),
            key=lambda name:profile[name]['milliseconds']/profile[name]['count']/profile[name]['file_bytes'],reverse=True)
        for name in candidates:
            if profile[name]['file_bytes']<=remaining:keep.append(name);remaining-=profile[name]['file_bytes']
        parameters.update(keep_names=keep,resident_mib=args.resident_mib,residency_selection='greedy measured load ms / PTE bytes; not a hard RSS limit',
            profile_run=measured['run_id'])
    report=run_job(ROOT,"infer-native",[str(ROOT/".venv/Scripts/python.exe"),"-u",str(Path(__file__).resolve()),"--worker"],parameters,policy,
        snapshot_provider=lambda:snapshot,timeout_seconds=1800)
    write_json(ROOT/f".dev/streaming-{args.fixture}-{args.mode}.json",report)
    print(json.dumps({k:report.get(k) for k in ["run_id","status","report_path","peak_worker_rss_mib","peak_job_committed_mib","elapsed_seconds"]},indent=2))
    return 0 if report["status"]=="succeeded" else 1

if __name__=="__main__":raise SystemExit(main())
