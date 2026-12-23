"""Compatibility probes only. Their artifacts are not installed into the APK."""
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
from llava_mobile.jobs import write_json

def artifact(path):
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b""): digest.update(block)
    return {"path":str(path),"bytes":path.stat().st_size,"sha256":digest.hexdigest()}

def cabi_check(path, samples):
    """Exercise the actual generic C++ wrapper built for the Android integration.

    This DLL has the same pinned source/configuration, but is Windows/x86-64.
    It does not prove ARM64 numerical behavior or Android lifecycle handling.
    """
    import ctypes as c
    import numpy as np
    dll=c.CDLL(str(ROOT/".cache/native/host/llava_engine.dll"))
    dll.llava_module_load.argtypes=[c.c_char_p];dll.llava_module_load.restype=c.c_void_p
    dll.llava_module_destroy.argtypes=[c.c_void_p];dll.llava_module_destroy.restype=None
    dll.llava_engine_error.restype=c.c_char_p
    dll.llava_module_forward.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_size_t,c.POINTER(c.c_int64),c.c_size_t,c.c_int64,c.c_void_p,c.c_size_t]
    dll.llava_module_forward.restype=c.c_int
    handle=dll.llava_module_load(str(path).encode())
    if not handle:raise RuntimeError(dll.llava_engine_error().decode())
    maximum=0.0
    try:
        for values,position,reference in samples:
            data=np.ascontiguousarray(values.numpy(),dtype=np.float32)
            expected=reference.numpy();actual=np.empty(expected.shape,dtype=np.float32)
            shape=(c.c_int64*data.ndim)(*data.shape)
            result=dll.llava_module_forward(handle,1,data.ctypes.data,data.size,shape,data.ndim,position,actual.ctypes.data,actual.size)
            if result:raise RuntimeError(dll.llava_engine_error().decode())
            np.testing.assert_allclose(actual,expected,atol=2e-4,rtol=1e-3)
            maximum=max(maximum,float(np.max(np.abs(actual-expected))))
    finally:dll.llava_module_destroy(handle)
    return {"platform":"Windows x86-64","samples":len(samples),"max_absolute_error":maximum,"passed":True}

def export_text(output, parameters):
    import torch
    from executorch.examples.models.qwen3_5.convert_weights import convert_weights
    from executorch.examples.models.llama.export_llama_lib import export_llama
    from executorch.extension.llm.export.config.llm_config import LlmConfig, ModelType, DtypeOverride
    manifest=json.loads((ROOT / "models/manifests/qwen3.5-0.8b-source.json").read_text())
    snapshot=Path(manifest["snapshot_path"])
    checkpoint=output / "text-meta.pth"
    convert_weights(str(snapshot),str(checkpoint))
    gc.collect()
    cfg=LlmConfig()
    cfg.base.model_class=ModelType.qwen3_5_0_8b
    cfg.base.checkpoint=str(checkpoint)
    # The wheel omits example JSON resources; use the matching pinned source.
    cfg.base.params=str(ROOT / ".cache/native/executorch-1.5.1/examples/models/qwen3_5/config/0_8b_config.json")
    cfg.base.metadata=json.dumps({"get_bos_id":248045,"get_eos_ids":[248046,248044]})
    cfg.model.use_kv_cache=True
    cfg.model.use_sdpa_with_kv_cache=False  # portable operators match the existing generic APK runtime
    cfg.model.enable_dynamic_shape=False
    cfg.model.dtype_override=DtypeOverride.fp32
    cfg.export.max_seq_length=parameters["context_length"]
    cfg.export.max_context_length=parameters["context_length"]
    cfg.export.output_dir=str(output)
    cfg.export.output_name=str(output / "qwen3.5-0.8b-text-fp32.pte")
    cfg.backend.xnnpack.enabled=True
    cfg.backend.xnnpack.extended_ops=True
    started=time.perf_counter()
    result=Path(export_llama(cfg))
    return {"stage":"export-text","scope":"text only; FP32 static one-token input; no quantization",
        "artifact":artifact(result),"elapsed_export_ms":(time.perf_counter()-started)*1000,
        "use_sdpa_with_kv_cache_custom_op":False,"context_length":parameters["context_length"],"runtime_verified":False,
        "upstream_config":artifact(Path(cfg.base.params))}

def native_text(output, parameters):
    import numpy as np
    import torch
    from executorch.runtime import Runtime
    reference=Path(parameters["reference_run"])
    exported=json.loads((Path(parameters["text_export_run"])/"worker-result.json").read_text(encoding="utf-8"))
    path=Path(exported["artifact"]["path"])
    if artifact(path)["sha256"] != exported["artifact"]["sha256"]: raise ValueError("pte_integrity")
    sample=json.loads((reference/"reference-text-input.json").read_text())
    expected=torch.from_numpy(np.fromfile(reference/"reference-text-first-logits.f32",dtype='<f4'))
    program=Runtime.get().load_program(str(path)); method=program.load_method("forward")
    tests=[]
    for repeat in range(2):
        started=time.perf_counter()
        for pos,token in enumerate(sample["ids"]):
            logits=method.execute([torch.tensor([[token]],dtype=torch.int64),torch.tensor([pos],dtype=torch.int64)])[0].clone().reshape(-1)
        relative_l2=float(torch.linalg.vector_norm(logits-expected)/torch.linalg.vector_norm(expected))
        maximum=float((logits-expected).abs().max())
        tokens=[]; position=len(sample["ids"])
        for _ in range(12):
            token=int(logits.argmax());tokens.append(token)
            if token in [248046,248044]:break
            logits=method.execute([torch.tensor([[token]],dtype=torch.int64),torch.tensor([position],dtype=torch.int64)])[0].clone().reshape(-1)
            position+=1
        expected_ids=json.loads((reference/"reference-cases.json").read_text(encoding="utf-8"))[0]["generated_token_ids"]
        row={"repeat":repeat,"relative_l2":relative_l2,"max_absolute_error":maximum,"generated_ids":tokens,
            "matches_reference_tokens":tokens==expected_ids,"elapsed_ms":(time.perf_counter()-started)*1000}
        tests.append(row); print(json.dumps(row),flush=True)
        if not torch.isfinite(logits).all() or relative_l2 > 1e-3 or tokens != expected_ids:
            write_json(output/"native-comparison.json",tests)
            raise ValueError("native_text_reference_mismatch")
    write_json(output/"native-comparison.json",tests)
    return {"stage":"native-text","tests":tests,"artifact":exported["artifact"],"runtime_verified":True,
        "scope":"text-only CPU PTE numerical/greedy/reset comparison; not Android or multimodal integration"}

def export_vision(output, parameters):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision
    from transformers.vision_utils import get_vision_position_ids, get_vision_interpolation_indices_and_weights
    source=json.loads((ROOT / "models/manifests/qwen3.5-0.8b-source.json").read_text())
    model=Qwen3_5ForConditionalGeneration.from_pretrained(source["snapshot_path"],local_files_only=True,
        trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
    visual=model.model.visual
    del model; gc.collect()
    inputs=torch.load(Path(parameters["reference_run"])/"vision-input.pt",weights_only=True)
    pixels,grid=inputs["pixel_values"],inputs["image_grid_thw"]
    if grid.tolist() != [[1,20,20]]: raise ValueError("probe_requires_single_320px_image")
    with torch.no_grad():
        expected=visual(pixels,grid).pooler_output.clone()
        indices,weights=get_vision_interpolation_indices_and_weights(grid,visual.num_grid_per_side,
            mode=visual.interpolation_mode,align_corners=visual.interpolation_align_corners,spatial_merge_size=2)
        learned_positions=(visual.pos_embed(indices)*weights[:,:,None]).sum(1)
        positions=get_vision_position_ids(grid,2)
        cos,sin=visual.rotary_pos_emb(torch.zeros(400,768),positions)
    class Vision(torch.nn.Module):
        """Single fixed grid adapter; keeps the learned weights unchanged.

        One patch-sized Conv3d is exactly a Linear over the already flattened
        patch. One image needs no dynamic attention-segment splitting.
        """
        def __init__(self):
            super().__init__();self.visual=visual
            self.register_buffer("positions",learned_positions.detach())
            self.register_buffer("cos",cos.detach());self.register_buffer("sin",sin.detach())
        def forward(self,pixels):
            proj=self.visual.patch_embed.proj
            h=torch.nn.functional.linear(pixels,proj.weight.flatten(1),proj.bias)+self.positions
            for block in self.visual.blocks:
                attn=block.attn
                q,k,v=attn.qkv(block.norm1(h)).reshape(400,3,attn.num_heads,-1).permute(1,0,2,3).unbind(0)
                q,k=apply_rotary_pos_emb_vision(q,k,self.cos,self.sin)
                q,k,v=[value.transpose(0,1).unsqueeze(0) for value in [q,k,v]]
                scores=torch.softmax(torch.matmul(q,k.transpose(-1,-2))*attn.scaling,dim=-1)
                value=torch.matmul(scores,v).transpose(1,2).reshape(400,768)
                h=h+attn.proj(value)
                h=h+block.mlp(block.norm2(h))
            return self.visual.merger(h)
    wrapper=Vision().eval();args=(pixels,)
    with torch.no_grad():torch.testing.assert_close(wrapper(*args),expected,atol=2e-4,rtol=1e-3)
    torch.save({"inputs":args,"expected":expected},output/"vision-reference.pt")
    with torch.no_grad():graph=torch.export.export(wrapper,args,strict=False)
    torch.export.save(graph,output/"qwen-vision.pt2")
    return {"stage":"export-vision","artifact":artifact(output/"qwen-vision.pt2"),
        "input_shapes":[list(v.shape) for v in args],"output_shape":list(expected.shape),
        "grid_thw":grid.tolist(),"adapter":"fixed single 320px image; patch Conv3d as Linear, static attention segments",
        "scope":"torch.export graph and eager adapter comparison only; no ExecuTorch runtime assertion"}

def layer_reference(output, parameters):
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    manifest=json.loads((ROOT / "models/manifests/qwen3.5-0.8b-source.json").read_text())
    model=Qwen3_5ForConditionalGeneration.from_pretrained(manifest["snapshot_path"],local_files_only=True,
        trust_remote_code=False,dtype=torch.float32,attn_implementation="eager").eval()
    prompt=json.loads((Path(parameters["reference_run"])/"reference-text-input.json").read_text())["ids"]
    samples={0:[],3:[]}; position=0
    def capture(index):
        def hook(module,args,kwargs,result):
            x=args[0] if args else kwargs["hidden_states"]
            y=result[0] if isinstance(result,tuple) else result
            samples[index].append({"position":position,"input":x.detach().clone(),"output":y.detach().clone()})
        return hook
    hooks=[model.model.language_model.layers[i].register_forward_hook(capture(i),with_kwargs=True) for i in samples]
    with torch.inference_mode():
        for length in [len(prompt),3]:
            cache=None
            for position,token in enumerate(prompt[:length]):
                result=model(input_ids=torch.tensor([[token]]),past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=result.past_key_values
    for hook in hooks:hook.remove()
    torch.save(samples,output/"layer-reference.pt")
    return {"stage":"layer-reference","layers":list(samples),"samples_per_layer":len(samples[0]),
        "scope":"independent HF single-token cache trajectory and reset, real checkpoint weights"}

def export_layers(output, parameters):
    import torch
    from safetensors import safe_open
    from executorch.examples.models.llama.model_args import ModelArgs
    from executorch.examples.models.llama.rope import Rope
    from executorch.examples.models.llama.attention import AttentionMHA, AttentionGatedDeltaNet
    from executorch.examples.models.llama.llama_transformer import TransformerBlock
    from executorch.examples.models.qwen3_5.convert_weights import _QWEN_3_5_TO_META
    from executorch.examples.models.checkpoint import get_mapped_key
    from executorch.exir import to_edge_transform_and_lower, ExecutorchBackendConfig
    from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.runtime import Runtime
    from llava_mobile.text_components import SliceKVCache
    manifest=json.loads((ROOT / "models/manifests/qwen3.5-0.8b-source.json").read_text())
    source=Path(manifest["snapshot_path"])
    index=json.loads((source/"model.safetensors.index.json").read_text())["weight_map"]
    config=json.loads((ROOT/".cache/native/executorch-1.5.1/examples/models/qwen3_5/config/0_8b_config.json").read_text())
    args=ModelArgs(**config,max_batch_size=1,max_seq_len=512,max_context_len=512,
        use_kv_cache=True,use_sdpa_with_kv_cache_op=False,enable_dynamic_shape=False,apply_embedding=False)
    samples=torch.load(Path(parameters["layer_reference_run"])/"layer-reference.pt",weights_only=True)
    class Layer(torch.nn.Module):
        def __init__(self,i):
            super().__init__();self.rope=Rope(args)
            cls=AttentionGatedDeltaNet if i==0 else AttentionMHA
            self.block=TransformerBlock(args,cls(args,i,self.rope),layer_id=i)
            if i==3:self.block.attention.kv_cache=SliceKVCache(args)
        def forward(self,x,position):
            cos,sin=self.rope.get_freqs(position,x.shape[1])
            return self.block(x,cos,sin,{"input_pos":position})[0]
    results=[]
    for i in [0,3]:
        module=Layer(i).eval();prefix=f"model.language_model.layers.{i}."
        weights={}
        selected=[name for name in index if name.startswith(prefix)]
        for shard in set(index[name] for name in selected):
            with safe_open(source/shard,framework="pt",device="cpu") as sf:
                for name in selected:
                    if index[name]!=shard:continue
                    mapped=get_mapped_key(name.replace("model.language_model.","model.",1),_QWEN_3_5_TO_META)
                    weights[mapped.removeprefix(f"layers.{i}.")]=sf.get_tensor(name).float()
        loaded=module.block.load_state_dict(weights,strict=False)
        if loaded.unexpected_keys or any(name in dict(module.block.named_parameters()) for name in loaded.missing_keys):raise ValueError(f"layer_load: {loaded}")
        # The distributed Python runtime and current app C++ runtime do not
        # register llama::gated_delta_rule.out. Use the upstream math fallback
        # only inside this probe; never modify installed library files.
        with patch("executorch.examples.models.llama.attention._get_gated_delta_rule_op",lambda:None), torch.no_grad():
            errors=[]
            for sample in samples[i]:
                actual=module(sample["input"],torch.tensor([sample["position"]]))
                torch.testing.assert_close(actual,sample["output"],atol=2e-4,rtol=1e-3)
                errors.append(float((actual-sample["output"]).abs().max()))
            for name,buffer in module.named_buffers():
                if name.endswith(("k_cache","v_cache","conv_state","recurrent_state")):buffer.zero_()
            graph=torch.export.export(module,(samples[i][0]["input"],torch.tensor([0])),strict=False)
            edge=to_edge_transform_and_lower(graph,partitioner=[XnnpackPartitioner()]).to_executorch(
                ExecutorchBackendConfig(passes=[InitializedMutableBufferPass([""])]))
            initialized_bytes=sum(len(b.storage) for b in (edge._emitter_output.mutable_data or []))
            if not initialized_bytes:raise ValueError("cache_initial_state_not_serialized")
        path=output/f"qwen-layer-{i:02}-fp32.pte"
        with path.open("wb") as stream:edge.write_to_file(stream)
        del edge,graph,module,weights;gc.collect()
        program=Runtime.get().load_program(str(path));method=program.load_method("forward")
        native_errors=[]
        for sample in samples[i]:
            actual=method.execute([sample["input"],torch.tensor([sample["position"]])])[0].clone()
            torch.testing.assert_close(actual,sample["output"],atol=2e-4,rtol=1e-3)
            native_errors.append(float((actual-sample["output"]).abs().max()))
        wrapper_result=cabi_check(path,[(s["input"],s["position"],s["output"]) for s in samples[i]])
        results.append({"layer":i,"type":config["layer_types"][i],"artifact":artifact(path),"cabi":wrapper_result,
            "samples":len(samples[i]),"initialized_cache_bytes":initialized_bytes,
            "eager_max_absolute_error":max(errors),"native_max_absolute_error":max(native_errors)})
        write_json(output/"layer-results.json",results)
        del method,program;gc.collect()
    return {"stage":"export-layers","layers":results,"runtime_verified":True,
        "scope":"two representative real-weight FP32 layers with cache/reset; not full model or Android"}

def lower_vision(output, parameters):
    import torch
    from executorch.exir import to_edge_transform_and_lower, ExecutorchBackendConfig
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.partition.config import ALL_PARTITIONER_CONFIGS
    from executorch.runtime import Runtime
    directory=Path(parameters["vision_export_run"])
    graph=torch.export.load(directory/"qwen-vision.pt2")
    baseline=torch.load(directory/"vision-reference.pt",weights_only=True)
    # XNNPACK's GELU visitor drops the approximate='tanh' argument. Keep GELU
    # in the portable runtime to preserve Qwen's trained activation function.
    configs=[c for c in ALL_PARTITIONER_CONFIGS if c.__name__ != "GeluConfig"]
    model=to_edge_transform_and_lower(graph,partitioner=[XnnpackPartitioner(configs=configs)]).to_executorch(ExecutorchBackendConfig())
    path=output/"qwen3.5-0.8b-vision-fp32.pte"
    with path.open("wb") as stream:model.write_to_file(stream)
    del model,graph;gc.collect()
    program=Runtime.get().load_program(str(path)); method=program.load_method("forward")
    actual=method.execute(list(baseline["inputs"]))[0].clone()
    comparison={"max_absolute_error":float((actual-baseline["expected"]).abs().max()),
        "relative_l2":float(torch.linalg.vector_norm(actual-baseline["expected"])/torch.linalg.vector_norm(baseline["expected"]))}
    write_json(output/"vision-comparison.json",comparison)
    torch.testing.assert_close(actual,baseline["expected"],atol=2e-4,rtol=1e-3)
    wrapper_result=cabi_check(path,[(baseline["inputs"][0],-1,baseline["expected"])])
    return {"stage":"lower-vision","artifact":artifact(path),"output_shape":list(actual.shape),
        **comparison,"runtime_verified":True,"cabi":wrapper_result,"portable_operators":["aten.gelu.out (approximate=tanh)"],
        "scope":"one fixed image grid CPU component; not full VLM or Android"}

def run(stage,output,parameters):
    import torch
    torch.set_num_threads(6);torch.set_num_interop_threads(1)
    os.environ["FLATC_EXECUTABLE"]=str(ROOT/".venv/Scripts/flatc.exe")
    return {"export-text":export_text,"native-text":native_text,"export-vision":export_vision,"lower-vision":lower_vision,
        "layer-reference":layer_reference,"export-layers":export_layers}[stage](output,parameters)
