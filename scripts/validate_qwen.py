"""Run bounded Qwen reference/export experiments without changing the app model."""
import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
from llava_mobile.jobs import run_job, write_json
from llava_mobile.resources import ACTIVE, Policy, apply_current_process_limits, collect_snapshot, evaluate

def probe_worker_decision(snapshot, kind, policy):
    # The offline-dashboard exception never authorizes running alongside a
    # newly observed active training job, including between the two gates.
    if snapshot.training_status in ACTIVE:
        policy=replace(policy,block_heavy_while_training=True)
    return evaluate(snapshot,kind,policy)


def source():
    manifest = json.loads((ROOT / "models/manifests/qwen3.5-0.8b-source.json").read_text(encoding="utf-8"))
    if manifest["status"] != "downloaded_and_verified" or manifest["revision"] != "2fc06364715b967f1860aea9cf38778875588b17":
        raise ValueError("unexpected_qwen_source")
    return manifest, Path(manifest.get("bundle_path",manifest["snapshot_path"]))


def reference(output, parameters):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from transformers.generation.streamers import BaseStreamer
    torch.set_num_threads(6); torch.set_num_interop_threads(1); torch.manual_seed(0)
    manifest, snapshot = source()
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    # Bound mobile-oriented inputs instead of the model's huge default image cap.
    processor.image_processor.size = {"shortest_edge": 256 * 256, "longest_edge": 384 * 384}
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(snapshot, local_files_only=True,
        trust_remote_code=False, dtype=torch.float32, attn_implementation="eager", output_loading_info=True)
    model.eval()
    if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
        raise ValueError(f"invalid_model_load: {loading}")
    loading = {key: sorted(value) if isinstance(value, set) else value for key, value in loading.items()}
    load_ms = (time.perf_counter() - started) * 1000
    print(f"Loaded reference in {load_ms:.0f} ms; {loading}", flush=True)
    fixtures = ROOT / ".dev/qwen/fixtures"; fixtures.mkdir(parents=True, exist_ok=True)
    for name, color in [("red", (255,0,0)), ("blue", (0,0,255))]:
        Image.new("RGB", (320,320), color).save(fixtures / f"{name}.png")
    cases = [
        {"id":"text-math", "prompt":"2+3等于多少？只写答案。", "image":None, "keywords":["5","五"]},
        {"id":"text-chinese", "prompt":"请用一句中文解释什么是离线运行。", "image":None, "keywords":["网络","联网"]},
        {"id":"image-pier", "prompt":"请用一句中文描述图片中的主要内容，不要猜测拍摄地点。", "image":ROOT / "apps/chat/public/example-pier.png", "keywords":["栈桥","码头","湖","桥"]},
        {"id":"image-followup", "prompt":"前景的栈桥主要是什么材质？简短回答。", "image":ROOT / "apps/chat/public/example-pier.png", "keywords":["木"]},
        {"id":"image-red", "prompt":"图片主要是什么颜色？只用中文回答颜色。", "image":fixtures / "red.png", "keywords":["红"]},
        {"id":"image-blue", "prompt":"图片主要是什么颜色？只用中文回答颜色。", "image":fixtures / "blue.png", "keywords":["蓝"]},
    ]
    class TimingStreamer(BaseStreamer):
        def __init__(self): self.prompt_seen=False; self.first=None
        def put(self, value):
            if not self.prompt_seen: self.prompt_seen=True
            elif self.first is None: self.first=time.perf_counter()
        def end(self): pass
    results = []; caption = None
    for case in cases:
        messages = [{"role":"system","content":"你是一个简洁、可靠的中文助手。"}]
        content = []
        image = Image.open(case["image"]).convert("RGB") if case["image"] else None
        if image: content.append({"type":"image","image":image})
        if case["id"] == "image-followup":
            content.append({"type":"text","text":cases[2]["prompt"]})
            messages.extend([{"role":"user","content":content},{"role":"assistant","content":caption}])
            content = []
        content.append({"type":"text","text":case["prompt"]}); messages.append({"role":"user","content":content})
        prepared = time.perf_counter()
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors="pt")
        preprocess_ms=(time.perf_counter()-prepared)*1000
        print(f"Run {case['id']}: {inputs['input_ids'].shape[-1]} input tokens", flush=True)
        if inputs['input_ids'].shape[-1] > 512: raise ValueError("test_context_budget_exceeded")
        if case["id"] == "text-math":
            with torch.inference_mode(): golden = model(**inputs, use_cache=False, logits_to_keep=1).logits[0,-1].float().cpu()
            golden.numpy().tofile(output / "reference-text-first-logits.f32")
            write_json(output / "reference-text-input.json", {"ids":inputs["input_ids"][0].tolist(),"vocab":golden.numel()})
        if case["id"] == "image-pier":
            torch.save({key:value for key,value in inputs.items() if key in ["pixel_values","image_grid_thw"]}, output / "vision-input.pt")
        streamer=TimingStreamer(); began=time.perf_counter()
        with torch.inference_mode(): generated=model.generate(**inputs, do_sample=False, max_new_tokens=96,
            use_cache=True, eos_token_id=[248046,248044], streamer=streamer)
        finished=time.perf_counter()
        ids=generated[0,inputs["input_ids"].shape[-1]:].tolist()
        answer=processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
        if case["id"] == "image-pier": caption=answer
        row={"id":case["id"],"prompt":case["prompt"],"answer":answer,"generated_token_ids":ids,
            "input_tokens":inputs["input_ids"].shape[-1],"generated_tokens_including_eos":len(ids),
            "preprocessing_ms":preprocess_ms,"warm_ttft_ms":(streamer.first-began)*1000 if streamer.first else None,
            "generation_ms":(finished-began)*1000,
            "decode_tokens_per_second":(len(ids)-1)/(finished-streamer.first) if len(ids)>1 and streamer.first else None,
            "image_grid_thw":inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None,
            "image_sha256":hashlib.sha256(case["image"].read_bytes()).hexdigest() if case["image"] else None,
            "contains_chinese":any('\u4e00' <= c <= '\u9fff' for c in answer),
            "keyword_smoke_pass":any(word in answer for word in case["keywords"]),
            "keyword_smoke_expected":case["keywords"],
            "finish_reason":"eos" if ids and ids[-1] in [248046,248044] else "length"}
        results.append(row); write_json(output / "reference-cases.json", results)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    return {"model_id":manifest["model_id"],"revision":manifest["revision"],"device":"cpu","dtype":"float32",
        "versions":{name:importlib.metadata.version(name) for name in ["torch","transformers","tokenizers","safetensors"]},
        "load_ms":load_ms,"loading_info":loading,"max_image_pixels":384*384,"max_new_tokens":96,
        "sampling":"greedy; enable_thinking=False","cases":results,"formal_accuracy_evaluation":False,
        "ttft_scope":"generation call through first output token; excludes load and preprocessing"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["reference","export-text","native-text","export-vision","lower-vision","layer-reference","export-layers","mobile-export","mobile-reference","mobile-verify"], default="reference")
    parser.add_argument("--worker", action="store_true")
    args=parser.parse_args()
    if args.worker:
        output=Path(os.environ["LLAVA_RUN_DIR"]).resolve()
        if not output.is_relative_to(ROOT / "runs"): raise ValueError("invalid_run_directory")
        request=json.loads((output / "request.json").read_text(encoding="utf-8"))
        policy=Policy(**request["policy"]); limits=apply_current_process_limits(policy, kind=request["kind"])
        snapshot=collect_snapshot(ROOT); decision=probe_worker_decision(snapshot, request["kind"], policy)
        if not decision.allowed:
            write_json(output / "worker-result.json", {"worker_status":"deferred","reason":decision.reasons,"second_preflight":asdict(snapshot)})
            return 2
        os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_HOME=str(ROOT / ".cache/runtime/artifacts/huggingface"))
        if args.stage == "reference": result=reference(output, request["parameters"])
        elif args.stage.startswith("mobile-"):
            from qwen_mobile_validation import run as mobile_run
            result=mobile_run(args.stage, output, request["parameters"])
        else:
            from qwen_export_probe import run
            result=run(args.stage, output, request["parameters"])
        write_json(output / "worker-result.json", {"worker_status":"succeeded","limits":limits,**result})
        return 0
    manifest,_=source()
    base=Policy.load(ROOT)
    kind="reference" if args.stage in ["reference","native-text","layer-reference","mobile-reference","mobile-verify"] else "export"
    snapshot=collect_snapshot(ROOT)
    policy=replace(base, allow_gpu=False, block_heavy_while_training=snapshot.training_status != "unknown",
        estimated_memory_gib={**base.estimated_memory_gib,"reference":6.0,"export":9.0})
    python=ROOT / (".venv-qwen" if args.stage in ["reference","export-vision","layer-reference","mobile-reference"] else ".venv") / "Scripts/python.exe"
    parameters={"model_id":manifest["model_id"],"revision":manifest["revision"],"stage":args.stage,
        "training_policy_reason":"User confirmed prior training finished; old dashboard offline. Override limited to this experiment, CPU only.",
        "context_length":512}
    for stage, key in [("reference","reference_run"),("export-text","text_export_run"),("export-vision","vision_export_run"),("layer-reference","layer_reference_run")]:
        record=ROOT / f".dev/qwen/{stage}-latest.json"
        if record.is_file():
            prior=json.loads(record.read_text(encoding="utf-8"))
            if prior["status"] == "succeeded": parameters[key]=str(Path(prior["report_path"]).parent)
    report=run_job(ROOT,kind,[str(python),"-u",str(Path(__file__).resolve()),"--stage",args.stage,"--worker"],parameters,policy,
        snapshot_provider=lambda:snapshot,timeout_seconds=3600)
    write_json(ROOT / f".dev/qwen/{args.stage}-latest.json",report)
    print(json.dumps({k:report.get(k) for k in ["run_id","status","error_code","report_path","peak_job_committed_mib","elapsed_seconds"]},indent=2))
    return 0 if report["status"] == "succeeded" else 1

if __name__ == "__main__": raise SystemExit(main())
