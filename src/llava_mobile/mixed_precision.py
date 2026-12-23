"""Explicit, independently verified higher-precision component overrides."""

import hashlib
import json
import os
from pathlib import Path


def load_down_projection_override(bundle: Path, component: str, context_length: int, *, attention_output=False):
    import torch
    from safetensors import safe_open
    from .text_components import load_component, source_candidates
    if not component.startswith("layer-"):
        raise ValueError("projection_override_requires_decoder_layer")
    model = load_component(bundle, component, context_length, quantize=True)
    index = json.loads((bundle / "model.safetensors.index.json").read_text())["weight_map"]
    names = ["block.feed_forward.w2"]
    if attention_output:
        names.append("block.attention.wo")
    for name in names:
        key = next(k for k in source_candidates(component, name + ".weight") if k in index)
        path = (bundle / index[key]).resolve()
        if not path.is_relative_to(bundle.resolve()):
            raise ValueError("checkpoint_shard_outside_bundle")
        with safe_open(path, framework="pt", device="cpu", backend="pread") as reader:
            weight = reader.get_tensor(key).float()
        projection = model.get_submodule(name)
        if weight.shape != projection.weight.shape:
            raise ValueError("override_weight_shape_mismatch")
        projection.weight = torch.nn.Parameter(weight, requires_grad=False)
    return model.eval()


def run(root: Path, parameters: dict, output: Path):
    from importlib.metadata import version
    from transformers import LlavaConfig
    from .inference import torch_setup
    from .registry import load_bundle
    from .text_components import artifact_info, export_component, validated_cached_component
    from .jobs import write_json
    torch_setup()
    bundle, source = load_bundle(root)
    config = LlavaConfig.from_pretrained(bundle, local_files_only=True).text_config
    component, context = parameters["component"], parameters["context_length"]
    attention_output = parameters.get("float_attention_output", False)
    precision = "8da4w-group128-bf16-scales; feed_forward.w2 FP32"
    if attention_output:
        precision += "; attention.wo FP32"
    identity = {"core_compiler_sha256": hashlib.sha256((Path(__file__).parent / "text_components.py").read_bytes()).hexdigest(),
                "override_compiler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_manifest_sha256": hashlib.sha256((root / "models/manifests/llava-export-source.json").read_bytes()).hexdigest(),
                "context_length": context, "max_prefill_tokens": min(32, context),
                "precision": precision,
                "versions": {key: version(key) for key in ("torch", "executorch", "torchao", "transformers", "safetensors")}}
    build_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = root / "models/bundles" / ("text-overrides-" + build_id[:16])
    directory.mkdir(parents=True, exist_ok=True)
    cached = validated_cached_component(directory, component, build_id)
    if cached:
        return {"mode": "export-text-override", "cache_hit": True, **cached}
    print(f"{component}: {precision}", flush=True)
    model = load_down_projection_override(bundle, component, context, attention_output=attention_output)
    result = export_component(model, component, output / (component + ".pte"), context, config.hidden_size)
    origin = Path(result["artifact"]["path"])
    target = directory / origin.name
    if target.exists():
        if artifact_info(target)["sha256"] != result["artifact"]["sha256"]:
            raise ValueError("override_artifact_conflict")
    else:
        os.link(origin, target)
    result["artifact"].update(path=str(target), filename=target.name)
    record = {"build_id": build_id, "identity": identity, "model_id": source["model_id"],
              "recipe_revision": source["recipe_revision"], "hidden_size": config.hidden_size,
              "vocab_size": config.vocab_size, "num_layers": config.num_hidden_layers,
              "context_length": context, "max_prefill_tokens": min(32, context),
              "validation_run": output.name, **result}
    write_json(directory / (component + ".json"), record)
    return {"mode": "export-text-override", "cache_hit": False, **record}
