"""Bounded-memory LLaVA text components, using the pinned official blocks."""

import gc
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from transformers import LlavaConfig


def model_args(config, context_length):
    from executorch.examples.models.llama.model_args import ModelArgs
    if config.model_type != "llama" or config.hidden_act != "silu":
        raise ValueError("unsupported_text_architecture")
    rope = getattr(config, "rope_parameters", None) or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("unsupported_rope_scaling")
    return ModelArgs(dim=config.hidden_size, hidden_dim=config.intermediate_size,
                     n_layers=config.num_hidden_layers, n_heads=config.num_attention_heads,
                     n_kv_heads=config.num_key_value_heads, vocab_size=config.vocab_size,
                     norm_eps=config.rms_norm_eps, max_batch_size=1,
                     max_seq_len=min(32, context_length), max_context_len=context_length,
                     use_kv_cache=True, enable_dynamic_shape=True, use_hf_rope=True,
                     apply_embedding=False, rope_theta=rope.get("rope_theta", 10000.0))


class DecoderLayer(torch.nn.Module):
    def __init__(self, args, index):
        super().__init__()
        from executorch.examples.models.llama.attention import AttentionMHA
        from executorch.examples.models.llama.llama_transformer import TransformerBlock
        from executorch.examples.models.llama.rope import Rope
        self.rope = Rope(args)
        self.block = TransformerBlock(args, AttentionMHA(args, index, self.rope), layer_id=index)
        self.block.attention.kv_cache = SliceKVCache(args)

    def forward(self, embeddings, input_pos):
        cos, sin = self.rope.get_freqs(input_pos, embeddings.shape[1])
        return self.block(embeddings, cos, sin, {"input_pos": input_pos})[0]


class SliceKVCache(torch.nn.Module):
    """Cache update using a kernel shipped by the Windows native runtime."""
    def __init__(self, args):
        super().__init__()
        self.capacity = args.max_context_len
        shape = (1, args.n_kv_heads, self.capacity, args.head_dim)
        self.register_buffer("k_cache", torch.zeros(shape, device="cpu"))
        self.register_buffer("v_cache", torch.zeros(shape, device="cpu"))

    def update(self, input_pos, k, v):
        start = input_pos[0].item()
        torch._check(start >= 0)
        torch._check(start + k.shape[2] <= self.capacity)
        self.k_cache.copy_(torch.slice_scatter(self.k_cache, k, dim=2, start=start, end=start + k.shape[2]))
        self.v_cache.copy_(torch.slice_scatter(self.v_cache, v, dim=2, start=start, end=start + v.shape[2]))
        return self.k_cache, self.v_cache


class OutputHead(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        from executorch.examples.models.llama.norm import RMSNorm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.output = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, embeddings):
        return self.output(self.norm(embeddings[:, -1, :]))


LAYER_KEYS = {
    "attention.wq": "self_attn.q_proj", "attention.wk": "self_attn.k_proj",
    "attention.wv": "self_attn.v_proj", "attention.wo": "self_attn.o_proj",
    "attention_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
    "feed_forward.w1": "mlp.gate_proj", "feed_forward.w2": "mlp.down_proj",
    "feed_forward.w3": "mlp.up_proj",
}


def source_candidates(component, parameter):
    if component == "embedding":
        suffix = "embed_tokens.weight"
    elif component == "output":
        if parameter == "output.weight":
            return ["language_model.lm_head.weight", "lm_head.weight"]
        suffix = "norm.weight"
    else:
        index = int(component.removeprefix("layer-"))
        name = parameter.removeprefix("block.").removesuffix(".weight")
        suffix = f"layers.{index}.{LAYER_KEYS[name]}.weight"
    return ["language_model.model." + suffix, "model.language_model." + suffix, "model." + suffix]


def load_component(bundle: Path, component: str, context_length: int, quantize=False):
    from safetensors import safe_open
    bundle = bundle.resolve()
    full_config = LlavaConfig.from_pretrained(bundle, local_files_only=True)
    config = full_config.text_config
    args = model_args(config, context_length)
    with torch.device("meta"):
        if component == "embedding":
            model = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        elif component == "output":
            model = OutputHead(config)
        elif component.startswith("layer-") and component.removeprefix("layer-").isdigit():
            index = int(component.removeprefix("layer-"))
            if not 0 <= index < config.num_hidden_layers:
                raise ValueError("layer_index_out_of_range")
            model = DecoderLayer(args, index)
        else:
            raise ValueError("unknown_text_component")
    weight_map = json.loads((bundle / "model.safetensors.index.json").read_text())["weight_map"]
    pending = []
    for name, parameter in model.named_parameters():
        key = next((k for k in source_candidates(component, name) if k in weight_map), None)
        if key is None and component == "output" and name == "output.weight" and full_config.tie_word_embeddings:
            key = next((k for k in source_candidates("embedding", "weight") if k in weight_map), None)
        if key is None:
            raise ValueError(f"missing_component_weight: {component}/{name}")
        path = (bundle / weight_map[key]).resolve()
        if not path.is_relative_to(bundle):
            raise ValueError("checkpoint_shard_outside_bundle")
        pending.append((name, tuple(parameter.shape), key, path))
    for name, shape, key, path in pending:
        with safe_open(path, framework="pt", device="cpu", backend="pread") as reader:
            value = reader.get_tensor(key).float()
        if tuple(value.shape) != shape:
            raise ValueError(f"component_weight_shape_mismatch: {name}")
        prefix, _, leaf = name.rpartition(".")
        parent = model.get_submodule(prefix) if prefix else model
        setattr(parent, leaf or name, torch.nn.Parameter(value, requires_grad=False))
        del value
        if quantize and isinstance(parent, torch.nn.Linear):
            from torchao.quantization import Int8DynamicActivationIntxWeightConfig, quantize_
            from torchao.quantization.granularity import PerGroup
            quantize_(parent, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4,
                                                                  weight_granularity=PerGroup(128),
                                                                  weight_scale_dtype=torch.bfloat16))
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("component_has_unmaterialized_state")
    return model.eval()


def artifact_info(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def compare_component(reference, result, *, quantized, enforce=True):
    if reference.shape != result.shape:
        raise ValueError("component_output_shape_mismatch")
    if not torch.isfinite(reference).all() or not torch.isfinite(result).all():
        raise ValueError("nonfinite_component_output")
    delta = result.double() - reference.double()
    relative = (delta.norm() / reference.double().norm().clamp_min(1e-12)).item()
    comparison = {"max_absolute_error": delta.abs().max().item(), "relative_l2": relative,
                  "sqnr_db": -20 * math.log10(relative) if relative else None,
                  "exact_match": relative == 0,
                  "pointwise_exceedances": int((delta.abs() > (2e-3 + 1e-3 * reference.double().abs())).sum())}
    if enforce:
        if relative > 1e-3:
            raise AssertionError(f"component_native_relative_l2_exceeded: {relative}")
        if not quantized:
            torch.testing.assert_close(result, reference, atol=2e-3, rtol=1e-3)
    return comparison


def export_component(model, component, path: Path, context_length: int, hidden_size: int):
    from executorch.backends.xnnpack.partition.config.xnnpack_config import ConfigPrecisionType
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
    from executorch.exir.passes import MemoryPlanningPass
    from executorch.exir.passes.quant_fusion_pass import QuantFusionPass
    from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
    from executorch.runtime import Runtime
    from .jobs import write_json
    flatc = Path(sys.executable).parent / ("flatc.exe" if os.name == "nt" else "flatc")
    os.environ.setdefault("FLATC_EXECUTABLE", str(flatc))
    started = time.perf_counter()
    layer = component.startswith("layer-")
    embedding = component == "embedding"
    quantized = any(isinstance(m, torch.nn.Linear) and hasattr(m.weight, "qdata") for m in model.modules())
    generator = torch.Generator().manual_seed(31)
    def inputs(length, position):
        if embedding:
            return (torch.randint(0, model.num_embeddings, (1, length), generator=generator),)
        x = torch.randn(1, length, hidden_size, generator=generator)
        return (x, torch.tensor([position])) if layer else (x,)
    samples = [inputs(n, p) for n, p in [(4, 0), (1, 4), (1, 5), (4, 0), (1, 4)]]
    # A restarted session must give the same answers for the same inputs.
    samples[3], samples[4] = samples[0], samples[1]
    token_dim = torch.export.Dim("tokens", min=1, max=min(32, context_length))
    dynamic = ({1: token_dim}, {0: 1}) if layer else ({1: token_dim},)
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        expected = [model(*sample).clone() for sample in samples]
        for name, buffer in model.named_buffers():
            if name.endswith(("k_cache", "v_cache")):
                buffer.zero_()
        print(f"{component}: trace and lower", flush=True)
        exported = torch.export.export(model, samples[0], dynamic_shapes=dynamic, strict=True)
        edge = to_edge_transform_and_lower(exported, partitioner=[
            XnnpackPartitioner(config_precisions=ConfigPrecisionType.DYNAMIC_QUANT, per_op_mode=True),
            XnnpackPartitioner(),
        ], compile_config=EdgeCompileConfig(_check_ir_validity=False))
        program = edge.to_executorch(ExecutorchBackendConfig(
            passes=[QuantFusionPass(), InitializedMutableBufferPass([""])],
            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
        initialized_cache_bytes = sum(len(b.storage) for b in (program._emitter_output.mutable_data or []))
        if layer and not initialized_cache_bytes:
            raise ValueError("cache_initial_state_not_serialized")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".pte.partial")
        with temporary.open("wb") as stream:
            program.write_to_file(stream)
        temporary.replace(path)
        del program, edge, exported
        gc.collect()
        print(f"{component}: native prefill/decode/restart", flush=True)
        runtime = Runtime.get().load_program(str(path))
        method = runtime.load_method("forward")
        actual = [method.execute(list(sample))[0].clone() for sample in samples]
        maximum = min(32, context_length)
        maximum_input = inputs(maximum, 0)
        maximum_expected = model(*maximum_input).clone()
        maximum_actual = method.execute(list(maximum_input))[0].clone()
        expected.append(maximum_expected)
        actual.append(maximum_actual)
        comparisons = [compare_component(reference, result, quantized=quantized, enforce=False)
                       for reference, result in zip(expected, actual)]
        write_json(path.with_suffix(".comparison.json"), comparisons)
        for reference, result, comparison in zip(expected, actual, comparisons):
            compare_component(reference, result, quantized=quantized)
        torch.testing.assert_close(actual[0], actual[3])
        torch.testing.assert_close(actual[1], actual[4])
    return {"runtime_verified": True, "component": component,
            "verified_sequence_lengths": [4, 1, 1, 4, 1],
            "verified_max_prefill": maximum,
            "initialized_cache_bytes": initialized_cache_bytes,
            "validation_policy": {"max_relative_l2": 1e-3, "min_sqnr_db": 60,
                                  "pointwise_gate": not quantized, "finite_and_shape_required": True},
            "max_relative_l2": max(c["relative_l2"] for c in comparisons),
            "elapsed_seconds": time.perf_counter() - started, "artifact": artifact_info(path)}


def validated_cached_component(directory: Path, component: str, build_id: str):
    record_path = directory / (component + ".json")
    if not record_path.is_file():
        return None
    record = json.loads(record_path.read_text(encoding="utf-8"))
    artifact = directory / (component + ".pte")
    if (record.get("build_id") != build_id or record.get("component") != component
            or record.get("runtime_verified") is not True or not artifact.is_file()):
        raise ValueError("component_cache_integrity: metadata or file missing")
    actual = artifact_info(artifact)
    if any(actual[key] != record["artifact"].get(key) for key in ("bytes", "sha256")):
        raise ValueError("component_cache_integrity: artifact hash mismatch")
    return record


def rebuild_index(directory: Path, metadata: dict):
    """Recover publication after interruption; runtime rechecks every hash."""
    from .jobs import write_json
    index = dict(metadata, components={})
    for name in metadata["expected_components"]:
        path = directory / (name + ".json")
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        artifact = directory / (name + ".pte")
        if (record.get("build_id") != metadata["build_id"] or record.get("component") != name
                or record.get("runtime_verified") is not True or not artifact.is_file()
                or artifact.stat().st_size != record["artifact"].get("bytes")):
            raise ValueError("component_index_integrity")
        index["components"][name] = record
    index["complete"] = set(index["components"]) == set(metadata["expected_components"])
    write_json(directory / "manifest.json", index)
    return index


def run(root: Path, parameters: dict, output: Path):
    from .inference import torch_setup
    from .registry import load_bundle
    from .jobs import write_json
    torch_setup()
    bundle, manifest = load_bundle(root)
    config = LlavaConfig.from_pretrained(bundle, local_files_only=True).text_config
    context = parameters["context_length"]
    component = parameters["component"]
    names = ["embedding", *[f"layer-{i:02}" for i in range(config.num_hidden_layers)], "output"]
    if component not in names:
        raise ValueError("unknown_text_component")
    identity = {"compiler_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_manifest_sha256": hashlib.sha256((root / "models/manifests/llava-export-source.json").read_bytes()).hexdigest(),
                "versions": {key: version(key) for key in ("torch", "executorch", "torchao", "transformers", "safetensors")},
                "context_length": context, "max_prefill_tokens": min(32, context),
                "linear_quantization": "8da4w-group128-bf16-scales", "embedding_precision": "float32",
                "cache_update": "slice_scatter", "cache_dtype": "float32"}
    build_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = root / "models/bundles" / ("text-" + build_id[:16])
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"schema_version": 1, "build_id": build_id, "identity": identity,
                "model_id": manifest["model_id"], "recipe_revision": manifest["recipe_revision"],
                "context_length": context, "max_prefill_tokens": min(32, context),
                "hidden_size": config.hidden_size, "vocab_size": config.vocab_size,
                "num_layers": config.num_hidden_layers, "expected_components": names}
    cached = validated_cached_component(directory, component, build_id)
    if cached:
        rebuild_index(directory, metadata)
        return {"mode": "export-text", "cache_hit": True, "bundle_manifest": str(directory / "manifest.json"), **cached}
    print(f"{component}: load checkpoint and quantize", flush=True)
    model = load_component(bundle, component, context, quantize=component != "embedding")
    result = export_component(model, component, output / (component + ".pte"), context, config.hidden_size)
    source = Path(result["artifact"]["path"])
    destination = directory / source.name
    if destination.exists():
        if artifact_info(destination)["sha256"] != result["artifact"]["sha256"]:
            raise ValueError("orphan_component_artifact_conflict")
    else:
        os.link(source, destination)
    result["artifact"]["path"] = str(destination)
    result["artifact"]["filename"] = destination.name
    record = {"build_id": build_id, "validation_run": output.name, **result}
    write_json(directory / (component + ".json"), record)
    index_path = directory / "manifest.json"
    rebuild_index(directory, metadata)
    return {"mode": "export-text", "cache_hit": False, "bundle_manifest": str(index_path), **record}
