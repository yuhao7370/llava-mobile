"""Independent LLaVA vision export: never instantiate the 7B text decoder."""

import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
from transformers import CLIPVisionModel, LlavaConfig
from transformers.models.llava.modeling_llava import LlavaMultiModalProjector


class VisionEncoder(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.vision_feature_select_strategy != "default" or not isinstance(config.vision_feature_layer, int):
            raise ValueError("vision_export_requires_single_default_feature_layer")
        config.vision_config._attn_implementation = "eager"
        self.vision_tower = CLIPVisionModel(config.vision_config)
        self.multi_modal_projector = LlavaMultiModalProjector(config)
        self.feature_layer = config.vision_feature_layer

    def forward(self, pixels):
        outputs = self.vision_tower(pixels, output_hidden_states=True)
        return self.multi_modal_projector(outputs.hidden_states[self.feature_layer][:, 1:])


def load_vision_encoder(bundle: Path) -> VisionEncoder:
    from safetensors import safe_open
    bundle = bundle.resolve()
    config = LlavaConfig.from_pretrained(bundle, local_files_only=True)
    with torch.device("meta"):
        model = VisionEncoder(config)
    index = json.loads((bundle / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    groups = {}
    for name in model.state_dict():
        source = next((key for key in (name, "model." + name) if key in index), None)
        if source is None:
            raise ValueError(f"missing_vision_weight: {name}")
        groups.setdefault(index[source], []).append((name, source))
    weights = {}
    for filename, names in groups.items():
        path = (bundle / filename).resolve()
        if not path.is_relative_to(bundle):
            raise ValueError("checkpoint_shard_outside_bundle")
        with safe_open(path, framework="pt", device="cpu", backend="pread") as reader:
            for name, source in names:
                weights[name] = reader.get_tensor(source).to(torch.float32)
    model.load_state_dict(weights, strict=True, assign=True)
    # CLIP position_ids is a non-persistent buffer, absent from checkpoints.
    # Meta construction saves allocation, but this buffer must be rebuilt.
    embedding = model.vision_tower.vision_model.embeddings
    embedding.position_ids = torch.arange(embedding.num_positions, device="cpu").expand((1, -1))
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("vision_model_has_unmaterialized_state")
    model.requires_grad_(False)
    return model.eval()


def compare_outputs(actual, quantized_reference, reference, path: Path, precision="int8-dynamic") -> dict:
    from .jobs import write_json
    # Long CLIP vectors accumulate noticeable error in FP32 cosine reductions.
    actual64, expected64, reference64 = actual.double(), quantized_reference.double(), reference.double()
    difference = actual64 - expected64
    reference_norm = reference64.norm().clamp_min(1e-12)
    relative_l2 = (difference.norm() / expected64.norm().clamp_min(1e-12)).item()
    # Calibrated against the unquantized full CLIP control, with an independent
    # global gate. INT8 retains its original, tighter pointwise tolerance.
    atol = 2e-3 if precision == "fp32" else 1e-4
    comparison = {
        "output_shape": list(actual.shape),
        "runtime_max_absolute_error": difference.abs().max().item(),
        "runtime_rmse": difference.square().mean().sqrt().item(),
        "runtime_relative_l2": relative_l2,
        "fp32_reference_cosine_similarity": torch.nn.functional.cosine_similarity(actual64.flatten(), reference64.flatten(), dim=0).clamp(-1, 1).item(),
        "fp32_reference_rmse": (actual64 - reference64).square().mean().sqrt().item(),
        "fp32_reference_relative_l2": ((actual64 - reference64).norm() / reference_norm).item(),
        "native_comparison_tolerance": {"atol": atol, "rtol": 1e-3, "max_relative_l2": 1e-3},
    }
    # Keep the actual error even if the native validation rejects this artifact.
    write_json(path, comparison)
    torch.testing.assert_close(actual, quantized_reference, atol=atol, rtol=1e-3)
    if relative_l2 > 1e-3:
        raise AssertionError(f"native_relative_l2_exceeded: {relative_l2} > 0.001")
    return comparison


def export_and_verify(model, pixels, path: Path, precision="int8-dynamic") -> dict:
    if precision not in {"fp32", "int8-dynamic"}:
        raise ValueError("unsupported_vision_precision")
    # ET 1.5.1's Windows resource lookup searches for "flatc", without .exe.
    # Resolve the installed launcher without requiring shell activation.
    flatc = Path(sys.executable).parent / ("flatc.exe" if os.name == "nt" else "flatc")
    if flatc.is_file():
        os.environ.setdefault("FLATC_EXECUTABLE", str(flatc))
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from executorch.backends.xnnpack.partition.config.xnnpack_config import ConfigPrecisionType
    from executorch.exir import to_edge_transform_and_lower
    from executorch.runtime import Runtime
    from torchao.quantization import Int8DynamicActivationIntxWeightConfig, quantize_
    from torchao.quantization.granularity import PerAxis

    started = time.perf_counter()
    with torch.no_grad():
        print("vision: compute FP32 reference", flush=True)
        reference = model(pixels).detach()
        if precision == "int8-dynamic":
            print("vision: quantize Linear weights to INT8, activations per token", flush=True)
            quantize_(model, Int8DynamicActivationIntxWeightConfig(
                weight_dtype=torch.int8, weight_granularity=PerAxis(0)))
        quantized = model
        quantized_reference = quantized(pixels).detach() if precision == "int8-dynamic" else reference
        del model
        gc.collect()
        print("vision: export and lower XNNPACK", flush=True)
        quantized_export = torch.export.export(quantized, (pixels,))
        partitioners = [XnnpackPartitioner()]
        if precision == "int8-dynamic":
            partitioners.insert(0, XnnpackPartitioner(config_precisions=ConfigPrecisionType.DYNAMIC_QUANT, per_op_mode=True))
        edge = to_edge_transform_and_lower(quantized_export, partitioner=partitioners)
        program = edge.to_executorch()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        with temporary.open("wb") as stream:
            program.write_to_file(stream)
        temporary.replace(path)
        del program, edge, quantized_export, quantized
        gc.collect()
        print("vision: execute native artifact and compare", flush=True)
        runtime = Runtime.get().load_program(str(path))
        actual = runtime.load_method("forward").execute([pixels])[0]
        comparison = compare_outputs(actual, quantized_reference, reference, path.with_suffix(".comparison.json"), precision=precision)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return {
        "runtime_verified": True, **comparison,
        "elapsed_seconds": time.perf_counter() - started,
        "artifact": {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()},
    }


def run(root: Path, parameters: dict, output: Path) -> dict:
    from .inference import image_and_processor, torch_setup
    from .export_compat import PREPROCESSING
    torch_setup()
    bundle, manifest, image, processor, prompt = image_and_processor(root, parameters)
    pixels = processor(text=prompt, images=image, return_tensors="pt")["pixel_values"]
    image.save(output / "input-canonical.png")
    print("vision: load vision-only checkpoint", flush=True)
    model = load_vision_encoder(bundle)
    parameter_count = sum(p.numel() for p in model.parameters())
    precision = parameters.get("vision_precision", "fp32")
    filename = "llava-vision-fp32.pte" if precision == "fp32" else "llava-vision-int8.pte"
    result = export_and_verify(model, pixels, output / filename, precision=precision)
    return {"mode": "export-vision", "component": "vision_tower_and_multimodal_projector",
            "complete_llava_model": False, "text_decoder_loaded": False,
            "model_id": manifest["model_id"], "recipe_revision": manifest["recipe_revision"],
            "backend": "xnnpack", "parameter_count_before_export": parameter_count,
            "preprocessing": PREPROCESSING, "input_shape": list(pixels.shape), "input_dtype": "float32",
            "precision": precision,
            "quantization": ("INT8 per-channel Linear weights, INT8 dynamic per-token activations; other operations FP32"
                             if precision == "int8-dynamic" else "none (FP32 control)"),
            "calibration_images": 0, "evaluation_images": 1,
            "calibration_scope": "no static calibration; one-image validation is not a general quality evaluation",
            "image_sha256": hashlib.sha256(Path(parameters["image_path"]).read_bytes()).hexdigest(), **result}
