"""Offline preprocessing, reference inference, and the pinned ExecuTorch export adapter.

Heavy libraries are intentionally imported only inside guarded worker functions.
"""

import hashlib
from contextlib import contextmanager
from functools import partial
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

from .registry import load_bundle
from .export_compat import PREPROCESSING, canonical_image, compatible_model_type

SYSTEM_PROMPT = (
    "A chat between a curious human and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the human's questions. "
)


def validate_context(input_tokens: int, new_tokens: int, context_length: int) -> None:
    if input_tokens + new_tokens > context_length:
        raise ValueError(f"context_budget_exceeded: {input_tokens} input + {new_tokens} output > {context_length}")


def image_and_processor(root: Path, parameters: dict, *, prepared_bundle=None, prepared_manifest=None, system_prompt=SYSTEM_PROMPT):
    from PIL import Image
    from transformers import AutoProcessor
    if prepared_bundle is None:
        bundle, manifest = load_bundle(root)
    else:
        bundle, manifest = Path(prepared_bundle), prepared_manifest
    image = None
    if parameters.get("image_path"):
        path = Path(parameters["image_path"])
        if path.stat().st_size > 20 * 1024**2:
            raise ValueError("image_file_exceeds_20_mib")
        with Image.open(path) as source:
            if source.width * source.height > 20_000_000:
                raise ValueError("image_exceeds_20_megapixels")
            image = canonical_image(source)
    processor = AutoProcessor.from_pretrained(bundle, local_files_only=True, trust_remote_code=False,
                                              patch_size=14, use_fast=False)
    if not processor.chat_template:
        raise ValueError("missing_chat_template")
    processor.chat_template = system_prompt + processor.chat_template
    from .chat_prompt import conversation
    messages = conversation(parameters["prompt"], parameters.get("history", []), image is not None)
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return bundle, manifest, image, processor, prompt


def torch_setup():
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    return torch


def preprocess(root: Path, parameters: dict, output: Path) -> dict:
    torch_setup()
    bundle, manifest, image, processor, prompt = image_and_processor(root, parameters)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    length = inputs["input_ids"].shape[-1]
    validate_context(length, parameters["max_new_tokens"], parameters["context_length"])
    result = {"mode": "preprocess", "weights_loaded": False, "model_id": manifest["model_id"],
            "recipe_revision": manifest["recipe_revision"], "bundle_path": str(bundle),
            "input_tokens": length, "pixel_values_shape": list(inputs["pixel_values"].shape),
            "image_size": list(image.size), "original_image_size": image.info["llava_original_size"],
            "preprocessing": PREPROCESSING,
            "image_sha256": hashlib.sha256(Path(parameters["image_path"]).read_bytes()).hexdigest()}
    image.save(output / "input-canonical.png")
    if parameters.get("check_export_adapter"):
        from .export_compat import check_tiny_adapter
        result["adapter_check"] = check_tiny_adapter(processor, image, inputs["pixel_values"])
    return result


@contextmanager
def checkpoint_reader():
    """Use safetensors' read backend in this single-task, sequential worker.

    The pinned HF loader does not expose the backend argument. Its local import
    is restored even on failure; no dependency files or other processes change.
    """
    import transformers.modeling_utils as modeling
    from safetensors import safe_open
    previous = modeling.safe_open
    modeling.safe_open = partial(safe_open, backend="pread")
    try:
        yield
    finally:
        modeling.safe_open = previous


def load_reference_model(bundle: Path, precision: str):
    """Quantize each linear weight as it is materialized, never a full FP32 copy."""
    if precision not in {"fp16", "int8", "nf4"}:
        raise ValueError(f"unsupported_reference_precision: {precision}")
    import torch
    from transformers import LlavaForConditionalGeneration

    # Pinned Transformers defaults to loading multiple weights asynchronously.
    # Disable it even for direct callers of this worker-only helper.
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    options = {}
    if precision == "int8":
        from transformers import TorchAoConfig
        from torchao.quantization import Int8WeightOnlyConfig
        options["quantization_config"] = TorchAoConfig(Int8WeightOnlyConfig(set_inductor_config=False))
    elif precision == "nf4":
        if not torch.cuda.is_available():
            raise RuntimeError("nf4_requires_cuda_torch: use .venv-gpu\\Scripts\\python.exe")
        from transformers import BitsAndBytesConfig
        limit = float(os.environ.get("LLAVA_GPU_MEMORY_LIMIT_GIB", "5.5")) * 1024**3
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.0), 0)
        torch.cuda.reset_peak_memory_stats(0)
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
            llm_int8_skip_modules=["model.vision_tower", "model.multi_modal_projector", "lm_head"],
        )

    class LocalCheckpointLlava(LlavaForConditionalGeneration):
        def _initialize_missing_keys(self, is_quantized):
            # Transformers 5.0.0rc1 marks the converted Linear, but not its new
            # Parameter. CLIP's parent attention initializer inspects that
            # Parameter directly and otherwise tries to randomize loaded INT8.
            for module in self.modules():
                if (isinstance(module, torch.nn.Linear) and getattr(module, "_is_hf_initialized", False)
                        and hasattr(module.weight, "qdata")):
                    module.weight._is_hf_initialized = True
            return super()._initialize_missing_keys(is_quantized)

    with checkpoint_reader():
        model, loading = LocalCheckpointLlava.from_pretrained(
            bundle, local_files_only=True, trust_remote_code=False,
            device_map="cuda:0" if precision == "nf4" else "cpu",
            dtype=torch.float32 if precision == "int8" else torch.float16,
            low_cpu_mem_usage=True, attn_implementation="eager", output_loading_info=True, **options,
        )
    if any(loading.values()):
        raise ValueError(f"incomplete_reference_checkpoint: {loading}")
    return model.eval()


def reference(root: Path, parameters: dict, output: Path) -> dict:
    torch = torch_setup()
    loaded_at = time.perf_counter()
    bundle, manifest, image, processor, prompt = image_and_processor(root, parameters)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    input_tokens = inputs["input_ids"].shape[-1]
    validate_context(input_tokens, parameters["max_new_tokens"], parameters["context_length"])
    from transformers.generation.streamers import BaseStreamer
    precision = parameters.get("precision", "fp16")
    model = load_reference_model(bundle, precision)
    if precision == "nf4":
        torch.cuda.synchronize()
    load_ms = (time.perf_counter() - loaded_at) * 1000
    image.save(output / "input-canonical.png")
    device = "cuda:0" if precision == "nf4" else "cpu"
    inputs = {key: value.to(device=device, dtype=model.dtype) if value.is_floating_point() else value.to(device)
              for key, value in inputs.items()}

    class TimingStreamer(BaseStreamer):
        def __init__(self):
            self.skip_prompt = True
            self.first_token_at = None

        def put(self, value):
            if self.skip_prompt:
                self.skip_prompt = False
                return
            if self.first_token_at is None:
                self.first_token_at = time.perf_counter()

        def end(self):
            pass

    streamer = TimingStreamer()
    if precision == "nf4":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=parameters["max_new_tokens"],
                                   do_sample=False, streamer=streamer, use_cache=True)
    if precision == "nf4":
        torch.cuda.synchronize()
    finished = time.perf_counter()
    tokens = generated[0, input_tokens:]
    count = tokens.numel()
    first = streamer.first_token_at
    return {"mode": "reference", "backend": "pytorch_cuda" if precision == "nf4" else "pytorch_cpu", "dtype": str(model.dtype),
            "precision": precision,
            "quantization": {"int8": "int8_weight_only_per_row", "nf4": "bitsandbytes_nf4_double_quant"}.get(precision),
            "quantized_linear_count": sum(hasattr(m.weight, "qdata") or hasattr(m.weight, "quant_state") for m in model.modules() if isinstance(m, torch.nn.Linear)),
            "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if precision == "nf4" else None,
            "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2 if precision == "nf4" else None,
            "model_id": manifest["model_id"], "recipe_revision": manifest["recipe_revision"],
            "preprocessing": PREPROCESSING,
            "answer": processor.tokenizer.decode(tokens, skip_special_tokens=True),
            "input_tokens": input_tokens, "generated_tokens_including_eos": count,
            "load_ms": load_ms, "generation_ms": (finished - started) * 1000,
            "ttft_ms": (first - started) * 1000 if first is not None else None,
            "decode_tokens_per_second": (count - 1) / (finished - first) if count > 1 and first is not None and finished > first else None,
            "image_sha256": hashlib.sha256(Path(parameters["image_path"]).read_bytes()).hexdigest(),
            "versions": {name: version(name) for name in ("torch", "torchao", "transformers", "executorch", "safetensors")
                         + (("bitsandbytes",) if precision == "nf4" else ())}}


def export(root: Path, parameters: dict, output: Path) -> dict:
    if version("executorch") != "1.5.1":
        raise ValueError("export_adapter_requires_executorch_1_5_1")
    torch = torch_setup()
    from transformers import LlavaForConditionalGeneration
    from executorch.examples.models.llava.model import LlavaModel
    from executorch.examples.models.llava.export_llava import export_all, get_tokenizer_for_llava_runner
    bundle, manifest, image, processor, prompt = image_and_processor(root, parameters)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    validate_context(inputs["input_ids"].shape[-1], parameters["max_new_tokens"], parameters["context_length"])

    class LocalLlavaModel(LlavaModel):
        """Replace network-bound initialization; reuse the pinned upstream export methods."""

        def __init__(self):
            self.use_sdpa_with_kv_cache_op = True
            self.max_context_len = parameters["context_length"]
            self.max_seq_len = parameters["context_length"]
            self.model = compatible_model_type(LlavaForConditionalGeneration).from_pretrained(
                bundle, local_files_only=True, trust_remote_code=False, device_map="cpu",
                dtype=torch.float16, low_cpu_mem_usage=True, attn_implementation="eager",
            ).eval()
            self.processor = processor
            self.tokenizer = processor.tokenizer
            self.image_processor = processor.image_processor
            self.image = image
            self.model_name = "llava-1.5-7b-hf"
            self.input = None
            self.resized_image = None

        def get_inputs_for_prefill(self):
            if self.input is None:
                self.input_ids = inputs["input_ids"]
                indexes = torch.where(self.input_ids == self.model.config.image_token_index)[1]
                if indexes.numel() == 0:
                    raise ValueError("missing_image_tokens")
                self.prompt_before_image = self.input_ids[:, :indexes[0]]
                self.prompt_after_image = self.input_ids[:, indexes[-1] + 1:]
                self.input = (self.prompt_before_image, *self.get_example_inputs(), self.prompt_after_image)
            return self.input

    model = LocalLlavaModel()
    image.save(output / "input-canonical.png")
    previous = Path.cwd()
    try:
        os.chdir(output)
        program = export_all(model)
        temporary = output / "llava.pte.partial"
        with temporary.open("wb") as stream:
            program.write_to_file(stream)
        temporary.replace(output / "llava.pte")
        get_tokenizer_for_llava_runner(model)
    finally:
        os.chdir(previous)
    artifacts = []
    for name in ("llava.pte", "tokenizer.bin", "tokenizer.model"):
        path = output / name
        if not path.is_file():
            raise ValueError(f"missing_export_artifact: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
        artifacts.append({"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    return {"mode": "export", "backend": "xnnpack", "recipe_revision": manifest["recipe_revision"],
            "preprocessing": PREPROCESSING,
            "context_length": parameters["context_length"], "quantization": "ExecuTorch 1.5.1 official LLaVA mixed-precision recipe",
            "artifacts": artifacts, "runtime_inference_verified": False}
