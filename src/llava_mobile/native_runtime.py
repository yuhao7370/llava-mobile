"""Validate and sequence native text components with bounded prefill chunks."""

import hashlib
import gc
import json
from pathlib import Path
import time


def verify_artifact(path: Path, metadata: dict):
    if not path.is_file() or path.stat().st_size != metadata.get("bytes"):
        raise ValueError(f"artifact_integrity: missing or wrong size: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != metadata.get("sha256"):
        raise ValueError(f"artifact_integrity: hash mismatch: {path.name}")


PROCESSOR_FILES = ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.model",
                   "tokenizer.json", "special_tokens_map.json", "added_tokens.json", "chat_template.json",
                   "chat_template.jinja", "processor_config.json", "generation_config.json", "README.md")


def package_processor(source: Path, target: Path):
    from .inference import SYSTEM_PROMPT
    for name in PROCESSOR_FILES[:4]:
        if not (source / name).is_file():
            raise ValueError(f"missing_processor_asset: {name}")
    target.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in PROCESSOR_FILES:
        origin = source / name
        if not origin.is_file():
            continue
        if origin.stat().st_size > 20 * 1024**2:
            raise ValueError("processor_asset_too_large")
        metadata = {"bytes": origin.stat().st_size, "sha256": hashlib.sha256(origin.read_bytes()).hexdigest()}
        destination = target / name
        if destination.exists():
            verify_artifact(destination, metadata)
        else:
            # Small mutable configs are copied, so edits cannot alter the
            # original checkpoint through a shared hardlink.
            temporary = target / (name + ".partial")
            temporary.write_bytes(origin.read_bytes())
            temporary.replace(destination)
        files[name] = metadata
    metadata = {"schema_version": 1, "system_prompt": SYSTEM_PROMPT, "files": files}
    validate_processor(target, metadata)
    return metadata


def validate_processor(directory: Path, metadata: dict):
    directory = directory.resolve()
    if metadata.get("schema_version") != 1 or not set(PROCESSOR_FILES[:4]).issubset(metadata.get("files", {})):
        raise ValueError("incomplete_processor_package")
    if not isinstance(metadata.get("system_prompt"), str) or len(metadata["system_prompt"]) > 4096:
        raise ValueError("invalid_processor_prompt")
    # AutoProcessor discovers templates/configs on disk, not just our manifest.
    # A sealed directory keeps undeclared files or subdirectories from changing behavior.
    expected = set(metadata["files"])
    if not directory.is_dir() or {entry.name for entry in directory.iterdir()} != expected:
        raise ValueError("unexpected_processor_assets")
    for name, info in metadata["files"].items():
        if name not in PROCESSOR_FILES:
            raise ValueError("invalid_processor_asset_name")
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError("processor_asset_outside_bundle")
        verify_artifact(path, info)


def validate_bundle(path: Path):
    path = path.resolve()
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError("text_bundle_manifest_too_large")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("complete") is not True:
        raise ValueError("incomplete_text_bundle")
    if data.get("schema_version") != 1:
        raise ValueError("unsupported_text_bundle_schema")
    for key, low, high in [("num_layers", 1, 64), ("hidden_size", 1, 16384),
                           ("vocab_size", 2, 200000), ("context_length", 4, 1024),
                           ("max_prefill_tokens", 1, 32)]:
        if type(data.get(key)) is not int or not low <= data[key] <= high:
            raise ValueError(f"invalid_text_bundle_dimension: {key}")
    if data["max_prefill_tokens"] > data["context_length"]:
        raise ValueError("invalid_prefill_limit")
    names = ["embedding", *[f"layer-{i:02}" for i in range(data["num_layers"])], "output"]
    if data.get("expected_components") != names or set(data.get("components", {})) != set(names):
        raise ValueError("incomplete_text_bundle")
    for name in names:
        record = data["components"][name]
        if record.get("runtime_verified") is not True or record.get("build_id") != data.get("build_id") or record.get("component") != name:
            raise ValueError("unverified_text_component")
        artifact = (path.parent / (name + ".pte")).resolve()
        if not artifact.is_relative_to(path.parent):
            raise ValueError("artifact_outside_text_bundle")
        verify_artifact(artifact, record["artifact"])
    return data


class TextSession:
    def __init__(self, embedding, layers, output, *, hidden_size, vocab_size, context_length, max_prefill_tokens):
        self.embedding, self.layers, self.output = embedding, layers, output
        self.hidden_size, self.vocab_size = hidden_size, vocab_size
        self.context_length, self.max_prefill_tokens = context_length, max_prefill_tokens
        self.position = 0
        self.failed = False

    @classmethod
    def from_bundle(cls, path: Path, on_progress=None):
        metadata = validate_bundle(path)
        from executorch.runtime import Runtime
        programs = []
        methods = {}
        for index, name in enumerate(metadata["expected_components"]):
            print(f"native: load {name}", flush=True)
            program = Runtime.get().load_program(str(path.resolve().parent / (name + ".pte")))
            method = program.load_method("forward")
            programs.append(program)
            def invoke(*inputs, method=method):
                return method.execute(list(inputs))[0]
            methods[name] = invoke
            if on_progress:
                on_progress(index + 1, len(metadata["expected_components"]))
        session = cls(methods["embedding"], [methods[f"layer-{i:02}"] for i in range(metadata["num_layers"])],
                      methods["output"], **{key: metadata[key] for key in ("hidden_size", "vocab_size", "context_length", "max_prefill_tokens")})
        session.programs = programs
        session.metadata = metadata
        return session

    def reset(self):
        if self.failed:
            raise RuntimeError("session_requires_reload_after_native_failure")
        # Every layer overwrites its new prefix; the causal mask excludes the old tail.
        self.position = 0

    def embed_tokens(self, ids):
        import torch
        if self.failed:
            raise RuntimeError("session_requires_reload_after_native_failure")
        if ids.dtype != torch.int64 or ids.device.type != "cpu" or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("invalid_token_tensor")
        if ids.numel() and (ids.min().item() < 0 or ids.max().item() >= self.vocab_size):
            raise ValueError("token_out_of_range")
        if ids.shape[1] > self.context_length:
            raise ValueError("context_budget_exceeded")
        if not ids.numel():
            return torch.empty(1, 0, self.hidden_size)
        try:
            with torch.inference_mode():
                parts = [self.embedding(chunk).clone() for chunk in ids.split(self.max_prefill_tokens, dim=1)]
                return torch.cat(parts, dim=1)
        except Exception:
            self.failed = True
            raise

    def prefill(self, embeddings, on_progress=None):
        import torch
        if self.failed:
            raise RuntimeError("session_requires_reload_after_native_failure")
        if (embeddings.dtype != torch.float32 or embeddings.device.type != "cpu" or embeddings.ndim != 3
                or embeddings.shape[0] != 1 or embeddings.shape[2] != self.hidden_size or embeddings.shape[1] < 1):
            raise ValueError("invalid_embedding_tensor")
        if self.position + embeddings.shape[1] > self.context_length:
            raise ValueError("context_budget_exceeded")
        try:
            with torch.inference_mode():
                processed = 0
                for chunk in embeddings.split(self.max_prefill_tokens, dim=1):
                    h = chunk.contiguous()
                    position = torch.tensor([self.position], dtype=torch.int64)
                    for layer in self.layers:
                        h = layer(h, position)
                    self.position += chunk.shape[1]
                    processed += chunk.shape[1]
                    if on_progress:
                        on_progress(processed, embeddings.shape[1])
                logits = self.output(h).clone()
                if not torch.isfinite(logits).all():
                    raise RuntimeError("nonfinite_native_logits")
                return logits
        except Exception:
            self.failed = True
            raise

    def decode(self, token):
        import torch
        if type(token) is not int or not 0 <= token < self.vocab_size:
            raise ValueError("token_out_of_range")
        if self.position >= self.context_length:
            raise ValueError("context_budget_exceeded")
        return self.prefill(self.embed_tokens(torch.tensor([[token]], dtype=torch.int64)))


def assemble_prompt(session, ids, image_features, image_token):
    import torch
    if (image_features.ndim != 3 or image_features.shape[0] != 1
            or image_features.shape[2] != session.hidden_size or image_features.dtype != torch.float32):
        raise ValueError("invalid_image_features")
    positions = (ids[0] == image_token).nonzero().flatten()
    if positions.numel() != image_features.shape[1] or not positions.numel():
        raise ValueError("invalid_image_token_span")
    first, last = positions[0].item(), positions[-1].item()
    if last - first + 1 != positions.numel():
        raise ValueError("invalid_image_token_span")
    return torch.cat([session.embed_tokens(ids[:, :first]), image_features,
                      session.embed_tokens(ids[:, last + 1:])], dim=1)


def publish_vision(root: Path, report: dict):
    """Link only the verified FP32 export into the canonical inference bundle."""
    from .jobs import write_json
    from .registry import MODEL_ID, RECIPE_REVISION

    result = report.get("result") or {}
    if (report["status"] != "succeeded" or result.get("runtime_verified") is not True
            or result.get("mode") != "export-vision" or result.get("precision") != "fp32"
            or result.get("model_id") != MODEL_ID or result.get("recipe_revision") != RECIPE_REVISION
            or result.get("output_shape") != [1, 576, 4096]):
        raise ValueError("unverified_vision_export")
    artifact = result["artifact"]
    source = Path(artifact["path"]).resolve()
    target = root / "models/bundles/llava-vision-fp32.pte"
    if source != (root / "runs" / report["run_id"] / target.name).resolve():
        raise ValueError("unexpected_vision_export_path")
    verify_artifact(source, artifact)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        # Never overwrite a different linked model or modify the original run.
        if not target.samefile(source):
            verify_artifact(target, artifact)
    else:
        target.hardlink_to(source)
    record = {
        "schema_version": 1, "status": "component_verified", "complete_llava_model": False,
        "model_id": MODEL_ID, "recipe_revision": RECIPE_REVISION, "precision": "fp32",
        "component": result["component"], "backend": result["backend"], "runtime_verified": True,
        "validation_run": report["run_id"], "runtime_relative_l2": result["runtime_relative_l2"],
        "input": {"shape": result["input_shape"], "dtype": result["input_dtype"],
                  "preprocessing": result["preprocessing"]},
        "output": {"shape": result["output_shape"], "dtype": "float32"},
        "comparison_tolerance": result["native_comparison_tolerance"],
        **artifact, "path": str(target),
    }
    write_json(root / "models/manifests/llava-vision-fp32.json", record)
    return record


def publish_bundle(root: Path, path: Path):
    from .jobs import write_json
    from .registry import load_bundle
    data = validate_bundle(path)
    source, source_manifest = load_bundle(root)
    if source_manifest["recipe_revision"] != data["recipe_revision"]:
        raise ValueError("processor_source_revision_mismatch")
    processor_metadata = package_processor(source, path.parent / "processor")
    write_json(path.parent / "processor-manifest.json", processor_metadata)
    record = {"schema_version": 1, "bundle_manifest": str(path.resolve()), "build_id": data["build_id"],
              "context_length": data["context_length"], "component_count": len(data["components"]),
              "components_verified": True, "full_generation_verified": False}
    write_json(root / "models/manifests/llava-text-xnnpack.json", record)
    return record


def run(root: Path, parameters: dict, output: Path):
    from .inference import torch_setup, image_and_processor
    from .chat_prompt import fit_prompt
    from .events import emit
    started = time.perf_counter()
    emit('phase', phase='preparing')
    torch = torch_setup()
    from executorch.runtime import Runtime
    if parameters.get("text_bundle"):
        text_path = Path(parameters["text_bundle"])
    else:
        pointer = json.loads((root / "models/manifests/llava-text-xnnpack.json").read_text())
        text_path = Path(pointer["bundle_manifest"])
    if text_path.stat().st_size > 2 * 1024**2:
        raise ValueError("text_bundle_manifest_too_large")
    metadata = json.loads(text_path.read_text())
    if metadata.get("complete") is not True:
        raise ValueError("incomplete_text_bundle")
    if metadata["context_length"] != parameters["context_length"]:
        raise ValueError("text_bundle_context_mismatch")
    processor_metadata = json.loads((text_path.parent / "processor-manifest.json").read_text())
    processor_directory = text_path.parent / "processor"
    validate_processor(processor_directory, processor_metadata)
    _, _, image, processor, prompt = image_and_processor(root, parameters, prepared_bundle=processor_directory,
                                                        prepared_manifest=metadata, system_prompt=processor_metadata["system_prompt"])
    inputs, prompt, history_used = fit_prompt(processor, image, parameters['prompt'], parameters.get('history', []),
                                            parameters['max_new_tokens'], parameters['context_length'])
    length = inputs["input_ids"].shape[1]
    vision = None
    features = None
    vision_started = vision_loaded = vision_finished = time.perf_counter()
    if image is not None:
        emit('phase', phase='checking_model')
        vision = json.loads((root / "models/manifests/llava-vision-fp32.json").read_text())
        if vision.get("runtime_verified") is not True or vision.get("recipe_revision") != metadata["recipe_revision"]:
            raise ValueError("unverified_or_mismatched_vision_component")
        vision_path = root / "models/bundles/llava-vision-fp32.pte"
        verify_artifact(vision_path, vision)
        image.save(output / "input-canonical.png")
        print("native: load and execute vision", flush=True)
        emit('phase', phase='loading_vision')
        vision_started = time.perf_counter()
        program = Runtime.get().load_program(str(vision_path))
        method = program.load_method("forward")
        vision_loaded = time.perf_counter()
        emit('phase', phase='analyzing_image')
        features = method.execute([inputs["pixel_values"]])[0].clone()
        if list(features.shape) != vision["output"]["shape"] or not torch.isfinite(features).all():
            raise ValueError("invalid_native_vision_output")
        vision_finished = time.perf_counter()
        del method, program
        gc.collect()
    load_started = time.perf_counter()
    emit('phase', phase='checking_model')
    session = TextSession.from_bundle(text_path, on_progress=lambda current, total:
                                     emit('phase', phase='loading_model', current=current, total=total))
    loaded_at = time.perf_counter()
    # The processor already expanded the image placeholder to one token per feature.
    if features is not None:
        image_token = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
        embeddings = assemble_prompt(session, inputs["input_ids"], features, image_token)
    else:
        embeddings = session.embed_tokens(inputs['input_ids'])
    print(f"native: prefill {length} tokens in chunks of {session.max_prefill_tokens}", flush=True)
    generation_started = time.perf_counter()
    emit('phase', phase='prefill', current=0, total=length)
    logits = session.prefill(embeddings, on_progress=lambda current, total:
                             emit('phase', phase='prefill', current=current, total=total))
    prefill_finished = time.perf_counter()
    tokens = []
    first_at = None
    eos = processor.tokenizer.eos_token_id
    emit('phase', phase='generating')
    for _ in range(parameters["max_new_tokens"]):
        token = int(logits.argmax(dim=-1).item())
        tokens.append(token)
        if first_at is None:
            first_at = time.perf_counter()
        print(f"native: token {len(tokens)}", flush=True)
        emit('text', text=processor.tokenizer.decode(tokens, skip_special_tokens=True))
        if token == eos or len(tokens) == parameters["max_new_tokens"]:
            break
        logits = session.decode(token)
    finished = time.perf_counter()
    return {"mode": "infer-native", "backend": "executorch_xnnpack_cpu", "model_id": metadata["model_id"],
            "recipe_revision": metadata["recipe_revision"], "text_build_id": metadata["build_id"],
            "vision_sha256": vision["sha256"] if vision else None, "vision_precision": "float32" if vision else None, "text_quantization": metadata["identity"]["linear_quantization"],
            "precision_overrides": metadata["identity"].get("precision_overrides", {}),
            "answer": processor.tokenizer.decode(tokens, skip_special_tokens=True), "generated_token_ids": tokens,
            "input_tokens": length, "generated_tokens_including_eos": len(tokens),
            "cold_ttft_ms": (first_at - started) * 1000,
            "cold_ttft_scope": "native run entry through first token: torch/runtime imports, preprocessing, hashes, loads, vision and text prefill; excludes supervisor, preflight and process startup",
            "vision_load_ms": (vision_loaded - vision_started) * 1000,
            "vision_execute_ms": (vision_finished - vision_loaded) * 1000,
            "text_load_and_verify_ms": (loaded_at - load_started) * 1000,
            "text_prefill_ms": (prefill_finished - generation_started) * 1000,
            "text_generation_ms": (finished - generation_started) * 1000,
            "decode_tokens_per_second": (len(tokens) - 1) / (finished - first_at) if len(tokens) > 1 and finished > first_at else None,
            "image_sha256": hashlib.sha256(Path(parameters["image_path"]).read_bytes()).hexdigest() if image is not None else None,
            "history_turns_used": history_used, "history_turns_dropped": len(parameters.get('history', [])) - history_used,
            "finish_reason": 'eos' if tokens[-1] == eos else 'length',
            "component_manifest": str(text_path.resolve()), "mobile_device_verified": False}
