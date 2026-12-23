"""Assemble verified mixed-precision components without recompiling good ones."""

import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

from .jobs import write_json
from .native_runtime import validate_bundle, verify_artifact


def is_numerical_failure(report, component):
    if (not component.startswith("layer-") or report.get("status") != "failed"
            or report.get("error_code") != "worker_failed" or report.get("worker_exit_code") != 1):
        return False
    path = Path(report["report_path"]).parent / (component + ".comparison.json")
    if not path.is_file():
        return False
    rows = json.loads(path.read_text())
    errors = [r.get("relative_l2") for r in rows]
    return bool(errors) and all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in errors) and max(errors) > 1e-3


def find_override(root: Path, component: str, context_length: int):
    if not component.startswith("layer-"):
        return None
    source = root / "models/manifests/llava-export-source.json"
    if not source.is_file():
        return None
    expected = {"core_compiler_sha256": hashlib.sha256((Path(__file__).parent / "text_components.py").read_bytes()).hexdigest(),
                "override_compiler_sha256": hashlib.sha256((Path(__file__).parent / "mixed_precision.py").read_bytes()).hexdigest(),
                "source_manifest_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "versions": {k: version(k) for k in ("torch", "executorch", "torchao", "transformers", "safetensors")}}
    candidates = sorted((root / "models/bundles").glob(f"text-overrides-*/{component}.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        record = json.loads(path.read_text())
        identity = record.get("identity", {})
        if record.get("context_length") != context_length or any(identity.get(k) != v for k, v in expected.items()):
            continue
        if record.get("component") != component or record.get("runtime_verified") is not True:
            continue
        verify_artifact(path.with_suffix(".pte"), record["artifact"])
        return path
    return None


def assemble(root: Path, base_path: Path, overrides: dict[str, Path]):
    base_path = base_path.resolve()
    base = json.loads(base_path.read_text())
    if type(base.get("num_layers")) is not int or not 1 <= base["num_layers"] <= 64:
        raise ValueError("invalid_base_layer_count")
    names = ["embedding", *[f"layer-{i:02}" for i in range(base["num_layers"])], "output"]
    if base.get("expected_components") != names or not set(overrides).issubset(names):
        raise ValueError("invalid_override_component_set")
    selected, precisions = {}, {}
    layout_keys = ("model_id", "recipe_revision", "hidden_size", "vocab_size", "num_layers", "context_length", "max_prefill_tokens")
    for name in names:
        if name in overrides:
            record_path = Path(overrides[name]).resolve()
            record = json.loads(record_path.read_text())
            identity = record["identity"]
            if (any(record.get(k) != base.get(k) for k in layout_keys)
                    or identity.get("core_compiler_sha256") != base["identity"]["compiler_sha256"]
                    or identity.get("source_manifest_sha256") != base["identity"]["source_manifest_sha256"]
                    or identity.get("versions") != base["identity"]["versions"]):
                raise ValueError("override_source_mismatch")
            origin = record_path.with_suffix(".pte")
            precisions[name] = identity["precision"]
        else:
            record = base["components"].get(name)
            if record is None or record.get("build_id") != base["build_id"]:
                raise ValueError(f"missing_base_component: {name}")
            origin = base_path.parent / (name + ".pte")
        if record.get("runtime_verified") is not True or record.get("component") != name:
            raise ValueError("unverified_override_component")
        verify_artifact(origin, record["artifact"])
        selected[name] = (origin, record)
    identity = dict(base["identity"], base_build_id=base["build_id"], precision_overrides=precisions,
                    linear_quantization="8da4w/bf16 with explicit FP32 projection overrides")
    digest_data = {"identity": identity, "artifacts": {n: r["artifact"]["sha256"] for n, (_, r) in selected.items()}}
    build_id = hashlib.sha256(json.dumps(digest_data, sort_keys=True).encode()).hexdigest()
    directory = root / "models/bundles" / ("text-mixed-" + build_id[:16])
    directory.mkdir(parents=True, exist_ok=True)
    components = {}
    for name, (origin, record) in selected.items():
        target = directory / (name + ".pte")
        if target.exists():
            verify_artifact(target, record["artifact"])
        else:
            os.link(origin, target)
        components[name] = dict(record, origin_build_id=record["build_id"], build_id=build_id,
                                artifact=dict(record["artifact"], path=str(target), filename=target.name))
        write_json(directory / (name + ".json"), components[name])
    index = dict(base, build_id=build_id, identity=identity, components=components, complete=True)
    path = directory / "manifest.json"
    write_json(path, index)
    validate_bundle(path)
    return path
