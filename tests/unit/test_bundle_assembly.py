import hashlib
import importlib.util
import json

import pytest


def setup_bundle(tmp_path):
    base = tmp_path / "base"; base.mkdir()
    overrides = tmp_path / "override"; overrides.mkdir()
    def record(directory, name, build):
        content = (build + name).encode()
        path = directory / (name + ".pte"); path.write_bytes(content)
        return {"component": name, "build_id": build, "runtime_verified": True,
                "artifact": {"path": str(path), "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}}
    layout = {"model_id": "test-model", "recipe_revision": "rev", "hidden_size": 4, "vocab_size": 8,
              "num_layers": 1, "context_length": 8, "max_prefill_tokens": 2}
    data = {"schema_version": 1, "complete": False, "build_id": "base", **layout,
            "expected_components": ["embedding", "layer-00", "output"],
            "identity": {"compiler_sha256": "core", "source_manifest_sha256": "source", "versions": {}, "linear_quantization": "int4"},
            "components": {name: record(base, name, "base") for name in ("embedding", "output")}}
    path = base / "manifest.json"; path.write_text(json.dumps(data))
    override = {**record(overrides, "layer-00", "override"), **layout,
                "identity": {"core_compiler_sha256": "core", "source_manifest_sha256": "source", "versions": {}, "precision": "mixed"}}
    other = overrides / "layer-00.json"; other.write_text(json.dumps(override))
    return path, other


def api():
    assert importlib.util.find_spec("llava_mobile.bundle_assembly"), "missing mixed bundle assembly"
    return importlib.import_module("llava_mobile.bundle_assembly")


def test_assemble_verified_override_without_reexporting_base(tmp_path):
    path, override = setup_bundle(tmp_path)
    result = api().assemble(tmp_path, path, {"layer-00": override})
    from llava_mobile.native_runtime import validate_bundle
    data = validate_bundle(result)
    assert data["complete"]
    assert data["identity"]["precision_overrides"] == {"layer-00": "mixed"}
    assert data["components"]["layer-00"]["origin_build_id"] == "override"


def test_assemble_rejects_different_checkpoint(tmp_path):
    path, override = setup_bundle(tmp_path)
    data = json.loads(override.read_text())
    data["identity"]["source_manifest_sha256"] = "wrong"
    override.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="override_source_mismatch"):
        api().assemble(tmp_path, path, {"layer-00": override})


def test_precision_retry_only_handles_measured_numerical_failures(tmp_path):
    module = api()
    (tmp_path / "layer-16.comparison.json").write_text(json.dumps([{"relative_l2": 0.0014}]))
    report = {"status": "failed", "error_code": "worker_failed", "worker_exit_code": 1,
              "report_path": str(tmp_path / "run.json")}
    assert module.is_numerical_failure(report, "layer-16")
    assert not module.is_numerical_failure(dict(report, status="aborted", error_code="memory_reserve_breached"), "layer-16")
    assert not module.is_numerical_failure(dict(report, worker_exit_code=3221225477), "layer-16")
