import hashlib
import json

import pytest

from llava_mobile.native_runtime import publish_vision
from llava_mobile.registry import MODEL_ID, RECIPE_REVISION


def test_only_verified_fp32_exports_are_linked_and_registered(tmp_path):
    source = tmp_path / "runs/test/llava-vision-fp32.pte"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"test")
    artifact = {"path": str(source), "bytes": 4, "sha256": hashlib.sha256(b"test").hexdigest()}
    result = {
        "mode": "export-vision", "precision": "fp32", "model_id": MODEL_ID,
        "recipe_revision": RECIPE_REVISION, "output_shape": [1, 576, 4096],
        "component": "vision", "backend": "xnnpack", "runtime_relative_l2": 0.0,
        "input_shape": [1, 3, 336, 336], "input_dtype": "float32",
        "preprocessing": "test", "native_comparison_tolerance": {},
        "runtime_verified": True, "artifact": artifact,
    }
    report = {"run_id": "test", "status": "succeeded", "result": result}
    target = tmp_path / "models/bundles" / source.name
    manifest = tmp_path / "models/manifests/llava-vision-fp32.json"
    for change in ({"precision": "int8-dynamic"}, {"runtime_verified": False},
                   {"artifact": dict(artifact, sha256="bad")}):
        with pytest.raises(ValueError):
            publish_vision(tmp_path, dict(report, result={**result, **change}))
        assert not target.exists() and not manifest.exists()
    record = publish_vision(tmp_path, report)
    assert source.samefile(target)
    assert json.loads(manifest.read_text(encoding="utf-8")) == record
    assert record["path"] == str(target)
    assert record["output"]["shape"] == [1, 576, 4096]
    assert publish_vision(tmp_path, report) == record
    target.unlink()
    target.write_bytes(b"keep")
    with pytest.raises(ValueError, match="hash mismatch"):
        publish_vision(tmp_path, report)
    assert target.read_bytes() == b"keep"
