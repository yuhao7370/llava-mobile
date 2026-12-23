import hashlib
import importlib
import json
import os
from pathlib import Path

import pytest


def fixture(root):
    snapshot = root / "cache/source"
    snapshot.mkdir(parents=True)
    (root / ".dev").mkdir()
    (root / "models/manifests").mkdir(parents=True)
    (root / ".dev/local.json").write_text(json.dumps({"artifactsRoot": str(root / "cache")}))
    files, remote = [], []
    for i in range(1, 4):
        name = f"model-{i:05d}-of-00003.safetensors"
        data = f"weights-{i}".encode()
        (snapshot / name).write_bytes(data)
        row = {"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        files.append(row)
        remote.append(dict(row))
    data = b'{"model_type":"llava"}'
    config = root / "downloaded-config.json"
    config.write_bytes(data)
    remote.append({"name": "config.json", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = {"model_id": "llava-hf/llava-1.5-7b-hf", "revision": "b234b804b114d9e37bb655e11cbbb5f5e971b7a9",
                "snapshot_path": str(snapshot), "status": "downloaded_and_verified", "files": files}
    (root / "models/manifests/llava-source.json").write_text(json.dumps(manifest))
    return snapshot, remote, lambda name: config


def test_recipe_reuses_weights_as_hardlinks_and_is_idempotent(tmp_path):
    registry = importlib.import_module("llava_mobile.registry")
    source, remote, fetch = fixture(tmp_path)
    first = registry.prepare_recipe(tmp_path, remote, fetch)
    second = registry.prepare_recipe(tmp_path, remote, fetch)
    assert first["status"] == "ready"
    assert first["bundle_path"] == second["bundle_path"]
    for name in [f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4)]:
        assert os.path.samefile(source / name, Path(first["bundle_path"]) / name)


def test_weight_mismatch_fails_before_fetching_or_writing_bundle(tmp_path):
    registry = importlib.import_module("llava_mobile.registry")
    _, remote, _ = fixture(tmp_path)
    remote[0]["sha256"] = "f" * 64
    with pytest.raises(ValueError, match="weight_hash_mismatch"):
        registry.prepare_recipe(tmp_path, remote, lambda name: pytest.fail("must not fetch"))
    assert not (tmp_path / "models/manifests/llava-export-source.json").exists()


def test_path_traversal_from_metadata_is_rejected(tmp_path):
    registry = importlib.import_module("llava_mobile.registry")
    _, remote, fetch = fixture(tmp_path)
    remote[-1]["name"] = "../escape.json"
    with pytest.raises(ValueError, match="unsafe_filename"):
        registry.prepare_recipe(tmp_path, remote, fetch)
    assert not (tmp_path / "escape.json").exists()


def test_corrupt_small_file_is_not_accepted(tmp_path):
    registry = importlib.import_module("llava_mobile.registry")
    _, remote, fetch = fixture(tmp_path)
    remote[-1]["sha256"] = "a" * 64
    with pytest.raises(ValueError, match="metadata_checksum_mismatch"):
        registry.prepare_recipe(tmp_path, remote, fetch)
    assert not (tmp_path / "models/manifests/llava-export-source.json").exists()


def test_existing_different_weight_is_never_overwritten(tmp_path):
    registry = importlib.import_module("llava_mobile.registry")
    _, remote, fetch = fixture(tmp_path)
    first = registry.prepare_recipe(tmp_path, remote, fetch)
    target = Path(first["bundle_path"]) / remote[0]["name"]
    target.unlink()
    target.write_bytes(b"other-data")
    with pytest.raises(ValueError, match="existing_weight_conflict"):
        registry.prepare_recipe(tmp_path, remote, fetch)
    assert target.read_bytes() == b"other-data"


def test_ready_manifest_does_not_allow_modified_configuration(tmp_path):
    registry = importlib.import_module("llava_mobile.registry")
    _, remote, fetch = fixture(tmp_path)
    prepared = registry.prepare_recipe(tmp_path, remote, fetch)
    (Path(prepared["bundle_path"]) / "config.json").write_text('{"model_type":"wrong"}')
    with pytest.raises(ValueError, match="bundle_metadata_changed"):
        registry.load_bundle(tmp_path)


def test_ready_manifest_does_not_allow_replaced_weight(tmp_path):
    registry = importlib.import_module("llava_mobile.registry")
    _, remote, fetch = fixture(tmp_path)
    prepared = registry.prepare_recipe(tmp_path, remote, fetch)
    target = Path(prepared["bundle_path"]) / remote[0]["name"]
    target.unlink()
    target.write_bytes(b"weights-1")
    with pytest.raises(ValueError, match="bundle_weight_identity_changed"):
        registry.load_bundle(tmp_path)
