"""Pin the export recipe without copying or rehashing 14GB during other training."""

import hashlib
import json
import os
from pathlib import Path

from .jobs import write_json

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
RECIPE_REVISION = "a272c74b2481d8aff3aa6fc2c4bf891fe57334fb"


def _name(value: str) -> str:
    if not value or value in {".", ".."} or "/" in value or "\\" in value or ":" in value:
        raise ValueError("unsafe_filename")
    return value


def prepare_recipe(root: Path, remote_files: list[dict], fetch_small_file) -> dict:
    root = Path(root).resolve()
    source_manifest = root / "models/manifests/llava-source.json"
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    if source["model_id"] != MODEL_ID or source["status"] != "downloaded_and_verified":
        raise ValueError("unverified_source_manifest")
    snapshot = Path(source["snapshot_path"]).resolve()
    if not snapshot.is_relative_to(root):
        raise ValueError("source_outside_project")
    config = json.loads((root / ".dev/local.json").read_text(encoding="utf-8-sig"))
    bundle = (Path(config["artifactsRoot"]) / "export-sources/llava-et-1.5.1").resolve()
    if not bundle.is_relative_to(root):
        raise ValueError("bundle_outside_project")
    known = {item["name"]: item for item in source["files"]}
    for item in remote_files:
        _name(item["name"])
    weights = [item for item in remote_files if item["name"].endswith(".safetensors")]
    if len(weights) != 3:
        raise ValueError("unexpected_weight_shard_count")
    for item in weights:
        name = item["name"]
        if name not in known or item.get("sha256") != known[name]["sha256"]:
            raise ValueError(f"weight_hash_mismatch: {name}")
        path = snapshot / name
        if not path.is_file() or path.stat().st_size != item["size"] or item["size"] != known[name]["size"]:
            raise ValueError(f"weight_size_mismatch: {name}")
    bundle.mkdir(parents=True, exist_ok=True)
    for item in weights:
        target = bundle / item["name"]
        existing = snapshot / item["name"]
        if target.exists():
            if not os.path.samefile(existing, target):
                raise ValueError(f"existing_weight_conflict: {item['name']}")
        else:
            os.link(existing, target)
    metadata = []
    for item in remote_files:
        name = item["name"]
        if name.endswith(".safetensors") or name == ".gitattributes":
            continue
        if item["size"] > 10 * 1024**2:
            raise ValueError(f"unexpected_metadata_size: {name}")
        downloaded = Path(fetch_small_file(name))
        data = downloaded.read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        if len(data) != item["size"]:
            raise ValueError(f"metadata_size_mismatch: {name}")
        if item.get("sha256"):
            valid = sha256 == item["sha256"]
        elif item.get("git_sha1"):
            valid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == item["git_sha1"]
        else:
            valid = False
        if not valid:
            raise ValueError(f"metadata_checksum_mismatch: {name}")
        target = bundle / name
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"existing_metadata_conflict: {name}")
        if not target.exists():
            target.write_bytes(data)
        metadata.append({"name": name, "size": len(data), "sha256": sha256})
    report = {"schema_version": 1, "status": "ready", "model_id": MODEL_ID,
              "recipe_revision": RECIPE_REVISION, "weight_source_revision": source["revision"],
              "bundle_path": str(bundle), "weights_hardlinked": True,
              "weight_hashes_rechecked_this_run": False,
              "weight_validation": "previously verified SHA256, current sizes, matching recipe hashes and hardlink identity",
              "source_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
              "metadata": metadata, "weights": weights, "full_inference_tested": False}
    write_json(root / "models/manifests/llava-export-source.json", report)
    return report


def prepare_from_hub(root: Path) -> dict:
    # Imports remain inside the guarded worker; unit tests do not need the ML stack.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from huggingface_hub import HfApi, hf_hub_download
    config = json.loads((root / ".dev/local.json").read_text(encoding="utf-8-sig"))
    cache = Path(config["artifactsRoot"]) / "huggingface/hub"
    info = HfApi(token=False).model_info(MODEL_ID, revision=RECIPE_REVISION, files_metadata=True)
    remote = [{"name": f.rfilename, "size": f.size,
               "sha256": f.lfs.sha256 if f.lfs else None, "git_sha1": f.blob_id}
              for f in info.siblings]
    return prepare_recipe(root, remote, lambda name: hf_hub_download(
        MODEL_ID, name, revision=RECIPE_REVISION, cache_dir=cache, token=False))


def load_bundle(root: Path) -> tuple[Path, dict]:
    record = json.loads((root / "models/manifests/llava-export-source.json").read_text(encoding="utf-8"))
    if record["status"] != "ready" or record["recipe_revision"] != RECIPE_REVISION:
        raise ValueError("export_recipe_not_ready")
    path = Path(record["bundle_path"]).resolve()
    if not path.is_relative_to(root.resolve()) or not (path / "config.json").is_file():
        raise ValueError("invalid_bundle_path")
    source_bytes = (root / "models/manifests/llava-source.json").read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != record["source_manifest_sha256"]:
        raise ValueError("source_manifest_changed")
    source = Path(json.loads(source_bytes)["snapshot_path"]).resolve()
    if not source.is_relative_to(root.resolve()):
        raise ValueError("source_outside_project")
    for item in record["weights"]:
        name = _name(item["name"])
        linked = path / name
        if not linked.is_file() or not (source / name).is_file() or linked.stat().st_size != item["size"] or not os.path.samefile(linked, source / name):
            raise ValueError(f"bundle_weight_identity_changed: {name}")
    for item in record["metadata"]:
        metadata = path / _name(item["name"])
        if not metadata.is_file() or metadata.stat().st_size != item["size"] or hashlib.sha256(metadata.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"bundle_metadata_changed: {item['name']}")
    return path, record
