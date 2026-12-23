"""Fetch a pinned public Qwen VLM; verify bytes, Git/LFS hashes and tensor index.

Uses the existing bounded/resumable range downloader. Does not load tensors or
modify the LLaVA checkpoint/manifest. All cache and output paths are on E:.
"""
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HOME"] = str(ROOT / ".cache/runtime/artifacts/huggingface")

from download_llava import download_weights, digest
from filelock import FileLock
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from llava_mobile.jobs import write_json
from llava_mobile.resources import Policy, apply_current_process_limits

def main():
    apply_current_process_limits(Policy.load(ROOT), kind="prepare")
    info = HfApi(token=False).model_info(REPO_ID, revision=REVISION, files_metadata=True)
    assert info.sha == REVISION
    snapshot = Path(snapshot_download(REPO_ID, revision=REVISION,
        cache_dir=ROOT / ".cache/runtime/artifacts/huggingface/hub",
        allow_patterns=["*.json", "*.txt", "*.jinja", "README.md", "LICENSE"],
        max_workers=4, token=False))
    shards = [s for s in info.siblings if s.rfilename.endswith(".safetensors")]
    download_weights(snapshot, shards, repo_id=REPO_ID, revision=REVISION, max_workers=4)
    files = []
    for item in info.siblings:
        if item.rfilename == ".gitattributes": continue
        path = snapshot / item.rfilename
        if not path.is_file() or path.stat().st_size != item.size: raise ValueError(f"incomplete_file: {item.rfilename}")
        sha = digest(path)
        if item.lfs:
            if sha != item.lfs.sha256: raise ValueError(f"sha256_mismatch: {item.rfilename}")
        else:
            blob = hashlib.sha1(f"blob {item.size}\0".encode() + path.read_bytes()).hexdigest()
            if blob != item.blob_id: raise ValueError(f"git_blob_mismatch: {item.rfilename}")
        files.append({"name":item.rfilename,"bytes":item.size,"sha256":sha})
        print(f"Verified {item.rfilename}", flush=True)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
    found = {}; parameters = {}; dtypes = {}
    for shard in shards:
        with safe_open(snapshot / shard.rfilename, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                if key in found: raise ValueError("duplicate_tensor")
                found[key] = shard.rfilename
                view = weights.get_slice(key); count = 1
                for dim in view.get_shape(): count *= dim
                group = "vision" if key.startswith("model.visual.") else "text" if key.startswith("model.language_model.") else "other"
                parameters[group] = parameters.get(group, 0) + count
                dtypes[view.get_dtype()] = dtypes.get(view.get_dtype(), 0) + count
    if found != index["weight_map"]: raise ValueError("tensor_index_mismatch")
    bundle=ROOT/"models/bundles/qwen3.5-0.8b-2fc06364715b967f"
    bundle.mkdir(parents=True,exist_ok=True)
    for item in files:
        original=snapshot/item["name"];target=bundle/item["name"]
        if target.exists():
            if not os.path.samefile(original,target) and digest(target)!=item["sha256"]:
                raise ValueError(f"existing_bundle_mismatch: {item['name']}")
        else:os.link(original,target)
    report = {"model_id":REPO_ID,"revision":REVISION,"snapshot_path":str(snapshot),
        "bundle_path":str(bundle),"bundle_storage":"NTFS hardlinks; do not edit model files in place",
        "verified_at":datetime.now(timezone.utc).isoformat(),"status":"downloaded_and_verified",
        "files":files,"total_file_bytes":sum(f["bytes"] for f in files),"tensor_count":len(found),
        "stored_parameters_by_group":parameters,"stored_parameters_by_dtype":dtypes,
        "inference_tested":False}
    write_json(ROOT / "models/manifests/qwen3.5-0.8b-source.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "files"}, indent=2), flush=True)

if __name__ == "__main__":
    with FileLock(str(ROOT / ".dev/qwen-download.lock"), timeout=0): main()
