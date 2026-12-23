"""Download the pinned LLaVA checkpoint and verify its files without loading weights."""

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Use the working HTTPS path; Xet stalled before writing data on this machine.
# Hub reads these settings at import time.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import httpx
from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_url, snapshot_download
from safetensors import safe_open

REPO_ID = "llava-hf/llava-1.5-7b-hf"
REVISION = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
PATTERNS = ["*.json", "*.safetensors", "*.model", "*.jinja", "README.md"]
CHUNK_BYTES = 16 * 1024 * 1024


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_weights(snapshot: Path, shards: list, *, repo_id=REPO_ID, revision=REVISION, max_workers=8) -> None:
    """Use bounded HTTP ranges because long CDN streams stall on this connection."""
    jobs = []
    states = {}
    for shard in shards:
        path = snapshot / shard.rfilename
        if path.exists() and path.stat().st_size == shard.size:
            continue
        partial = path.with_suffix(path.suffix + ".partial")
        checkpoint = path.with_suffix(path.suffix + ".download.json")
        state = {"revision": revision, "size": shard.size, "chunk_bytes": CHUNK_BYTES, "done": []}
        if partial.exists():
            if partial.stat().st_size != shard.size:
                raise RuntimeError(f"Invalid partial file length: {partial}")
            if checkpoint.exists():
                old = json.loads(checkpoint.read_text())
                if any(old[k] != state[k] for k in ("revision", "size", "chunk_bytes")):
                    raise RuntimeError(f"Incompatible resume checkpoint: {checkpoint}")
                state = old
        else:
            with partial.open("wb") as stream:
                stream.truncate(shard.size)
        state["done"] = set(state["done"])
        states[shard.rfilename] = (path, partial, checkpoint, state, threading.Lock())
        for start in range(0, shard.size, CHUNK_BYTES):
            chunk_id = start // CHUNK_BYTES
            if chunk_id not in state["done"]:
                jobs.append((shard, chunk_id, start, min(start + CHUNK_BYTES, shard.size) - 1))
    if not states:
        return
    total = sum(s.size for s in shards)
    cancel = threading.Event()
    with httpx.Client(follow_redirects=True, timeout=30, limits=httpx.Limits(max_connections=8)) as client:
        def fetch(job):
            shard, chunk_id, start, end = job
            path, partial, checkpoint, state, lock = states[shard.rfilename]
            url = hf_hub_url(repo_id, shard.rfilename, revision=revision) + "?download=true"
            for attempt in range(5):
                if cancel.is_set():
                    raise RuntimeError("Download cancelled after another range failed")
                try:
                    content = bytearray()
                    started = time.monotonic()
                    with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get("content-range") != f"bytes {start}-{end}/{shard.size}":
                            raise RuntimeError("CDN returned an unexpected byte range")
                        for block in response.iter_raw():
                            content.extend(block)
                            if len(content) > end - start + 1 or time.monotonic() - started > 90:
                                raise RuntimeError("Range download exceeded its byte or time limit")
                    if len(content) != end - start + 1:
                        raise RuntimeError("Incomplete byte range")
                    with partial.open("r+b", buffering=0) as stream:
                        stream.seek(start)
                        stream.write(content)
                        os.fsync(stream.fileno())
                    with lock:
                        state["done"].add(chunk_id)
                        saved = {**state, "done": sorted(state["done"])}
                        temp = checkpoint.with_suffix(".json.tmp")
                        temp.write_text(json.dumps(saved), encoding="utf-8")
                        temp.replace(checkpoint)
                    return len(content)
                except (httpx.HTTPError, RuntimeError) as error:
                    if attempt == 4:
                        cancel.set()
                        raise RuntimeError(f"Failed {shard.rfilename} chunk {chunk_id}: {type(error).__name__}") from None
                    time.sleep(min(2 ** attempt, 8))
        completed = sum(
            min(CHUNK_BYTES, state["size"] - chunk * CHUNK_BYTES)
            for _, _, _, state, _ in states.values()
            for chunk in state["done"]
        ) + sum(s.size for s in shards if s.rfilename not in states)
        last_report = time.monotonic()
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for future in as_completed(pool.submit(fetch, job) for job in jobs):
                completed += future.result()
                if time.monotonic() - last_report >= 15:
                    print(f"Received: {completed / 1e9:.2f} GB / {total / 1e9:.2f} GB", flush=True)
                    last_report = time.monotonic()
    for name, (path, partial, checkpoint, state, _) in states.items():
        expected_count = (state["size"] + CHUNK_BYTES - 1) // CHUNK_BYTES
        if len(state["done"]) != expected_count:
            raise RuntimeError(f"Missing ranges: {name}")
        partial.replace(path)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / ".dev/local.json").read_text(encoding="utf-8-sig"))
    cache = Path(config["artifactsRoot"]) / "huggingface" / "hub"
    info = HfApi(token=False).model_info(REPO_ID, revision=REVISION, files_metadata=True)
    print(f"Downloading {REPO_ID}@{REVISION} to {cache}", flush=True)
    snapshot = Path(snapshot_download(
        REPO_ID, revision=REVISION, cache_dir=cache, allow_patterns=PATTERNS,
        ignore_patterns=["*.safetensors"], max_workers=4, token=False,
    ))
    download_weights(snapshot, [s for s in info.siblings if s.rfilename.endswith(".safetensors")])
    files = []
    for item in info.siblings:
        path = snapshot / item.rfilename
        if item.rfilename == ".gitattributes":
            continue
        if not path.is_file() or path.stat().st_size != item.size:
            raise RuntimeError(f"Missing or incomplete file: {item.rfilename}")
        sha = digest(path)
        if item.lfs and sha != item.lfs.sha256:
            raise RuntimeError(f"SHA256 mismatch: {item.rfilename}")
        files.append({"name": item.rfilename, "size": item.size, "sha256": sha})
        print(f"Verified {item.rfilename}", flush=True)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    found = {}
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(snapshot / shard, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                if key in found:
                    raise RuntimeError(f"Duplicate tensor: {key}")
                found[key] = shard
    if found != index["weight_map"]:
        raise RuntimeError("Tensor index does not match safetensors headers")
    report = {
        "model_id": REPO_ID, "revision": REVISION, "snapshot_path": str(snapshot),
        "status": "downloaded_and_verified", "tensor_count": len(found),
        "total_file_bytes": sum(f["size"] for f in files), "files": files,
        "inference_tested": False,
    }
    manifest = root / "models/manifests/llava-source.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2), flush=True)


if __name__ == "__main__":
    lock_path = Path(__file__).resolve().parents[1] / ".dev/llava-download.lock"
    with FileLock(str(lock_path), timeout=0):
        main()
