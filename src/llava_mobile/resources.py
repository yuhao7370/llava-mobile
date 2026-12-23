"""Read host state and restrict only this project's processes."""

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import sys
import subprocess
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

import psutil

GIB = 1024**3
ACTIVE = {"training", "validating", "preparing", "initializing", "capturing", "exporting", "stopping"}
IDLE = {"completed", "trained", "stopped", "failed", "paused", "idle", "standalone"}
HEAVY = {"reference", "reference-int8", "reference-nf4", "export", "export-vision", "export-text", "infer-native"}


@dataclass(frozen=True)
class Policy:
    cpu_threads: int = 1
    reserve_memory_gib: float = 6.0
    max_start_cpu_percent: float = 75.0
    block_heavy_while_training: bool = True
    allow_gpu: bool = False
    gpu_memory_limit_gib: float = 5.5
    gpu_reserve_gib: float = 1.0
    estimated_memory_gib: dict = field(default_factory=lambda: {
        "prepare": 0.5, "preprocess": 1.5, "reference": 16.0, "reference-int8": 11.0,
        "reference-nf4": 9.5, "export": 28.0, "export-vision": 7.5, "export-text": 7.0, "infer-native": 9.5,
    })
    timeout_seconds: dict = field(default_factory=lambda: {
        "prepare": 180, "preprocess": 120, "reference": 900, "reference-int8": 900,
        "reference-nf4": 900, "export": 3600, "export-vision": 900, "export-text": 600, "infer-native": 1800,
    })

    def __post_init__(self):
        if type(self.cpu_threads) is not int or not 1 <= self.cpu_threads <= 8:
            raise ValueError("cpu_threads must be between 1 and 8")
        if not math.isfinite(self.reserve_memory_gib) or self.reserve_memory_gib < 1:
            raise ValueError("reserve_memory_gib must be at least 1")
        if not 0 < self.max_start_cpu_percent <= 100:
            raise ValueError("invalid CPU threshold")
        if type(self.allow_gpu) is not bool:
            raise ValueError("allow_gpu must be boolean")
        if not math.isfinite(self.gpu_memory_limit_gib) or self.gpu_memory_limit_gib <= 0:
            raise ValueError("invalid GPU memory budget")
        if not math.isfinite(self.gpu_reserve_gib) or self.gpu_reserve_gib < 1:
            raise ValueError("GPU reserve must be at least 1GiB")
        for kind in ("prepare", "preprocess", "reference", "reference-int8", "reference-nf4", "export", "export-vision", "export-text", "infer-native"):
            if not math.isfinite(self.estimated_memory_gib[kind]) or self.estimated_memory_gib[kind] <= 0:
                raise ValueError(f"invalid memory estimate: {kind}")
            if not math.isfinite(self.timeout_seconds[kind]) or self.timeout_seconds[kind] <= 0:
                raise ValueError(f"invalid timeout: {kind}")

    @classmethod
    def load(cls, root: Path):
        return cls(**json.loads((root / "config/resource-policy.json").read_text(encoding="utf-8-sig")))


@dataclass(frozen=True)
class Snapshot:
    available_memory_gib: float
    cpu_percent: float
    training_status: str
    training_pid: int | None = None
    training_global_step: int | None = None
    observation_error: str | None = None
    gpu_available_memory_gib: float | None = None
    gpu_total_memory_gib: float | None = None
    gpu_name: str | None = None


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reasons: list[str]
    required_available_gib: float


def evaluate(snapshot: Snapshot, kind: str, policy: Policy) -> Decision:
    if kind not in policy.estimated_memory_gib:
        raise ValueError(f"Unknown workload: {kind}")
    reasons = []
    if kind in HEAVY and policy.block_heavy_while_training:
        if snapshot.training_status in ACTIVE:
            reasons.append("protected_training_active")
        elif snapshot.training_status not in IDLE:
            reasons.append("training_state_unknown")
    required = policy.reserve_memory_gib + policy.estimated_memory_gib[kind]
    if not math.isfinite(snapshot.available_memory_gib) or snapshot.available_memory_gib < required:
        reasons.append("insufficient_available_memory")
    if not math.isfinite(snapshot.cpu_percent) or snapshot.cpu_percent > policy.max_start_cpu_percent:
        reasons.append("cpu_busy")
    if kind == "reference-nf4":
        if not policy.allow_gpu:
            reasons.append("gpu_disabled")
        if snapshot.gpu_available_memory_gib is None or not math.isfinite(snapshot.gpu_available_memory_gib):
            reasons.append("gpu_state_unknown")
        elif snapshot.gpu_available_memory_gib < policy.gpu_memory_limit_gib + policy.gpu_reserve_gib:
            reasons.append("insufficient_gpu_memory")
    return Decision(not reasons, reasons, required)


def observe_training(root: Path) -> dict:
    """Only GET the user-configured loopback status endpoint. Never send controls."""
    try:
        config = json.loads((root / ".dev/protected-workload.json").read_text(encoding="utf-8-sig"))
        # Explicit opt-in for machines with no training dashboard. A configured
        # endpoint that cannot be reached must still yield an unknown state.
        if config == {"mode": "standalone"}:
            return {"status": "standalone", "pid": None, "global_step": None}
        url = config["dashboardUrl"]
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("training endpoint must be loopback")
        with build_opener(ProxyHandler({})).open(url, timeout=3) as response:
            raw = response.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("training status response is too large")
        data = json.loads(raw)
        training = data.get("training") or {}
        run_status = (data.get("run") or {}).get("status")
        status = training.get("status") or run_status or "unknown"
        if run_status in ACTIVE:
            status = run_status
        return {"status": status, "pid": training.get("pid"), "global_step": training.get("global_step")}
    except Exception as error:
        return {"status": "unknown", "pid": None, "global_step": None, "error": type(error).__name__}


def collect_snapshot(root: Path) -> Snapshot:
    observed = observe_training(root)
    gpu = {}
    try:
        result = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.free,memory.total,name",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                timeout=3, check=True, creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
        free, total, name = result.stdout.strip().split(",", 2)
        gpu = {"gpu_available_memory_gib": float(free) / 1024,
               "gpu_total_memory_gib": float(total) / 1024, "gpu_name": name.strip()}
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return Snapshot(psutil.virtual_memory().available / GIB, psutil.cpu_percent(interval=0.1),
                    observed["status"], observed["pid"], observed["global_step"], observed.get("error"), **gpu)


def worker_environment(policy: Policy, base=None, kind=None) -> dict:
    env = dict(os.environ if base is None else base)
    env.update({
        "CUDA_VISIBLE_DEVICES": "0" if policy.allow_gpu and kind == "reference-nf4" else "-1",
        "LLAVA_GPU_MEMORY_LIMIT_GIB": str(policy.gpu_memory_limit_gib),
        "OMP_NUM_THREADS": str(policy.cpu_threads),
        "MKL_NUM_THREADS": str(policy.cpu_threads), "OPENBLAS_NUM_THREADS": str(policy.cpu_threads),
        "NUMEXPR_NUM_THREADS": str(policy.cpu_threads), "TOKENIZERS_PARALLELISM": "false",
        "HF_DEACTIVATE_ASYNC_LOAD": "1",
        "MAX_JOBS": str(policy.cpu_threads), "CMAKE_BUILD_PARALLEL_LEVEL": str(policy.cpu_threads),
        "CARGO_BUILD_JOBS": str(policy.cpu_threads),
        "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1",
    })
    return env


def apply_current_process_limits(policy: Policy, kind=None) -> dict:
    os.environ.update(worker_environment(policy, kind=kind))
    process = psutil.Process()
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 10)
    if hasattr(process, "cpu_affinity"):
        allowed = process.cpu_affinity()
        process.cpu_affinity(allowed[-policy.cpu_threads:])
    return {"pid": process.pid, "priority": int(process.nice()),
            "affinity": process.cpu_affinity() if hasattr(process, "cpu_affinity") else None}
