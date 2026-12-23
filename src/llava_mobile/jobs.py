"""Run a single owned worker; refusal and failure are first-class experiment records."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from filelock import FileLock, Timeout
import psutil

from .resources import GIB, collect_snapshot, evaluate, worker_environment
from .containment import WindowsJob


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def code_version() -> dict:
    source_root = Path(__file__).resolve().parents[2]
    try:
        env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=source_root, env=env,
                                text=True, capture_output=True, timeout=3, check=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain"], cwd=source_root, env=env,
                                 text=True, capture_output=True, timeout=3, check=True).stdout.strip()
        return {"commit": commit, "dirty": bool(changed)}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def run_job(root: Path, kind: str, command: list[str], parameters: dict, policy,
            snapshot_provider=None, memory_provider=None, timeout_seconds=None,
            cancel_check=None, on_event=None) -> dict:
    root = Path(root).resolve()
    started = time.monotonic()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + kind + "-" + uuid4().hex[:6]
    directory = root / "runs" / run_id
    directory.mkdir(parents=True)
    report_path = directory / "run.json"
    snapshot = (snapshot_provider or (lambda: collect_snapshot(root)))()
    decision = evaluate(snapshot, kind, policy)
    report = {"schema_version": 1, "run_id": run_id, "kind": kind,
              "code_version": code_version(), "supervisor_pid": os.getpid(),
              "supervisor_creation_time": psutil.Process().create_time(),
              "created_at": datetime.now(timezone.utc).isoformat(), "parameters": parameters,
              "policy": asdict(policy), "preflight": asdict(snapshot), "decision": asdict(decision),
              "status": "deferred", "worker_pid": None, "result": None,
              "peak_worker_rss_mib": None,
              "peak_job_committed_mib": None,
              "memory_metric": "sampled sum of RSS for the owned process tree; shared pages may be counted more than once",
              "report_path": str(report_path)}
    if not decision.allowed:
        report["elapsed_seconds"] = time.monotonic() - started
        write_json(report_path, report)
        return report
    if cancel_check and cancel_check():
        report.update(status="aborted", error_code="cancelled", elapsed_seconds=time.monotonic() - started)
        write_json(report_path, report)
        return report
    lock = FileLock(str(root / ".dev/model-job.lock"), timeout=0)
    (root / ".dev").mkdir(exist_ok=True)
    try:
        lock.acquire()
    except Timeout:
        report.update(status="busy", error_code="another_project_worker_active")
        write_json(report_path, report)
        return report
    process = None
    containment = None
    try:
        from .events import EventTail
        events = EventTail(directory / "events.jsonl") if on_event else None
        def forward_events():
            if events is not None:
                for event in events.read():
                    on_event(event)
        env = worker_environment(policy, kind=kind)
        env["LLAVA_RUN_DIR"] = str(directory)
        env["LLAVA_PROJECT_ROOT"] = str(root)
        scratch = directory / "tmp"
        scratch.mkdir()
        for key in ("TEMP", "TMP", "TMPDIR"):
            env[key] = str(scratch)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        for key, folder in {"TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "torch-extensions",
                            "TORCHINDUCTOR_CACHE_DIR": "torchinductor", "MPLCONFIGDIR": "matplotlib"}.items():
            env[key] = str(root / ".cache" / folder)
        deadline = timeout_seconds if timeout_seconds is not None else policy.timeout_seconds[kind]
        if deadline <= 0:
            raise ValueError("timeout must be positive")
        write_json(directory / "request.json", {"kind": kind, "parameters": parameters, "policy": asdict(policy)})
        memory_limit = int((snapshot.available_memory_gib - policy.reserve_memory_gib) * GIB)
        containment = WindowsJob(memory_limit, policy.cpu_threads)
        report["containment"] = {"type": "windows_job_object", "kill_on_close": True,
                                 "process_tree_commit_limit_bytes": memory_limit}
        with (directory / "worker.log").open("w", encoding="utf-8") as log:
            process = containment.start(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            report.update(status="running", worker_pid=process.pid)
            write_json(report_path, report)
            try:
                owned = psutil.Process(process.pid)
                if hasattr(owned, "cpu_affinity"):
                    owned.cpu_affinity(owned.cpu_affinity()[-policy.cpu_threads:])
            except psutil.NoSuchProcess:
                owned = None
            worker_started = time.monotonic()
            while process.poll() is None:
                if cancel_check and cancel_check():
                    report.update(status="aborted", error_code="cancelled")
                    containment.terminate()
                    break
                forward_events()
                if owned is not None:
                    try:
                        rss = 0.0
                        for member in [owned, *owned.children(recursive=True)]:
                            try:
                                rss += member.memory_info().rss / (1024**2)
                            except psutil.NoSuchProcess:
                                pass
                        report["peak_worker_rss_mib"] = max(report["peak_worker_rss_mib"] or 0, rss)
                    except psutil.NoSuchProcess:
                        pass
                available = (memory_provider or (lambda: psutil.virtual_memory().available / GIB))()
                if available < policy.reserve_memory_gib:
                    report.update(status="aborted", error_code="memory_reserve_breached")
                    containment.terminate()
                    break
                if time.monotonic() - worker_started > deadline:
                    report.update(status="timeout", error_code="worker_deadline_exceeded")
                    containment.terminate()
                    break
                time.sleep(0.1)
            report["worker_exit_code"] = process.wait()
            forward_events()
        if report["status"] == "running":
            result_path = directory / "worker-result.json"
            result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else None
            if isinstance(result, dict) and result.get("worker_status") == "deferred" and report["worker_exit_code"] == 2:
                report.update(status="deferred", result=result)
            elif report["worker_exit_code"] != 0:
                report.update(status="failed", error_code="worker_failed")
            elif not result_path.is_file():
                report.update(status="failed", error_code="missing_worker_result")
            else:
                if not isinstance(result, dict):
                    raise ValueError("worker result must be an object")
                report.update(status="succeeded", result=result)
    except KeyboardInterrupt:
        if containment is not None:
            containment.terminate()
        report.update(status="aborted", error_code="interrupted")
    except Exception as error:
        if containment is not None:
            containment.terminate()
        report.update(status="failed", error_code=type(error).__name__, error=str(error))
    finally:
        try:
            if containment is not None:
                try:
                    report["peak_job_committed_mib"] = containment.peak_memory_bytes() / 1024**2
                except Exception as error:
                    report["telemetry_error"] = f"{type(error).__name__}: {error}"
                finally:
                    containment.close()
            if process is not None:
                process.wait(timeout=5)
        finally:
            lock.release()
    report["elapsed_seconds"] = time.monotonic() - started
    write_json(report_path, report)
    return report
