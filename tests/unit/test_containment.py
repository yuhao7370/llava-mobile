import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows process containment")


def test_job_reports_committed_memory_peak_after_worker_exits():
    containment = importlib.import_module("llava_mobile.containment")
    job = containment.WindowsJob(96 * 1024**2, 1)
    try:
        process = job.start([sys.executable, "-c", "buffer=bytearray(8*1024**2); print(len(buffer))"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = process.communicate(timeout=10)
        assert process.returncode == 0, err
        assert out.strip() == b"8388608"
        assert hasattr(job, "peak_memory_bytes"), "missing job commit measurement"
        assert 8 * 1024**2 <= job.peak_memory_bytes() <= 96 * 1024**2
    finally:
        job.close()


def wait_gone(pid):
    deadline = time.monotonic() + 4
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not psutil.pid_exists(pid)


def cleanup_test_process(pid):
    try:
        process = psutil.Process(pid)
        for child in reversed(process.children(recursive=True)):
            child.kill()
        process.kill()
    except psutil.NoSuchProcess:
        pass


def test_interruption_finalizes_record_and_stops_worker(tmp_path, monkeypatch):
    jobs = importlib.import_module("llava_mobile.jobs")
    r = importlib.import_module("llava_mobile.resources")
    original = subprocess.Popen
    launched = []

    def start(*args, **kwargs):
        process = original(*args, **kwargs)
        launched.append(process)
        return process

    def interrupt():
        raise KeyboardInterrupt()

    monkeypatch.setattr(jobs.subprocess, "Popen", start)
    try:
        try:
            report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", "import time;time.sleep(30)"], {}, r.Policy(),
                                  snapshot_provider=lambda: r.Snapshot(12, 10, "training"), memory_provider=interrupt)
        except KeyboardInterrupt:
            pytest.fail("interruption escaped without a finalized record")
        assert report["status"] == "aborted"
        assert report["error_code"] == "interrupted"
        worker = next(process for process in launched if process.pid == report["worker_pid"])
        assert worker.poll() is not None
        assert json.loads(Path(report["report_path"]).read_text())["status"] == "aborted"
    finally:
        for process in launched:
            if process.poll() is None:
                cleanup_test_process(process.pid)
                process.wait(timeout=5)


def test_child_is_contained_after_worker_exits(tmp_path):
    jobs = importlib.import_module("llava_mobile.jobs")
    r = importlib.import_module("llava_mobile.resources")
    marker = tmp_path / "child-pid"
    code = f"""
import subprocess,sys
from pathlib import Path
p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
Path({str(marker)!r}).write_text(str(p.pid))
sys.exit(3)
"""
    pid = None
    try:
        report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", code], {}, r.Policy(),
                              snapshot_provider=lambda: r.Snapshot(12, 10, "training"), memory_provider=lambda: 12.0)
        pid = int(marker.read_text())
        assert report["status"] == "failed"
        assert wait_gone(pid), "owned child survived its worker"
    finally:
        if pid and psutil.pid_exists(pid):
            cleanup_test_process(pid)


def test_os_closes_owned_job_when_supervisor_exits_abruptly(tmp_path):
    root = Path(__file__).resolve().parents[2]
    marker = tmp_path / "worker-pid"
    supervisor = tmp_path / "supervisor.py"
    worker_code = f"import os,time;from pathlib import Path;Path({marker.as_posix()!r}).write_text(str(os.getpid()));time.sleep(30)"
    supervisor.write_text(f"""
import os,sys
from pathlib import Path
from llava_mobile.jobs import run_job
from llava_mobile.resources import Policy,Snapshot
def crash():
    if Path({str(marker)!r}).exists(): os._exit(17)
    return 12.0
command=[sys.executable,'-c',{worker_code!r}]
run_job(Path({str(tmp_path)!r}),'prepare',command,{{}},Policy(),snapshot_provider=lambda:Snapshot(12,10,'training'),memory_provider=crash)
""")
    env = dict(os.environ, PYTHONPATH=str(root / "src"))
    process = subprocess.Popen([sys.executable, str(supervisor)], env=env)
    pid = None
    try:
        assert process.wait(timeout=10) == 17
        pid = int(marker.read_text())
        assert wait_gone(pid), "worker survived abrupt supervisor exit"
    finally:
        if process.poll() is None:
            cleanup_test_process(process.pid)
        if pid and psutil.pid_exists(pid):
            cleanup_test_process(pid)
