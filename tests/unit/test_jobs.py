import importlib
import json
from pathlib import Path
import subprocess
import sys
import pytest


def apis():
    return importlib.import_module("llava_mobile.jobs"), importlib.import_module("llava_mobile.resources")


@pytest.mark.parametrize("exit_code, expected_status", [(0, "succeeded"), (1, "failed")])
def test_telemetry_failure_does_not_lose_final_result(tmp_path, monkeypatch, exit_code, expected_status):
    jobs, r = apis()
    def unavailable(self):
        raise OSError("simulated Job telemetry unavailable")
    monkeypatch.setattr(jobs.WindowsJob, "peak_memory_bytes", unavailable)
    code = ("import os,json,sys; from pathlib import Path; "
            "Path(os.environ['LLAVA_RUN_DIR'],'worker-result.json').write_text(json.dumps({'ok':True})); "
            f"sys.exit({exit_code})")
    report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", code], {}, r.Policy(),
                          snapshot_provider=lambda: r.Snapshot(12, 10, "training"), memory_provider=lambda: 12.0)
    assert report["status"] == expected_status
    assert report["peak_job_committed_mib"] is None
    assert "simulated Job telemetry unavailable" in report["telemetry_error"]
    saved = json.loads(Path(report["report_path"]).read_text())
    assert saved["status"] == expected_status
    assert saved["worker_exit_code"] == exit_code


def test_blocked_run_never_starts_command(tmp_path):
    jobs, r = apis()
    marker = tmp_path / "must-not-exist"
    command = [sys.executable, "-c", f"from pathlib import Path;Path({str(marker)!r}).touch()"]
    report = jobs.run_job(tmp_path, "reference", command, {}, r.Policy(),
                          snapshot_provider=lambda: r.Snapshot(12, 10, "training"))
    assert report["status"] == "deferred"
    assert report["worker_pid"] is None
    assert not marker.exists()
    assert Path(report["report_path"]).is_file()


def test_worker_gets_limits_and_result_is_recorded(tmp_path):
    jobs, r = apis()
    code = """
import json, os, tempfile
from pathlib import Path
Path(os.environ['LLAVA_RUN_DIR'],'worker-result.json').write_text(json.dumps({'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'threads':os.environ['OMP_NUM_THREADS'], 'temp_inside_run':Path(tempfile.gettempdir()).is_relative_to(Path(os.environ['LLAVA_RUN_DIR']))}))
"""
    report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", code], {}, r.Policy(),
                          snapshot_provider=lambda: r.Snapshot(12, 10, "training"),
                          memory_provider=lambda: 12.0)
    assert report["status"] == "succeeded"
    assert report["result"] == {"gpu": "-1", "threads": "1", "temp_inside_run": True}
    assert report["peak_worker_rss_mib"] > 0


def test_zero_exit_without_result_is_not_success(tmp_path):
    jobs, r = apis()
    report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", "pass"], {}, r.Policy(),
                          snapshot_provider=lambda: r.Snapshot(12, 10, "training"), memory_provider=lambda: 12.0)
    assert report["status"] == "failed"
    assert report["error_code"] == "missing_worker_result"


def test_timeout_terminates_worker_but_not_unrelated_process(tmp_path):
    jobs, r = apis()
    sentinel = subprocess.Popen([sys.executable, "-c", "import time;time.sleep(30)"])
    try:
        report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", "import time;time.sleep(30)"],
                              {}, r.Policy(), timeout_seconds=0.4,
                              snapshot_provider=lambda: r.Snapshot(12, 10, "training"), memory_provider=lambda: 12.0)
        assert report["status"] == "timeout"
        assert sentinel.poll() is None
    finally:
        sentinel.terminate()
        sentinel.wait(timeout=5)


def test_falling_memory_aborts_only_own_worker(tmp_path):
    jobs, r = apis()
    report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", "import time;time.sleep(30)"],
                          {}, r.Policy(), snapshot_provider=lambda: r.Snapshot(12, 10, "training"),
                          memory_provider=lambda: 4.0)
    assert report["status"] == "aborted"
    assert report["error_code"] == "memory_reserve_breached"


def test_worker_can_defer_after_second_resource_check(tmp_path):
    jobs, r = apis()
    code = """
import json,os,sys
from pathlib import Path
Path(os.environ['LLAVA_RUN_DIR'],'worker-result.json').write_text(json.dumps({'worker_status':'deferred','reason':'training became active'}))
sys.exit(2)
"""
    report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", code], {}, r.Policy(),
                          snapshot_provider=lambda: r.Snapshot(12, 10, "training"), memory_provider=lambda: 12.0)
    assert report["status"] == "deferred"
    assert report["result"]["reason"] == "training became active"


def test_memory_measurement_includes_worker_descendants(tmp_path):
    jobs, r = apis()
    code = """
import json,os,subprocess,sys,time
from pathlib import Path
child=subprocess.Popen([sys.executable,'-c','import time;data=bytearray(24*1024*1024);time.sleep(0.8)'])
child.wait()
Path(os.environ['LLAVA_RUN_DIR'],'worker-result.json').write_text(json.dumps({'finished':True}))
"""
    report = jobs.run_job(tmp_path, "prepare", [sys.executable, "-c", code], {}, r.Policy(),
                          snapshot_provider=lambda: r.Snapshot(12, 10, "training"), memory_provider=lambda: 12.0)
    assert report["status"] == "succeeded"
    assert report["peak_worker_rss_mib"] >= 24


def test_cancel_check_terminates_only_owned_worker_and_streams_events(tmp_path):
    jobs, r = apis()
    sentinel = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'])
    events = []
    code = """
import os,time,json
from pathlib import Path
Path(os.environ['LLAVA_RUN_DIR'],'events.jsonl').write_text(json.dumps({'type':'phase','phase':'test'})+'\\n')
time.sleep(30)
"""
    try:
        report = jobs.run_job(tmp_path, 'prepare', [sys.executable, '-c', code], {}, r.Policy(),
                              snapshot_provider=lambda: r.Snapshot(12, 10, 'completed'), memory_provider=lambda: 12.0,
                              cancel_check=lambda: bool(events), on_event=events.append, timeout_seconds=10)
        assert report['status'] == 'aborted'
        assert report['error_code'] == 'cancelled'
        assert {'type': 'phase', 'phase': 'test'} in events
        assert sentinel.poll() is None
    finally:
        sentinel.terminate(); sentinel.wait(timeout=5)
