import importlib
import json
import os
import subprocess
import sys


def api():
    return importlib.import_module("llava_mobile.resources")


def test_active_training_blocks_heavy_even_with_spare_memory():
    r = api()
    decision = r.evaluate(r.Snapshot(48, 10, "training"), "reference", r.Policy())
    assert not decision.allowed
    assert "protected_training_active" in decision.reasons


def test_unknown_training_is_not_treated_as_idle():
    r = api()
    decision = r.evaluate(r.Snapshot(48, 10, "unknown"), "export", r.Policy())
    assert not decision.allowed
    assert "training_state_unknown" in decision.reasons


def test_standalone_is_explicit_and_cannot_override_a_dashboard(tmp_path):
    r = api()
    config = tmp_path / ".dev/protected-workload.json"
    config.parent.mkdir()
    assert r.observe_training(tmp_path)["status"] == "unknown"
    config.write_text('{"mode":"standalone","dashboardUrl":"invalid"}')
    assert r.observe_training(tmp_path)["status"] == "unknown"
    config.write_text('{"mode":"standalone"}')
    status = r.observe_training(tmp_path)["status"]
    assert status == "standalone"
    assert r.evaluate(r.Snapshot(48, 10, status), "export", r.Policy()).allowed
    assert not r.evaluate(r.Snapshot(1, 10, status), "export", r.Policy()).allowed


def test_memory_reserve_is_kept_for_other_applications():
    r = api()
    decision = r.evaluate(r.Snapshot(20, 10, "completed"), "reference", r.Policy())
    assert not decision.allowed
    assert "insufficient_available_memory" in decision.reasons


def test_light_preparation_can_coexist_with_training():
    r = api()
    assert r.evaluate(r.Snapshot(12, 10, "training"), "prepare", r.Policy()).allowed


def test_busy_cpu_prevents_starting_new_work():
    r = api()
    decision = r.evaluate(r.Snapshot(12, 96, "training"), "prepare", r.Policy())
    assert not decision.allowed
    assert "cpu_busy" in decision.reasons


def test_quantized_workload_keeps_training_gate_with_its_own_memory_estimate():
    r = api()
    policy = r.Policy(cpu_threads=6, reserve_memory_gib=3)
    assert r.evaluate(r.Snapshot(16, 10, "completed"), "reference-int8", policy).allowed
    assert r.evaluate(r.Snapshot(16, 10, "completed"), "reference-int8", policy).required_available_gib == 14
    assert not r.evaluate(r.Snapshot(16, 10, "training"), "reference-int8", policy).allowed
    assert not r.evaluate(r.Snapshot(11, 10, "completed"), "reference-int8", policy).allowed
    assert not r.evaluate(r.Snapshot(13, 10, "completed"), "reference", policy).allowed


def test_worker_loads_weights_sequentially_to_bound_temporary_memory():
    r = api()
    env = r.worker_environment(r.Policy(), {"HF_DEACTIVATE_ASYNC_LOAD": "0"})
    assert env["HF_DEACTIVATE_ASYNC_LOAD"] == "1"


def test_gpu_inference_requires_opt_in_memory_and_idle_training():
    r = api()
    policy = r.Policy(allow_gpu=True, reserve_memory_gib=3)
    ready = r.Snapshot(13, 10, "completed", gpu_available_memory_gib=7, gpu_total_memory_gib=8)
    assert r.evaluate(ready, "reference-nf4", policy).allowed
    assert r.evaluate(ready, "reference-nf4", policy).required_available_gib == 12.5
    assert not r.evaluate(ready, "reference-nf4", r.Policy()).allowed
    training = r.Snapshot(12, 10, "training", gpu_available_memory_gib=7, gpu_total_memory_gib=8)
    assert not r.evaluate(training, "reference-nf4", policy).allowed
    crowded = r.Snapshot(12, 10, "completed", gpu_available_memory_gib=5, gpu_total_memory_gib=8)
    assert "insufficient_gpu_memory" in r.evaluate(crowded, "reference-nf4", policy).reasons
    assert "gpu_state_unknown" in r.evaluate(r.Snapshot(12, 10, "completed"), "reference-nf4", policy).reasons


def test_gpu_visibility_is_limited_to_gpu_workload():
    r = api()
    policy = r.Policy(allow_gpu=True)
    assert r.worker_environment(policy, kind="reference-nf4")["CUDA_VISIBLE_DEVICES"] == "0"
    assert r.worker_environment(policy, kind="reference-int8")["CUDA_VISIBLE_DEVICES"] == "-1"
    assert r.worker_environment(r.Policy(), kind="reference-nf4")["CUDA_VISIBLE_DEVICES"] == "-1"


def test_invalid_policy_cannot_disable_memory_protection():
    r = api()
    import pytest

    with pytest.raises(ValueError):
        r.Policy(reserve_memory_gib=-1)


def test_child_limits_do_not_change_parent_environment():
    r = api()
    original = os.environ.get("CUDA_VISIBLE_DEVICES")
    env = r.worker_environment(r.Policy(), {"CUDA_VISIBLE_DEVICES": "0"})
    assert env["CUDA_VISIBLE_DEVICES"] == "-1"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == original


def test_current_process_limits_apply_in_child_only():
    api()
    code = """
import json, os, psutil
from llava_mobile.resources import Policy, apply_current_process_limits
apply_current_process_limits(Policy())
p=psutil.Process()
print(json.dumps({'cpus':len(p.cpu_affinity()),'nice':int(p.nice()),'gpu':os.environ['CUDA_VISIBLE_DEVICES']}))
"""
    env = dict(os.environ, PYTHONPATH=str(__import__('pathlib').Path(__file__).parents[2] / 'src'))
    result = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, check=True)
    data = json.loads(result.stdout)
    assert data["cpus"] == 1
    assert data["gpu"] == "-1"
    if sys.platform == "win32":
        import psutil
        assert data["nice"] == int(psutil.BELOW_NORMAL_PRIORITY_CLASS)
