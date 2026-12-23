import importlib.util
from dataclasses import replace
from pathlib import Path

from llava_mobile.resources import Policy, Snapshot


def probe():
    path=Path(__file__).resolve().parents[2]/"scripts/validate_qwen.py"
    spec=importlib.util.spec_from_file_location("qwen_probe",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_new_training_is_blocked_even_if_old_dashboard_was_offline():
    policy=replace(Policy(),block_heavy_while_training=False)
    decision=probe().probe_worker_decision(Snapshot(40,0,"training"),"reference",policy)
    assert not decision.allowed
    assert "protected_training_active" in decision.reasons


def test_offline_exception_does_not_bypass_memory_or_cpu_gate():
    policy=replace(Policy(),block_heavy_while_training=False)
    decision=probe().probe_worker_decision(Snapshot(1,95,"unknown"),"reference",policy)
    assert not decision.allowed
    assert set(decision.reasons)=={"insufficient_available_memory","cpu_busy"}
