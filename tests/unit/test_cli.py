import json
import os
from pathlib import Path
import subprocess
import sys

SOURCE = Path(__file__).resolve().parents[2] / "src"


def invoke(root, *arguments):
    env = dict(os.environ, PYTHONPATH=str(SOURCE), CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, "-m", "llava_mobile", "--root", str(root), *arguments],
                          capture_output=True, text=True, encoding="utf-8", env=env, timeout=20)


def test_help_does_not_require_model_or_machine_configuration(tmp_path):
    result = invoke(tmp_path, "--help")
    assert result.returncode == 0
    assert not (tmp_path / "runs").exists()


def test_invalid_output_length_is_rejected_before_any_work(tmp_path):
    result = invoke(tmp_path, "infer", "--image", "missing.jpg", "--max-new-tokens", "0")
    assert result.returncode == 2
    assert not (tmp_path / "runs").exists()


def test_inference_is_deferred_when_training_cannot_be_observed(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/resource-policy.json").write_text("{}")
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"not decoded because the resource gate must run first")
    result = invoke(tmp_path, "infer", "--image", str(image), "--prompt", "Describe it.")
    assert result.returncode == 2
    data = json.loads(result.stdout)
    assert data["status"] == "deferred"
    assert "training_state_unknown" in data["decision"]["reasons"]
    assert data["worker_pid"] is None


def test_context_budget_rejects_image_tokens_plus_output_overflow():
    from importlib import import_module
    module = import_module("llava_mobile.inference")
    import pytest
    with pytest.raises(ValueError, match="context_budget_exceeded"):
        module.validate_context(700, 128, 768)
    module.validate_context(620, 32, 768)


def test_int8_inference_uses_guarded_quantized_workload(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/resource-policy.json").write_text("{}")
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"not decoded before the resource gate")
    result = invoke(tmp_path, "infer", "--image", str(image), "--precision", "int8")
    assert result.returncode == 2
    data = json.loads(result.stdout)
    assert data["kind"] == "reference-int8"
    assert data["parameters"]["precision"] == "int8"
    assert "training_state_unknown" in data["decision"]["reasons"]
    assert data["worker_pid"] is None


def test_text_export_does_not_need_an_image_and_still_checks_training(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/resource-policy.json").write_text("{}")
    result = invoke(tmp_path, "export-text", "--component", "layer-00")
    assert result.returncode == 2
    data = json.loads(result.stdout)
    assert data["kind"] == "export-text"
    assert data["parameters"]["component"] == "layer-00"
    assert "training_state_unknown" in data["decision"]["reasons"]


def test_native_inference_is_guarded_before_reading_model_files(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/resource-policy.json").write_text("{}")
    image = tmp_path / "sample.jpg"; image.write_bytes(b"not decoded")
    result = invoke(tmp_path, "infer-native", "--image", str(image), "--text-bundle", str(tmp_path / "not-yet-built.json"))
    assert result.returncode == 2
    data = json.loads(result.stdout)
    assert data["kind"] == "infer-native"
    assert data["worker_pid"] is None
    assert "training_state_unknown" in data["decision"]["reasons"]


def test_batch_export_stops_on_interrupt_and_returns_130(tmp_path, monkeypatch):
    from llava_mobile import cli
    (tmp_path / "config").mkdir()
    (tmp_path / "config/resource-policy.json").write_text("{}")
    calls = []
    def interrupted(*args):
        calls.append(args)
        return {"status": "aborted", "error_code": "interrupted", "report_path": "saved-run.json"}
    monkeypatch.setattr(cli, "run_job", interrupted)
    monkeypatch.setattr(cli, "apply_current_process_limits", lambda *a, **k: None)
    assert cli.main(["--root", str(tmp_path), "export-text", "--component", "all"]) == 130
    assert len(calls) == 1


def test_attention_override_reaches_guarded_single_layer_job(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/resource-policy.json").write_text("{}")
    result = invoke(tmp_path, "export-text", "--component", "layer-21",
                    "--float-down-projection", "--float-attention-output")
    assert result.returncode == 2
    data = json.loads(result.stdout)
    assert data["parameters"]["float_down_projection"] is True
    assert data["parameters"]["float_attention_output"] is True
    assert data["worker_pid"] is None


def test_adaptive_export_bounds_precision_retries_and_retains_failures(tmp_path, monkeypatch, capsys):
    from llava_mobile import cli
    (tmp_path / "config").mkdir()
    (tmp_path / "config/resource-policy.json").write_text("{}")
    parameters = []
    def run(root, kind, command, request, policy):
        parameters.append(request)
        directory = root / f"attempt-{len(parameters)}"; directory.mkdir()
        path = directory / "run.json"
        if request["component"] == "embedding":
            return {"status": "succeeded", "report_path": str(path),
                    "result": {"bundle_manifest": str(root / "base.json")}}
        (directory / "layer-00.comparison.json").write_text('[{"relative_l2":0.002}]')
        return {"status": "failed", "error_code": "worker_failed", "worker_exit_code": 1,
                "report_path": str(path)}
    monkeypatch.setattr(cli, "run_job", run)
    monkeypatch.setattr(cli, "apply_current_process_limits", lambda *a, **k: None)
    assert cli.main(["--root", str(tmp_path), "export-text", "--adaptive-precision"]) == 1
    assert len(parameters) == 4
    assert [(p["float_down_projection"], p["float_attention_output"]) for p in parameters[1:]] == [
        (False, False), (True, False), (True, True)]
    summary = json.loads(capsys.readouterr().out)
    assert sum(row["status"] == "failed" for row in summary["components"]) == 3
    assert summary["published_bundle"] is None
