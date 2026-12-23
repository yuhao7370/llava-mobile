"""Worker entry point. No ML import occurs before restrictions and a second gate."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

from .jobs import write_json
from .resources import Policy, apply_current_process_limits, collect_snapshot, evaluate


def main() -> int:
    root = Path(os.environ["LLAVA_PROJECT_ROOT"]).resolve()
    output = Path(os.environ["LLAVA_RUN_DIR"]).resolve()
    if not output.is_relative_to(root / "runs"):
        raise ValueError("worker output must be a project run directory")
    request = json.loads((output / "request.json").read_text(encoding="utf-8"))
    kind = sys.argv[1]
    if kind != request["kind"]:
        raise ValueError("worker workload does not match guarded request")
    policy = Policy(**request["policy"])
    limits = apply_current_process_limits(policy, kind=kind)
    snapshot = collect_snapshot(root)
    decision = evaluate(snapshot, kind, policy)
    if not decision.allowed:
        write_json(output / "worker-result.json", {"worker_status": "deferred", "reason": decision.reasons,
                                                    "second_preflight": asdict(snapshot)})
        return 2
    os.environ["HF_HOME"] = str(Path(json.loads((root / ".dev/local.json").read_text(encoding="utf-8-sig"))["artifactsRoot"]) / "huggingface")
    if kind == "prepare":
        from .registry import prepare_from_hub
        result = prepare_from_hub(root)
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from .inference import preprocess, reference, export
        if kind == "export-vision":
            from .vision_export import run as export_vision
        else:
            export_vision = None
        if kind == "export-text":
            if request["parameters"].get("float_down_projection"):
                from .mixed_precision import run as export_text
            else:
                from .text_components import run as export_text
        else:
            export_text = None
        if kind == "infer-native":
            from .native_runtime import run as infer_native
        else:
            infer_native = None
        result = {"preprocess": preprocess, "reference": reference, "reference-int8": reference, "reference-nf4": reference,
                  "export": export, "export-vision": export_vision, "export-text": export_text,
                  "infer-native": infer_native}[kind](root, request["parameters"], output)
    write_json(output / "worker-result.json", {"worker_status": "succeeded", "limits": limits, **result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
