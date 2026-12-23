"""The public CLI performs resource checks before importing any model library."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .jobs import run_job
from .resources import Policy, apply_current_process_limits, collect_snapshot, evaluate


def positive_tokens(value):
    number = int(value)
    if not 1 <= number <= 256:
        raise argparse.ArgumentTypeError("max-new-tokens must be between 1 and 256")
    return number


def context_size(value):
    number = int(value)
    if not 640 <= number <= 1024:
        raise argparse.ArgumentTypeError("context-length must be between 640 and 1024 for this first-stage recipe")
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Resource-aware local LLaVA experiments")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("command", choices=["status", "prepare", "preprocess", "infer", "infer-native", "export", "export-vision", "export-text"])
    parser.add_argument("--component", choices=["all", "embedding", "output", *[f"layer-{i:02}" for i in range(32)]], default="all")
    parser.add_argument("--text-bundle", type=Path, help="Native text manifest; otherwise use the published local bundle")
    parser.add_argument("--float-down-projection", action="store_true", help="Experimental: retain one decoder layer's down projection in FP32")
    parser.add_argument("--float-attention-output", action="store_true", help="Also retain the attention output projection in FP32; requires --float-down-projection")
    parser.add_argument("--adaptive-precision", action="store_true", help="Batch export: retry measured numerical failures with bounded FP32 projection overrides")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--prompt", default="Describe the image in one short sentence.")
    parser.add_argument("--max-new-tokens", type=positive_tokens, default=32)
    parser.add_argument("--context-length", type=context_size, default=768)
    parser.add_argument("--precision", choices=["fp16", "int8", "nf4"], default="fp16",
                        help="Reference inference: CPU FP16/INT8, or CUDA NF4 in the GPU environment")
    parser.add_argument("--vision-precision", choices=["fp32", "int8-dynamic"], default="fp32",
                        help="Vision component: FP32 control or experimental dynamic INT8")
    parser.add_argument("--check-export-adapter", action="store_true", help="Run a tiny synthetic adapter check during preprocessing")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.float_down_projection and (args.command != "export-text" or not args.component.startswith("layer-")):
        parser.error("--float-down-projection requires export-text --component layer-NN")
    if args.float_attention_output and not args.float_down_projection:
        parser.error("--float-attention-output requires --float-down-projection")
    if args.adaptive_precision and (args.command != "export-text" or args.component != "all"):
        parser.error("--adaptive-precision requires export-text --component all")
    if args.precision != "fp16" and args.command != "infer":
        parser.error("quantized --precision is supported only by infer")
    if args.vision_precision != "fp32" and args.command != "export-vision":
        parser.error("--vision-precision is supported only by export-vision")
    if args.command in {"preprocess", "infer", "infer-native", "export", "export-vision"}:
        if args.image is None or not args.image.is_file():
            parser.error("--image must name an existing local image")
        if not args.prompt.strip():
            parser.error("--prompt must not be empty")
    try:
        policy = Policy.load(root)
        if args.command == "status":
            snapshot = collect_snapshot(root)
            print(json.dumps({"snapshot": asdict(snapshot), "decisions": {
                kind: asdict(evaluate(snapshot, kind, policy)) for kind in policy.estimated_memory_gib
            }}, ensure_ascii=False, indent=2))
            return 0
        kind = "reference" if args.command == "infer" else args.command
        if args.command == "infer" and args.precision in {"int8", "nf4"}:
            kind = "reference-" + args.precision
        apply_current_process_limits(policy, kind=kind)
        parameters = {"prompt": args.prompt.strip(), "max_new_tokens": args.max_new_tokens,
                      "context_length": args.context_length,
                      "check_export_adapter": args.check_export_adapter,
                      "precision": args.precision,
                      "vision_precision": args.vision_precision,
                      "component": args.component,
                      "text_bundle": str(args.text_bundle.resolve()) if args.text_bundle else None,
                      "float_down_projection": args.float_down_projection,
                      "float_attention_output": args.float_attention_output,
                      "image_path": str(args.image.resolve()) if args.image else None}
        if args.command == "export-text" and args.component == "all":
            summaries = []
            overrides = {}
            base_manifest = None
            if args.adaptive_precision:
                from .bundle_assembly import assemble, find_override, is_numerical_failure
            for component in ["embedding", *[f"layer-{i:02}" for i in range(32)], "output"]:
                print(f"export-text: {component}", file=sys.stderr, flush=True)
                known = find_override(root, component, args.context_length) if args.adaptive_precision else None
                if known:
                    overrides[component] = known
                    summaries.append({"component": component, "status": "succeeded", "reused_override": str(known)})
                    continue
                report = run_job(root, kind, [sys.executable, "-m", "llava_mobile.worker", kind],
                                 dict(parameters, component=component), policy)
                if args.adaptive_precision and is_numerical_failure(report, component):
                    summaries.append({"component": component, "status": report["status"], "precision": "int4", "report_path": report["report_path"]})
                    report = run_job(root, kind, [sys.executable, "-m", "llava_mobile.worker", kind],
                                     dict(parameters, component=component, float_down_projection=True), policy)
                    if is_numerical_failure(report, component):
                        summaries.append({"component": component, "status": report["status"], "precision": "float-down", "report_path": report["report_path"]})
                        report = run_job(root, kind, [sys.executable, "-m", "llava_mobile.worker", kind],
                                         dict(parameters, component=component, float_down_projection=True,
                                              float_attention_output=True), policy)
                    if report["status"] == "succeeded":
                        overrides[component] = Path(report["result"]["artifact"]["path"]).with_suffix(".json")
                summaries.append({"component": component, "status": report["status"], "report_path": report["report_path"]})
                if report["status"] != "succeeded":
                    break
                if report["result"].get("bundle_manifest"):
                    base_manifest = Path(report["result"]["bundle_manifest"])
            if report["status"] == "succeeded":
                from .native_runtime import publish_bundle
                if base_manifest is None:
                    raise ValueError("missing_base_text_manifest")
                final_manifest = assemble(root, base_manifest, overrides) if overrides else base_manifest
                published = publish_bundle(root, final_manifest)
            else:
                published = None
            print(json.dumps({"status": report["status"], "components": summaries,
                              "published_bundle": published, "last_report": report}, ensure_ascii=False, indent=2))
            if report.get("error_code") == "interrupted":
                return 130
            return 0 if report["status"] == "succeeded" else 2 if report["status"] in {"deferred", "busy"} else 1
        report = run_job(root, kind, [sys.executable, "-m", "llava_mobile.worker", kind], parameters, policy)
        if kind == "export-vision" and args.vision_precision == "fp32" and report["status"] == "succeeded":
            from .native_runtime import publish_vision
            report["published_vision"] = publish_vision(root, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report.get("error_code") == "interrupted":
            return 130
        return 0 if report["status"] == "succeeded" else 2 if report["status"] in {"deferred", "busy"} else 1
    except Exception as error:
        print(json.dumps({"status": "failed", "error_code": type(error).__name__, "error": str(error)}, ensure_ascii=False))
        return 1
