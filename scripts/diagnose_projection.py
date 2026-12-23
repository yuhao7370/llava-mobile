"""One-off, guarded localization of the layer-21 native/eager mismatch."""
import json
import os
from pathlib import Path
import sys

from llava_mobile.jobs import run_job, write_json
from llava_mobile.resources import Policy, apply_current_process_limits, collect_snapshot, evaluate

root = Path(__file__).resolve().parents[1]
policy = Policy.load(root)
apply_current_process_limits(policy, kind="export-text")
if "--worker" not in sys.argv:
    report = run_job(root, "export-text", [sys.executable, __file__, "--worker"],
                     {"diagnostic": "isolated-linear", "component": "layer-21"}, policy)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "succeeded" else 1)
assert evaluate(collect_snapshot(root), "export-text", policy).allowed
out = Path(os.environ["LLAVA_RUN_DIR"])
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["FLATC_EXECUTABLE"] = str(Path(sys.executable).parent / "flatc.exe")

import gc
import torch
from llava_mobile.inference import torch_setup
from llava_mobile.registry import load_bundle
from llava_mobile.text_components import load_component, compare_component
from executorch.backends.xnnpack.partition.config.xnnpack_config import ConfigPrecisionType
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, to_edge_transform_and_lower
from executorch.exir.passes import MemoryPlanningPass
from executorch.exir.passes.quant_fusion_pass import QuantFusionPass
from executorch.runtime import Runtime

torch_setup()
bundle, _ = load_bundle(root)
model = load_component(bundle, "layer-21", 768, quantize=True)
records, handles = {}, []
def capture(name):
    def hook(module, args, result):
        records.setdefault(name, []).append((args[0].clone(), result.clone()))
    return hook
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        handles.append(module.register_forward_hook(capture(name)))
generator = torch.Generator().manual_seed(31)
with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
    for n, p in [(4, 0), (1, 4), (1, 5), (4, 0), (1, 4), (32, 0)]:
        model(torch.randn(1, n, 4096, generator=generator), torch.tensor([p]))
    for handle in handles:
        handle.remove()
    results = {}
    for name, rows in records.items():
        print(name, "trace", flush=True)
        module = model.get_submodule(name)
        exported = torch.export.export(module, (rows[0][0],),
                          dynamic_shapes=({1: torch.export.Dim("tokens", min=1, max=32)},))
        edge = to_edge_transform_and_lower(exported, partitioner=[
            XnnpackPartitioner(config_precisions=ConfigPrecisionType.DYNAMIC_QUANT, per_op_mode=True),
            XnnpackPartitioner()], compile_config=EdgeCompileConfig(_check_ir_validity=False))
        program = edge.to_executorch(ExecutorchBackendConfig(passes=[QuantFusionPass()],
                            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
        path = out / (name + ".pte")
        with path.open("wb") as stream:
            program.write_to_file(stream)
        del program, edge, exported
        gc.collect()
        runtime = Runtime.get().load_program(str(path))
        method = runtime.load_method("forward")
        results[name] = [compare_component(expected, method.execute([x])[0].clone(),
                         quantized=True, enforce=False) for x, expected in rows]
        print(name, [r["relative_l2"] for r in results[name]], flush=True)
        del method, runtime
        gc.collect()
write_json(out / "worker-result.json", {"worker_status": "succeeded", "diagnostic": results})
