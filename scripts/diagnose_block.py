"""Guarded boundary trace; diagnostic output is never published as a model."""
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
                     {"diagnostic": "block-boundaries", "component": "layer-21"}, policy)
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
from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
from executorch.runtime import Runtime
torch_setup()
bundle, _ = load_bundle(root)
layer = load_component(bundle, "layer-21", 768, quantize=True)
class TracedLayer(torch.nn.Module):
    def __init__(self, layer):
        super().__init__(); self.layer = layer
    def forward(self, x, position):
        block = self.layer.block
        cos, sin = self.layer.rope.get_freqs(position, x.shape[1])
        norm1 = block.attention_norm(x)
        attn = block.attention
        bsz, seqlen, _ = norm1.shape
        q0 = attn.wq(norm1).view(bsz, seqlen, attn.n_local_heads, attn.head_dim)
        q, k, v = attn._prepare_qkv(q0, norm1, bsz, seqlen, cos, sin)
        current_k, current_v = k, v
        k, v = attn.kv_cache.update(position, k, v)
        start = position[-1].item()
        torch._check(start >= 0)
        torch._check(start < 768)
        attn_mask = attn.mask.narrow(0, start, q.size(2))
        prewo = attn.SDPA(position, q, k, v, bsz, seqlen, attn_mask)
        a = attn.wo(prewo)
        h = x + a
        norm2 = block.ffn_norm(h)
        gate, up = block.feed_forward.w1(norm2), block.feed_forward.w3(norm2)
        product = torch.nn.functional.silu(gate) * up
        down = block.feed_forward.w2(product)
        return norm1, a, h, norm2, gate, up, product, down, h + down, q, current_k, current_v, prewo
model = TracedLayer(layer)
g = torch.Generator().manual_seed(31)
samples = [(torch.randn(1,n,4096,generator=g),torch.tensor([p])) for n,p in [(4,0),(1,4),(1,5),(4,0),(1,4)]]
samples[3], samples[4] = samples[0], samples[1]
samples.append((torch.randn(1,32,4096,generator=g),torch.tensor([0])))
with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
    expected = [[x.clone() for x in model(*s)] for s in samples]
    for name, buffer in model.named_buffers():
        if name.endswith(("k_cache", "v_cache")): buffer.zero_()
    exported = torch.export.export(model, samples[0], dynamic_shapes=({1:torch.export.Dim("tokens",min=1,max=32)},{0:1}))
    edge = to_edge_transform_and_lower(exported, partitioner=[
            XnnpackPartitioner(config_precisions=ConfigPrecisionType.DYNAMIC_QUANT, per_op_mode=True),
            XnnpackPartitioner()], compile_config=EdgeCompileConfig(_check_ir_validity=False))
    program = edge.to_executorch(ExecutorchBackendConfig(passes=[QuantFusionPass(),InitializedMutableBufferPass([""])],
                            memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False)))
    path = out / "trace.pte"
    with path.open("wb") as stream: program.write_to_file(stream)
    del program,edge,exported
    gc.collect()
    runtime = Runtime.get().load_program(str(path))
    method = runtime.load_method("forward")
    names = ["norm1", "attention", "residual", "norm2", "gate", "up", "product", "down", "output", "q", "k", "v", "sdpa"]
    results = []
    for sample, row in zip(samples, expected):
        actual = [x.clone() for x in method.execute(list(sample))]
        result = {name:compare_component(e,a,quantized=True,enforce=False) for name,e,a in zip(names,row,actual)}
        # Isolate FFN response to the actual preceding native inputs.
        for name, module, index, output_index in [("gate_on_native_norm",layer.block.feed_forward.w1,3,4),
                 ("up_on_native_norm",layer.block.feed_forward.w3,3,5),
                 ("down_on_native_product",layer.block.feed_forward.w2,6,7),
                 ("wo_on_native_sdpa",layer.block.attention.wo,12,1)]:
            result[name] = compare_component(module(actual[index]),actual[output_index],quantized=True,enforce=False)
        results.append(result)
        print(sample[0].shape, {n:r["relative_l2"] for n,r in result.items()},flush=True)
write_json(out / "worker-result.json", {"worker_status":"succeeded","diagnostic":results})
