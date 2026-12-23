"""Bounded, restartable Qwen3.5 component export for the native mobile runner.

Run through validate_qwen.py --stage mobile-export. Source BF16 tied embeddings
are stored once; the native head converts values during its matrix-vector pass.
"""
import gc
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

from llava_mobile.jobs import write_json

ROOT = Path(__file__).resolve().parents[1]


def run(output, parameters):
    import torch
    from safetensors import safe_open
    from executorch.examples.models.llama.model_args import ModelArgs
    from executorch.examples.models.llama.rope import Rope
    from executorch.examples.models.llama.attention import AttentionMHA, AttentionGatedDeltaNet
    from executorch.examples.models.llama.llama_transformer import TransformerBlock
    from executorch.examples.models.qwen3_5.convert_weights import _QWEN_3_5_TO_META
    from executorch.examples.models.checkpoint import get_mapped_key
    from executorch.exir import to_edge_transform_and_lower, ExecutorchBackendConfig
    from executorch.exir.passes.init_mutable_pass import InitializedMutableBufferPass
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
    from llava_mobile.text_components import SliceKVCache
    from qwen_export_probe import artifact

    manifest = json.loads((ROOT / 'models/manifests/qwen3.5-0.8b-source.json').read_text(encoding="utf-8"))
    source = Path(manifest['bundle_path'])
    index = json.loads((source / 'model.safetensors.index.json').read_text(encoding="utf-8"))['weight_map']
    config = json.loads((ROOT / '.cache/native/executorch-1.5.1/examples/models/qwen3_5/config/0_8b_config.json').read_text(encoding="utf-8"))
    args = ModelArgs(**config, max_batch_size=1, max_seq_len=512, max_context_len=512,
        use_kv_cache=True, use_sdpa_with_kv_cache_op=False, enable_dynamic_shape=False, apply_embedding=False)
    bundle = ROOT / 'models/bundles/qwen3.5-0.8b-mobile-fp32-v1'
    text = bundle / 'text'; text.mkdir(parents=True, exist_ok=True)
    vision_record = json.loads((ROOT / '.dev/qwen/lower-vision-latest.json').read_text(encoding='utf-8'))
    if vision_record['status'] != 'succeeded' or not vision_record['result'].get('runtime_verified'):
        raise ValueError('verified_vision_export_required')
    vision = vision_record['result']['artifact']
    if artifact(Path(vision['path'])) != vision: raise ValueError('vision_source_integrity')
    target = bundle / 'vision.pte'
    if target.exists():
        if artifact(target)['sha256'] != vision['sha256']: raise ValueError('existing_vision_mismatch')
    else: os.link(vision['path'], target)

    def tensor(name):
        with safe_open(source / index[name], framework='pt', device='cpu') as sf:
            return sf.get_tensor(name)

    # Preserve the exact BF16 checkpoint weights without duplicating a 1 GB
    # FP32 matrix in separate embedding/head programs.
    def write_array(path, values):
        # dist may hard-link a previous export. Never truncate a shared weight
        # inode; only reuse an exact match or publish a newly named inode.
        digest = hashlib.sha256(values).hexdigest()
        if path.exists():
            if artifact(path)['sha256'] != digest: raise ValueError('existing_weight_mismatch')
            return
        temporary = path.with_suffix(path.suffix + '.partial')
        values.tofile(temporary); temporary.replace(path)

    weight = tensor('model.language_model.embed_tokens.weight')
    assert weight.dtype == torch.bfloat16 and tuple(weight.shape) == (248320, 1024)
    write_array(text / 'tied-embedding.bf16', weight.view(torch.uint16).numpy())
    del weight
    write_array(text / 'norm.f32', tensor('model.language_model.norm.weight').float().numpy())

    class Layer(torch.nn.Module):
        def __init__(self, i):
            super().__init__(); self.rope = Rope(args)
            self.full = config['layer_types'][i] == 'full_attention'
            cls = AttentionMHA if self.full else AttentionGatedDeltaNet
            self.block = TransformerBlock(args, cls(args, i, self.rope), layer_id=i)
            if self.full:
                self.block.attention.kv_cache = SliceKVCache(args)
            self.register_buffer('axes', (torch.arange(32) % 3).repeat(2).reshape(1, 64))

        def forward(self, x, positions):
            # [cache position, temporal, height, width]. Cache offsets must not
            # be confused with the compressed image mRoPE coordinates.
            cos = self.rope.freqs_cos[positions[1:]].gather(0, self.axes)
            sin = self.rope.freqs_sin[positions[1:]].gather(0, self.axes)
            return self.block(x, cos, sin, {'input_pos': positions[:1]})[0]

    results = []
    for i in range(24):
        path = text / f'layer-{i:02}.pte'
        receipt = text / f'layer-{i:02}.json'
        if path.is_file() and receipt.is_file():
            row = json.loads(receipt.read_text(encoding="utf-8"))
            if row['artifact'] == artifact(path) and row['adapter'] == 'mrope4-v1':
                results.append(row); print(f'Reusing layer {i:02}', flush=True); continue
        module = Layer(i).eval(); prefix = f'model.language_model.layers.{i}.'
        weights = {}
        for name in index:
            if name.startswith(prefix):
                key = get_mapped_key(name.replace('model.language_model.', 'model.', 1), _QWEN_3_5_TO_META)
                weights[key.removeprefix(f'layers.{i}.')] = tensor(name).float()
        loaded = module.block.load_state_dict(weights, strict=False)
        if loaded.unexpected_keys or any(k in dict(module.block.named_parameters()) for k in loaded.missing_keys):
            raise ValueError(f'layer_load: {loaded}')
        with patch('executorch.examples.models.llama.attention._get_gated_delta_rule_op', lambda: None), torch.no_grad():
            graph = torch.export.export(module, (torch.zeros(1, 1, 1024), torch.zeros(4, dtype=torch.int64)), strict=False)
            edge = to_edge_transform_and_lower(graph, partitioner=[XnnpackPartitioner()]).to_executorch(
                ExecutorchBackendConfig(passes=[InitializedMutableBufferPass([''])]))
            initialized = sum(len(b.storage) for b in (edge._emitter_output.mutable_data or []))
            if not initialized: raise ValueError('missing_initialized_state')
            temporary = path.with_suffix('.pte.partial')
            with temporary.open('wb') as stream: edge.write_to_file(stream)
            temporary.replace(path)
        row = {'layer': i, 'type': config['layer_types'][i], 'adapter': 'mrope4-v1',
            'artifact': artifact(path), 'initialized_bytes': initialized}
        write_json(receipt, row); results.append(row)
        print(f'Exported layer {i:02}: {path.stat().st_size:,} bytes', flush=True)
        del edge, graph, module, weights; gc.collect()
    result = {'stage': 'mobile-export', 'bundle': str(bundle), 'layers': results,
        'source_revision': manifest['revision'], 'runtime_verified': False,
        'scope': '24 FP32 decoder components + exact tied BF16 weights; verification is a separate required step'}
    write_json(bundle / 'export.json', result)
    return result
