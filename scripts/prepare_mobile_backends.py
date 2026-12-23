"""Seal both mobile catalogs; publish Qwen only after full native verification."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
from llava_mobile.jobs import write_json
from llava_mobile.state_layout import inspect_kv_layout
from qwen_export_probe import artifact


def qwen_layout(path, full):
    from executorch.exir._serialize._program import _get_extended_header, _flatbuffer_to_program
    os.environ['FLATC_EXECUTABLE'] = str(ROOT / '.venv/Scripts/flatc.exe')
    with path.open('rb') as stream:
        header = _get_extended_header(stream.read(128))
        if not header or not header.is_valid() or not 8 <= header.program_size <= 16*1024**2: raise ValueError('invalid_header')
        stream.seek(0); plan = _flatbuffer_to_program(stream.read(header.program_size)).execution_plan[0]
    sizes = list(plan.non_const_buffer_sizes)
    if sizes[0] != 0 or sum(sizes) > 1024**3: raise ValueError('invalid_arena')
    regions = []; shapes = []
    for value in plan.values:
        t = value.val; alloc = getattr(t, 'allocation_info', None)
        if alloc is None or not getattr(t, 'data_buffer_idx', 0): continue
        shape = list(t.sizes)
        if (int(t.scalar_type) != 6 or t.storage_offset or int(t.shape_dynamism) or t.extra_tensor_info is not None
            or list(t.dim_order) != list(range(len(shape)))): raise ValueError('unsupported_qwen_state')
        length = math.prod(shape)*4; offset = alloc.memory_offset_low | (alloc.memory_offset_high << 32)
        if not 1 <= alloc.memory_id < len(sizes) or offset+length > sizes[alloc.memory_id]: raise ValueError('invalid_state_bounds')
        shapes.append(shape); regions.append([alloc.memory_id-1, offset, length])
    expected = [[1,2,512,256]]*2 if full else [[1,6144,4],[1,16,128,128]]
    if sorted(shapes) != sorted(expected): raise ValueError('unexpected_qwen_cache_shapes')
    return {'regions': regions, 'bytes': sum(r[2] for r in regions), 'planned_sizes': sizes[1:]}


def seal(catalog):
    catalog.pop('fingerprint', None)
    catalog['fingerprint'] = hashlib.sha256(json.dumps(catalog, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return catalog


def refresh_llava(llava):
    pointer = json.loads((ROOT / 'models/manifests/llava-text-xnnpack.json').read_text(encoding="utf-8"))
    source = Path(pointer['bundle_manifest']).parent
    layouts = []
    for i in range(32):
        info = inspect_kv_layout(source / f'layer-{i:02}.pte', 4096, 768)
        record = next(f for f in llava['files'] if f['path'] == f'text/layer-{i:02}.pte')
        layouts.append({'regions': info['regions'], 'bytes': info['bytes'], 'plannedSizes': info['planned_sizes'], 'artifactSha256': record['sha256']})
    llava.update(architecture='llava', stateLayouts=layouts, retainedLayers=[0,1,2,3,4,5,6,7,8,9,10,12,13,15,17,24,30])
    seal(llava)
    write_json(ROOT / 'apps/chat/src-tauri/mobile-model.json', llava)
    write_json(ROOT / 'dist/models' / llava['id'] / 'mobile-model.json', llava)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--catalog-only', action='store_true')
    parser.add_argument('--qwen-only', action='store_true', help='Keep the bundled LLaVA catalog without loading 7B weights')
    args = parser.parse_args()
    llava = json.loads((ROOT / 'apps/chat/src-tauri/mobile-model.json').read_text(encoding="utf-8"))
    if not args.qwen_only:
        refresh_llava(llava)

    bundle = ROOT / 'models/bundles/qwen3.5-0.8b-mobile-fp32-v1'
    manifest = json.loads((ROOT / 'models/manifests/qwen3.5-0.8b-source.json').read_text(encoding="utf-8"))
    processor = bundle / 'processor'; processor.mkdir(exist_ok=True)
    source = Path(manifest['bundle_path'])
    for name in ['tokenizer.json', 'tokenizer_config.json', 'preprocessor_config.json', 'chat_template.jinja', 'config.json']:
        # The previous distribution can still be hardlinked to these files.
        temp = processor / (name + '.partial')
        shutil.copyfile(source / name, temp)
        temp.replace(processor / name)
    records = []
    paths = [bundle / 'vision.pte', bundle / 'text/tied-embedding.bf16', bundle / 'text/norm.f32']
    paths += [bundle / f'text/layer-{i:02}.pte' for i in range(24)]
    paths += sorted(processor.iterdir())
    for path in paths:
        info = artifact(path); info['path'] = path.relative_to(bundle).as_posix(); records.append(info)
    layouts = []
    for i in range(24):
        info = qwen_layout(bundle / f'text/layer-{i:02}.pte', i%4 == 3)
        record = next(f for f in records if f['path'] == f'text/layer-{i:02}.pte')
        layouts.append({'regions': info['regions'], 'bytes': info['bytes'], 'plannedSizes': info['planned_sizes'], 'artifactSha256': record['sha256']})
    qwen = seal({'schema':1, 'id':'qwen3.5-0.8b-mobile-v1', 'modelId':manifest['model_id'], 'architecture':'qwen3.5',
        'textBuildId': manifest['revision']+'-mrope4-v1', 'runtimeVersion':llava['runtimeVersion'], 'runtimeCommit':llava['runtimeCommit'],
        'contextLength':512, 'maxPrefillTokens':1, 'hiddenSize':1024, 'vocabSize':248320, 'layerCount':24,
        'imageTokens':100, 'imageTokenId':248056, 'eosTokenId':248046, 'extraEosTokenIds':[248044], 'maxNewTokens':64,
        'systemPrompt':'你是一个简洁、可靠的中文助手。', 'files':records, 'totalBytes':sum(r['bytes'] for r in records),
        'stateLayouts':layouts, 'retainedLayers':[0,1,2,3,4,5,6,7,8,9,10,11]})
    write_json(ROOT / 'apps/chat/src-tauri/mobile-qwen.json', qwen)
    write_json(bundle / 'mobile-model.json', qwen)
    if not args.catalog_only:
        validation = json.loads((ROOT / '.dev/qwen/mobile-verify-latest.json').read_text(encoding="utf-8"))
        if validation['status'] != 'succeeded': raise ValueError('full_native_verification_required')
        for record in records:
            target = ROOT / 'dist/models' / qwen['id'] / record['path']; target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if artifact(target)['sha256'] != record['sha256']: raise ValueError('existing_pack_mismatch')
            else: os.link(bundle / record['path'], target)
        write_json(ROOT / 'dist/models' / qwen['id'] / 'mobile-model.json', qwen)
    print(json.dumps({'llava':llava['fingerprint'], 'qwen':qwen['fingerprint'], 'qwenBytes':qwen['totalBytes'], 'qwenFiles':len(records)}))

if __name__ == '__main__': main()
