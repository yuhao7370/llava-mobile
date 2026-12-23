"""Prepare a portable, hash-pinned model directory without duplicating PTE data."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode())

def prepare(make_pack=True):
    from llava_mobile.native_runtime import validate_bundle, validate_processor, verify_artifact
    from llava_mobile.resources import Policy, apply_current_process_limits
    apply_current_process_limits(Policy.load(ROOT), kind='prepare')
    pointer = json.loads((ROOT / 'models/manifests/llava-text-xnnpack.json').read_text())
    manifest_path = Path(pointer['bundle_manifest'])
    text = validate_bundle(manifest_path)
    processor = json.loads((manifest_path.parent / 'processor-manifest.json').read_text())
    validate_processor(manifest_path.parent / 'processor', processor)
    vision = json.loads((ROOT / 'models/manifests/llava-vision-fp32.json').read_text())
    verify_artifact(Path(vision['path']), vision)
    if text['identity']['versions']['executorch'] != '1.5.1' or not vision['runtime_verified']:
        raise ValueError('Unsupported source runtime or unverified vision component')
    records, sources = [], {}
    def add(relative, source, info):
        records.append({'path': relative, 'bytes': info['bytes'], 'sha256': info['sha256']})
        sources[relative] = source
    add('vision.pte', Path(vision['path']), vision)
    for name in text['expected_components']:
        add(f'text/{name}.pte', manifest_path.parent / f'{name}.pte', text['components'][name]['artifact'])
    for name, info in processor['files'].items():
        add(f'processor/{name}', manifest_path.parent / 'processor' / name, info)
    catalog = {'schema': 1, 'id': 'llava-1.5-7b-' + text['build_id'][:16], 'modelId': text['model_id'],
               'textBuildId': text['build_id'], 'runtimeVersion': '1.5.1',
               'runtimeCommit': '3b60683923245cf472b7323426920e15623ba361',
               'contextLength': 768, 'maxPrefillTokens': 32, 'hiddenSize': 4096, 'vocabSize': 32064,
               'layerCount': 32, 'imageTokens': 576, 'imageTokenId': 32000, 'eosTokenId': 2,
               'maxNewTokens': 64, 'systemPrompt': processor['system_prompt'],
               'files': records, 'totalBytes': sum(r['bytes'] for r in records)}
    from llava_mobile.state_layout import inspect_kv_layout
    catalog['architecture'] = 'llava'
    catalog['stateLayouts'] = []
    catalog['retainedLayers'] = [0,1,2,3,4,5,6,7,8,9,10,12,13,15,17,24,30]
    for i in range(32):
        info=inspect_kv_layout(manifest_path.parent / f'layer-{i:02}.pte',4096,768)
        record=next(r for r in records if r['path']==f'text/layer-{i:02}.pte')
        catalog['stateLayouts'].append({'regions':info['regions'],'bytes':info['bytes'],
            'plannedSizes':info['planned_sizes'],'artifactSha256':record['sha256']})
    catalog['fingerprint'] = hashlib.sha256(json.dumps(catalog, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    write_json(ROOT / 'apps/chat/src-tauri/mobile-model.json', catalog)
    if make_pack:
        destination = ROOT / 'dist/models' / catalog['id']
        for record in records:
            source, target = sources[record['path']], destination / record['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not os.path.samefile(source, target): verify_artifact(target, record)
            else:
                os.link(source, target)
        write_json(destination / 'mobile-model.json', catalog)
        print(destination)
    print(json.dumps({'id': catalog['id'], 'fingerprint': catalog['fingerprint'], 'files': len(records), 'bytes': catalog['totalBytes']}))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--catalog-only', action='store_true'); args = parser.parse_args()
    prepare(not args.catalog_only)
