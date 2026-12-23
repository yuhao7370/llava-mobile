"""Supervised full-model validation and export dispatch."""
import json
from pathlib import Path
from llava_mobile.jobs import write_json

ROOT = Path(__file__).resolve().parents[1]

def reference(output, parameters):
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    manifest = json.loads((ROOT / 'models/manifests/qwen3.5-0.8b-source.json').read_text(encoding="utf-8"))
    source = manifest['bundle_path']
    processor = AutoProcessor.from_pretrained(source, local_files_only=True)
    processor.image_processor.size = {'shortest_edge': 320**2, 'longest_edge': 320**2}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(source, local_files_only=True,
        dtype=torch.float32, attn_implementation='eager').eval()
    cases = [
        ('math', '2+3等于多少？只写答案。', None),
        ('pier', '请用一句中文描述图片中的主要内容，不要猜测拍摄地点。', ROOT / 'apps/chat/public/example-pier.png'),
        ('red', '图片主要是什么颜色？只用中文回答颜色。', ROOT / '.dev/qwen/fixtures/red.png'),
        ('blue', '图片主要是什么颜色？只用中文回答颜色。', ROOT / '.dev/qwen/fixtures/blue.png'),
    ]
    results = []
    for name, question, path in cases:
        messages = [{'role': 'system', 'content': '你是一个简洁、可靠的中文助手。'}]
        content = []
        if path:
            picture = ImageOps.fit(ImageOps.exif_transpose(Image.open(path)).convert('RGB'), (320, 320), method=Image.Resampling.BICUBIC)
            picture.save(output / f'{name}.png')
            content.append({'type': 'image', 'image': picture})
        content.append({'type': 'text', 'text': question})
        messages.append({'role': 'user', 'content': content})
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors='pt')
        torch.save(dict(inputs), output / f'{name}-inputs.pt')
        ids = inputs['input_ids'][0].tolist()
        with torch.inference_mode():
            first = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            generated = model.generate(**inputs, max_new_tokens=12, do_sample=False)[0, len(ids):].tolist()
            if path:
                pos, delta = model.model.get_rope_index(inputs['input_ids'], image_grid_thw=inputs['image_grid_thw'],
                    mm_token_type_ids=inputs['mm_token_type_ids'])
                pixels = inputs['pixel_values'].float().numpy()
                pixels.tofile(output / f'{name}-pixels.f32')
            else:
                pos = torch.arange(len(ids)).view(1, 1, -1).expand(3, 1, -1); delta = torch.tensor([[0]])
        first.numpy().tofile(output / f'{name}-logits.f32')
        row = {'id': name, 'prompt': question, 'rendered': rendered, 'inputIds': ids,
            'positions': pos[:, 0].T.tolist(), 'delta': int(delta[0, 0]), 'generatedIds': generated,
            'text': processor.tokenizer.decode(generated, skip_special_tokens=True), 'image': str(path) if path else None}
        results.append(row); write_json(output / 'cases.json', results)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return {'stage': 'mobile-reference', 'cases': results, 'fixed_image_size': 320}

def verify(output, parameters):
    import ctypes as c
    import numpy as np
    import time
    ref_record = json.loads((ROOT / '.dev/qwen/mobile-reference-latest.json').read_text(encoding="utf-8"))
    if ref_record['status'] != 'succeeded': raise ValueError('missing_reference')
    reference = Path(ref_record['report_path']).parent
    cases = json.loads((reference / 'cases.json').read_text(encoding="utf-8"))
    bundle = ROOT / 'models/bundles/qwen3.5-0.8b-mobile-fp32-v1'
    dll = c.CDLL(str(ROOT / '.cache/native/host/llava_engine.dll'))
    dll.llava_module_load.argtypes = [c.c_char_p]; dll.llava_module_load.restype = c.c_void_p
    dll.llava_module_destroy.argtypes = [c.c_void_p]
    dll.llava_engine_error.restype = c.c_char_p
    dll.llava_module_forward_positions.argtypes = [c.c_void_p,c.c_int,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t]
    dll.llava_bf16_head.argtypes = [c.c_void_p,c.c_size_t,c.c_void_p,c.c_void_p,c.c_size_t,c.c_void_p,c.c_size_t]
    weights = np.memmap(bundle / 'text/tied-embedding.bf16', dtype='<u2', mode='r', shape=(248320,1024))
    norm = np.fromfile(bundle / 'text/norm.f32', dtype='<f4')
    def load(path):
        handle = dll.llava_module_load(str(path).encode())
        if not handle: raise RuntimeError(dll.llava_engine_error().decode())
        return handle
    def forward(handle, x, positions, shape):
        x = np.ascontiguousarray(x, dtype=np.float32); sizes = np.array(x.shape, dtype=np.int64)
        pos = np.array(positions, dtype=np.int64); result = np.empty(shape, dtype=np.float32)
        if dll.llava_module_forward_positions(handle, 1, x.ctypes.data, x.size, sizes.ctypes.data, x.ndim,
            pos.ctypes.data, pos.size, result.ctypes.data, result.size): raise RuntimeError(dll.llava_engine_error().decode())
        return result
    def embed(ids): return (np.array(weights[ids], dtype=np.uint32) << 16).view(np.float32)
    def head(x):
        x = np.ascontiguousarray(x, dtype=np.float32); logits = np.empty(248320, dtype=np.float32)
        if dll.llava_bf16_head(weights.ctypes.data, weights.size, x.ctypes.data, norm.ctypes.data, 1024, logits.ctypes.data, logits.size):
            raise RuntimeError(dll.llava_engine_error().decode())
        return logits
    rows = []
    for case in cases + cases[:1]:  # reload/reset after a different multimodal conversation
        started = time.perf_counter(); layers = []
        ids = case['inputIds']; n = len(ids)
        hidden = embed(ids)
        if case['image']:
            pixels = np.fromfile(reference / f"{case['id']}-pixels.f32", dtype='<f4').reshape(400,1536)
            vision = load(bundle / 'vision.pte')
            try: features = forward(vision, pixels, [], (100,1024))
            finally: dll.llava_module_destroy(vision)
            hidden[np.array(ids) == 248056] = features
        positions = [[i, *p] for i,p in enumerate(case['positions'])]
        try:
            for i in range(24):
                layer = load(bundle / f'text/layer-{i:02}.pte'); layers.append(layer)
                for j in range(n): hidden[j] = forward(layer, hidden[j].reshape(1,1,1024), positions[j], (1,1,1024)).reshape(-1)
            logits = head(hidden[-1])
            expected = np.fromfile(reference / f"{case['id']}-logits.f32", dtype='<f4')
            relative = float(np.linalg.norm(logits-expected)/np.linalg.norm(expected))
            maximum = float(np.max(np.abs(logits-expected)))
            first_ms = (time.perf_counter()-started)*1000
            generated = []
            for step in range(12):
                token = int(logits.argmax()); generated.append(token)
                if token in [248046,248044]: break
                hidden = embed([token]).reshape(1,1,1024)
                for layer in layers:
                    hidden = forward(layer, hidden, [n+step]+[n+step+case['delta']]*3, (1,1,1024))
                logits = head(hidden.reshape(-1))
            expected_ids = []
            for token in case['generatedIds']:
                expected_ids.append(token)
                if token in [248046,248044]: break
            row = {'id': case['id'], 'relative_l2': relative, 'max_absolute_error': maximum,
                'generated_ids': generated, 'matches_reference': generated == expected_ids,
                'cold_ttft_ms': first_ms, 'elapsed_ms': (time.perf_counter()-started)*1000}
            rows.append(row); write_json(output / 'comparison.json', rows); print(json.dumps(row), flush=True)
            if relative > 1e-3 or generated != expected_ids: raise ValueError('full_native_reference_mismatch')
        finally:
            for layer in layers: dll.llava_module_destroy(layer)
    return {'stage': 'mobile-verify', 'passed': True, 'cases': rows, 'platform': 'Windows x86-64 C ABI',
        'scope': 'full text+image pipeline and tied BF16 head; not Android device validation', 'reference': str(reference)}
def run(stage, output, parameters):
    import os
    import torch
    from pathlib import Path
    torch.set_num_threads(6); torch.set_num_interop_threads(1)
    os.environ['FLATC_EXECUTABLE'] = str(Path(__file__).resolve().parents[1] / '.venv/Scripts/flatc.exe')
    if stage == 'mobile-export':
        from export_qwen_mobile import run as export
        return export(output, parameters)
    if stage == 'mobile-reference':
        return reference(output, parameters)
    return verify(output, parameters)
