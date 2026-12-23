"""Generate independent Python/HF/Pillow references, then run the Rust checks.

No weights are loaded. Output lives in .dev/mobile-golden; requires the sealed
processor and the built mobile-verify executable (CARGO_TARGET_DIR on E:).
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
os.environ.update(OMP_NUM_THREADS='2', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
from llava_mobile.resources import Policy, apply_current_process_limits
apply_current_process_limits(Policy.load(ROOT), kind='prepare')
import numpy as np
from PIL import Image
from llava_mobile.inference import image_and_processor
from llava_mobile.chat_prompt import fit_prompt
from llava_mobile.export_compat import canonical_image

target = ROOT / '.dev/mobile-golden'
target.mkdir(parents=True, exist_ok=True)
catalog_path = ROOT / 'apps/chat/src-tauri/mobile-model.json'
catalog = json.loads(catalog_path.read_text())
bundle = ROOT / 'dist/models' / catalog['id']
_, _, _, processor, _ = image_and_processor(ROOT, {'prompt': 'hello'}, prepared_bundle=bundle / 'processor', prepared_manifest={}, system_prompt=catalog['systemPrompt'])
cases = []
for prompt, image, history in [
    ('Say hello.', False, []),
    ('这张图片里有什么？🙂', True, []),
    ('What is it made of?', True, [{'user':'Describe the image.', 'assistant':'A wooden pier.'}]),
    ('Explain briefly.', True, [{'user': 'Why? ' * 30, 'assistant': 'Because. ' * 25}] * 6),
]:
    pixels = Image.new('RGB', (336, 336), (64,128,192)) if image else None
    values, rendered, used = fit_prompt(processor, pixels, prompt, history, 64, 768)
    cases.append(dict(prompt=prompt, image=image, history=history, ids=values['input_ids'][0].tolist(), rendered=rendered, historyUsed=used))
images = []
for i, (w,h) in enumerate([(336,336),(701,439),(439,701),(123,197),(337,336),(2001,336),(1,90)]):
    y,x = np.mgrid[:h,:w]
    data = np.stack([(x*3+y*7)%256, (x*13+y*5)%256, (x*x+y*11)%256], axis=-1).astype(np.uint8)
    image = Image.fromarray(data)
    source = target / f'image-{i}.png'
    image.save(source)
    canonical = canonical_image(image)
    pixels = processor.image_processor(images=canonical, return_tensors='np')['pixel_values'].astype('<f4')
    images.append(dict(path=str(source), rgb=hashlib.sha256(canonical.tobytes()).hexdigest(), pixels=hashlib.sha256(pixels.tobytes()).hexdigest()))
# PNG eXIf preserves pixels exactly and exercises orientation without JPEG decoder
# IDCT rounding differences, which are permitted for different JPEG decoders.
exif = Image.Exif(); exif[274] = 6
source = target / 'orientation.png'
Image.fromarray(data).save(source, exif=exif)
with Image.open(source) as source_image: canonical = canonical_image(source_image)
pixels = processor.image_processor(images=canonical, return_tensors='np')['pixel_values'].astype('<f4')
images.append(dict(path=str(source), rgb=hashlib.sha256(canonical.tobytes()).hexdigest(), pixels=hashlib.sha256(pixels.tobytes()).hexdigest()))
fixture = target / 'expected.json'
fixture.write_text(json.dumps(dict(catalog=str(catalog_path), tokenizer=str(bundle / 'processor/tokenizer.json'), prompts=cases, images=images)), encoding='utf-8')
exe = ROOT / '.cache/mobile-core-target/debug/mobile-verify.exe'
subprocess.run([str(exe), str(fixture)], check=True, cwd=ROOT)
