"""Export a small real Llama for the same C ABI/Rust orchestration as Android.

This is a Windows host test with random weights, not a phone performance test.
"""
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
target = ROOT / '.dev/mobile-native-test'
target.mkdir(parents=True, exist_ok=True)
os.environ.update(OMP_NUM_THREADS='2', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TEMP=str(target), TMP=str(target))
from llava_mobile.resources import Policy, apply_current_process_limits
apply_current_process_limits(Policy.load(ROOT), kind='prepare')
import torch
torch.set_num_threads(2)
torch.manual_seed(23)
from transformers import LlamaConfig, LlavaConfig, LlavaForConditionalGeneration, CLIPVisionConfig
from llava_mobile.text_components import load_component, export_component
from llava_mobile.native_runtime import TextSession, assemble_prompt
from llava_mobile.vision_export import load_vision_encoder, export_and_verify
from llava_mobile.inference import image_and_processor
from llava_mobile.chat_prompt import fit_prompt

catalog = json.loads((ROOT / 'apps/chat/src-tauri/mobile-model.json').read_text())
processor_path = ROOT / 'dist/models' / catalog['id'] / 'processor'
shutil.copytree(processor_path, target / 'processor', dirs_exist_ok=True)
catalog.update(stateLayouts=[], retainedLayers=[], hiddenSize=128, layerCount=2, maxNewTokens=4, contextLength=768)
config = LlavaConfig(text_config=LlamaConfig(vocab_size=32064, hidden_size=128, intermediate_size=256,
                     num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4),
                     vision_config=CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                     num_hidden_layers=2, num_attention_heads=2, image_size=336, patch_size=14), image_token_index=32000)
hf = LlavaForConditionalGeneration(config).eval()
source = target / 'source'; hf.save_pretrained(source, max_shard_size="100KB")
(target / 'text').mkdir(exist_ok=True)
for name in ['embedding', 'layer-00', 'layer-01', 'output']:
    component = load_component(source, name, 768, quantize=name.startswith('layer-'))
    export_component(component, name, target / 'text' / f'{name}.pte', 768, hidden_size=128)
# Run the Python native reference, independently of the C++ wrapper.
from executorch.runtime import Runtime
programs = [Runtime.get().load_program(str(target / 'text' / f'{name}.pte')) for name in ['embedding','layer-00','layer-01','output']]
methods = [program.load_method('forward') for program in programs]
call = lambda m: lambda *args: m.execute(list(args))[0].clone()
session = TextSession(call(methods[0]), [call(m) for m in methods[1:3]], call(methods[3]), hidden_size=128, vocab_size=32064, context_length=768, max_prefill_tokens=32)
_, _, _, processor, _ = image_and_processor(ROOT, {'prompt': 'Say hello.'}, prepared_bundle=processor_path, prepared_manifest={}, system_prompt=catalog['systemPrompt'])
inputs, _, _ = fit_prompt(processor, None, 'Say hello.', [], 4, 768)
logits = session.prefill(session.embed_tokens(inputs['input_ids']))
tokens = []
for _ in range(4):
    token = int(logits.argmax(-1).item()); tokens.append(token)
    if token == 2 or len(tokens) == 4: break
    logits = session.decode(token)
(target / 'catalog.json').write_text(json.dumps(catalog), encoding='utf-8')
expected = {'tokens':tokens,'text':processor.tokenizer.decode(tokens, skip_special_tokens=True)}
shutil.copyfile(ROOT / 'apps/chat/public/example-pier.png', target / 'image.png')
_, _, image, processor, _ = image_and_processor(ROOT, {'prompt':'Describe.', 'image_path':str(target / 'image.png')}, prepared_bundle=processor_path, prepared_manifest={}, system_prompt=catalog['systemPrompt'])
inputs, _, _ = fit_prompt(processor, image, 'Describe.', [], 4, 768)
export_and_verify(load_vision_encoder(source), inputs['pixel_values'], target / 'vision.pte', precision='fp32')
vision_program = Runtime.get().load_program(str(target / 'vision.pte'))
features = vision_program.load_method('forward').execute([inputs['pixel_values']])[0].clone()
inputs['pixel_values'].numpy().astype('<f4').tofile(target / 'pixels.f32')
features.numpy().astype('<f4').tofile(target / 'vision.f32')
session.reset()
logits = session.prefill(assemble_prompt(session, inputs['input_ids'], features, 32000))
image_tokens = []
for _ in range(4):
    token = int(logits.argmax(-1).item()); image_tokens.append(token)
    if token == 2 or len(image_tokens) == 4: break
    logits = session.decode(token)
expected['imageTokens'] = image_tokens
expected['imageText'] = processor.tokenizer.decode(image_tokens, skip_special_tokens=True)
expected['layers'] = []
for i, (length, position) in enumerate([(32,0),(1,32),(1,33),(4,0),(1,4)]):
    data = torch.randn(1,length,128)
    reference = methods[1].execute([data,torch.tensor([position])])[0].clone()
    data.numpy().astype('<f4').tofile(target / f'layer-{i}-input.f32')
    reference.numpy().astype('<f4').tofile(target / f'layer-{i}-output.f32')
    expected['layers'].append({'length':length,'position':position})
(target / 'expected.json').write_text(json.dumps(expected), encoding='utf-8')
print(json.dumps({'tokens':tokens,'imageTokens':image_tokens,'context':768,'hidden':128,'layers':2,'quantized':True}))

from llava_mobile.state_layout import inspect_kv_layout
from qwen_export_probe import artifact
catalog['files'] = []
catalog['stateLayouts'] = []
for i in range(2):
    path=target / f'text/layer-{i:02}.pte'; info=artifact(path)
    info['path']=path.relative_to(target).as_posix();catalog['files'].append(info)
    layout=inspect_kv_layout(path,128,768)
    catalog['stateLayouts'].append({'regions':layout['regions'],'bytes':layout['bytes'],
        'plannedSizes':layout['planned_sizes'],'artifactSha256':info['sha256']})
catalog['retainedLayers']=[0]
(target / 'catalog.json').write_text(json.dumps(catalog),encoding='utf-8')
