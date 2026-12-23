"""Fixed desktop IPC entry point; ML work only runs inside the existing Job."""
import argparse
import base64
import binascii
from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
import re
import sys

import psutil

from .jobs import run_job
from .resources import Policy, apply_current_process_limits


@dataclass
class ParentWatch:
    pid: int
    created: float

    def alive(self):
        try:
            process = psutil.Process(self.pid)
            return process.is_running() and abs(process.create_time() - self.created) < .01
        except psutil.Error:
            return False


def prepare_request(request: dict, directory: Path):
    request_id = request.get('requestId', '')
    if not isinstance(request_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,64}', request_id):
        raise ValueError('invalid_request_id')
    prompt = request.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8000:
        raise ValueError('invalid_prompt')
    history = request.get('history', [])
    if not isinstance(history, list) or len(history) > 6:
        raise ValueError('invalid_history')
    for turn in history:
        if (not isinstance(turn, dict) or set(turn) != {'user', 'assistant'}
                or not isinstance(turn['user'], str) or not isinstance(turn['assistant'], str)
                or not 1 <= len(turn['user']) <= 8000 or not 1 <= len(turn['assistant']) <= 40000):
            raise ValueError('invalid_history')
    image_path = None
    image = request.get('imageDataUrl')
    if image is not None:
        if not isinstance(image, str) or len(image) > 12 * 1024**2:
            raise ValueError('invalid_image_size')
        match = re.fullmatch(r'data:image/(png|jpeg|webp);base64,(.*)', image, flags=re.DOTALL)
        if not match:
            raise ValueError('unsupported_image')
        try:
            content = base64.b64decode(match[2], validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError('invalid_image_encoding') from error
        if not content or len(content) > 8 * 1024**2:
            raise ValueError('invalid_image_size')
        from PIL import Image
        try:
            with Image.open(io.BytesIO(content)) as decoded:
                if decoded.format != {'png': 'PNG', 'jpeg': 'JPEG', 'webp': 'WEBP'}[match[1]]:
                    raise ValueError('invalid_image_format')
                if decoded.width * decoded.height > 20_000_000:
                    raise ValueError('invalid_image_dimensions')
                decoded.verify()
        except (OSError, Image.DecompressionBombError) as error:
            raise ValueError('invalid_image') from error
        image_path = directory / ('input.' + match[1])
        image_path.write_bytes(content)
    return {'prompt': prompt.strip(), 'history': history, 'image_path': str(image_path) if image_path else None,
            'max_new_tokens': 64, 'context_length': 768, 'ui_request_id': request_id}


def error_message(code: str):
    messages = {
        'insufficient_available_memory': '可用内存不足，请稍后重试。',
        'cpu_busy': '电脑正在处理其他任务，请稍后重试。',
        'protected_training_active': '检测到其他训练任务，暂不启动推理。',
        'training_state_unknown': '暂时无法确认训练状态，已暂停启动推理。',
        'another_project_worker_active': '另一个模型任务尚未结束，请稍后重试。',
        'context_budget_exceeded': '问题超过模型上下文限制，请缩短问题或新建对话。',
        'memory_reserve_breached': '为保留系统内存，本次推理已停止。',
        'worker_deadline_exceeded': '模型响应超时，请重新尝试。',
        'empty_model_response': '模型没有返回内容，请换个问题再试。',
    }
    if code.startswith(('invalid_image', 'unsupported_image')):
        return '无法使用这张图片，请选择 8MB、2000 万像素以内的 JPG、PNG 或 WebP。'
    return messages.get(code, '模型运行失败，请查看本次实验记录后重试。')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--parent-pid', type=int, required=True)
    parser.add_argument('--parent-created', type=float, required=True)
    args = parser.parse_args()
    root = Path(os.environ['LLAVA_PROJECT_ROOT']).resolve()
    path = args.request.resolve()
    request_id = path.parent.name
    def send(event):
        print(json.dumps({**event, 'requestId': request_id}, ensure_ascii=False), flush=True)
    try:
        if not path.is_relative_to(root / '.dev/ui-requests') or path.stat().st_size > 16 * 1024**2:
            raise ValueError('invalid_request_path')
        parent = ParentWatch(args.parent_pid, args.parent_created)
        cancel_file = path.parent / 'cancel'
        def cancelled():
            return cancel_file.exists() or not parent.alive()
        if cancelled():
            send({'type': 'cancelled'}); return 0
        policy = Policy.load(root)
        apply_current_process_limits(policy, kind='infer-native')
        request = json.loads(path.read_text(encoding='utf8'))
        if request.get('requestId') != request_id:
            raise ValueError('invalid_request_id')
        parameters = prepare_request(request, path.parent)
        pointer = json.loads((root / 'models/manifests/llava-text-xnnpack.json').read_text())
        context = pointer.get('context_length')
        if type(context) is not int or not 640 <= context <= 1024:
            raise ValueError('invalid_model_context')
        parameters['context_length'] = context
        send({'type': 'phase', 'phase': 'preparing'})
        report = run_job(root, 'infer-native', [sys.executable, '-m', 'llava_mobile.worker', 'infer-native'],
                         parameters, policy, cancel_check=cancelled, on_event=send)
        if cancelled() or report.get('error_code') == 'cancelled':
            send({'type': 'cancelled', 'runId': report['run_id']}); return 0
        if report['status'] == 'succeeded':
            result = report['result']
            if not result.get('answer', '').strip():
                send({'type': 'error', 'code': 'empty_model_response', 'message': error_message('empty_model_response'), 'runId': report['run_id']})
                return 1
            send({'type': 'complete', 'text': result['answer'], 'runId': report['run_id'], 'metrics': {
                key: result.get(key) for key in ('input_tokens', 'generated_tokens_including_eos', 'cold_ttft_ms',
                                                'decode_tokens_per_second', 'history_turns_used', 'finish_reason')}})
            return 0
        code = report.get('error_code', '')
        if report['status'] == 'deferred':
            reasons = report.get('decision', {}).get('reasons') or (report.get('result') or {}).get('reason') or ['resource_deferred']
            code = reasons[0] if isinstance(reasons, list) else reasons
        log = Path(report['report_path']).parent / 'worker.log'
        if log.exists() and 'context_budget_exceeded' in log.read_text(encoding='utf8', errors='replace')[-6000:]:
            code = 'context_budget_exceeded'
        send({'type': 'error', 'code': code, 'message': error_message(code), 'runId': report['run_id']})
        return 1
    except (BrokenPipeError, KeyboardInterrupt):
        return 1
    except Exception as error:
        code = str(error) if isinstance(error, ValueError) else type(error).__name__
        send({'type': 'error', 'code': code, 'message': error_message(code)})
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
