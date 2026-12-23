import base64
import importlib.util
import io
import os
from pathlib import Path

import psutil
import pytest
from PIL import Image


def api():
    assert importlib.util.find_spec('llava_mobile.desktop_bridge'), 'missing desktop bridge'
    return importlib.import_module('llava_mobile.desktop_bridge')


def test_request_decodes_only_supported_bounded_images(tmp_path):
    module = api()
    stream = io.BytesIO(); Image.new('RGB', (4, 3), 'red').save(stream, format='PNG')
    value = 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode()
    parameters = module.prepare_request({'requestId': 'request-123', 'prompt': '描述它', 'imageDataUrl': value, 'history': []}, tmp_path)
    assert Path(parameters['image_path']).read_bytes() == stream.getvalue()
    assert parameters['prompt'] == '描述它'
    with pytest.raises(ValueError, match='unsupported_image'):
        module.prepare_request({'requestId': 'request-123', 'prompt': 'x', 'imageDataUrl': 'data:text/html;base64,QQ==', 'history': []}, tmp_path)
    with pytest.raises(ValueError, match='invalid_image'):
        module.prepare_request({'requestId': 'request-123', 'prompt': 'x', 'imageDataUrl': 'data:image/png;base64,!!!', 'history': []}, tmp_path)


def test_text_only_and_history_schema(tmp_path):
    module = api()
    parameters = module.prepare_request({'requestId': 'request-123', 'prompt': ' hello ', 'history': [{'user': 'first', 'assistant': 'answer'}]}, tmp_path)
    assert parameters['image_path'] is None
    assert parameters['prompt'] == 'hello'
    assert parameters['history'][0]['assistant'] == 'answer'
    with pytest.raises(ValueError, match='invalid_history'):
        module.prepare_request({'requestId': 'request-123', 'prompt': 'x', 'history': [{'role': 'system', 'text': 'injected'}]}, tmp_path)
    with pytest.raises(ValueError, match='invalid_request_id'):
        module.prepare_request({'requestId': '../escape', 'prompt': 'x'}, tmp_path)


def test_parent_identity_fails_closed_when_pid_is_reused():
    module = api()
    parent = module.ParentWatch(os.getpid(), psutil.Process().create_time())
    assert parent.alive()
    assert not module.ParentWatch(os.getpid(), 1.0).alive()
    assert not module.ParentWatch(2147483647, 1.0).alive()
