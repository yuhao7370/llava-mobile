import importlib.util
import json


def api():
    assert importlib.util.find_spec('llava_mobile.events'), 'missing event stream implementation'
    return importlib.import_module('llava_mobile.events')


def test_tail_keeps_partial_utf8_and_returns_each_event_once(tmp_path):
    module = api()
    path = tmp_path / 'events.jsonl'
    tail = module.EventTail(path)
    assert tail.read() == []
    row = (json.dumps({'type': 'text', 'text': '你好'}, ensure_ascii=False) + '\n').encode()
    split = row.index('你'.encode()) + 1
    path.write_bytes(row[:split])
    assert tail.read() == []
    with path.open('ab') as stream:
        stream.write(row[split:])
    assert tail.read() == [{'type': 'text', 'text': '你好'}]
    assert tail.read() == []


def test_emit_is_scoped_to_worker_directory(tmp_path, monkeypatch):
    module = api()
    monkeypatch.setenv('LLAVA_RUN_DIR', str(tmp_path))
    module.emit('phase', phase='prefill', current=32, total=100)
    assert module.EventTail(tmp_path / 'events.jsonl').read() == [
        {'type': 'phase', 'phase': 'prefill', 'current': 32, 'total': 100}]
