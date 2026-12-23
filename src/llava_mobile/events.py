"""Small append-only worker events, separate from diagnostic stdout."""
import json
import os
from pathlib import Path


def emit(kind: str, **values):
    directory = os.environ.get('LLAVA_RUN_DIR')
    if not directory:
        return
    row = (json.dumps({'type': kind, **values}, ensure_ascii=False) + '\n').encode('utf8')
    if len(row) > 1024 * 1024:
        raise ValueError('event_too_large')
    with (Path(directory) / 'events.jsonl').open('ab') as stream:
        stream.write(row)


class EventTail:
    def __init__(self, path: Path):
        self.path, self.offset, self.pending = path, 0, b''

    def read(self):
        if not self.path.is_file():
            return []
        events = []
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            while chunk := stream.read(256 * 1024):
                self.offset += len(chunk)
                self.pending += chunk
                rows = self.pending.split(b'\n')
                self.pending = rows.pop()
                if len(self.pending) > 1024 * 1024:
                    raise ValueError('event_too_large')
                for row in rows:
                    if row:
                        value = json.loads(row.decode('utf8'))
                        if not isinstance(value, dict):
                            raise ValueError('invalid_worker_event')
                        events.append(value)
        return events
