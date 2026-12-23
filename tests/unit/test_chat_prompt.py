import importlib.util
from types import SimpleNamespace

import pytest


def api():
    assert importlib.util.find_spec('llava_mobile.chat_prompt'), 'missing bounded chat prompt'
    return importlib.import_module('llava_mobile.chat_prompt')


def test_image_is_inserted_once_even_with_history():
    rows = api().conversation('latest', [{'user': 'first', 'assistant': 'answer'}], True)
    assert [r['role'] for r in rows] == ['user', 'assistant', 'user']
    assert sum(part['type'] == 'image' for row in rows for part in row['content']) == 1
    assert rows[0]['content'][0] == {'type': 'image'}
    assert rows[-1]['content'] == [{'type': 'text', 'text': 'latest'}]


def test_budget_drops_complete_old_turns_and_never_the_current_question():
    class Processor:
        def apply_chat_template(self, rows, **kwargs):
            return '|'.join(part['text'] for row in rows for part in row['content'] if part['type'] == 'text')
        def __call__(self, *, text, **kwargs):
            return {'input_ids': SimpleNamespace(shape=(1, len(text)))}
    inputs, prompt, kept = api().fit_prompt(Processor(), None, 'latest', [
        {'user': 'old old', 'assistant': 'old answer'}, {'user': 'new', 'assistant': 'answer'}], 10, 30)
    assert prompt == 'new|answer|latest'
    assert kept == 1
    with pytest.raises(ValueError, match='context_budget_exceeded'):
        api().fit_prompt(Processor(), None, 'x' * 31, [], 10, 30)
