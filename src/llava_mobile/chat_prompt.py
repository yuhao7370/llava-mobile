"""One-image conversations with whole-turn context trimming."""


def conversation(prompt: str, history: list[dict], has_image: bool):
    rows = []
    for turn in history:
        rows.extend([{'role': 'user', 'content': [{'type': 'text', 'text': turn['user']}]},
                     {'role': 'assistant', 'content': [{'type': 'text', 'text': turn['assistant']}]}])
    rows.append({'role': 'user', 'content': [{'type': 'text', 'text': prompt}]})
    if has_image:
        rows[0]['content'].insert(0, {'type': 'image'})
    return rows


def fit_prompt(processor, image, prompt: str, history: list[dict], new_tokens: int, context_length: int):
    remaining = list(history)
    while True:
        text = processor.apply_chat_template(conversation(prompt, remaining, image is not None),
                                             tokenize=False, add_generation_prompt=True)
        options = {'text': text, 'return_tensors': 'pt'}
        if image is not None:
            options['images'] = image
        inputs = processor(**options)
        if inputs['input_ids'].shape[1] + new_tokens <= context_length:
            return inputs, text, len(remaining)
        if not remaining:
            raise ValueError('context_budget_exceeded')
        remaining.pop(0)
