import builtins
import importlib
from types import SimpleNamespace

from PIL import Image
import pytest


def test_aliases_forward_without_registering_duplicate_members():
    module = importlib.import_module("llava_mobile.export_compat")

    class ModernModel:
        def __init__(self):
            self.model = SimpleNamespace(language_model=object(), vision_tower=object(), multi_modal_projector=object())

    model = module.compatible_model_type(ModernModel)()
    before = dict(vars(model))
    assert model.language_model is model.model.language_model
    assert model.vision_tower is model.model.vision_tower
    assert model.multi_modal_projector is model.model.multi_modal_projector
    assert vars(model) == before


@pytest.mark.parametrize("size", [(1000, 666), (1000, 667), (667, 1000), (1, 1000)])
def test_canonical_image_satisfies_export_even_dimensions(size):
    module = importlib.import_module("llava_mobile.export_compat")
    result = module.canonical_image(Image.new("RGB", size, "white"))
    assert result.size == (336, 336)
    assert result.mode == "RGB"


def test_invalid_context_is_rejected_before_model_library_import(tmp_path, monkeypatch):
    inference = importlib.import_module("llava_mobile.inference")
    monkeypatch.setattr(inference, "torch_setup", lambda: None)
    processor = lambda **kwargs: {"input_ids": SimpleNamespace(shape=(1, 750))}
    monkeypatch.setattr(inference, "image_and_processor", lambda *args: (tmp_path, {}, None, processor, "prompt"))
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "transformers":
            raise AssertionError("model library imported before context validation")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ValueError, match="context_budget_exceeded"):
        inference.reference(tmp_path, {"max_new_tokens": 32, "context_length": 768}, tmp_path)
