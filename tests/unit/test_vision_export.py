"""Real small-model export and native execution, without the 7B checkpoint."""

import importlib.util
import json

import pytest


@pytest.fixture
def tiny_checkpoint(tmp_path, monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    import torch
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration
    torch.set_num_threads(2)
    torch.manual_seed(19)
    config = LlavaConfig(
        text_config=LlamaConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2),
        vision_config=CLIPVisionConfig(hidden_size=64, intermediate_size=128,
                                      num_hidden_layers=2, num_attention_heads=2,
                                      image_size=28, patch_size=14, projection_dim=64),
        image_token_index=63,
    )
    model = LlavaForConditionalGeneration(config).eval()
    model.save_pretrained(tmp_path, max_shard_size="100KB")
    return tmp_path, model


def vision_api():
    assert importlib.util.find_spec("llava_mobile.vision_export"), "missing independent vision exporter"
    return importlib.import_module("llava_mobile.vision_export")


def test_vision_only_load_matches_hf_without_language_parameters(tiny_checkpoint):
    import torch
    path, full = tiny_checkpoint
    model = vision_api().load_vision_encoder(path)
    assert all("language_model" not in name for name, _ in model.named_parameters())
    pixels = torch.randn(1, 3, 28, 28)
    with torch.inference_mode():
        hidden = full.model.vision_tower(pixels, output_hidden_states=True).hidden_states[-2][:, 1:]
        expected = full.model.multi_modal_projector(hidden)
        actual = model(pixels)
    torch.testing.assert_close(actual, expected)


def test_missing_vision_weight_fails_instead_of_random_initialization(tiny_checkpoint):
    path, _ = tiny_checkpoint
    index_path = path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    key = next(k for k in index["weight_map"] if "vision_tower" in k)
    del index["weight_map"][key]
    index_path.write_text(json.dumps(index))
    with pytest.raises(ValueError, match="missing_vision_weight"):
        vision_api().load_vision_encoder(path)


def test_quantized_vision_pte_executes_and_matches_quantized_pytorch(tiny_checkpoint):
    import torch
    path, _ = tiny_checkpoint
    api = vision_api()
    model = api.load_vision_encoder(path)
    result = api.export_and_verify(model, torch.randn(1, 3, 28, 28), path / "vision.pte")
    assert result["runtime_verified"] is True
    assert result["output_shape"] == [1, 4, 128]
    assert result["runtime_max_absolute_error"] < 1e-4
    assert (path / "vision.pte").stat().st_size > 100


def test_token_outliers_do_not_erase_small_features(tmp_path, monkeypatch):
    """Different image tokens need separate activation scales."""
    import tempfile
    import torch
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    torch.set_num_threads(2)
    class OutlierProbe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                self.projection.weight.copy_(torch.eye(8))

        def forward(self, features):
            # Like a discarded CLS token, the large first token is not output.
            return self.projection(features)[:, 1:]

    features = torch.full((1, 512, 8), 0.2)
    features[0, 0, :] = 1000
    result = vision_api().export_and_verify(OutlierProbe().eval(), features, tmp_path / "outliers.pte")
    assert result["fp32_reference_rmse"] < 0.01


def test_failed_native_comparison_preserves_numerical_diagnostics(tmp_path):
    import torch
    api = vision_api()
    assert hasattr(api, "compare_outputs"), "missing persistent comparison diagnostics"
    path = tmp_path / "comparison.json"
    with pytest.raises(AssertionError):
        api.compare_outputs(torch.ones(1, 4), torch.zeros(1, 4), torch.zeros(1, 4), path)
    result = json.loads(path.read_text())
    assert result["runtime_max_absolute_error"] == 1.0
    assert result["runtime_rmse"] == 1.0


def test_fp32_vision_control_matches_native_output(tiny_checkpoint):
    import torch
    path, _ = tiny_checkpoint
    api = vision_api()
    result = api.export_and_verify(api.load_vision_encoder(path), torch.randn(1, 3, 28, 28),
                                   path / "vision-fp32.pte", precision="fp32")
    assert result["runtime_verified"]
    assert result["fp32_reference_cosine_similarity"] > 0.99999
    assert result["fp32_reference_rmse"] < 1e-5


def test_fp32_roundoff_allowance_does_not_relax_int8_validation(tmp_path):
    import torch
    api = vision_api()
    expected = torch.ones(1, 512)
    actual = expected.clone()
    actual[0, 0] += 0.0013
    result = api.compare_outputs(actual, expected, expected, tmp_path / "fp32.json", precision="fp32")
    assert result["runtime_relative_l2"] < 1e-3
    with pytest.raises(AssertionError):
        api.compare_outputs(actual, expected, expected, tmp_path / "int8.json", precision="int8-dynamic")


def test_fp32_global_error_gate_rejects_small_but_systematic_error(tmp_path):
    import torch
    api = vision_api()
    with pytest.raises(AssertionError, match="relative_l2"):
        api.compare_outputs(torch.full((1, 512), 0.0007), torch.full((1, 512), 0.0001),
                            torch.full((1, 512), 0.0001), tmp_path / "bad.json", precision="fp32")


def test_long_vector_cosine_is_numerically_bounded(tmp_path):
    import torch
    vector = torch.linspace(-2, 3, 2_359_296).unsqueeze(0)
    result = vision_api().compare_outputs(vector, vector, vector, tmp_path / "identical.json")
    assert 1 - 1e-12 <= result["fp32_reference_cosine_similarity"] <= 1
