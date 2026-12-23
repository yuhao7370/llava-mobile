"""Exercise the actual offline HF loader and CPU quantization with tiny weights."""

import importlib

import pytest


def test_int8_checkpoint_load_preserves_multimodal_forward(tmp_path, monkeypatch):
    import torch
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration

    torch.set_num_threads(2)
    torch.manual_seed(7)
    config = LlavaConfig(
        text_config=LlamaConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2),
        vision_config=CLIPVisionConfig(hidden_size=64, intermediate_size=128,
                                      num_hidden_layers=2, num_attention_heads=2,
                                      image_size=28, patch_size=14, projection_dim=64),
        image_token_index=63,
    )
    original = LlavaForConditionalGeneration(config).eval()
    original.save_pretrained(tmp_path)
    module = importlib.import_module("llava_mobile.inference")
    assert hasattr(module, "load_reference_model"), "missing bounded-memory model loader"
    quantized = module.load_reference_model(tmp_path, "int8")
    weight = quantized.model.language_model.layers[0].self_attn.q_proj.weight
    assert weight.qdata.dtype == torch.int8
    assert weight.qdata.numel() == 128 * 128
    assert quantized.model.language_model.embed_tokens.weight.dtype == torch.float32
    inputs = {"input_ids": torch.tensor([[1, 63, 63, 63, 63, 2]]),
              "pixel_values": torch.randn(1, 3, 28, 28)}
    with torch.inference_mode():
        expected = original(**inputs).logits
        actual = quantized(**inputs).logits
        generated = quantized.generate(**inputs, do_sample=False, max_new_tokens=2)
    torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.05)
    assert generated.shape[-1] > inputs["input_ids"].shape[-1]


def test_unknown_precision_is_rejected_before_checkpoint_access(tmp_path):
    module = importlib.import_module("llava_mobile.inference")
    assert hasattr(module, "load_reference_model"), "missing bounded-memory model loader"
    with pytest.raises(ValueError, match="unsupported_reference_precision"):
        module.load_reference_model(tmp_path / "missing", "int3")


def test_checkpoint_reader_restores_hf_state_after_failure(tmp_path):
    import torch
    import transformers.modeling_utils as modeling
    from safetensors.torch import save_file
    module = importlib.import_module("llava_mobile.inference")
    assert hasattr(module, "checkpoint_reader"), "missing non-mmap checkpoint reader"
    path = tmp_path / "tensor.safetensors"
    save_file({"value": torch.arange(6, dtype=torch.float16)}, path)
    previous = modeling.safe_open
    with pytest.raises(RuntimeError, match="test failure"):
        with module.checkpoint_reader():
            with modeling.safe_open(path, framework="pt", device="cpu") as reader:
                torch.testing.assert_close(reader.get_tensor("value"), torch.arange(6, dtype=torch.float16))
            raise RuntimeError("test failure")
    assert modeling.safe_open is previous
