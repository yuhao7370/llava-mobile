import importlib.util
import json

import pytest


def api():
    assert importlib.util.find_spec("llava_mobile.text_components"), "missing layerwise text implementation"
    return importlib.import_module("llava_mobile.text_components")


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    import tempfile
    import torch
    from transformers import LlamaConfig, LlavaConfig, LlavaForConditionalGeneration, CLIPVisionConfig
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    torch.set_num_threads(2)
    torch.manual_seed(23)
    config = LlavaConfig(text_config=LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4),
                         vision_config=CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14),
                         image_token_index=127)
    model = LlavaForConditionalGeneration(config).eval()
    model.save_pretrained(tmp_path, max_shard_size="100KB")
    return tmp_path, model


def test_fp32_components_reproduce_hf_prefill_and_cached_decode(checkpoint):
    import torch
    path, hf = checkpoint
    module = api()
    embedding = module.load_component(path, "embedding", 16)
    blocks = [module.load_component(path, f"layer-{i:02}", 16) for i in range(2)]
    head = module.load_component(path, "output", 16)
    ids = torch.tensor([[1, 12, 27, 8]])
    with torch.no_grad():
        h = embedding(ids)
        for block in blocks:
            h = block(h, torch.tensor([0]))
        actual = head(h)
        expected = hf.language_model if hasattr(hf, "language_model") else hf.model.language_model
        ref = hf.lm_head(expected(input_ids=ids).last_hidden_state[:, -1])
        torch.testing.assert_close(actual, ref, atol=2e-5, rtol=1e-4)
        next_ids = torch.tensor([[6]])
        h = embedding(next_ids)
        for block in blocks:
            h = block(h, torch.tensor([4]))
        ref = hf.lm_head(expected(input_ids=torch.cat([ids, next_ids], 1)).last_hidden_state[:, -1])
        torch.testing.assert_close(head(h), ref, atol=2e-5, rtol=1e-4)


def test_missing_layer_weight_is_rejected_before_any_partial_load(checkpoint):
    path, _ = checkpoint
    p = path / "model.safetensors.index.json"
    data = json.loads(p.read_text())
    key = next(k for k in data["weight_map"] if "layers.0.self_attn.q_proj.weight" in k)
    del data["weight_map"][key]
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="missing_component_weight"):
        api().load_component(path, "layer-00", 16)


def test_native_layer_preserves_prefill_decode_and_restart(checkpoint):
    import torch
    path, _ = checkpoint
    module = api()
    layer = module.load_component(path, "layer-00", 16, quantize=True)
    result = module.export_component(layer, "layer-00", path / "layer.pte", 16, hidden_size=128)
    assert result["initialized_cache_bytes"] >= 4 * 16 * 32 * 4
    assert result["runtime_verified"]
    assert result["verified_sequence_lengths"] == [4, 1, 1, 4, 1]
    assert result["max_relative_l2"] < 1e-3
    assert result["verified_max_prefill"] == 16
    # Independently exercise a late context position on a fresh native method,
    # then restart, beyond the exporter's early-position smoke sequence.
    from executorch.runtime import Runtime
    program = Runtime.get().load_program(str(path / "layer.pte"))
    method = program.load_method("forward")
    for name, buffer in layer.named_buffers():
        if name.endswith(("k_cache", "v_cache")):
            buffer.zero_()
    with torch.no_grad(), torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
        for length, position in [(1, 15), (4, 0), (1, 4)]:
            inputs = [torch.randn(1, length, 128), torch.tensor([position])]
            reference = layer(*inputs)
            actual = method.execute(inputs)[0].clone()
            module.compare_component(reference, actual, quantized=True)


def test_cache_reuse_rejects_tampered_component(tmp_path):
    module = api()
    assert hasattr(module, "validated_cached_component"), "missing resumable component verification"
    artifact = tmp_path / "layer-00.pte"
    artifact.write_bytes(b"verified component")
    info = module.artifact_info(artifact)
    record = {"runtime_verified": True, "artifact": info, "build_id": "abc", "component": "layer-00"}
    (tmp_path / "layer-00.json").write_text(json.dumps(record))
    assert module.validated_cached_component(tmp_path, "layer-00", "abc")["runtime_verified"]
    artifact.write_bytes(b"tampered component")
    with pytest.raises(ValueError, match="component_cache_integrity"):
        module.validated_cached_component(tmp_path, "layer-00", "abc")


def test_bundle_index_can_be_rebuilt_after_interrupted_publication(tmp_path):
    module = api()
    assert hasattr(module, "rebuild_index"), "missing recoverable bundle index"
    for component in ("embedding", "output"):
        artifact = tmp_path / (component + ".pte")
        artifact.write_bytes(component.encode())
        (tmp_path / (component + ".json")).write_text(json.dumps({
            "build_id": "abc", "component": component, "runtime_verified": True,
            "artifact": module.artifact_info(artifact)}))
    result = module.rebuild_index(tmp_path, {"build_id": "abc", "expected_components": ["embedding", "output"]})
    assert result["complete"]
    assert set(json.loads((tmp_path / "manifest.json").read_text())["components"]) == {"embedding", "output"}


def test_quantized_kernel_comparison_uses_strict_global_error_budget():
    import torch
    module = api()
    assert hasattr(module, "compare_component"), "missing quantized comparison policy"
    reference = torch.ones(1, 4096)
    actual = reference.clone(); actual[0, 0] += 0.005
    result = module.compare_component(reference, actual, quantized=True)
    assert result["sqnr_db"] > 60
    assert result["pointwise_exceedances"] == 1
    with pytest.raises(AssertionError):
        module.compare_component(reference, actual, quantized=False)
    with pytest.raises(AssertionError, match="relative_l2"):
        module.compare_component(reference, reference + 0.005, quantized=True)


def test_quantized_comparison_rejects_nonfinite_output():
    import torch
    module = api()
    assert hasattr(module, "compare_component"), "missing quantized comparison policy"
    with pytest.raises(ValueError, match="nonfinite"):
        module.compare_component(torch.ones(1, 4), torch.full((1, 4), float("nan")), quantized=True)


def test_group_scales_match_xnnpack_bfloat16_storage(checkpoint):
    import torch
    path, _ = checkpoint
    model = api().load_component(path, "layer-00", 16, quantize=True)
    scale = model.block.attention.wq.weight.scale
    assert scale.dtype == torch.bfloat16
    torch.testing.assert_close(scale.float(), scale.bfloat16().float(), rtol=0, atol=0)


def test_selective_float_projection_preserves_other_quantized_weights(checkpoint):
    import torch
    path, hf = checkpoint
    assert importlib.util.find_spec("llava_mobile.mixed_precision"), "missing selective precision override"
    module = importlib.import_module("llava_mobile.mixed_precision")
    model = module.load_down_projection_override(path, "layer-00", 16)
    assert hasattr(model.block.feed_forward.w1.weight, "qdata")
    assert not hasattr(model.block.feed_forward.w2.weight, "qdata")
    torch.testing.assert_close(model.block.feed_forward.w2.weight,
                               hf.model.language_model.layers[0].mlp.down_proj.weight, rtol=0, atol=0)


def test_attention_output_override_preserves_qkv_and_gate_quantization(checkpoint):
    import torch
    from llava_mobile.mixed_precision import load_down_projection_override
    path, hf = checkpoint
    model = load_down_projection_override(path, "layer-00", 16, attention_output=True)
    assert hasattr(model.block.attention.wq.weight, "qdata")
    assert hasattr(model.block.feed_forward.w1.weight, "qdata")
    assert not hasattr(model.block.attention.wo.weight, "qdata")
    assert not hasattr(model.block.feed_forward.w2.weight, "qdata")
    torch.testing.assert_close(model.block.attention.wo.weight,
                               hf.model.language_model.layers[0].self_attn.o_proj.weight, rtol=0, atol=0)
