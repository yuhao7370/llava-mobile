import importlib.util
import json
from pathlib import Path

import pytest


def api():
    assert importlib.util.find_spec("llava_mobile.native_runtime"), "missing native text orchestration"
    return importlib.import_module("llava_mobile.native_runtime")


def fixture_manifest(tmp_path):
    from llava_mobile.text_components import artifact_info
    names = ["embedding", "layer-00", "output"]
    entries = {}
    for name in names:
        path = tmp_path / (name + ".pte")
        path.write_bytes(name.encode())
        entries[name] = {"build_id": "test", "component": name, "runtime_verified": True,
                         "artifact": artifact_info(path)}
    data = {"schema_version": 1, "complete": True, "build_id": "test", "num_layers": 1,
            "hidden_size": 4, "vocab_size": 8, "context_length": 8, "max_prefill_tokens": 2,
            "expected_components": names, "components": entries}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(data))
    return path


def test_manifest_refuses_missing_or_modified_components_before_native_import(tmp_path):
    path = fixture_manifest(tmp_path)
    module = api()
    assert module.validate_bundle(path)["num_layers"] == 1
    (tmp_path / "layer-00.pte").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact_integrity"):
        module.validate_bundle(path)


def test_manifest_refuses_incomplete_export(tmp_path):
    path = fixture_manifest(tmp_path)
    data = json.loads(path.read_text()); data["complete"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="incomplete_text_bundle"):
        api().validate_bundle(path)


def test_chunking_positions_boundaries_and_reset_use_real_attention(tmp_path):
    import torch
    from transformers import LlamaConfig, LlavaConfig, LlavaForConditionalGeneration, CLIPVisionConfig
    from llava_mobile.text_components import load_component
    torch.set_num_threads(2)
    torch.manual_seed(5)
    config = LlavaConfig(text_config=LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4),
                         vision_config=CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14),image_token_index=63)
    hf = LlavaForConditionalGeneration(config).eval()
    hf.save_pretrained(tmp_path, max_shard_size="10KB")
    module = api()
    session = module.TextSession(load_component(tmp_path, "embedding", 8),
                                [load_component(tmp_path, "layer-00", 8)],
                                load_component(tmp_path, "output", 8),
                                hidden_size=32, vocab_size=64, context_length=8, max_prefill_tokens=2)
    ids = torch.tensor([[1, 7, 12, 3, 6]])
    with torch.no_grad():
        expected = hf.lm_head(hf.model.language_model(input_ids=ids).last_hidden_state[:, -1])
    actual = session.prefill(session.embed_tokens(ids))
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
    assert session.position == 5
    for token in (8, 11, 13):
        actual = session.decode(token)
        ids = torch.cat([ids, torch.tensor([[token]])], 1)
    with torch.no_grad():
        expected = hf.lm_head(hf.model.language_model(input_ids=ids).last_hidden_state[:, -1])
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="context_budget"):
        session.decode(9)
    assert session.position == 8
    session.reset()
    torch.testing.assert_close(session.prefill(session.embed_tokens(ids)), expected, atol=2e-5, rtol=1e-4)
    with pytest.raises(ValueError, match="token_out_of_range"):
        session.decode(64)


def test_image_features_replace_only_the_contiguous_image_span():
    import torch
    module = api()
    assert hasattr(module, "assemble_prompt"), "missing multimodal native assembly"
    session = module.TextSession(torch.nn.Embedding(16, 4), [], torch.nn.Identity(),
                                hidden_size=4, vocab_size=16, context_length=8, max_prefill_tokens=2)
    features = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    ids = torch.tensor([[1, 9, 9, 9, 2]])
    result = module.assemble_prompt(session, ids, features, 9)
    torch.testing.assert_close(result[:, 1:4], features)
    torch.testing.assert_close(result[:, :1], session.embed_tokens(ids[:, :1]))
    with pytest.raises(ValueError, match="image_token_span"):
        module.assemble_prompt(session, torch.tensor([[9, 1, 9, 9, 2]]), features, 9)


def test_native_failure_requires_a_new_session():
    import torch
    module = api()
    def failing_layer(x, position):
        if position.item() > 0:
            raise RuntimeError("simulated native failure")
        return x
    session = module.TextSession(torch.nn.Embedding(8, 4), [failing_layer], torch.nn.Identity(),
                                hidden_size=4, vocab_size=8, context_length=8, max_prefill_tokens=2)
    with pytest.raises(RuntimeError, match="simulated"):
        session.prefill(torch.ones(1, 3, 4))
    with pytest.raises(RuntimeError, match="requires_reload"):
        session.reset()
