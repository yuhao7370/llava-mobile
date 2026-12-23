import importlib
import json

import pytest


def test_processor_assets_are_self_contained_and_verified(tmp_path):
    module = importlib.import_module("llava_mobile.native_runtime")
    assert hasattr(module, "package_processor"), "missing processor package"
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.model"):
        (source / name).write_bytes(name.encode())
    manifest = module.package_processor(source, target)
    assert len(manifest["files"]) == 4
    module.validate_processor(target, manifest)
    (target / "tokenizer_config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact_integrity"):
        module.validate_processor(target, manifest)
    assert (source / "tokenizer_config.json").read_bytes() == b"tokenizer_config.json"


def test_missing_tokenizer_is_not_published(tmp_path):
    module = importlib.import_module("llava_mobile.native_runtime")
    assert hasattr(module, "package_processor"), "missing processor package"
    with pytest.raises(ValueError, match="missing_processor_asset"):
        module.package_processor(tmp_path, tmp_path / "package")


@pytest.mark.parametrize("extra", ["processor_config.json", "chat_templates"])
def test_unlisted_loader_assets_are_rejected(tmp_path, extra):
    module = importlib.import_module("llava_mobile.native_runtime")
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.model"):
        (source / name).write_bytes(name.encode())
    manifest = module.package_processor(source, target)
    if extra.endswith(".json"):
        (target / extra).write_text('{"chat_template":"unexpected override"}')
    else:
        (target / extra).mkdir()
        (target / extra / "default.jinja").write_text("unexpected override")
    with pytest.raises(ValueError, match="unexpected_processor_assets"):
        module.validate_processor(target, manifest)
    with pytest.raises(ValueError, match="unexpected_processor_assets"):
        module.package_processor(source, target)
