"""Small, explicit compatibility rules for the pinned LLaVA export recipe."""

PREPROCESSING = "exif-rgb-center-crop-bicubic-336-v1"


def canonical_image(source):
    from PIL import Image, ImageOps
    original_size = list(source.size)
    oriented = ImageOps.exif_transpose(source).convert("RGB")
    image = ImageOps.fit(oriented, (336, 336), method=Image.Resampling.BICUBIC)
    image.info["llava_original_size"] = original_size
    return image


def compatible_model_type(base):
    """Expose the ET wrapper's old read paths without registering extra modules."""
    class ExportCompatibleLlava(base):
        @property
        def language_model(self):
            return self.model.language_model

        @property
        def vision_tower(self):
            return self.model.vision_tower

        @property
        def multi_modal_projector(self):
            return self.model.multi_modal_projector

    return ExportCompatibleLlava


def check_tiny_adapter(processor, image, expected_pixels):
    """Developer diagnostic: small random weights, never the downloaded 7B weights."""
    import torch
    from transformers import CLIPVisionConfig, LlamaConfig, LlavaConfig, LlavaForConditionalGeneration
    from executorch.examples.models.llava.model import Llava, prepare_image

    config = LlavaConfig(
        text_config=LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2),
        vision_config=CLIPVisionConfig(hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=2, num_attention_heads=2,
                                      image_size=28, patch_size=14, projection_dim=16),
        image_token_index=63,
    )
    if config.text_config.hidden_size != 16 or config.text_config.num_hidden_layers != 1 or config.vision_config.hidden_size != 16:
        raise ValueError("tiny_check_configuration_exceeds_expected_size")
    original = LlavaForConditionalGeneration(config).eval()
    compatible = compatible_model_type(LlavaForConditionalGeneration)(config).eval()
    if set(original.state_dict()) != set(compatible.state_dict()):
        raise ValueError("compatibility_aliases_changed_state_dict")

    class VisionProbe:
        model_ = compatible
        image_processor = processor.image_processor
        vision_feature_layer = -2
        vision_feature_select_strategy = "default"
        _feature_select = Llava._feature_select

    probe = VisionProbe()
    with torch.inference_mode():
        embedded = Llava.embed_tokens(probe, torch.tensor([[1, 2]]))
        projected = Llava.encode_images(probe, torch.zeros(1, 3, 28, 28))
        if tuple(embedded.shape) != (1, 2, 16) or tuple(projected.shape) != (1, 4, 16):
            raise ValueError("tiny_adapter_output_shape_mismatch")
        raw = prepare_image(image, 336, 336)
        normalized = Llava.image_preprocess(probe, raw)
        torch.testing.assert_close(normalized, expected_pixels, rtol=0, atol=1e-5)
    return {"tiny_parameter_count": sum(p.numel() for p in compatible.parameters()),
            "state_dict_keys_unchanged": True, "embedding_shape": list(embedded.shape),
            "vision_projection_shape": list(projected.shape),
            "reference_export_pixel_max_error": (normalized - expected_pixels).abs().max().item(),
            "real_checkpoint_loaded": False}
