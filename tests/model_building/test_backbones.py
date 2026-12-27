import pytest
import torch
from torchvision import models

from pyTorchAutoForge.model_building import (
    BackboneConfig,
    BackboneFactory,
    Conv2dAdapterConfig,
    EfficientNetBackbone,
    EfficientNetConfig,
    FeatureExtractorFactory,
)


def test_efficientnet_preserves_the_requested_imagenet_head() -> None:
    """Keep the original classifier only when it can consume a pooled vector."""
    config_ = EfficientNetConfig(
        model_name="b0", input_resolution=(64, 96), pretrained=False,
        remove_classifier=False, remove_gap_layer=False, device="cpu", output_type="last",
    )
    model_ = FeatureExtractorFactory(config_).eval()
    with torch.no_grad():
        for parameter_ in model_.parameters():
            parameter_.zero_()
        logits_ = model_(torch.ones(1, 3, 64, 96))
    torch.testing.assert_close(logits_, torch.zeros(1, 1000))

    # Reject an ambiguous choice of head or an unpooled map feeding a linear head.
    with pytest.raises(ValueError, match="remove_classifier"):
        EfficientNetConfig(remove_classifier=False, output_size=2, device="cpu")
    with pytest.raises(ValueError, match="remove_gap_layer"):
        EfficientNetConfig(remove_gap_layer=True, output_size=2, device="cpu")


def test_efficientnet_projects_a_rectangular_stage_in_image_coordinates() -> None:
    """Map uniform 2 by 3 point scores to x=48, y=16 in a 64 by 144 image."""
    config_ = EfficientNetConfig(
        model_name="b3", input_resolution=(64, 144), pretrained=False, device="cpu",
        remove_classifier=True, remove_gap_layer=True, output_type="spatial_features",
        feature_tapping_output_resolution_channels={"2": {"channels": 1, "resolution": (2, 3)}},
    )
    model_ = FeatureExtractorFactory(config_).eval()
    with torch.no_grad():
        for parameter_ in model_.parameters():
            parameter_.zero_()
        features_ = model_(torch.ones(1, 3, 64, 144))

    # Average the columns 0, 48, 96 and rows 0, 32. The final stride is 32.
    torch.testing.assert_close(features_[2], torch.tensor([[48.0, 16.0]]))
    assert features_[-1].shape == (1, 1536, 2, 5)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_efficientnet_projects_intermediate_features_on_the_requested_device(device: str) -> None:
    """Check both projections and the classifier with a one-channel input."""
    # Use meta tensors to expose mixed devices on hosts without a GPU.
    extractor_ = EfficientNetConfig(
        model_name="b0", input_resolution=(64, 64), pretrained=False, output_size=10,
        device=device, output_type="spill_features", remove_gap_layer=False,
        feature_tapping_output_resolution_channels={
            "1": {"resolution": (1, 1), "channels": 2, "linear_output_size": 4}
        },
    )
    adapter_ = Conv2dAdapterConfig(output_size=(64, 64), channel_sizes=(1, 3))
    model_ = BackboneFactory(BackboneConfig(extractor_, adapter_)).eval()

    # Count nine feature stages, the pooled output and the ten-class head.
    with torch.no_grad():
        outputs_ = model_(torch.ones(2, 1, 128, 128, device=device))
    assert len(outputs_) == 11
    assert outputs_[1].shape == (2, 4)
    assert outputs_[-1].shape == (2, 10)
    assert all(value_.device.type == device for value_ in outputs_)


@pytest.mark.parametrize(
    ("pretrained", "expected_weights"),
    [(True, models.EfficientNet_B0_Weights.IMAGENET1K_V1), (False, None)],
)
def test_efficientnet_selects_weights_without_downloading(
    monkeypatch: pytest.MonkeyPatch,
    pretrained: bool,
    expected_weights: models.EfficientNet_B0_Weights | None,
) -> None:
    # Check the factory argument and return a backbone with an identity feature stage.
    def Build_backbone(*, weights: models.EfficientNet_B0_Weights | None) -> torch.nn.Module:
        assert weights is expected_weights
        return torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity())

    monkeypatch.setattr(models, "efficientnet_b0", Build_backbone)
    config_ = EfficientNetConfig(
        model_name="b0", input_resolution=(2, 2), pretrained=pretrained, output_size=None,
        device="cpu", output_type="last", feature_tapping_output_resolution_channels=None,
    )
    backbone_ = EfficientNetBackbone(config_)
    input_ = torch.ones(1, 3, 2, 2)

    torch.testing.assert_close(backbone_(input_), torch.ones(1, 3, 2, 2))
