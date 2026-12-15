"""Build image feature extractors and their optional input adapters."""

from dataclasses import dataclass, field
from functools import singledispatch
from typing import Literal, cast, get_args

import torch
from torch import nn

from pyTorchAutoForge.model_building._validation import (
    _Require_positive_int,
    _Require_positive_int_pair,
)
from pyTorchAutoForge.model_building.backbones.input_adapters import (
    BaseAdapterConfig,
    InputAdapterFactory,
)
from pyTorchAutoForge.setup import BaseConfigClass


@dataclass
class FeatureExtractorConfig(BaseConfigClass):
    """Select the input shape and output of a feature extractor.

    Attributes:
        input_resolution: Height and width of the image after the optional adapter.
        pretrained: Load the specified backbone's ImageNet weights.
        output_size: Size of a replacement linear layer after average pooling.
        remove_classifier: Omit the original classification head.
        remove_gap_layer: Return spatial features without global average pooling.
        device: Device for the extractor and its projections.
        input_channels: Number of input channels the backbone expects.
        output_type: Return the final output or a list of stage outputs with
            selected stages projected to vectors or coordinates.
    """

    input_resolution: tuple[int, int] = (512, 512)
    pretrained: bool = False
    # Dimension of the final linear layer (if you want to add a linear layer)
    output_size: int | None = None
    remove_classifier: bool = True
    remove_gap_layer: bool = False
    device: torch.device | str | None = None
    input_channels: int = 3

    # Whether to return only the final feature map, or all intermediate outputs
    output_type: Literal['last', 'spill_features', 'spatial_features'] = 'last'

    def __post_init__(self) -> None:
        """Choose a device only when the caller has left it unspecified."""
        # Defer the accelerator probe until automatic selection is needed.
        if self.device is None:
            from pyTorchAutoForge.utils import GetDeviceMulti

            self.device = GetDeviceMulti()

@dataclass
class BackboneConfig(BaseConfigClass):
    """
    Configuration for a backbone model.

    Attributes:
        adapter_cfg: configuration for the input adapter (if any).
        feature_extractor_cfg: Configuration for the input feature extractor.
    """
    feature_extractor_cfg: FeatureExtractorConfig
    adapter_cfg: BaseAdapterConfig | None = None

    def __post_init__(self) -> None:
        """Check that the adapter supplies the feature extractor's input."""
        if self.feature_extractor_cfg is None:
            raise ValueError("Provide a feature extractor configuration.")
        if self.adapter_cfg is None:
            return

        # A tabular scaler produces columns, with no image channels or resolution.
        channels_ = getattr(self.adapter_cfg, "channel_sizes", None)
        size_ = getattr(self.adapter_cfg, "output_size", None)
        if channels_ is None or size_ is None:
            raise ValueError("An image adapter must specify channel_sizes and output_size.")
        if channels_[-1] != self.feature_extractor_cfg.input_channels:
            raise ValueError("Adapter output channels must match feature extractor input channels.")
        if size_ != self.feature_extractor_cfg.input_resolution:
            raise ValueError("Adapter output size must match feature extractor input resolution.")


# Define factory with dispatch
@singledispatch
def FeatureExtractorFactory(model_cfg: FeatureExtractorConfig) -> nn.Module:
    """
    Build and return a backbone based on the provided config instance.
    New config types can be registered decorated with @FeatureExtractorFactory.register.
    """
    raise ValueError(f"No backbone registered for config type {type(model_cfg).__name__}")


def BackboneFactory(cfg: BackboneConfig) -> nn.Sequential:
    """Connect an optional input adapter to a feature extractor.

    Args:
        cfg: Extractor settings and the optional adapter that supplies its inputs.

    Returns:
        The adapter, if any, followed by the configured feature extractor.
    """
    # Keep a trainable adapter on the same device as the extractor it feeds.
    modules_: list[nn.Module] = []
    if cfg.adapter_cfg is not None:
        adapter_ = InputAdapterFactory(cfg.adapter_cfg)
        if cfg.feature_extractor_cfg.device is not None:
            adapter_.to(cfg.feature_extractor_cfg.device)
        modules_.append(adapter_)

    modules_.append(FeatureExtractorFactory(cfg.feature_extractor_cfg))
    return nn.Sequential(*modules_)


_EfficientNetVariant = Literal["b0", "b1", "b2", "b3", "b4", "b6"]
_StageProjections = dict[str, dict[str, tuple[int, int] | list[int] | int]]


def _Default_projections() -> _StageProjections:
    """Project the first group of MBConv blocks to a 128-element vector."""
    return {"1": {"resolution": (32, 32), "channels": 1, "linear_output_size": 128}}


@dataclass
class EfficientNetConfig(FeatureExtractorConfig):
    """Select an EfficientNet and the stage outputs to project.

    Attributes:
        model_name: Variant name without the ``efficientnet_`` prefix.
        feature_tapping_output_resolution_channels: Map each stage number as a
            string to ``resolution`` (height, width) and ``channels``. For a vector
            projection also specify ``linear_output_size``.
        expectation_normalization_factor: Divisor for both coordinates or a pair
            of divisors in (x, y) order.
    """

    model_name: _EfficientNetVariant = "b0"
    feature_tapping_output_resolution_channels: _StageProjections | None = field(
        default_factory=_Default_projections,
    )
    expectation_normalization_factor: int | float | tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        """Reject conflicting heads and invalid projections before loading weights."""
        # Keep the accepted names in one place, including for configuration files.
        if self.model_name not in get_args(_EfficientNetVariant):
            raise ValueError(f"Unknown EfficientNet variant {self.model_name!r}.")
        _Require_positive_int("input_channels", self.input_channels)
        if self.input_channels != 3:
            raise ValueError("EfficientNet needs three input channels. Use an input adapter.")
        self.input_resolution = _Require_positive_int_pair("input_resolution", self.input_resolution)
        if self.output_type not in ("last", "spill_features", "spatial_features"):
            raise ValueError(f"Unknown EfficientNet output_type {self.output_type!r}.")

        # Both classifier choices consume one value per channel after global pooling.
        if self.output_size is not None:
            _Require_positive_int("output_size", self.output_size)
            if not self.remove_classifier:
                raise ValueError("Set remove_classifier=True to replace the classification head.")
        if self.remove_gap_layer and (not self.remove_classifier or self.output_size is not None):
            raise ValueError(
                "A linear head requires global average pooling. Set remove_gap_layer=False."
            )

        # Read fields by name so a YAML mapping can list keys in any order.
        if self.output_type == "last":
            return
        for key_, projection_ in (self.feature_tapping_output_resolution_channels or {}).items():
            if not isinstance(key_, str) or not key_.isdecimal() or str(int(key_)) != key_:
                raise ValueError(f"Expected a stage index as a decimal string, got {key_!r}.")
            if not isinstance(projection_, dict) or not {"resolution", "channels"} <= projection_.keys():
                raise ValueError(f"Stage {key_} needs resolution and channels.")
            if projection_.keys() - {"resolution", "channels", "linear_output_size"}:
                raise ValueError(f"Unknown projection option at stage {key_}.")
            size_ = _Require_positive_int_pair("resolution", projection_["resolution"])
            _Require_positive_int("channels", cast(int, projection_["channels"]))
            if self.output_type == "spill_features":
                if "linear_output_size" not in projection_:
                    raise ValueError(f"Stage {key_} needs linear_output_size for a vector output.")
                _Require_positive_int("linear_output_size", cast(int, projection_["linear_output_size"]))
            elif size_[0] > self.input_resolution[0] or size_[1] > self.input_resolution[1]:
                raise ValueError(f"Stage {key_} resolution {size_} exceeds {self.input_resolution}.")


# Register the builder here and not in efficient_net.py, because the factory must also work if nobody imported that module.
@FeatureExtractorFactory.register
def _(model_cfg: EfficientNetConfig) -> nn.Module:
    from pyTorchAutoForge.model_building.backbones.efficient_net import EfficientNetBackbone

    return EfficientNetBackbone(model_cfg)

### ResNet
@dataclass
class ResNetConfig(FeatureExtractorConfig):
    # Which ResNet variant to use
    model_name: Literal['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152'] = 'resnet18'

    def __post_init__(self):
        self.input_channels = 3

#@FeatureExtractorFactory.register
#def _(model_cfg: ResNetConfig):
#    return ResNetBackbone(model_cfg)
######################
