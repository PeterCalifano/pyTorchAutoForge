"""Extract feature maps, vectors or spatial coordinates from torchvision EfficientNet."""

from typing import cast

import torch
from torch import nn
from torchvision import models

from pyTorchAutoForge.model_building.backbones.spatial_features_operators import SpatialSoftArgmax2d
from pyTorchAutoForge.model_building.poolingBlocks import OnnxAdaptiveMaxPool2d

# The factory registers the builder in base_backbones before importing this module.
from .base_backbones import EfficientNetConfig


class EfficientNetBackbone(nn.Module):
    """Extract the final or selected intermediate features of a torchvision EfficientNet.

    Args:
        cfg: Backbone, projection and output settings. An explicit device applies to
            every layer, including the projections of intermediate features.
    """

    def __init__(self, cfg: EfficientNetConfig) -> None:
        """Build the feature layers before moving the complete model."""
        super().__init__()
        self.cfg = cfg

        # Select the same ImageNet weights as torchvision's legacy pretrained option.
        model_name_ = f"efficientnet_{cfg.model_name}"
        effnet_factory_ = getattr(models, model_name_)
        weights_ = models.get_model_weights(model_name_)["IMAGENET1K_V1"] if cfg.pretrained else None
        model_ = effnet_factory_(weights=weights_)

        # Preserve the nesting of existing feature_extractor state dictionaries.
        modules_ = list(model_.children())[:-1]
        if cfg.output_type == "last":
            layers_ = modules_[0].children() if cfg.remove_gap_layer else iter(modules_)
            self.feature_extractor = nn.ModuleList([nn.Sequential(*layers_)])
        else:
            self.feature_extractor = nn.ModuleList(modules_[0].children())
            self.feature_spill_preprocessor = nn.ModuleDict()
            for key_ in cfg.feature_tapping_output_resolution_channels or {}:
                if int(key_) >= len(self.feature_extractor):
                    raise ValueError(f"No EfficientNet feature stage {key_}.")
                stage_ = self.feature_extractor[int(key_)]
                self.feature_spill_preprocessor[key_] = self._build_projection(key_, stage_)
            if not cfg.remove_gap_layer:
                self.feature_extractor.append(model_.avgpool)

        # Keep the original dropout and weights only when the caller requests the classifier.
        self.output_layer: nn.Module | None = None
        if not cfg.remove_classifier:
            self.output_layer = model_.classifier
        elif cfg.output_size is not None:
            self.output_layer = nn.Linear(model_.classifier[1].in_features, cfg.output_size)

        # Include the intermediate projections, their buffers and the optional head.
        if cfg.device is not None:
            self.to(cfg.device)

    def _build_projection(self, key: str, stage: nn.Module) -> nn.Sequential:
        """Reduce one stage to a descriptor or one point per output channel."""
        # Use the width of the actual torchvision stage. Stem and final convolutions
        # expose it directly. Intermediate stages end in an MBConv block.
        block_ = stage if hasattr(stage, "out_channels") else list(stage.children())[-1]
        in_channels_ = cast(int, block_.out_channels)
        projections_ = self.cfg.feature_tapping_output_resolution_channels
        assert projections_ is not None
        projection_ = projections_[key]
        channels_ = cast(int, projection_["channels"])
        height_, width_ = cast(tuple[int, int], projection_["resolution"])

        # Keep the grid unchanged until pooling. Padding a pointwise filter adds a border.
        layers_: list[nn.Module] = [
            nn.Conv2d(in_channels_, channels_, kernel_size=1),
            OnnxAdaptiveMaxPool2d((height_, width_)),
            nn.PReLU(num_parameters=channels_),
        ]
        if self.cfg.output_type == "spill_features":
            size_ = cast(int, projection_["linear_output_size"])
            layers_.extend((nn.Flatten(), nn.Linear(channels_ * height_ * width_, size_)))
        else:
            # Image shapes use height first. Pixel coordinates use x first.
            image_height_, image_width_ = self.cfg.input_resolution
            layers_.append(SpatialSoftArgmax2d(
                input_resolution=(height_, width_),
                num_input_channels=channels_,
                downsampling_res_factor=(image_width_ / width_, image_height_ / height_),
                expectation_normalization_factor=self.cfg.expectation_normalization_factor,
            ))
        return nn.Sequential(*layers_)

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """Run the extractor and optionally project selected intermediate features.

        Args:
            x: Batch of RGB images in channel-first order.

        Returns:
            The final feature map or classifier output for ``last``. For intermediate
            outputs, return the stages in order, followed by any pool and head.
        """
        # Keep unprojected values on the main path so a projection cannot feed the next stage.
        features_: list[torch.Tensor] = []
        for layer_ in self.feature_extractor:
            x = layer_(x)
            if self.cfg.output_type != "last":
                features_.append(x)

        # Run the head once on the final pooled features in both output modes.
        if self.output_layer is not None:
            x = self.output_layer(x.flatten(1))
        if self.cfg.output_type == "last":
            return x

        for key_, projection_ in self.feature_spill_preprocessor.items():
            features_[int(key_)] = projection_(features_[int(key_)])
        if self.output_layer is not None:
            features_.append(x)
        return features_
