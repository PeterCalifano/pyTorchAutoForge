"""Scale input features and adapt image channels and resolution for a backbone."""

from dataclasses import dataclass
from functools import singledispatch
from typing import Literal, TypeAlias

import numpy as np
import torch
from torch import nn

from pyTorchAutoForge.datasets import Fit_scaler, NormalizationType
from pyTorchAutoForge.model_building._validation import _Require_positive_int_pair, _Require_positive_int
from pyTorchAutoForge.model_building.backbones.image_processing_operators import (
    LaplacianOfGaussian,
    LocalVarianceMap,
    ThresholdMask,
    SobelGradient,
)
from pyTorchAutoForge.model_building.convolutionalBlocks import ConvolutionalBlock2d
from pyTorchAutoForge.model_building.factories.block_factories import _Regularizer_factory
from pyTorchAutoForge.setup import BaseConfigClass
from pyTorchAutoForge.utils.conversion_utils import Rgb_to_grayscale


@dataclass
class BaseAdapterConfig(BaseConfigClass):
    """Select an input adapter by its configuration type."""


class BaseAdapter(nn.Module):
    """Convert input data to the layout expected by a model."""


@dataclass
class _ImageAdapterConfig(BaseAdapterConfig):
    """Check the image dimensions before dispatching to a convolution or interpolation."""

    output_size: tuple[int, int]
    channel_sizes: tuple[int, int]

    def __post_init__(self) -> None:
        """Require height, width and both channel counts before unpacking the pairs."""
        self.output_size = _Require_positive_int_pair("output_size", self.output_size)
        self.channel_sizes = _Require_positive_int_pair("channel_sizes", self.channel_sizes)


@dataclass
class Conv2dAdapterConfig(_ImageAdapterConfig):
    """Choose the pooled image size and the input and output channel counts."""


@dataclass
class ResizeAdapterConfig(_ImageAdapterConfig):
    """Resize BCHW images before copying channels or adding feature maps."""

    channel_sizes: tuple[int, int] = (1, 3)
    mode: Literal["nearest", "bilinear", "bicubic"] = "bicubic"

    def __post_init__(self) -> None:
        """Check the image dimensions and the interpolation mode for two spatial axes."""
        super().__post_init__()
        if self.mode not in ("nearest", "bilinear", "bicubic"):
            raise ValueError("Choose nearest, bilinear or bicubic interpolation for 2D images.")


_Filter: TypeAlias = Literal["sobel", "local_variance", "laplacian"]
_FILTERS: dict[_Filter, type[nn.Module]] = {
    "sobel": SobelGradient,
    "local_variance": LocalVarianceMap,
    "laplacian": LaplacianOfGaussian,
}


@dataclass
class ImageMaskFilterAdapterConfig(ResizeAdapterConfig):
    """Describe the optional mask and ordered filters following the luminance channel."""

    threshold_method: Literal["quantile", "absolute"] | None = "quantile"
    threshold: float = 0.9
    filters: tuple[_Filter, ...] | None = ("sobel",)

    def __post_init__(self) -> None:
        """Check the requested output width before building the feature maps."""
        super().__post_init__()
        if self.threshold_method not in (None, "quantile", "absolute"):
            raise ValueError("Choose quantile, absolute or None for threshold_method.")
        filters_ = self.filters or ()
        for method_ in filters_:
            if method_ not in _FILTERS:
                raise ValueError(f"Unknown filter {method_!r}. Choose from {tuple(_FILTERS)}.")

        # Reserve one channel for luminance and one for each requested operation.
        channels_ = 1 + int(self.threshold_method is not None) + len(filters_)
        if self.channel_sizes[1] != channels_:
            raise ValueError(f"The requested mask and filters require {channels_} output channels.")


_Coefficient: TypeAlias = float | list[float] | np.ndarray | torch.Tensor


@dataclass
class ScalerAdapterConfig(BaseAdapterConfig):
    """Select fixed coefficients, fitted column statistics or BatchNorm1d.

    Supply a matrix with one training observation per row for automatic scaling.
    For BatchNorm, input_size is the number of features in a sample.
    """

    scale: _Coefficient | None = None
    bias: _Coefficient | None = None
    scaling_mode: Literal["auto_compute_stats", "precomputed_stats", "batchnorm"] = "precomputed_stats"
    input_size: int | None = None
    data_matrix: np.ndarray | torch.Tensor | None = None
    normalization_type: NormalizationType = NormalizationType.MINMAX

    def __post_init__(self) -> None:
        """Check the selected mode before a factory builds the network."""
        if self.scaling_mode not in ("auto_compute_stats", "precomputed_stats", "batchnorm"):
            raise ValueError("Choose auto_compute_stats, precomputed_stats or batchnorm.")
        if self.scaling_mode == "batchnorm" and self.input_size is not None:
            _Require_positive_int("input_size", self.input_size)


def _As_coefficient(name: str, value: _Coefficient) -> torch.Tensor:
    """Copy a fixed scalar or one coefficient per feature without retaining a graph."""
    if not isinstance(value, (int, float, list, np.ndarray, torch.Tensor)):
        raise TypeError(f"{name} must be a scalar or vector of numbers.")
    tensor_ = torch.as_tensor(value, dtype=torch.float32)
    if tensor_.ndim > 1 or tensor_.numel() == 0:
        raise ValueError(f"{name} must be a scalar or a nonempty vector.")
    return tensor_.detach().clone()


class ScalerAdapter(BaseAdapter):
    """Apply a fixed affine transform or train a BatchNorm1d layer.

    Args:
        cfg: Scaling mode and its settings: ``scale`` and ``bias`` for
            ``precomputed_stats``, ``data_matrix`` and ``normalization_type`` for
            ``auto_compute_stats``, ``input_size`` for ``batchnorm``.

    Raises:
        TypeError: A coefficient is not a number or a vector of numbers.
        ValueError: A setting that the mode needs is missing or has the wrong shape.
    """

    scale: torch.Tensor
    bias: torch.Tensor

    def __init__(self, cfg: ScalerAdapterConfig) -> None:
        """Fit once and keep only the coefficients needed by the forward pass."""
        super().__init__()
        self.scaling_mode = cfg.scaling_mode
        self.batchnorm_layer: nn.Module | None = None
        self.input_size: int | None = None

        # Build BatchNorm1d with the same helper as the linear blocks.
        if self.scaling_mode == "batchnorm":
            if cfg.input_size is None:
                raise ValueError("BatchNorm requires input_size.")
            _Require_positive_int("input_size", cfg.input_size)
            self.batchnorm_layer = _Regularizer_factory(0, "batchnorm", cfg.input_size)
            return

        # Convert fitted statistics to x * scale + bias, including constant columns.
        scale: _Coefficient | None = cfg.scale
        bias: _Coefficient | None = cfg.bias
        if self.scaling_mode == "auto_compute_stats":
            if cfg.data_matrix is None:
                raise ValueError("Provide data_matrix to fit input statistics.")
            scaler_ = Fit_scaler(cfg.data_matrix, cfg.normalization_type)
            if cfg.normalization_type is NormalizationType.ZSCORE:
                scale = 1.0 / scaler_.scale_
                bias = -scaler_.mean_ / scaler_.scale_
            else:
                scale = scaler_.scale_
                bias = scaler_.min_

        # Keep scalars broadcastable and bind vectors to the feature axis.
        if scale is None:
            raise ValueError("Set scale in ScalerAdapterConfig for precomputed_stats.")
        scale_ = _As_coefficient("scale", scale)
        bias_ = (
            torch.zeros_like(scale_) if bias is None
            else _As_coefficient("bias", bias)
        )
        if scale_.ndim == 1 and bias_.ndim == 1 and scale_.shape != bias_.shape:
            raise ValueError("The scale and bias vectors must have equal length.")
        if scale_.ndim or bias_.ndim:
            self.input_size = max(scale_.numel(), bias_.numel())
        self.register_buffer("scale", scale_)
        self.register_buffer("bias", bias_.to(device=scale_.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale feature rows using the same parameters for every batch."""
        if self.batchnorm_layer is not None:
            normalized_: torch.Tensor = self.batchnorm_layer(x)
            return normalized_

        # Reject a feature mismatch before broadcasting could duplicate input columns.
        if not torch.jit.is_tracing() and self.input_size is not None and (
            x.ndim != 2 or x.shape[1] != self.input_size
        ):
            raise ValueError(f"Expected shape (batch, {self.input_size}), got {tuple(x.shape)}.")
        return x * self.scale + self.bias


class Conv2dResolutionChannelsAdapter(ConvolutionalBlock2d, BaseAdapter):
    """Project channels with a stride-two pointwise convolution and average pool."""

    def __init__(self, cfg: Conv2dAdapterConfig) -> None:
        """Use the original projection geometry and PyTorch weight initialization."""
        super().__init__(
            *cfg.channel_sizes, kernel_size=1, conv_stride=2, bias=False,
            activ_type="none", regularizer_type="none", init_method=None,
            pool_type="AdaptiveAvgPool2d", output_size=cfg.output_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Accept images in the caller's precision and cast to the convolution dtype."""
        return super().forward(x.to(dtype=self.conv.weight.dtype))


class _ResizeAdapter(BaseAdapter):
    """Apply one spatial interpolation before a channel transformation."""

    def __init__(self, cfg: ResizeAdapterConfig) -> None:
        super().__init__()
        self.output_size = cfg.output_size
        self.in_channels, self.out_channels = cfg.channel_sizes
        self.mode = cfg.mode

    def _resize(self, x: torch.Tensor) -> torch.Tensor:
        """Resize each channel. Keep a floating dtype; convert integer images to float32."""
        if not torch.jit.is_tracing() and (x.ndim != 4 or x.shape[1] != self.in_channels):
            raise ValueError(f"Expected BCHW images with {self.in_channels} channels.")
        images_: torch.Tensor = nn.functional.interpolate(
            x if x.is_floating_point() else x.float(), size=self.output_size, mode=self.mode,
        )
        return images_


class ResizeCopyChannelsAdapter(_ResizeAdapter):
    """Resize an image and repeat whole channel groups in the original order."""

    def __init__(self, cfg: ResizeAdapterConfig) -> None:
        """Reject a target width that would discard a channel or need part of a copy."""
        super().__init__(cfg)
        if self.out_channels % self.in_channels:
            raise ValueError("The output channels must be a multiple of the input channels.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return floating-point BCHW images with the requested number of channels."""
        images_ = self._resize(x)
        if self.out_channels == self.in_channels:
            return images_
        return images_.repeat(1, self.out_channels // self.in_channels, 1, 1)


class ImageMaskFilterAdapter(_ResizeAdapter):
    """Append an optional binary mask and per-pixel features to resized luminance."""

    def __init__(self, cfg: ImageMaskFilterAdapterConfig) -> None:
        """Build the same mask operator for fixed and per-image thresholds."""
        super().__init__(cfg)
        self.threshold_mask: ThresholdMask | None = None
        if cfg.threshold_method == "quantile":
            self.threshold_mask = ThresholdMask(quantile=cfg.threshold)
        elif cfg.threshold_method == "absolute":
            self.threshold_mask = ThresholdMask(threshold=cfg.threshold)
        self.filters = nn.ModuleList(_FILTERS[method_]() for method_ in cfg.filters or ())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Keep both image axes explicit so one sample cannot affect another's mask."""
        image_ = Rgb_to_grayscale(self._resize(x))
        channels_ = [image_]
        if self.threshold_mask is not None:
            channels_.append(self.threshold_mask(image_))
        channels_.extend(operator_(image_) for operator_ in self.filters)
        return torch.cat(channels_, dim=1)


@singledispatch
def InputAdapterFactory(cfg: BaseAdapterConfig) -> nn.Module:
    """Build the adapter registered for the supplied configuration type.

    Raises:
        ValueError: No builder is registered for this configuration.
    """
    raise ValueError(f"No adapter registered for config type {type(cfg).__name__}.")


@InputAdapterFactory.register
def _(cfg: Conv2dAdapterConfig) -> Conv2dResolutionChannelsAdapter:
    return Conv2dResolutionChannelsAdapter(cfg)


@InputAdapterFactory.register
def _(cfg: ResizeAdapterConfig) -> ResizeCopyChannelsAdapter:
    return ResizeCopyChannelsAdapter(cfg)


@InputAdapterFactory.register
def _(cfg: ImageMaskFilterAdapterConfig) -> ImageMaskFilterAdapter:
    return ImageMaskFilterAdapter(cfg)


@InputAdapterFactory.register
def _(cfg: ScalerAdapterConfig) -> ScalerAdapter:
    return ScalerAdapter(cfg)
