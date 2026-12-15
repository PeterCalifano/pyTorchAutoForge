"""Convolution, activation, normalization, pooling and feature fusion blocks."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, Literal, TypeAlias

import torch
from torch import Tensor, nn
from torch.nn.functional import interpolate

from pyTorchAutoForge.model_building._validation import _Ntuple, _Require_int, _Require_positive_int
from pyTorchAutoForge.model_building.factories.block_factories import (
    ActivationType,
    NormalizationLayerType,
    _Activation_factory,
    _Initialize_weights,
    _Pooling_factory,
    _Regularizer_factory,
    activ_types,
    init_methods,
    pooling_types,
    regularizer_types,
)

_Size: TypeAlias = int | Sequence[int]
_Convolution: TypeAlias = nn.Conv1d | nn.Conv2d | nn.Conv3d


class _ConvolutionalBlock(nn.Module):
    """Build the common layers once, keeping the original state dictionary names."""

    _num_spatial_dims: ClassVar[int]
    _conv_type: ClassVar[Callable[..., _Convolution]]
    _max_pool: ClassVar[pooling_types]

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: _Size,
        pool_kernel_size: _Size = 2,
        pool_type: pooling_types | None = None,
        activ_type: activ_types = "prelu",
        regularizer_type: regularizer_types = "none",
        regularizer_param: float | int | None = None,
        conv_stride: _Size = 1,
        conv_padding: _Size | Literal["same", "valid"] = 0,
        conv_dilation: _Size = 1,
        prelu_params: Literal["all", "unique"] = "unique",
        init_method: init_methods | None = "xavier_uniform",
        *,
        output_size: int | Sequence[int | None] | None = None,
        groups: int = 1,
        bias: bool | None = None,
        norm_before_activation: bool = False,
        inplace: bool = True,
    ) -> None:
        """Configure one convolution and its output layers.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of convolution filters.
            kernel_size: Scalar or kernel size per spatial axis.
            pool_kernel_size: Kernel and stride for ordinary pooling.
            pool_type: Max pooling of the matching dimension if omitted. Use
                ``"none"`` for no pooling or ``"AdaptiveAvgPool2d"`` for adaptive 2D averaging.
            activ_type: Activation name or ``ActivationType``.
            regularizer_type: Normalization, dropout or ``"none"``.
            regularizer_param: GroupNorm group count or dropout probability.
            conv_stride: Convolution stride per spatial axis.
            conv_padding: Padding per side, ``"valid"`` for none or ``"same"`` to center
                an odd kernel.
            conv_dilation: Spacing between kernel elements.
            prelu_params: ``"unique"`` for a shared slope or ``"all"`` for one per channel.
            init_method: Weight initialization, or ``None`` to keep PyTorch's
                initialization of both weight and bias.
            output_size: Output size for adaptive pooling. A ``None`` axis in a 2D
                or 3D target preserves that spatial dimension.
            groups: Divisor of the input and output channel counts.
            bias: Explicit bias setting. When omitted, disable the bias for
                BatchNorm applied directly before activation.
            norm_before_activation: Apply the regularizer before the activation.
            inplace: Allow activations to overwrite the preceding layer's output.

        Raises:
            TypeError: If a size or group count is not an integer or a switch is invalid.
            ValueError: If a dimension, group count, padding or layer choice is invalid.
        """
        super().__init__()

        # Check the groups before PyTorch can treat a Boolean as one channel.
        _Require_positive_int("in_channels", in_channels)
        _Require_positive_int("out_channels", out_channels)
        _Require_positive_int("groups", groups)
        if in_channels % groups or out_channels % groups:
            raise ValueError(
                f"groups={groups} must divide in_channels={in_channels} "
                f"and out_channels={out_channels}."
            )
        if bias is not None and not isinstance(bias, bool):
            raise TypeError("bias must be a bool or None.")
        if not isinstance(norm_before_activation, bool):
            raise TypeError("norm_before_activation must be a bool.")

        # Use symmetric padding even for strided convolutions. Each output
        # extent before pooling is the input extent divided by stride, rounded up.
        kernel_ = _Ntuple("kernel_size", kernel_size, self._num_spatial_dims)
        stride_ = _Ntuple("conv_stride", conv_stride, self._num_spatial_dims)
        dilation_ = _Ntuple("conv_dilation", conv_dilation, self._num_spatial_dims)
        if conv_padding == "same":
            if any(width_ % 2 == 0 for width_ in kernel_):
                raise ValueError("Same padding requires odd kernel sizes.")
            padding_ = tuple(
                step_ * (width_ - 1) // 2 for step_, width_ in zip(dilation_, kernel_, strict=True)
            )
        elif conv_padding == "valid":
            padding_ = (0,) * self._num_spatial_dims
        else:
            padding_ = _Ntuple(
                "conv_padding", conv_padding, self._num_spatial_dims, allow_zero=True
            )

        # BatchNorm cancels a preceding bias. An intervening activation changes
        # the calculation, so the original order retains its bias and checkpoint key.
        regularizer_ = _Regularizer_factory(
            self._num_spatial_dims, regularizer_type, out_channels, regularizer_param
        )
        self.norm_before_activation = norm_before_activation
        if bias is None:
            bias = not (
                norm_before_activation
                and isinstance(regularizer_, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
            )
        self.conv = self._conv_type(
            in_channels,
            out_channels,
            kernel_,
            stride=stride_,
            padding=padding_,
            dilation=dilation_,
            groups=groups,
            bias=bias,
        )
        self.activ = _Activation_factory(activ_type, out_channels, prelu_params, inplace=inplace)
        self.regularizer = regularizer_

        # A pool must operate on the same spatial axes as the convolution.
        pool_ = self._max_pool if pool_type is None else pool_type
        if pool_.lower() != "none" and not pool_.lower().endswith(f"{self._num_spatial_dims}d"):
            raise ValueError(f"Expected a {self._num_spatial_dims}D pool, got {pool_!r}.")
        kernel_pool_ = _Ntuple("pool_kernel_size", pool_kernel_size, self._num_spatial_dims)
        output_size_ = (
            _Ntuple(
                "output_size", output_size, self._num_spatial_dims,
                allow_none=self._num_spatial_dims > 1,
            )
            if output_size is not None else None
        )
        self.pool = _Pooling_factory(pool_, kernel_pool_, output_size_)
        _Initialize_weights(self.conv, init_method)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the requested ordering and pool the resulting features."""
        features_ = self.conv(x)
        if self.norm_before_activation:
            features_ = self.activ(self.regularizer(features_))
        else:
            features_ = self.regularizer(self.activ(features_))
        output_: Tensor = self.pool(features_)
        return output_


class ConvolutionalBlock1d(_ConvolutionalBlock):
    """Filter sequences of shape (batch, channels, length) using ``nn.Conv1d``."""

    _num_spatial_dims = 1
    _conv_type = nn.Conv1d
    _max_pool: ClassVar[pooling_types] = "MaxPool1d"


class ConvolutionalBlock2d(_ConvolutionalBlock):
    """Filter images of shape (batch, channels, height, width) using ``nn.Conv2d``.

    Keep the convolution, activation, regularizer and pool in this order for old
    checkpoints. Use ``norm_before_activation=True`` for the order used in MobileNetV2.

    Example:
        >>> stem = ConvolutionalBlock2d(
        ...     3, 8, 3, conv_padding="same", conv_stride=2, pool_type="none",
        ...     activ_type=ActivationType.RELU6, regularizer_type=NormalizationLayerType.BATCH,
        ...     norm_before_activation=True, inplace=False,
        ... ).eval()
        >>> tuple(stem(torch.zeros(1, 3, 7, 10)).shape)
        (1, 8, 4, 5)
    """

    _num_spatial_dims = 2
    _conv_type = nn.Conv2d
    _max_pool: ClassVar[pooling_types] = "MaxPool2d"


class ConvolutionalBlock3d(_ConvolutionalBlock):
    """Filter volumes of shape (batch, channels, depth, height, width) using ``nn.Conv3d``."""

    _num_spatial_dims = 3
    _conv_type = nn.Conv3d
    _max_pool: ClassVar[pooling_types] = "MaxPool3d"


def _Expanded_channels(in_channels: int, expand_ratio: float) -> int:
    """Return the inverted-residual hidden width ``floor(in_channels * ratio + 0.5)``.

    The product is evaluated in double precision and rounded half up.

    Args:
        in_channels: Input channel count (positive).
        expand_ratio: Finite expansion ratio ``>= 1.0``.

    Returns:
        The hidden channel count, never smaller than ``in_channels``.

    Raises:
        TypeError: If ``in_channels`` is not an ``int`` or ``expand_ratio`` is not a real
            number (``bool`` is rejected).
        ValueError: If ``in_channels`` is not positive or ``expand_ratio`` is not finite
            or is below 1.0.

    Example:
        >>> _Expanded_channels(24, 4.0), _Expanded_channels(10, 2.5), _Expanded_channels(3, 1.5)
        (96, 25, 5)
        >>> _Expanded_channels(8, 0.5)
        Traceback (most recent call last):
            ...
        ValueError: expand_ratio must be finite and >= 1.0, got 0.5.
    """
    _Require_positive_int("in_channels", in_channels)
    if isinstance(expand_ratio, bool) or not isinstance(expand_ratio, (int, float)):
        raise TypeError(
            f"expand_ratio must be a real number, got {type(expand_ratio).__name__}."
        )
    if not math.isfinite(expand_ratio) or expand_ratio < 1.0:
        raise ValueError(f"expand_ratio must be finite and >= 1.0, got {expand_ratio}.")

    # Round half up so a half-channel tie goes to the larger width.
    return math.floor(in_channels * expand_ratio + 0.5)


class InvertedResidual2d(nn.Module):
    """Expand channels, apply a depthwise filter and project to a linear output.

    Each layer is a ``ConvolutionalBlock2d`` without pooling. The expansion
    is an identity when the rounded width equals the input width. The
    projection omits the activation so negative features can pass through.
    An identity skip requires matching widths and unit stride.

    Example:
        >>> block = InvertedResidual2d(8, 16, stride=2, expand_ratio=2.5).eval()
        >>> block.hidden_channels, block.use_residual
        (20, False)
        >>> tuple(block(torch.zeros(1, 8, 9, 14)).shape)
        (1, 16, 5, 7)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int = 1,
        expand_ratio: float = 4.0,
        kernel_size: int = 3,
        normalization: NormalizationLayerType = NormalizationLayerType.BATCH,
        activation: ActivationType = ActivationType.RELU6,
        num_groups: int | None = None,
        use_residual: bool | None = None,
    ) -> None:
        """Validate the configuration and build ``expand``/``depthwise``/``project``.

        Args:
            in_channels: Input channel count.
            out_channels: Output channel count.
            stride: Depthwise stride, 1 or 2.
            expand_ratio: Finite hidden-width ratio ``>= 1.0``.
            kernel_size: Odd depthwise kernel size.
            normalization: Normalization selector for all three stages.
            activation: Activation for the expansion and depthwise stages.
            num_groups: GroupNorm group count, required for and only valid with ``GROUP``.
            use_residual: Set to ``None`` to use a skip whenever the shapes match.

        Raises:
            TypeError: If a count is not an ``int``, ``expand_ratio`` is not a real number,
                ``use_residual`` is not ``bool | None`` or a selector has the wrong enum type.
            ValueError: If a count is not positive, ``stride`` is not 1 or 2, the kernel is
                even, ``expand_ratio`` is invalid, ``num_groups`` is invalid or a residual
                is requested with different input and output shapes.
        """
        super().__init__()
        # Reject ambiguous configuration before registering any child modules.
        _Require_int("stride", stride)
        if stride not in (1, 2):
            raise ValueError(f"InvertedResidual2d stride must be 1 or 2, got {stride}.")
        _Require_positive_int("kernel_size", kernel_size)
        if not isinstance(activation, ActivationType):
            raise TypeError("activation must be an ActivationType.")
        if not isinstance(normalization, NormalizationLayerType):
            raise TypeError("normalization must be a NormalizationLayerType.")
        if num_groups is not None and normalization is not NormalizationLayerType.GROUP:
            raise ValueError("num_groups only applies to GroupNorm.")
        hidden_channels_ = _Expanded_channels(in_channels, expand_ratio)

        # Resolve the skip only after checking that its tensor shapes can match.
        if use_residual is not None and not isinstance(use_residual, bool):
            raise TypeError(
                f"use_residual must be a bool or None, got {type(use_residual).__name__}."
            )
        _Require_positive_int("out_channels", out_channels)
        same_shape_ = stride == 1 and in_channels == out_channels
        if use_residual and not same_shape_:
            raise ValueError(
                "use_residual=True requires stride == 1 and in_channels == out_channels, got "
                f"stride={stride}, in_channels={in_channels}, out_channels={out_channels}."
            )

        self.use_residual = same_shape_ if use_residual is None else use_residual
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels_
        self.out_channels = out_channels
        self.stride = stride

        # Use the same padding, normalization and bias rules in all three
        # convolutions. Keep the input intact for the optional residual path.
        block_ = partial(
            ConvolutionalBlock2d,
            pool_type="none",
            conv_padding="same",
            regularizer_type=normalization,
            regularizer_param=num_groups,
            norm_before_activation=True,
            bias=normalization is NormalizationLayerType.NONE,
            inplace=False,
            prelu_params="all",
            init_method=None,
        )
        self.expand: nn.Module = (
            block_(in_channels, hidden_channels_, 1, activ_type=activation)
            if hidden_channels_ != in_channels
            else nn.Identity()
        )

        # One group per hidden channel makes the spatial filter depthwise.
        self.depthwise = block_(
            hidden_channels_,
            hidden_channels_,
            kernel_size,
            conv_stride=stride,
            groups=hidden_channels_,
            activ_type=activation,
        )
        self.project = block_(hidden_channels_, out_channels, 1, activ_type=ActivationType.IDENTITY)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the inverted residual block.

        Args:
            x: Input tensor of shape ``(N, in_channels, H, W)``.

        Returns:
            Projected NCHW features, with the input added when the residual is enabled.
        """
        features_: Tensor = self.project(self.depthwise(self.expand(x)))

        # Add the identity skip without overwriting its input.
        if self.use_residual:
            return x + features_
        return features_


fuser_type = Literal["feature_add", "channel_concat", "multihead_attention", "identity"]


@dataclass
class FeatureMapFuserConfig:
    """Describe the two inputs and how to merge a skip connection.

    Attributes:
        in_channels: Width of the main feature map.
        skip_channels: Width of the skip feature map.
        tensor_ndim: Tensor rank, including the batch dimension.
        fuser_module_type: Operation applied to the two inputs.
        num_heads: Number of attention heads, if used.
        resample_before_attention: Resize the keys and values to the query grid.
        mode: PyTorch interpolation mode for the skip map. Use linear, bicubic or
            trilinear by rank when omitted.
    """

    in_channels: int
    skip_channels: int
    tensor_ndim: int = 4
    fuser_module_type: fuser_type = "channel_concat"
    num_heads: int | None = None
    resample_before_attention: bool = False
    mode: str | None = None

    def build(self) -> FeatureMapFuser:
        """Build the configured module."""
        return FeatureMapFuser(
            self.tensor_ndim,
            self.fuser_module_type,
            self.in_channels,
            self.skip_channels,
            self.num_heads,
            self.resample_before_attention,
            mode=self.mode,
        )


class FeatureMapFuser(nn.Module):
    """Add, concatenate or attend to skip features at the main input resolution."""

    def __init__(
        self,
        tensor_ndim: int,
        fuser_type: fuser_type,
        in_channels: int,
        skip_channels: int | None = None,
        num_heads: int | None = None,
        resample_before_attention: bool = False,
        *,
        mode: str | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        add_bias_kv: bool = False,
        add_zero_attn: bool = False,
        kdim: int | None = None,
        vdim: int | None = None,
    ) -> None:
        """Select the merge operation and construct its learned layers once.

        Args:
            tensor_ndim: Use 2 for vectors, 4 for images or 5 for volumes.
            fuser_type: Use ``feature_add``, ``channel_concat``, ``multihead_attention``
                or ``identity``.
            in_channels: Number of main input and output channels.
            skip_channels: Skip width for projection or attention.
            num_heads: Number of heads dividing the main channel count.
            resample_before_attention: Resize the skip map before attention.
            mode: PyTorch interpolation mode. Use linear, bicubic or trilinear by rank
                when omitted.
            dropout: Dropout probability on attention weights.
            bias: Include biases in attention projections.
            add_bias_kv: Append learned bias vectors to the keys and values.
            add_zero_attn: Append a zero key and value.
            kdim: Key width. Must match the skip channels when specified.
            vdim: Value width. Keys and values use the same skip tensor.

        Raises:
            ValueError: The operation, ranks or channel counts are incompatible.
        """
        super().__init__()
        self.fuser_type = fuser_type
        self.fuser: Callable[[Tensor, Tensor], Tensor]
        if fuser_type == "identity":
            self.fuser = self._identity_fuser
            return

        # Give each spatial rank its original interpolation mode.
        modes_ = {2: "linear", 4: "bicubic", 5: "trilinear"}
        if tensor_ndim not in modes_:
            raise ValueError(
                "Expected tensor_ndim of 2 for vectors, 4 for images or 5 for volumes."
            )
        self._tensor_ndim = tensor_ndim
        self._mode = modes_[tensor_ndim] if mode is None else mode
        if skip_channels is not None:
            _Require_positive_int("skip_channels", skip_channels)
        if fuser_type == "feature_add":
            # Resizing a map changes its spatial dimensions only. Prevent a
            # one-channel map from silently contributing to every channel.
            if tensor_ndim != 2 and skip_channels not in (None, in_channels):
                raise ValueError("For feature_add, skip_channels must equal in_channels.")
            self.fuser = self._feature_add_fuser
            return

        # Keep the projection name so existing concatenation checkpoints still load.
        if tensor_ndim == 2:
            raise ValueError(f"{fuser_type} requires a 4D or 5D feature map.")
        if fuser_type == "channel_concat":
            if skip_channels is None:
                raise ValueError("channel_concat requires skip_channels.")
            projection_ = nn.Conv2d if tensor_ndim == 4 else nn.Conv3d
            self.proj = projection_(in_channels + skip_channels, in_channels, kernel_size=1)
            self.fuser = self._channel_concat_fuser
            return

        # Derive both attention widths from the single skip tensor.
        if fuser_type != "multihead_attention":
            raise ValueError(f"Unknown fuser_type {fuser_type!r}.")
        if num_heads is None:
            raise ValueError("multihead_attention requires num_heads.")
        _Require_positive_int("num_heads", num_heads)
        if in_channels % num_heads != 0:
            raise ValueError("num_heads must divide in_channels.")
        widths_ = {width_ for width_ in (skip_channels, kdim, vdim) if width_ is not None}
        if len(widths_) > 1:
            raise ValueError("kdim and vdim must match skip_channels.")
        skip_width_ = next(iter(widths_), in_channels)
        self._attention_fusion_multihead = nn.MultiheadAttention(
            in_channels,
            num_heads,
            dropout=dropout,
            bias=bias,
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
            kdim=skip_width_,
            vdim=skip_width_,
        )
        self._resample_before_attention = resample_before_attention
        self.fuser = self._attention_fuser

    def forward(self, x: Tensor, skip_features: Tensor) -> Tensor:
        """Merge the skip input into a tensor with the shape of ``x``."""
        return self.fuser(x, skip_features)

    def _identity_fuser(self, x: Tensor, skip: Tensor) -> Tensor:
        """Bypass the skip input entirely."""
        return x

    def _resample_skip(self, x: Tensor, skip: Tensor) -> Tensor:
        """Resize spatial axes while preserving the original vector or map rank."""
        # Supply a singleton channel for vectors and omit align_corners for nearest and area.
        vector_ = self._tensor_ndim == 2
        resized_: Tensor = interpolate(
            skip.unsqueeze(1) if vector_ else skip,
            size=x.shape[1:] if vector_ else x.shape[2:],
            mode=self._mode,
            align_corners=None if self._mode in ("nearest", "nearest-exact", "area") else True,
        )
        return resized_.squeeze(1) if vector_ else resized_

    def _feature_add_fuser(self, x: Tensor, skip: Tensor) -> Tensor:
        """Add each resized skip feature to the matching main feature."""
        # A skip pairs observations one to one. Vectors may differ in length.
        if x.ndim != self._tensor_ndim or skip.ndim != self._tensor_ndim:
            raise ValueError(f"Both inputs to feature_add must have rank {self._tensor_ndim}.")
        if not torch.jit.is_tracing():
            if x.shape[0] != skip.shape[0]:
                raise ValueError("Both inputs to feature_add must have the same batch size.")
            if self._tensor_ndim != 2 and x.shape[1] != skip.shape[1]:
                raise ValueError("Both maps for feature_add must have the same channel count.")
        return x + self._resample_skip(x, skip)

    def _channel_concat_fuser(self, x: Tensor, skip: Tensor) -> Tensor:
        """Project the concatenated channels back to the main input width."""
        output_: Tensor = self.proj(torch.cat((x, self._resample_skip(x, skip)), dim=1))
        return output_

    def _attention_fuser(self, x: Tensor, skip: Tensor) -> Tensor:
        """Attend to skip features with one query per spatial position."""
        # Flatten only the grid so that images and volumes use the same sequence layout.
        if self._resample_before_attention:
            skip = self._resample_skip(x, skip)
        queries_ = x.flatten(2).permute(2, 0, 1)
        keys_ = skip.flatten(2).permute(2, 0, 1)
        features_: Tensor
        features_, _ = self._attention_fusion_multihead(queries_, keys_, keys_)
        return features_.permute(1, 2, 0).reshape_as(x)
