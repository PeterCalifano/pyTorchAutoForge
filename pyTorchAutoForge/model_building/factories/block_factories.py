"""Build the layers used by convolutional and fully connected blocks."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from math import gcd
from typing import Literal, TypeAlias, cast

# Import torch before its submodules so concurrent first imports finish in order.
from torch import Tensor, nn

from pyTorchAutoForge.model_building._validation import _Require_positive_int


class ActivationType(Enum):
    """Choose a PyTorch activation using the original block configuration strings.

    ``SILU`` uses the Swish function with beta equal to one. ``IDENTITY`` leaves
    the input unchanged. The block selects the slope count for ``PRELU``.
    """

    IDENTITY = "none"
    RELU = "relu"
    RELU6 = "relu6"
    LEAKY_RELU = "leakyrelu"
    SILU = "swish"
    HARDSWISH = "hardswish"
    GELU = "gelu"
    PRELU = "prelu"
    ELU = "elu"
    SELU = "selu"
    SOFTPLUS = "softplus"
    SIGMOID = "sigmoid"
    TANH = "tanh"


class NormalizationLayerType(Enum):
    """Normalization choices for linear and convolutional blocks."""

    NONE = "none"
    BATCH = "batchnorm"
    GROUP = "groupnorm"
    LAYER = "layernorm"
    INSTANCE = "instancenorm"


# Keep the original string settings usable by network templates and YAML callers.
activ_types: TypeAlias = (
    ActivationType
    | Literal[
        "prelu",
        "leakyrelu",
        "relu",
        "relu6",
        "elu",
        "selu",
        "gelu",
        "swish",
        "hardswish",
        "softplus",
        "sigmoid",
        "tanh",
        "none",
    ]
)
regularizer_types: TypeAlias = (
    NormalizationLayerType
    | Literal[
        "dropout",
        "batchnorm",
        "groupnorm",
        "layernorm",
        "instancenorm",
        "none",
    ]
)
pooling_types_1d: TypeAlias = Literal[
    "MaxPool1d",
    "AvgPool1d",
    "AdaptiveMaxPool1d",
    "AdaptiveAvgPool1d",
    "none",
]
pooling_types_2d: TypeAlias = Literal[
    "MaxPool2d",
    "AvgPool2d",
    "AdaptiveMaxPool2d",
    "AdaptiveAvgPool2d",
    "none",
]
pooling_types_3d: TypeAlias = Literal[
    "MaxPool3d",
    "AvgPool3d",
    "AdaptiveMaxPool3d",
    "AdaptiveAvgPool3d",
    "none",
]
pooling_types: TypeAlias = pooling_types_1d | pooling_types_2d | pooling_types_3d
init_methods: TypeAlias = Literal[
    "xavier_uniform",
    "kaiming_uniform",
    "xavier_normal",
    "kaiming_normal",
    "orthogonal",
    "identity",
    "zero",
    "default",
]


def _Initialize_weights(
    layer: nn.Linear | nn.Conv1d | nn.Conv2d | nn.Conv3d,
    method: init_methods | None,
) -> None:
    """Apply one initialization rule to convolutional and linear layers.

    Args:
        layer: PyTorch layer with weights and an optional bias.
        method: Initialization name. ``"default"`` keeps the weight and zeros the
            bias as in the original blocks. ``None`` keeps both PyTorch initial values.

    Raises:
        ValueError: If the initialization method is unknown.
    """
    if method is None:
        return

    # A grouped convolution needs a separate identity filter in each group.
    match method.lower():
        case "identity":
            # Supply the signatures missing from PyTorch's initialization functions.
            if isinstance(layer, nn.Linear):
                identity_: Callable[[Tensor], Tensor] = nn.init.eye_
                identity_(layer.weight)
            else:
                dirac_: Callable[[Tensor, int], Tensor] = nn.init.dirac_
                dirac_(layer.weight, layer.groups)
        case "xavier_uniform":
            nn.init.xavier_uniform_(layer.weight)
        case "kaiming_uniform":
            nn.init.kaiming_uniform_(layer.weight)
        case "xavier_normal":
            nn.init.xavier_normal_(layer.weight)
        case "kaiming_normal":
            nn.init.kaiming_normal_(layer.weight)
        case "orthogonal":
            nn.init.orthogonal_(layer.weight)
        case "zero":
            nn.init.zeros_(layer.weight)
        case "default":
            pass
        case _:
            raise ValueError(f"Unsupported initialization method: {method}")

    # Keep bias initialization independent of the weight distribution.
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def _Activation_factory(
    activ_type: activ_types,
    out_channels: int,
    prelu_params: Literal["all", "unique"],
    *,
    inplace: bool = True,
) -> nn.Module:
    """Build the activation for one convolutional or linear output.

    Args:
        activ_type: Activation name or enum member.
        out_channels: Number of channels or output features.
        prelu_params: Use ``"all"`` for one slope per channel, ``"unique"`` for a shared slope.
        inplace: Allow activations that support it to overwrite their input.

    Returns:
        The selected activation, or an identity for a linear output.

    Raises:
        ValueError: If the activation or PReLU slope setting is unknown.
        TypeError: If ``inplace`` is not a Boolean.
    """
    if not isinstance(inplace, bool):
        raise TypeError("inplace must be a bool.")

    # Resolve textual settings once, then use the same constructors for typed callers.
    if not isinstance(activ_type, ActivationType):
        activ_type = ActivationType(activ_type.lower())
    match activ_type:
        case ActivationType.PRELU:
            if prelu_params not in ("all", "unique"):
                raise ValueError("prelu_params must be 'all' or 'unique'.")
            return nn.PReLU(out_channels if prelu_params == "all" else 1)
        case ActivationType.LEAKY_RELU:
            return nn.LeakyReLU(negative_slope=0.01, inplace=inplace)
        case ActivationType.RELU:
            return nn.ReLU(inplace=inplace)
        case ActivationType.RELU6:
            return nn.ReLU6(inplace=inplace)
        case ActivationType.ELU:
            return nn.ELU(inplace=inplace)
        case ActivationType.SELU:
            return nn.SELU(inplace=inplace)
        case ActivationType.GELU:
            return nn.GELU()
        case ActivationType.SILU:
            return nn.SiLU(inplace=inplace)
        case ActivationType.HARDSWISH:
            return nn.Hardswish(inplace=inplace)
        case ActivationType.SOFTPLUS:
            return nn.Softplus()
        case ActivationType.SIGMOID:
            return nn.Sigmoid()
        case ActivationType.TANH:
            return nn.Tanh()
        case ActivationType.IDENTITY:
            return nn.Identity()


# The pooling layers share a constructor within each family, across dimensions.
_POOLING: dict[str, Callable[..., nn.Module]] = {
    "maxpool1d": nn.MaxPool1d,
    "avgpool1d": nn.AvgPool1d,
    "maxpool2d": nn.MaxPool2d,
    "avgpool2d": nn.AvgPool2d,
    "maxpool3d": nn.MaxPool3d,
    "avgpool3d": nn.AvgPool3d,
    "adaptivemaxpool1d": nn.AdaptiveMaxPool1d,
    "adaptiveavgpool1d": nn.AdaptiveAvgPool1d,
    "adaptivemaxpool2d": nn.AdaptiveMaxPool2d,
    "adaptiveavgpool2d": nn.AdaptiveAvgPool2d,
    "adaptivemaxpool3d": nn.AdaptiveMaxPool3d,
    "adaptiveavgpool3d": nn.AdaptiveAvgPool3d,
}


def _Pooling_factory(
    pool_type: pooling_types,
    kernel_size: int | tuple[int, ...],
    output_size: int | tuple[int | None, ...] | None = None,
) -> nn.Module:
    """Build a spatial pool using its kernel or an explicit adaptive output size."""
    name_ = pool_type.lower()
    if name_ == "none":
        return nn.Identity()
    if name_ not in _POOLING:
        raise ValueError(f"Unsupported pooling type: {pool_type}")

    # PyTorch uses the kernel as the stride for a non-overlapping pool.
    if name_.startswith("adaptive"):
        if output_size is None:
            raise ValueError("output_size is required for adaptive pooling.")
        return _POOLING[name_](output_size)
    return _POOLING[name_](kernel_size)


class _ChannelsFirstLayerNorm(nn.LayerNorm):
    """Apply PyTorch LayerNorm across channels at each spatial location."""

    def forward(self, input: Tensor) -> Tensor:
        """Move channels last for LayerNorm, then restore the convolution layout."""
        # Use a nonnegative axis so the ONNX exporter writes a valid Transpose permutation.
        last_ = input.dim() - 1
        return super().forward(input.movedim(1, last_)).movedim(last_, 1)


def _Build_group_norm(
    out_channels: int,
    num_groups: int,
    *,
    eps: float = 1e-5,
    affine: bool = True,
) -> nn.GroupNorm:
    """Check that every group has the same width, including on converted networks."""
    _Require_positive_int("GroupNorm group count", num_groups)
    if out_channels % num_groups:
        raise ValueError(
            f"out_channels ({out_channels}) must be divisible by group count ({num_groups})."
        )
    return nn.GroupNorm(num_groups, out_channels, eps=eps, affine=affine)


def Convert_batchnorm_to_groupnorm(model: nn.Module, num_groups: int = 32) -> nn.Module:
    """Replace BatchNorm2d layers for fine-tuning without batch statistics.

    Load any BatchNorm weights first. The conversion retains each layer's
    scale, bias, epsilon and training mode. GroupNorm has no running statistics.

    Args:
        model: Model whose child layers to replace in place.
        num_groups: Requested group count. Each layer uses the greatest common
            divisor of this count and its channel count.

    Returns:
        The input model, or a new GroupNorm if the root itself was BatchNorm2d.

    Raises:
        TypeError: The requested group count is not an integer.
        ValueError: The requested group count is not positive.
    """
    _Require_positive_int("num_groups", num_groups)

    # Visit every path, including references to layers shared by several branches.
    replacements_: dict[nn.Module, nn.GroupNorm] = {}
    for path_, layer_ in model.named_modules(remove_duplicate=False):
        if not isinstance(layer_, nn.BatchNorm2d):
            continue
        if layer_ not in replacements_:
            groups_ = gcd(num_groups, layer_.num_features)
            norm_ = _Build_group_norm(
                layer_.num_features, groups_, eps=layer_.eps, affine=layer_.affine,
            )

            # Reuse parameters so optimizers, frozen flags, device and dtype stay valid.
            if layer_.affine:
                norm_.weight = layer_.weight
                norm_.bias = layer_.bias
            replacements_[layer_] = norm_.train(layer_.training)

        # A root layer has no parent on which to set an attribute.
        if not path_:
            return replacements_[layer_]
        parent_, _, name_ = path_.rpartition(".")
        setattr(model.get_submodule(parent_), name_, replacements_[layer_])
    return model


def _Regularizer_factory(
    num_spatial_dims: int,
    regularizer_type: regularizer_types,
    out_channels: int,
    regularizer_param: float | int | None = None,
) -> nn.Module:
    """Build one normalization or dropout layer for an output.

    Args:
        num_spatial_dims: Number of spatial dimensions, or zero for a linear layer.
        regularizer_type: Layer name or normalization enum member.
        out_channels: Number of output channels or features.
        regularizer_param: Dropout probability or GroupNorm group count.

    Returns:
        The requested layer or an identity for ``"none"``.

    Raises:
        ValueError: If the name, probability or channel grouping is invalid.
        TypeError: If a GroupNorm group count is not an integer.
    """
    name_ = (
        regularizer_type.value
        if isinstance(regularizer_type, NormalizationLayerType)
        else regularizer_type.lower()
    )
    if name_ == "none":
        return nn.Identity()

    # Each group must receive an equal integral number of channels. Validate
    # here for every block, including each width in an inverted residual.
    if name_ == "groupnorm":
        if regularizer_param is None:
            raise ValueError("GroupNorm requires a positive integer group count.")
        return _Build_group_norm(out_channels, cast(int, regularizer_param))
    if name_ == "layernorm":
        return (
            _ChannelsFirstLayerNorm(out_channels)
            if num_spatial_dims
            else nn.LayerNorm(out_channels)
        )

    # A linear output has no spatial axis on which to compute instance statistics.
    if num_spatial_dims == 0:
        if name_ == "instancenorm":
            raise ValueError("InstanceNorm needs a spatial dimension. Use LayerNorm for features.")
        num_spatial_dims = 1  # BatchNorm1d and ordinary dropout both support (batch, features).
    if num_spatial_dims not in (1, 2, 3):
        raise ValueError(f"Expected 0 to 3 spatial dimensions, got {num_spatial_dims}.")
    if name_ == "batchnorm":
        return (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)[num_spatial_dims - 1](out_channels)
    if name_ == "instancenorm":
        return (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)[num_spatial_dims - 1](
            out_channels, affine=True
        )
    if name_ == "dropout":
        if regularizer_param is None or not 0 < regularizer_param < 1:
            raise ValueError("Dropout requires a rate in (0, 1).")
        return (nn.Dropout, nn.Dropout2d, nn.Dropout3d)[num_spatial_dims - 1](regularizer_param)
    raise ValueError(f"Unsupported regularizer: {regularizer_type}")
