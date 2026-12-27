"""Build convolutional and fully connected networks from block configurations."""

import warnings
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import nn

from pyTorchAutoForge.model_building._validation import _Require_int, _Require_positive_int
from pyTorchAutoForge.model_building.convolutionalBlocks import (
    ConvolutionalBlock2d,
    FeatureMapFuser,
    fuser_type,
)
from pyTorchAutoForge.model_building.factories.block_factories import (
    ActivationType,
    activ_types,
    init_methods,
    pooling_types,
    regularizer_types,
)
from pyTorchAutoForge.model_building.fullyConnectedBlocks import (
    FullyConnectedBlockConfig,
    FullyConnectedStack,
)
from pyTorchAutoForge.setup import BaseConfigClass

# Activations whose layers start from Kaiming normal when init_method is "default".
_KAIMING_ACTIVATIONS = frozenset({"relu", "relu6", "leakyrelu", "prelu", "elu", "selu"})


class AutoForgeModule(nn.Module):
    """Give a template model a display name. Use SaveModel and LoadModel for files."""

    def __init__(self, module_name: str | None = None) -> None:
        """Use the class name unless the caller supplies a model name."""
        super().__init__()
        self.module_name = type(self).__name__ if module_name is None else module_name


@dataclass
class TemplateNetBaseConfig(BaseConfigClass):
    """Set the widths, regularization and initialization of a template model."""

    model_name: str = "template_network"

    # Architecture design
    regularizer_type: regularizer_types = "none"
    regularizer_param: int | float = 0.0

    out_channels_sizes: list[int] | None = None

    # Weights initialization method
    init_method: init_methods = "default"

    # Additional features
    mc_dropout_samples: int = 1  # Set >1 if building using ensemble wrapper

    def _select_default_init(self, activation: activ_types) -> None:
        """Use Kaiming normal for ReLU and ELU variants when init_method is "default"."""
        name_ = activation.value if isinstance(activation, ActivationType) else activation
        if name_ in _KAIMING_ACTIVATIONS and self.init_method == "default":
            self.init_method = "kaiming_normal"


@dataclass
class TemplateConvNetConfig(TemplateNetBaseConfig):
    """Apply the same convolution settings to each block in a network."""

    pool_type: pooling_types = "MaxPool2d"
    activ_type: activ_types = "prelu"
    conv_stride: int | tuple[int, int] = 1
    conv_padding: int | tuple[int, int] | Literal["same"] = 0
    conv_dilation: int | tuple[int, int] = 1
    prelu_params: Literal["all", "unique"] = "unique"

    # Nominal size of input tensor. Optional to verify design can work
    reference_input_size: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        self._select_default_init(self.activ_type)


@dataclass
class TemplateConvNet2dConfig(TemplateConvNetConfig):
    """Pair each output width with a kernel size and an optional pooling size."""

    save_intermediate_features: bool = False

    kernel_sizes: list[int] | None = None
    pool_kernel_sizes: list[int] | int | None = None
    in_channels: int = 3  # Default is 3

    # Project the final channels before the optional linear regression head.
    head_channels: int | None = None
    head_out_features: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()

        # Require a 2D pool or none, then one kernel, pool size and width per block.
        if not self.pool_type.endswith("2d") and self.pool_type != "none":
            raise ValueError(
                "TemplateConvNet2dConfig: pool_type must be 'MaxPool2d', 'AvgPool2d', "
                f"'AdaptiveMaxPool2d', 'AdaptiveAvgPool2d' or 'none'. Found {self.pool_type}."
            )
        if self.kernel_sizes is None:
            raise ValueError(
                "TemplateConvNet2dConfig: 'kernel_sizes' cannot be None")
        if self.pool_kernel_sizes is None and self.pool_type != "none":
            raise ValueError(
                "TemplateConvNet2dConfig: 'pool_kernel_sizes' cannot be None")
        if self.out_channels_sizes is None:
            raise ValueError(
                "TemplateConvNet2dConfig: 'out_channels_sizes' cannot be None")

        if len(self.kernel_sizes) != len(self.out_channels_sizes):
            raise ValueError(
                "TemplateConvNet2dConfig: 'kernel_sizes' and 'out_channels_sizes' must have "
                "the same length"
            )
        if isinstance(self.pool_kernel_sizes, list):
            if len(self.kernel_sizes) != len(self.pool_kernel_sizes):
                raise ValueError(
                    "TemplateConvNet2dConfig: 'kernel_sizes' and 'pool_kernel_sizes' must have "
                    "the same length. Alternatively, pool_kernel_sizes must be scalar integer."
                )

        # Give each block one pool size, including a placeholder for an identity pool.
        if self.pool_kernel_sizes is None:
            self.pool_kernel_sizes = [1] * len(self.kernel_sizes)
        elif isinstance(self.pool_kernel_sizes, int):
            self.pool_kernel_sizes = [self.pool_kernel_sizes] * len(self.kernel_sizes)


@dataclass
class TemplateConvNetFeatureFuser2dConfig(TemplateConvNet2dConfig):
    """Select the blocks that merge a skip feature map before convolution."""

    skip_channels: list[int] = field(default_factory=list)
    fusion_block_indices: list[int] = field(default_factory=list)
    fuser_types: list[fuser_type] = field(default_factory=list)
    num_heads: list[int] = field(default_factory=lambda: [1])

    def __post_init__(self) -> None:
        super().__post_init__()

        # Bind each merge to one existing convolution and one skip feature map.
        count_ = len(self.fusion_block_indices)
        if count_ == 0 or len(self.skip_channels) != count_:
            raise ValueError("Provide a skip channel count for each fusion_block_indices.")
        for index_ in self.fusion_block_indices:
            _Require_int("fusion_block_indices", index_)
        if len(set(self.fusion_block_indices)) != count_ or any(
            index_ < 0 or index_ >= len(self.kernel_sizes or [])
            for index_ in self.fusion_block_indices
        ):
            raise ValueError("Each fusion_block_indices must identify a distinct convolution.")

        # Accept a shared choice or a separate value at each merge.
        if len(self.fuser_types) == 1:
            self.fuser_types = self.fuser_types * count_
        if len(self.num_heads) == 1:
            self.num_heads = self.num_heads * count_
        if len(self.fuser_types) != count_ or len(self.num_heads) != count_:
            raise ValueError("Specify one merge type and attention head count per merge.")


@dataclass
class TemplateFullyConnectedNetConfig(TemplateNetBaseConfig):
    """Describe the combined input width, hidden layers and output width."""

    # Architecture definition
    in_features: int | None = None
    out_features: int | None = None

    activ_type: activ_types = "prelu"

    prelu_params: Literal["all", "unique"] = "unique"

    def __post_init__(self) -> None:
        if self.out_channels_sizes is None:
            raise ValueError(
                "TemplateFullyConnectedNetConfig: 'out_channels_sizes' cannot be None")
        if self.in_features is None:
            raise ValueError(
                "TemplateFullyConnectedNetConfig: 'in_features' cannot be None")
        if self.in_features <= 0:
            raise ValueError(
                "TemplateFullyConnectedNetConfig: 'in_features' must be a positive integer")

        if self.out_features is None:
            # Assume last layer is given by last entry of out_channels_sizes
            if not self.out_channels_sizes:
                raise ValueError("Set out_features when there are no hidden layers.")
            self.out_features = self.out_channels_sizes[-1]
            warnings.warn(
                "TemplateFullyConnectedNetConfig: 'out_features' is None. Using the last "
                f"value of 'out_channels_sizes': {self.out_features}.",
                UserWarning,
                stacklevel=2,
            )

        if self.mc_dropout_samples > 1 and (
            self.regularizer_param == 0.0 or self.regularizer_type != "dropout"
        ):
            raise ValueError("Dropout ensembles require regularizer_type='dropout' and "
                             "a nonzero dropout probability in regularizer_param.")

        self._select_default_init(self.activ_type)


class MonteCarloDropout(AutoForgeModule):
    """Average Monte Carlo dropout predictions without changing BatchNorm statistics.

    Args:
        model: Network returning a tensor for each input.
        num_samples: Number of predictions per evaluation input.
        enabled: Set to false for an ordinary evaluation pass.
    """

    def __init__(
        self, model: nn.Module, num_samples: int = 20, enabled: bool = True,
    ) -> None:
        """Check the sample count before running a potentially expensive network."""
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("model must be an instance of nn.Module.")
        _Require_positive_int("num_samples", num_samples)
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool.")

        # Keep the same module path so existing state dictionaries load directly.
        self.base_model = model
        self.num_samples = num_samples
        self.enabled = enabled
        self.last_mean: torch.Tensor | None = None
        self.last_median: torch.Tensor | None = None
        self.last_variance: torch.Tensor | None = None

    def get_last_stats(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the last mean, median and sample variance, detached from autograd.

        Raises:
            ValueError: No forward pass has completed.
        """
        if self.last_mean is None or self.last_median is None or self.last_variance is None:
            raise ValueError("Run a forward pass before reading dropout statistics.")
        return self.last_mean, self.last_median, self.last_variance

    def forward(self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Return a single training prediction or the per-sample mean during evaluation."""
        if self.training or not self.enabled:
            # Respect frozen layers and keep the training graph out of saved diagnostics.
            output_: torch.Tensor = self.base_model(x)
            self.last_mean = output_.detach()
            self.last_median = self.last_mean
            self.last_variance = torch.zeros_like(output_)
            return output_

        # Enable only registered dropout layers that the caller had in evaluation mode.
        dropouts_ = [
            module_ for module_ in self.base_model.modules()
            if isinstance(module_, nn.modules.dropout._DropoutNd) and not module_.training
        ]
        try:
            for module_ in dropouts_:
                module_.train()

            # Stack predictions on a separate axis for images, vectors and paired inputs.
            with torch.no_grad():
                predictions_ = torch.stack([self.base_model(x) for _ in range(self.num_samples)])
        finally:
            for module_ in dropouts_:
                module_.eval()

        # Use the sample variance when defined and zero for one prediction.
        self.last_mean = predictions_.mean(dim=0)
        self.last_median = predictions_.median(dim=0).values
        self.last_variance = predictions_.var(dim=0, unbiased=self.num_samples > 1)
        return self.last_mean


class _ConvolutionalTemplate2d(AutoForgeModule):
    """Build the same convolution blocks and output layers with or without skip inputs."""

    def __init__(self, cfg: TemplateConvNet2dConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.out_channels_sizes is None or cfg.kernel_sizes is None:
            raise ValueError("Set out_channels_sizes and kernel_sizes for every block.")
        if not isinstance(cfg.pool_kernel_sizes, list):
            raise ValueError("Expected one pooling size per block.")
        self.out_channels_sizes = cfg.out_channels_sizes
        self.num_blocks = len(cfg.kernel_sizes)

        # Keep one group of settings for each block, with matching checkpoint indices.
        self.blocks = nn.ModuleList()
        in_channels_ = cfg.in_channels
        for width_, kernel_, pool_ in zip(
            self.out_channels_sizes, cfg.kernel_sizes, cfg.pool_kernel_sizes, strict=True
        ):
            self.blocks.append(ConvolutionalBlock2d(
                in_channels=in_channels_,
                out_channels=width_,
                kernel_size=kernel_,
                pool_kernel_size=pool_,
                output_size=pool_,
                pool_type=cfg.pool_type,
                activ_type=cfg.activ_type,
                regularizer_type=cfg.regularizer_type,
                regularizer_param=cfg.regularizer_param,
                conv_stride=cfg.conv_stride,
                conv_padding=cfg.conv_padding,
                conv_dilation=cfg.conv_dilation,
                init_method=cfg.init_method,
                prelu_params=cfg.prelu_params,
            ))
            in_channels_ = width_

        # Match the linear input to the channels after the optional 1 by 1 projection.
        self.head = nn.Sequential()
        if cfg.head_out_features is not None:
            if cfg.head_channels is None:
                cfg.head_channels = in_channels_
            projected_ = cfg.head_channels
            if projected_ != in_channels_:
                self.head.append(nn.Conv2d(in_channels_, projected_, 1))
            self.head.append(nn.AdaptiveAvgPool2d((1, 1)))
            self.head.append(nn.Flatten())
            self.head.append(nn.Linear(projected_, cfg.head_out_features))

    def _forward_blocks(
        self, x: torch.Tensor, skips: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Collect features before the optional projection and global pooling."""
        features_: list[torch.Tensor] = []
        for index_, block_ in enumerate(self.blocks):
            x = block_(x) if skips is None else block_(x, skips[index_])
            if self.cfg.save_intermediate_features:
                features_.append(x)
        return self.head(x), features_


class TemplateConvNet2d(_ConvolutionalTemplate2d):
    """Apply a stack of 2D convolutions and an optional linear output layer.

    Args:
        cfg: Channel counts, convolution, activation, normalization and pooling settings.

    Example:
        >>> cfg = TemplateConvNet2dConfig(
        ...     kernel_sizes=[3, 3], pool_kernel_sizes=2, out_channels_sizes=[16, 32]
        ... )
        >>> model = TemplateConvNet2d(cfg)
        >>> out, features = model(torch.randn(1, 3, 64, 64))
        >>> tuple(out.shape)
        (1, 32, 14, 14)
    """

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return the output and, when requested, one feature map per convolution."""
        return self._forward_blocks(x)


class FeatureMapFuserConv2dBlock(nn.Module):
    """Merge a skip feature map before applying a convolutional block."""

    def __init__(self, fuser_module: FeatureMapFuser, conv2d_block: ConvolutionalBlock2d) -> None:
        super().__init__()
        self.fuser = fuser_module
        self.conv = conv2d_block

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Fuse both feature maps at the main input resolution."""
        result_: torch.Tensor = self.conv(self.fuser(x, skip))
        return result_


class TemplateConvNetFeatureFuser2d(_ConvolutionalTemplate2d):
    """Merge a list of skip inputs at the specified convolutional blocks."""

    def __init__(self, cfg: TemplateConvNetFeatureFuser2dConfig) -> None:
        """Attach each merge to the corresponding input of the shared convolution stack."""
        super().__init__(cfg)

        # Preserve block and skip indices even when only some layers use extra features.
        positions_ = {index_: pos_ for pos_, index_ in enumerate(cfg.fusion_block_indices)}
        for index_, block_ in enumerate(self.blocks):
            assert isinstance(block_, ConvolutionalBlock2d)
            pos_ = positions_.get(index_)
            if pos_ is None:
                fuser_ = FeatureMapFuser(4, "identity", block_.conv.in_channels)
            else:
                fuser_ = FeatureMapFuser(
                    tensor_ndim=4, fuser_type=cfg.fuser_types[pos_],
                    in_channels=block_.conv.in_channels,
                    skip_channels=cfg.skip_channels[pos_],
                    num_heads=cfg.num_heads[pos_],
                )
            self.blocks[index_] = FeatureMapFuserConv2dBlock(fuser_, block_)

    def forward(
        self, x: tuple[torch.Tensor, list[torch.Tensor]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return the output and requested features for an image and one skip per block."""
        x_, skips_ = x
        if len(skips_) != self.num_blocks:
            raise ValueError("Supply one skip input per convolutional block.")
        return self._forward_blocks(x_, skips_)


class TemplateFullyConnectedNet(FullyConnectedStack, AutoForgeModule):
    """Configure a fully connected stack with a linear output and optional skip features."""

    def __init__(self, cfg: TemplateFullyConnectedNetConfig) -> None:
        """Use the configured activation and regularizer on the hidden layers only."""
        if cfg.in_features is None or cfg.out_features is None or cfg.out_channels_sizes is None:
            raise ValueError("Set the input, hidden and output sizes of the fully connected network.")

        # Keep each layer under blocks.N, including the final unactivated projection.
        in_channels_ = cfg.in_features
        blocks_ = []
        for width_ in cfg.out_channels_sizes:
            blocks_.append(FullyConnectedBlockConfig(
                in_channels_, width_, activ_type=cfg.activ_type,
                regularizer_type=cfg.regularizer_type, regularizer_param=cfg.regularizer_param,
                init_method=cfg.init_method, prelu_params=cfg.prelu_params,
            ))
            in_channels_ = width_
        blocks_.append(FullyConnectedBlockConfig(
            in_channels_, cfg.out_features, activ_type="none",
            regularizer_type="none", init_method=cfg.init_method,
        ))
        super().__init__(blocks_)
        self.cfg = cfg

    def forward(
        self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor]
    ) -> torch.Tensor:
        """Apply the stack to one input or to two matrices with corresponding samples.

        Args:
            x: A tensor, or a pair of matrices with shapes (batch, features) and
                (batch, skip features). Accept the list returned by DataLoader as well
                as a tuple. Their combined width must equal in_features.

        Returns:
            One prediction per input sample.

        Raises:
            ValueError: If the two inputs have different batch sizes or the wrong width.
        """
        if isinstance(x, (tuple, list)):
            # PyTorch's default collation returns a list for a dataset's tuple.
            if len(x) != 2:
                raise ValueError("Supply the input and skip as a pair of matrices.")
            x_, skip_ = x
            if x_.ndim != 2 or skip_.ndim != 2:
                raise ValueError("Both inputs must have shape (batch, features).")
            if not torch.jit.is_tracing():
                if x_.shape[0] != skip_.shape[0]:
                    raise ValueError("The input and skip must have the same batch size.")
                if x_.shape[1] + skip_.shape[1] != self.cfg.in_features:
                    raise ValueError(f"Expected {self.cfg.in_features} combined input features.")
            x = torch.cat((x_, skip_), dim=-1)
        return super().forward(x)

    @classmethod
    def build_mc_dropout(cls, cfg: TemplateFullyConnectedNetConfig) -> MonteCarloDropout:
        """Repeat the same network with independent dropout masks during evaluation."""
        return MonteCarloDropout(cls(cfg), num_samples=cfg.mc_dropout_samples)


class NormalizeImg(nn.Module):
    def __init__(self, normaliz_factor: float = 255.0):
        super(NormalizeImg, self).__init__()

        # Register parameters as non-trainable (constant)
        self.register_buffer('normaliz_value',
                             torch.tensor(normaliz_factor))

    def forward(self, x):
        return x / self.normaliz_value  # [0, normaliz_value] -> [0, 1]

# Define the Denormalize layer
class DenormalizeImg(nn.Module):
    def __init__(self, normaliz_factor: float = 255.0):
        super(DenormalizeImg, self).__init__()

        # Register parameters as non-trainable (constant)
        self.register_buffer('normaliz_value', torch.tensor(normaliz_factor))

    def forward(self, x):
        return x * self.normaliz_value  # [0, 1] -> [0, normaliz_value]
