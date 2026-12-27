"""Build linear layers, sequential stacks and residual projections."""

import dataclasses
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from pyTorchAutoForge.model_building.factories.block_factories import (
    _Activation_factory,
    _Initialize_weights,
    _Regularizer_factory,
    activ_types,
    init_methods,
    regularizer_types,
)


@dataclass
class FullyConnectedBlockConfig:
    """Choose input and output widths, activation and regularization for one block."""

    in_features: int
    out_features: int
    activ_type: activ_types = "sigmoid"
    regularizer_type: regularizer_types = "none"
    regularizer_param: float | int = 0.0
    prelu_params: Literal["all", "unique"] = "unique"
    init_method: init_methods | None = "xavier_normal"
    inplace: bool = True


class FullyConnectedBlock(nn.Module):
    """Apply a linear transformation, activation and optional regularization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activ_type: activ_types = "sigmoid",
        regularizer_type: regularizer_types = "none",
        regularizer_param: float | int = 0.0,
        prelu_params: Literal["all", "unique"] = "unique",
        init_method: init_methods | None = "xavier_normal",
        *,
        inplace: bool = True,
    ) -> None:
        """Build the layers with the same activation and initialization options as a convolution."""
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Preserve the linear layer's checkpoint keys and the per-feature PReLU option.
        self.linear = nn.Linear(in_features, out_features)
        self.activ = _Activation_factory(activ_type, out_features, prelu_params, inplace=inplace)
        self.regularizer = _Regularizer_factory(0, regularizer_type, out_features, regularizer_param)
        _Initialize_weights(self.linear, init_method)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Regularize the activated features."""
        result_: torch.Tensor = self.regularizer(self.activ(self.linear(x)))
        return result_


# %% FullyConnectedStack modules
class FullyConnectedStack(nn.Module):
    """Apply linear blocks in the order they were configured or appended."""

    def __init__(self, block_configs: list[FullyConnectedBlockConfig] | None = None) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()

        if block_configs is not None:
            for cfg_ in block_configs:
                self.add_block(cfg_)

    def add_block(self, block_cfg: FullyConnectedBlockConfig) -> None:
        """
        Adds a fully connected block to the block stack.

        Args:
            block_cfg (FullyConnectedBlockConfig): A configuration object containing parameters
            to create a FullyConnectedBlock.
        """

        # Forward the stack's initialization choice to the block constructor.
        settings_ = dataclasses.asdict(block_cfg)
        settings_["init_method"] = settings_.pop("init_method")
        self.blocks.append(FullyConnectedBlock(**settings_))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the configured blocks in order."""
        for block_ in self.blocks:
            x = block_(x)
        return x


class FullyConnectedResidualStack(FullyConnectedStack):
    """Add input features to corresponding outputs of a stack of linear blocks.

    Args:
        input_skip_indices: Zero-based input features to copy for each sample.
        output_skip_indices: A distinct output column for every selected input.
        block_configs: Optional blocks in forward order. Use `add_block` to append.

    Raises:
        TypeError: An index list contains noninteger entries.
        ValueError: The indices do not define valid input and output pairs.
    """

    input_skip_indices: torch.Tensor
    output_skip_indices: torch.Tensor

    def __init__(
        self,
        input_skip_indices: list[int],
        output_skip_indices: list[int],
        block_configs: list[FullyConnectedBlockConfig] | None = None,
    ) -> None:
        # Validate pairs before broadcasting can repeat a single skip unintentionally.
        for name_, indices_ in (("input", input_skip_indices), ("output", output_skip_indices)):
            if not isinstance(indices_, list) or not all(type(index_) is int for index_ in indices_):
                raise TypeError(f"{name_}_skip_indices must be a list of integers.")
            if not indices_ or min(indices_) < 0:
                raise ValueError(f"{name_}_skip_indices must contain nonnegative feature indices.")
        if len(input_skip_indices) != len(output_skip_indices):
            raise ValueError("Specify one output skip index per input skip index.")
        if len(set(output_skip_indices)) != len(output_skip_indices):
            raise ValueError("Output skip indices must be distinct.")

        # Store the required widths before moving buffers to an accelerator.
        # Reading the indices back on every forward would synchronize the device.
        self._required_input_width = max(input_skip_indices) + 1
        self._required_output_width = max(output_skip_indices) + 1
        super().__init__(block_configs)
        if block_configs is not None:
            self._check_skip_widths()

        # Retain the checkpoint keys and move indices with the model.
        self.register_buffer("input_skip_indices", torch.tensor(input_skip_indices))
        self.register_buffer("output_skip_indices", torch.tensor(output_skip_indices))

    def _check_skip_widths(self) -> None:
        """Allow narrow hidden layers while checking both ends of a completed stack."""
        if not self.blocks:
            raise ValueError("Add at least one block before applying residual connections.")
        if self._required_input_width > self.blocks[0].in_features:
            raise ValueError("An input skip index exceeds the input width.")
        if self._required_output_width > self.blocks[-1].out_features:
            raise ValueError("An output skip index exceeds the output width.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add each input to its designated output, keeping rows independent."""
        # Appending a block can change the output width after construction.
        self._check_skip_widths()

        # Select input columns before a possible in-place activation.
        residual_ = torch.index_select(x, 1, self.input_skip_indices)
        output_ = super().forward(x)
        updated_ = torch.index_select(output_, 1, self.output_skip_indices) + residual_
        return output_.index_copy(1, self.output_skip_indices, updated_)
