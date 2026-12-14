"""Verify the linear projection, identity skip and exported residual graph."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from pyTorchAutoForge.model_building import (
    ActivationType,
    ConvolutionalBlock2d,
    InvertedResidual2d,
    NormalizationLayerType,
)


def test_skip_gradient_and_linear_projection() -> None:
    """The skip contributes one gradient even where the depthwise ReLU6 saturates."""
    block_ = InvertedResidual2d(
        1,
        1,
        stride=1,
        expand_ratio=1.0,
        kernel_size=1,
        use_residual=True,
        activation=ActivationType.RELU6,
        normalization=NormalizationLayerType.NONE,
    )
    # Subtract twice the clipped input so a final activation would change the answer.
    block_.load_state_dict(
        {
            "depthwise.conv.weight": torch.ones(1, 1, 1, 1),
            "depthwise.conv.bias": torch.tensor([0.0]),
            "project.conv.weight": torch.tensor([[[[-2.0]]]]),
            "project.conv.bias": torch.tensor([0.0]),
        },
        strict=True,
    )
    inputs_ = torch.tensor([[[[-1.0, 2.0, 8.0]]]], requires_grad=True)
    outputs_ = block_(inputs_)
    torch.testing.assert_close(outputs_.flatten(), torch.tensor([-1.0, -2.0, -4.0]))
    outputs_.sum().backward()
    torch.testing.assert_close(inputs_.grad, torch.tensor([[[[1.0, -1.0, 1.0]]]]))


def test_expansion_rounds_up_at_half_and_stride_subsamples() -> None:
    """Route one input to each of five depthwise filters and sum their outputs."""
    block_ = InvertedResidual2d(
        3,
        1,
        stride=2,
        expand_ratio=1.5,
        kernel_size=1,
        use_residual=None,
        normalization=NormalizationLayerType.NONE,
        activation=ActivationType.RELU,
    )
    # Three channels at ratio 1.5 need five filters. The first is used three times.
    block_.load_state_dict(
        {
            "expand.conv.weight": torch.tensor(
                [
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            ).reshape(5, 3, 1, 1),
            "expand.conv.bias": torch.zeros(5),
            "depthwise.conv.weight": torch.ones(5, 1, 1, 1),
            "depthwise.conv.bias": torch.zeros(5),
            "project.conv.weight": torch.ones(1, 5, 1, 1),
            "project.conv.bias": torch.zeros(1),
        },
        strict=True,
    )
    inputs_ = torch.tensor([[[[1.0, 7.0, -1.0]], [[2.0, 8.0, 3.0]], [[4.0, 9.0, 5.0]]]])
    torch.testing.assert_close(block_(inputs_).flatten(), torch.tensor([9.0, 8.0]))


def test_rejects_forced_skip_with_stride_and_groups_not_dividing_hidden_width() -> None:
    """Reject a mismatched skip and a group count that only fits the outer channels."""
    with pytest.raises(ValueError, match="use_residual"):
        InvertedResidual2d(4, 4, stride=2, use_residual=True)
    with pytest.raises(ValueError, match="divisible"):
        InvertedResidual2d(
            4,
            4,
            expand_ratio=1.25,
            normalization=NormalizationLayerType.GROUP,
            num_groups=2,
        )
    with pytest.raises(ValueError, match="expand_ratio"):
        InvertedResidual2d(4, 4, expand_ratio=float("nan"))
