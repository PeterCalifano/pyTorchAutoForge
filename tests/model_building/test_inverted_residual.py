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
from tests.onnx_helpers import Cpu_session, Export_opset17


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


_DYNAMIC_AXES = {
    "image": {0: "batch", 2: "height", 3: "width"},
    "features": {0: "batch", 2: "out_height", 3: "out_width"},
}
_ORT_SHAPES = [(1, 9, 14), (3, 16, 16), (1, 7, 5), (3, 1, 1)]


def _Onnx_artifacts() -> dict[str, tuple[nn.Module, int]]:
    """Cover striding, groups, dilation, normalization and both residual paths."""
    conv_ = partial(
        ConvolutionalBlock2d,
        pool_type="none",
        conv_padding="same",
        norm_before_activation=True,
        inplace=False,
    )
    return {
        "batchnorm_stride": (
            conv_(3, 8, 3, conv_stride=2, regularizer_type="batchnorm", activ_type="relu"),
            3,
        ),
        # A non-square input exposes invalid ONNX Transpose axes around LayerNorm.
        "channel_layernorm": (
            conv_(3, 8, 1, regularizer_type="layernorm", activ_type="none"),
            3,
        ),
        "depthwise_groupnorm": (
            conv_(
                8,
                8,
                5,
                groups=8,
                regularizer_type="groupnorm",
                regularizer_param=4,
                activ_type=ActivationType.HARDSWISH,
            ),
            8,
        ),
        "dilated_prelu": (
            conv_(4, 6, 3, conv_dilation=2, activ_type="prelu", prelu_params="all"),
            4,
        ),
        "grouped_batchnorm": (
            conv_(4, 6, 3, groups=2, regularizer_type="batchnorm", activ_type=ActivationType.GELU),
            4,
        ),
        "residual_batchnorm": (
            InvertedResidual2d(8, 8, expand_ratio=4.0, activation=ActivationType.RELU6),
            8,
        ),
        "residual_leaky_relu": (
            InvertedResidual2d(
                6,
                6,
                expand_ratio=1.0,
                kernel_size=5,
                activation=ActivationType.LEAKY_RELU,
            ),
            6,
        ),
        "residual_stride_groupnorm": (
            InvertedResidual2d(
                8,
                16,
                stride=2,
                expand_ratio=2.5,
                normalization=NormalizationLayerType.GROUP,
                num_groups=4,
                activation=ActivationType.SILU,
            ),
            8,
        ),
    }


@pytest.mark.export
def test_onnx_matches_eager_on_dynamic_shapes(tmp_path: Path) -> None:
    """Compare every exported output with PyTorch across four independent input sizes."""
    onnx_ = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    generator_ = torch.Generator().manual_seed(32)
    for name_, (model_, channels_) in _Onnx_artifacts().items():
        model_.eval()
        path_ = Export_opset17(
            model_,
            torch.randn(2, channels_, 12, 10, generator=generator_),
            tmp_path / f"{name_}.onnx",
            (["image"], ["features"]),
            _DYNAMIC_AXES,
        )
        onnx_.checker.check_model(str(path_))

        # Require the declared names and a single feature tensor at every resolution.
        session_ = Cpu_session(path_)
        assert [output_.name for output_ in session_.get_outputs()] == ["features"]
        for batch_, height_, width_ in _ORT_SHAPES:
            inputs_ = torch.randn(batch_, channels_, height_, width_, generator=generator_)
            with torch.no_grad():
                eager_ = model_(inputs_).numpy()
            (actual_,) = session_.run(None, {"image": inputs_.numpy()})
            np.testing.assert_allclose(actual_, eager_, rtol=1e-5, atol=1e-5, err_msg=name_)
