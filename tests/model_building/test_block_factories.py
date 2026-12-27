"""Check the shared layer choices through the public convolution and linear blocks."""

from typing import cast

import pytest
import torch
from torch import nn

from pyTorchAutoForge.model_building import (
    ActivationType,
    Convert_batchnorm_to_groupnorm,
    ConvolutionalBlock2d,
)
from pyTorchAutoForge.model_building.fullyConnectedBlocks import (
    FullyConnectedBlock,
    FullyConnectedBlockConfig,
    FullyConnectedStack,
)


@pytest.mark.parametrize(
    ("activation", "expected"),
    [
        (ActivationType.HARDSWISH, [0.0, -1 / 3, 5 / 3, 8.0]),
        (ActivationType.RELU6, [0.0, 0.0, 2.0, 6.0]),
        (ActivationType.LEAKY_RELU, [-0.04, -0.01, 2.0, 8.0]),
    ],
)
def test_activation_matches_for_images_and_features(
    activation: ActivationType, expected: list[float],
) -> None:
    """Compare the two configuration formats at both bends and inside the curve."""
    features_ = torch.tensor([[-4.0, -1.0, 2.0, 8.0]])
    image_ = features_.reshape(1, 1, 2, 2)
    linear_ = FullyConnectedBlock(
        4, 4, activ_type=activation, init_method="identity", inplace=True,
    )
    conv_ = ConvolutionalBlock2d(
        1, 1, 1, pool_type="none", activ_type=activation.value,
        init_method="identity", inplace=False,
    )
    torch.testing.assert_close(linear_(features_).flatten(), torch.tensor(expected))
    torch.testing.assert_close(conv_(image_).flatten(), torch.tensor(expected))


def test_stack_uses_its_initializer_and_per_feature_slopes() -> None:
    """Apply two independent negative slopes to an identity projection."""
    stack_ = FullyConnectedStack([
        FullyConnectedBlockConfig(2, 2, activ_type="prelu", prelu_params="all", init_method="identity")
    ])
    with torch.no_grad():
        stack_.get_parameter("blocks.0.activ.weight").copy_(torch.tensor([0.25, 0.5]))
    inputs_ = torch.tensor([[-4.0, -4.0]], requires_grad=True)
    outputs_ = stack_(inputs_)
    torch.testing.assert_close(outputs_, torch.tensor([[-1.0, -2.0]]))
    outputs_.sum().backward()
    torch.testing.assert_close(inputs_.grad, torch.tensor([[0.25, 0.5]]))


def test_group_norm_uses_the_requested_channel_pairs() -> None:
    """Each pair has a different mean and a unit variance."""
    layer_ = FullyConnectedBlock(
        4, 4, activ_type="none", regularizer_type="groupnorm", regularizer_param=2,
        init_method="identity",
    )
    outputs_ = layer_(torch.tensor([[2.0, 4.0, 10.0, 8.0]]))
    torch.testing.assert_close(
        outputs_, torch.tensor([[-1.0, 1.0, 1.0, -1.0]]), atol=1e-5, rtol=0,
    )


@pytest.mark.parametrize("count", [True, 2.0, 1.5])
def test_group_norm_rejects_non_integer_groups(count: float) -> None:
    """Reject ambiguous counts even if integer conversion would divide the width."""
    with pytest.raises(TypeError, match="group count"):
        ConvolutionalBlock2d(4, 4, 1, regularizer_type="groupnorm", regularizer_param=count)


def test_block_reports_invalid_settings_at_construction() -> None:
    """Reject impossible probabilities, groups and activation options before training."""
    with pytest.raises(ValueError, match="Dropout"):
        FullyConnectedBlock(2, 2, regularizer_type="dropout", regularizer_param=1.1)
    with pytest.raises(ValueError, match="group count"):
        FullyConnectedBlock(2, 2, regularizer_type="groupnorm", regularizer_param=0)
    with pytest.raises(ValueError, match="prelu_params"):
        FullyConnectedBlock(2, 2, activ_type="prelu", prelu_params="pair")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="initialization"):
        FullyConnectedBlock(2, 2, init_method="invalid")  # type: ignore[arg-type]


def test_replacing_frozen_batch_norm_preserves_fine_tuning() -> None:
    """Keep the original affine parameters in an optimizer built before conversion."""
    norm_ = nn.BatchNorm2d(3, eps=1 / 3, dtype=torch.float64).eval()
    with torch.no_grad():
        norm_.weight.copy_(torch.tensor([2., 3., 4.]))
        norm_.bias.copy_(torch.tensor([10., 20., 30.]))
    norm_.weight.requires_grad_(False)
    optimizer_ = torch.optim.SGD(norm_.parameters(), lr=1.0)
    model_ = Convert_batchnorm_to_groupnorm(nn.Sequential(norm_).eval(), num_groups=32)

    # Each row has variance 2/3. With epsilon 1/3 the denominator is one.
    inputs_ = torch.tensor([[1., 2., 3.], [3., 2., 1.]], dtype=torch.float64)[:, :, None, None]
    output_ = model_(inputs_).flatten(1)
    expected_ = torch.tensor([[8., 20., 34.], [12., 20., 26.]], dtype=torch.float64)
    torch.testing.assert_close(output_, expected_)

    # Backpropagate one row. Each bias loses one and the frozen scale must stay fixed.
    output_[0].sum().backward()
    optimizer_.step()
    torch.testing.assert_close(model_(inputs_).flatten(1), expected_ - 1)
    assert not any(layer_.training for layer_ in model_.modules())


def test_replacing_shared_batch_norm_keeps_one_non_affine_layer() -> None:
    """Share the converted module across branches without adding trainable parameters."""
    norm_ = nn.BatchNorm2d(6, eps=1 / 3, affine=False)
    branches_ = nn.ModuleDict({"left": nn.Sequential(norm_), "right": norm_})
    Convert_batchnorm_to_groupnorm(branches_, num_groups=4)

    # Six channels and four requested groups have two as their greatest common divisor.
    inputs_ = torch.arange(1., 7.).reshape(1, 6, 1, 1)
    expected_ = torch.tensor([[-1., 0., 1., -1., 0., 1.]])
    torch.testing.assert_close(branches_["right"](inputs_).flatten(1), expected_)
    assert branches_["left"].get_submodule("0") is branches_["right"]
    assert not list(branches_.parameters())

    # A standalone root has no parent on which to install the replacement.
    converted_ = Convert_batchnorm_to_groupnorm(norm_, num_groups=4)
    torch.testing.assert_close(converted_(inputs_).flatten(1), expected_)


@pytest.mark.parametrize(("groups", "error"), [(True, TypeError), (2.5, TypeError), (0, ValueError)])
def test_conversion_rejects_invalid_groups_before_replacing_layers(
    groups: object, error: type[Exception],
) -> None:
    """Preserve the model when the requested group count cannot be used."""
    model_ = nn.Sequential(nn.BatchNorm2d(2))
    with pytest.raises(error, match="group"):
        Convert_batchnorm_to_groupnorm(model_, cast(int, groups))
    assert isinstance(model_[0], nn.BatchNorm2d)


def test_converted_efficientnet_accepts_a_two_output_regression_head() -> None:
    """Fit the template head to the pooled output of the converted backbone."""
    from torchvision import models

    from pyTorchAutoForge.model_building import (
        TemplateFullyConnectedNet,
        TemplateFullyConnectedNetConfig,
    )

    # Remove the classifier while keeping the backbone's global average pooling.
    backbone_ = models.efficientnet_b0(weights=None)
    features_: nn.Module = nn.Sequential(*list(backbone_.children())[:-1])
    features_ = Convert_batchnorm_to_groupnorm(features_, num_groups=32)

    # Supply the final two coordinates separately from the hidden widths.
    head_ = TemplateFullyConnectedNet(TemplateFullyConnectedNetConfig(
        in_features=1280, out_channels_sizes=[256, 128, 32, 16], out_features=2,
        prelu_params="all", init_method="kaiming_uniform",
    ))
    model_ = nn.Sequential(features_, nn.Flatten(), head_).eval()
    with torch.no_grad():
        assert model_(torch.ones(2, 3, 32, 32)).shape == (2, 2)
