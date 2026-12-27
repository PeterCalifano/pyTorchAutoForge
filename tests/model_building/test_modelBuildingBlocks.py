"""Check network templates with convolution, fusion, skip features and dropout."""

from dataclasses import asdict
from typing import Literal, cast

import pytest
import torch
from torch import nn

from pyTorchAutoForge.model_building.convolutionalBlocks import fuser_type
from pyTorchAutoForge.model_building.factories.block_factories import activ_types, pooling_types
from pyTorchAutoForge.model_building.modelBuildingBlocks import (
    AutoForgeModule,
    DenormalizeImg,
    MonteCarloDropout,
    NormalizeImg,
    TemplateConvNet2d,
    TemplateConvNet2dConfig,
    TemplateConvNetFeatureFuser2d,
    TemplateConvNetFeatureFuser2dConfig,
    TemplateFullyConnectedNet,
    TemplateFullyConnectedNetConfig,
)


def test_autoforge_module_custom_name() -> None:
    """Expose the caller's display name for the model."""
    assert AutoForgeModule(module_name="my_module").module_name == "my_module"

# %% Image normalization classes tests
def test_normalize_img_forward():
    norm = NormalizeImg(normaliz_factor=10.0)
    x = torch.tensor([10.0, 20.0, 30.0])
    out = norm(x)
    # Should divide every element by 10
    assert torch.allclose(out, torch.tensor([1.0, 2.0, 3.0]))

def test_renormalize_img_forward():
    renorm = DenormalizeImg(normaliz_factor=5.0)
    x = torch.tensor([1.0, 2.0, 3.0])
    out = renorm(x)
    # Should multiply every element by 5
    assert torch.allclose(out, torch.tensor([5.0, 10.0, 15.0]))

@pytest.mark.parametrize("pool_sizes", [2, [2, 2]])
def test_convnet_pools_each_block_without_saving_features(pool_sizes: int | list[int]) -> None:
    """Reduce 32 pixels to 15 and then 5 with two valid convolutions and max pools."""
    model_ = TemplateConvNet2d(TemplateConvNet2dConfig(
        kernel_sizes=[3, 5], pool_type="MaxPool2d", pool_kernel_sizes=pool_sizes,
        out_channels_sizes=[4, 8], in_channels=1, save_intermediate_features=False,
    ))
    output_, skips_ = model_(torch.ones(2, 1, 32, 32))
    assert output_.shape == (2, 8, 5, 5)
    assert skips_ == []


@pytest.mark.parametrize("bad_pool", ["MaxPool3d", "AvgPool1d", "AdaptiveAvgPool3", "AdaptiveMaxPool1d"])
def test_convnet_rejects_non_image_pooling(bad_pool: str) -> None:
    """Reject pooling for a different spatial rank before constructing a network."""
    with pytest.raises(ValueError, match="pool_type"):
        TemplateConvNet2dConfig(
            kernel_sizes=[3], pool_type=cast(pooling_types, bad_pool),
            pool_kernel_sizes=[2], out_channels_sizes=[4],
        )


@pytest.mark.parametrize(("kernels", "pools", "widths", "field"), [
    (None, [2], [4], "kernel_sizes"),
    ([3], None, [4], "pool_kernel_sizes"),
    ([3], [2], None, "out_channels_sizes"),
    ([3], [2, 2], [4], "pool_kernel_sizes"),
    ([3], [2], [4, 8], "out_channels_sizes"),
])
def test_convnet_requires_one_kernel_pool_and_width_per_block(
    kernels: list[int] | None, pools: list[int] | None, widths: list[int] | None, field: str,
) -> None:
    """Name the missing or mismatched setting in the configuration error."""
    with pytest.raises(ValueError, match=field):
        TemplateConvNet2dConfig(
            kernel_sizes=kernels, pool_type="MaxPool2d", pool_kernel_sizes=pools,
            out_channels_sizes=widths,
        )


@pytest.mark.parametrize("with_skip", [False, True])
def test_convnet_projects_normalized_features_after_dilation(with_skip: bool) -> None:
    """Check both template paths with a 5 by 5 effective kernel and a wider projection."""
    # The zero filters leave only the GroupNorm offset in every channel.
    cfg_ = TemplateConvNet2dConfig(
        kernel_sizes=[3], conv_padding=1, conv_dilation=2, pool_type="none",
        in_channels=1, out_channels_sizes=[8], init_method="zero",
        regularizer_type="groupnorm", regularizer_param=2, save_intermediate_features=True,
        head_channels=16, head_out_features=1,
    )
    model_: nn.Module
    if with_skip:
        model_ = TemplateConvNetFeatureFuser2d(TemplateConvNetFeatureFuser2dConfig(
            **asdict(cfg_), skip_channels=[1], fusion_block_indices=[0],
            fuser_types=["feature_add"],
        ))
    else:
        model_ = TemplateConvNet2d(cfg_)

    # Sum eight offsets of two at each position, then sum all 16 projected channels.
    with torch.no_grad():
        for layer_ in model_.modules():
            if isinstance(layer_, nn.GroupNorm):
                layer_.bias.fill_(2.0)
            if isinstance(layer_, nn.Linear) or (
                isinstance(layer_, nn.Conv2d) and layer_.kernel_size == (1, 1)
            ):
                layer_.weight.fill_(1.0)
                if layer_.bias is not None:
                    layer_.bias.zero_()
    images_ = torch.ones(2, 1, 7, 9)
    output_, (features_,) = model_((images_, [images_]) if with_skip else images_)
    torch.testing.assert_close(features_, torch.full((2, 8, 5, 7), 2.0))
    torch.testing.assert_close(output_, torch.tensor([[256.0], [256.0]]))


def test_template_convnet2d_forward_with_intermediate_and_regressor():
    """ Test forward with intermediate features and regressor in TemplateConvNet2d """

    linear_out_size = 4

    cfg = TemplateConvNet2dConfig(
        kernel_sizes=[3],
        pool_type="AvgPool2d",
        pool_kernel_sizes=[2],
        out_channels_sizes=[4],
        in_channels=1,
        save_intermediate_features=True,
        head_out_features=linear_out_size
    )

    model = TemplateConvNet2d(cfg)
    model.eval()

    x = torch.randn(3, 1, 8, 8)
    out, feats = model(x)
    
    # After conv3 -> 6x6, pool2 -> 3x3, adaptive avg->1x1, flatten, linear->2
    assert out.shape == (3, linear_out_size)
    assert len(feats) == 1
    assert feats[0].shape == (3, 4, 3, 3)

# %% TemplateConvNet2d tests
@pytest.mark.parametrize("with_skip", [False, True])
def test_convnet_returns_each_requested_resolution(with_skip: bool) -> None:
    """Reduce 32 to 15, 6 and 2 by valid 3 by 3 convolutions and 2 by 2 pooling."""
    cfg_ = TemplateConvNet2dConfig(
        in_channels=1, out_channels_sizes=[2, 4, 6], kernel_sizes=[3, 3, 3],
        pool_type="AvgPool2d", pool_kernel_sizes=2, save_intermediate_features=True,
    )
    x_ = torch.ones(1, 1, 32, 32)
    if with_skip:
        # Keep skip indices aligned even when only the middle block merges a map.
        model_ = TemplateConvNetFeatureFuser2d(TemplateConvNetFeatureFuser2dConfig(
            **asdict(cfg_),
            skip_channels=[2], fusion_block_indices=[1], fuser_types=["feature_add"],
        ))
        output_, features_ = model_((x_, [x_, torch.ones(1, 2, 15, 15), x_]))
    else:
        output_, features_ = TemplateConvNet2d(cfg_)(x_)
    assert [tuple(x_.shape) for x_ in features_] == [(1, 2, 15, 15), (1, 4, 6, 6), (1, 6, 2, 2)]
    assert output_.shape == (1, 6, 2, 2)


@pytest.mark.parametrize("method", ["zero", "identity"])
def test_convnet_initializes_pointwise_filters(method: Literal["zero", "identity"]) -> None:
    """Map all three channels to zero or pass them through unchanged."""
    model_ = TemplateConvNet2d(TemplateConvNet2dConfig(
        kernel_sizes=[1], pool_type="none", out_channels_sizes=[3], in_channels=3,
        activ_type="none", regularizer_type="none", init_method=method,
        save_intermediate_features=False,
    ))
    inputs_ = torch.tensor([[[[1., -2.]], [[3., -4.]], [[5., -6.]]]])
    output_, skips_ = model_(inputs_)
    torch.testing.assert_close(output_, inputs_ if method == "identity" else torch.zeros(1, 3, 1, 2))
    assert skips_ == []


@pytest.mark.parametrize("enabled", [False, True])
def test_monte_carlo_dropout_keeps_batch_norm_frozen(enabled: bool) -> None:
    """Use the stored mean and variance even while sampling new dropout masks."""
    # PyTorch 2.11 needs eps > 0. 1e-30 rounds away next to these variances.
    normalization_ = nn.BatchNorm2d(1, eps=1e-30, affine=False)
    normalization_.load_state_dict({
        "running_mean": torch.tensor([1.]), "running_var": torch.tensor([4.]),
        "num_batches_tracked": torch.tensor(0),
    })
    base_ = nn.Sequential(normalization_, nn.Dropout2d(1.0))
    model_ = MonteCarloDropout(
        base_, num_samples=3, enabled=enabled,
    ).eval()

    # With all channels dropped the prediction is zero. Otherwise (x - 1) / 2 gives 1 and 3.
    inputs_ = torch.tensor([[[[3., 7.]]]])
    expected_ = torch.zeros(1, 1, 1, 2) if enabled else torch.tensor([[[[1., 3.]]]])
    torch.testing.assert_close(model_(inputs_), expected_)
    mean_, median_, variance_ = model_.get_last_stats()
    torch.testing.assert_close(mean_, expected_)
    torch.testing.assert_close(median_, expected_)
    torch.testing.assert_close(variance_, torch.zeros(1, 1, 1, 2))
    assert not any(module_.training for module_ in base_.modules())
    assert normalization_.state_dict()["num_batches_tracked"].item() == 0


def test_dropout_ensemble_accepts_a_frozen_layer_during_training() -> None:
    """Keep the caller's frozen BatchNorm and retain gradients through the trainable layer."""
    # PyTorch 2.11 needs eps > 0. 1e-30 rounds away next to these variances.
    base_ = nn.Sequential(nn.BatchNorm1d(1, affine=False, eps=1e-30), nn.Linear(1, 1, bias=False))
    model_ = MonteCarloDropout(base_, num_samples=3).train()
    base_[0].eval()
    base_.load_state_dict({
        "0.running_mean": torch.tensor([1.]), "0.running_var": torch.tensor([4.]),
        "0.num_batches_tracked": torch.tensor(0), "1.weight": torch.tensor([[3.]]),
    })

    # One example is enough when the normalization uses its running statistics.
    output_ = model_(torch.tensor([[5.]]))
    torch.testing.assert_close(output_, torch.tensor([[6.]]))
    output_.sum().backward()
    torch.testing.assert_close(next(model_.parameters()).grad, torch.tensor([[2.]]))
    assert not base_[0].training
    assert not model_.get_last_stats()[0].requires_grad


def test_monte_carlo_dropout_restores_modes_after_a_failed_forward() -> None:
    """Return dropout to evaluation mode even if the projection rejects its input width."""
    base_ = nn.Sequential(nn.Dropout(0.5), nn.Linear(2, 1))
    model_ = MonteCarloDropout(base_, num_samples=3).eval()
    with pytest.raises(RuntimeError, match="shapes"):
        model_(torch.ones(2, 3))
    assert not base_[0].training


# %% TemplateFullyConnectedNetConfig tests
def test_template_fcnet_config_out_channels_none():
    with pytest.raises(ValueError) as exc:
        TemplateFullyConnectedNetConfig(
            in_features=4
        )
    assert "out_channels_sizes" in str(exc.value)

def test_template_fcnet_config_input_layer_none():
    with pytest.raises(ValueError) as exc:
        TemplateFullyConnectedNetConfig(
            out_channels_sizes=[5, 6]
        )
    assert "in_features" in str(exc.value)

def test_fcnet_requires_a_width_for_a_purely_linear_output() -> None:
    """Report the missing output size without trying to index an empty layer list."""
    with pytest.raises(ValueError, match="out_features"):
        TemplateFullyConnectedNetConfig(out_channels_sizes=[], in_features=3)


@pytest.mark.parametrize(("activation", "uses_kaiming"), [
    ("relu", True), ("prelu", True), ("selu", True), ("gelu", False), ("swish", False),
])
def test_default_init_selects_kaiming_only_for_relu_and_elu_variants(
    activation: str, uses_kaiming: bool,
) -> None:
    """Match the activation name exactly, so GELU does not count as an ELU variant."""
    cfg_ = TemplateFullyConnectedNetConfig(
        in_features=2, out_channels_sizes=[], out_features=1,
        activ_type=cast(activ_types, activation), init_method="default",
    )
    assert (cfg_.init_method == "kaiming_normal") is uses_kaiming


def test_template_fcnet_config_dropout_ensemble_invalid():
    with pytest.raises(ValueError):
        TemplateFullyConnectedNetConfig(
            out_channels_sizes=[4, 5],
            in_features=2,
            mc_dropout_samples=2
        )

def test_fcnet_combines_skip_features_with_the_matching_sample() -> None:
    """Compute 2x minus y plus three times the skip feature plus one for both rows."""
    model_ = TemplateFullyConnectedNet(TemplateFullyConnectedNetConfig(
        in_features=3, out_channels_sizes=[], out_features=1,
    ))
    model_.load_state_dict({
        "blocks.0.linear.weight": torch.tensor([[2.0, -1.0, 3.0]]),
        "blocks.0.linear.bias": torch.tensor([1.0]),
    })

    # The two observations stay independent, including with a zero-width skip.
    inputs_ = torch.tensor([[1.0, 2.0], [-1.0, 4.0]])
    skip_ = torch.tensor([[5.0], [2.0]])
    expected_ = torch.tensor([[16.0], [1.0]])
    torch.testing.assert_close(model_((inputs_, skip_)), expected_)

    # Exercise default collation on exactly the same two observations.
    dataset_ = torch.utils.data.TensorDataset(inputs_, skip_)
    loader_ = torch.utils.data.DataLoader(dataset_, batch_size=2)
    torch.testing.assert_close(model_(next(iter(loader_))), expected_)
    all_features_ = torch.tensor([[1.0, 2.0, 5.0], [-1.0, 4.0, 2.0]])
    torch.testing.assert_close(model_((all_features_, torch.empty(2, 0))), expected_)

    # Preserve the sample dimension and report zero variance for a single prediction.
    wrapper_ = MonteCarloDropout(model_, num_samples=1).eval()
    torch.testing.assert_close(wrapper_((inputs_, skip_)), expected_)
    torch.testing.assert_close(wrapper_.get_last_stats()[2], torch.zeros(2, 1))

    # Reject a different number of rows or a combined width other than three.
    with pytest.raises(ValueError, match="batch"):
        model_((inputs_, skip_[:1]))
    with pytest.raises(ValueError, match="features"):
        model_((inputs_, inputs_))


def test_fcnet_projects_hidden_features_to_the_requested_width() -> None:
    """Use a separate output layer when the final hidden width differs."""
    model_ = TemplateFullyConnectedNet(TemplateFullyConnectedNetConfig(
        out_channels_sizes=[8, 4], in_features=3, out_features=2,
    ))
    assert model_(torch.ones(5, 3)).shape == (5, 2)


def test_template_fcnet_zero_init_outputs_zero():
    cfg = TemplateFullyConnectedNetConfig(
        out_channels_sizes=[5],
        in_features=5,
        out_features=5,
        activ_type="none",
        regularizer_type="none",
        init_method="zero",
    )
    model = TemplateFullyConnectedNet(cfg)
    x = torch.randn(3, 5)
    out = model(x)
    assert torch.allclose(out, torch.zeros_like(out))

def test_template_fcnet_identity_init_passthrough():
    cfg = TemplateFullyConnectedNetConfig(
        out_channels_sizes=[],
        in_features=4,
        out_features=4,
        activ_type="none",
        regularizer_type="none",
        init_method="identity",
    )
    model = TemplateFullyConnectedNet(cfg)
    x = torch.randn(2, 4)
    out = model(x)
    assert torch.allclose(out, x)


def test_wrapper_requires_nn_module() -> None:
    """Reject an invalid network before the first prediction."""
    with pytest.raises(TypeError, match="nn.Module"):
        MonteCarloDropout(model=cast(nn.Module, 123), num_samples=5)


def test_wrapper_get_last_stats_no_forward() -> None:
    """Do not report statistics before a prediction exists."""
    wrapper_ = MonteCarloDropout(nn.Linear(2, 2), num_samples=3)
    with pytest.raises(ValueError, match="forward"):
        wrapper_.get_last_stats()


def test_built_dropout_ensemble_can_evaluate_without_masks() -> None:
    """Keep both features when an identity network runs with ensembling disabled."""
    cfg_ = TemplateFullyConnectedNetConfig(
        out_channels_sizes=[2], in_features=2, out_features=2, activ_type="none",
        init_method="identity", regularizer_type="dropout", regularizer_param=0.25,
        mc_dropout_samples=5,
    )
    wrapper_ = TemplateFullyConnectedNet.build_mc_dropout(cfg_).eval()
    wrapper_.enabled = False
    torch.testing.assert_close(wrapper_(torch.tensor([[2., 4.]])), torch.tensor([[2., 4.]]))


def test_fusion_applies_a_shared_merge_type_to_both_skips() -> None:
    """Add two skips through identity convolutions so the final pixel is 1 + 2 - 1."""
    model_ = TemplateConvNetFeatureFuser2d(TemplateConvNetFeatureFuser2dConfig(
        kernel_sizes=[1, 1], pool_type="none", out_channels_sizes=[1, 1],
        in_channels=1, skip_channels=[1, 1], fusion_block_indices=[0, 1],
        fuser_types=["feature_add"], num_heads=[1],
        activ_type="none", regularizer_type="none", init_method="identity",
    ))
    inputs_ = torch.ones(1, 1, 1, 1)
    output_, _ = model_((inputs_, [torch.tensor([[[[2.]]]]), torch.tensor([[[[-1.]]]])]))
    torch.testing.assert_close(output_, torch.tensor([[[[2.]]]]))


@pytest.mark.parametrize(("widths", "indices", "merges"), [
    ([], [0], ["feature_add"]),
    ([1], [], ["feature_add"]),
    ([1], [0], []),
    ([1, 2], [0], ["feature_add"]),
    ([1], [0, 1], ["feature_add"]),
    ([1], [0], ["feature_add", "channel_concat"]),
    ([1, 1], [0, 0], ["feature_add"]),
    ([1], [2], ["feature_add"]),
])
def test_fusion_requires_a_width_and_merge_per_selected_block(
    widths: list[int], indices: list[int], merges: list[fuser_type],
) -> None:
    """Reject ambiguous skip placement and incomplete merge specifications."""
    with pytest.raises(ValueError, match="merge|fusion_block_indices"):
        TemplateConvNetFeatureFuser2dConfig(
            kernel_sizes=[3, 3], pool_type="none", out_channels_sizes=[4, 4],
            skip_channels=widths, fusion_block_indices=indices, fuser_types=merges,
        )


@pytest.mark.parametrize("index", [True, 0.5])
def test_fusion_rejects_a_non_integer_block_index(index: object) -> None:
    """Reject values that could alias a different block or silently drop a skip."""
    with pytest.raises(TypeError, match="fusion_block_indices"):
        TemplateConvNetFeatureFuser2dConfig(
            kernel_sizes=[1, 1], pool_type="none", out_channels_sizes=[1, 1],
            skip_channels=[1], fusion_block_indices=[cast(int, index)],
            fuser_types=["feature_add"],
        )


# %% TemplateConvNetFeatureFuser2d tests
@pytest.mark.parametrize("merge", ["feature_add", "channel_concat", "multihead_attention"])
def test_fusion_resamples_a_larger_skip_map(merge: fuser_type) -> None:
    """Merge a larger feature map before a valid convolution and a 2 by 2 max pool."""
    model_ = TemplateConvNetFeatureFuser2d(TemplateConvNetFeatureFuser2dConfig(
        kernel_sizes=[3], pool_type="MaxPool2d", pool_kernel_sizes=[2],
        out_channels_sizes=[4], in_channels=3, skip_channels=[3],
        fusion_block_indices=[0], fuser_types=[merge], num_heads=[1],
        save_intermediate_features=True,
    ))
    inputs_ = torch.ones(2, 3, 6, 6)
    output_, (features_,) = model_((inputs_, [torch.ones(2, 3, 9, 9)]))
    assert output_.shape == features_.shape == (2, 4, 2, 2)
