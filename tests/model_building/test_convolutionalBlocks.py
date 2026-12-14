"""Exercise the public convolutional blocks and their feature fusers."""

import pytest
import torch

from pyTorchAutoForge.model_building import (
    ConvolutionalBlock1d,
    ConvolutionalBlock2d,
    ConvolutionalBlock3d,
    NormalizationLayerType,
)
from pyTorchAutoForge.model_building.convolutionalBlocks import (
    FeatureMapFuser,
    FeatureMapFuserConfig,
)
from pyTorchAutoForge.model_building.factories.block_factories import (
    activ_types,
    init_methods,
    pooling_types,
    regularizer_types,
)

_Block = type[ConvolutionalBlock1d | ConvolutionalBlock2d | ConvolutionalBlock3d]


def test_original_checkpoint_and_batch_norm_order() -> None:
    """Load an old bias and distinguish clipping before and after mean subtraction."""
    # Use the original key names directly, without constructing a reference model.
    weights_ = {
        "conv.weight": torch.ones(1, 1, 1, 1),
        "conv.bias": torch.tensor([0.0]),
        "regularizer.weight": torch.tensor([1.0]),
        "regularizer.bias": torch.tensor([0.0]),
        "regularizer.running_mean": torch.tensor([1.0]),
        "regularizer.running_var": torch.tensor([1.0]),
        "regularizer.num_batches_tracked": torch.tensor(0),
    }
    inputs_ = torch.tensor([[[[-2.0, 2.0, 8.0]]]])
    original_ = ConvolutionalBlock2d(
        1,
        1,
        1,
        pool_type="none",
        activ_type="relu6",
        regularizer_type="batchnorm",
        norm_before_activation=False,
        bias=None,
        inplace=True,
    ).eval()
    original_.load_state_dict(weights_, strict=True)
    torch.testing.assert_close(
        original_(inputs_).flatten(),
        torch.tensor([-1.0, 1.0, 5.0]),
        rtol=0,
        atol=3e-5,
    )

    # Direct BatchNorm removes the need for a bias. Apply the same offset before ReLU6.
    del weights_["conv.bias"]
    normalized_ = ConvolutionalBlock2d(
        1,
        1,
        1,
        pool_type="none",
        activ_type="relu6",
        regularizer_type="batchnorm",
        norm_before_activation=True,
        bias=None,
        inplace=False,
    ).eval()
    normalized_.load_state_dict(weights_, strict=True)
    torch.testing.assert_close(
        normalized_(inputs_).flatten(),
        torch.tensor([0.0, 1.0, 6.0]),
        rtol=0,
        atol=1e-5,
    )


def test_dilated_depthwise_filter_preserves_both_channels_at_stride_two() -> None:
    """Select the four even row and column intersections in each channel."""
    layer_ = ConvolutionalBlock2d(
        2,
        2,
        [3, 3],
        groups=2,
        pool_type="none",
        activ_type="none",
        conv_stride=[2, 2],
        conv_dilation=[2, 1],
        conv_padding="same",
        init_method="identity",
    )
    inputs_ = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    torch.testing.assert_close(
        layer_(inputs_),
        torch.tensor([[[[0.0, 2.0], [8.0, 10.0]], [[12.0, 14.0], [20.0, 22.0]]]]),
    )


def test_layer_norm_compares_channels_at_each_pixel() -> None:
    """Keep the two channels distinct from the three image columns."""
    block_ = ConvolutionalBlock2d(
        2,
        2,
        1,
        pool_type="none",
        activ_type="none",
        regularizer_type=NormalizationLayerType.LAYER,
        init_method="identity",
    )
    inputs_ = torch.tensor([[[[1.0, 3.0, 6.0]], [[5.0, 3.0, 2.0]]]])

    # The per-pixel means are 3, 3 and 4. A constant pair has two zero residuals.
    expected_ = torch.tensor([[[[-1.0, 0.0, 1.0]], [[1.0, 0.0, -1.0]]]])
    torch.testing.assert_close(block_(inputs_), expected_, atol=2e-6, rtol=0)


def test_centered_filters_in_sequences_and_volumes() -> None:
    """Keep the same convolution settings across dimensions."""
    sequence_ = ConvolutionalBlock1d(
        1,
        1,
        3,
        conv_padding="same",
        pool_type="none",
        activ_type="relu6",
        init_method="identity",
        inplace=False,
    )
    volume_ = ConvolutionalBlock3d(
        1,
        1,
        3,
        conv_padding="same",
        pool_type="none",
        activ_type="relu6",
        init_method="identity",
        inplace=False,
    )
    inputs_ = torch.tensor([[[-1.0, 2.0, 7.0]]])
    expected_ = torch.tensor([0.0, 2.0, 6.0])
    torch.testing.assert_close(sequence_(inputs_).flatten(), expected_)
    torch.testing.assert_close(volume_(inputs_.reshape(1, 1, 3, 1, 1)).flatten(), expected_)


def test_pool_preserves_rows_and_relu_leaves_convolution_values_intact() -> None:
    """Average two rectified columns per row without changing the saved convolution."""
    layer_ = ConvolutionalBlock2d(
        1, 1, 1, conv_padding="valid", pool_type="AdaptiveAvgPool2d", output_size=(None, 1),
        activ_type="relu", inplace=False, init_method="identity",
    )
    saved_: list[torch.Tensor] = []
    layer_.conv.register_forward_hook(lambda module, args, result: saved_.append(result))

    # The first column is negative in both rows and must survive in the hook.
    output_ = layer_(torch.tensor([[[[-2., 4.], [-3., 6.]]]]))
    assert output_.tolist() == [[[[2.], [3.]]]]
    assert saved_[0].tolist() == [[[[-2., 4.], [-3., 6.]]]]


def test_invalid_spatial_and_group_settings() -> None:
    """Reject filters that cannot be centered or partitioned as requested."""
    with pytest.raises(TypeError, match="kernel_size"):
        ConvolutionalBlock2d(2, 2, [True, 3])
    with pytest.raises(ValueError, match="odd"):
        ConvolutionalBlock2d(2, 2, (2, 3), conv_padding="same")
    with pytest.raises(ValueError, match="divide"):
        ConvolutionalBlock2d(2, 3, 3, groups=2)
    with pytest.raises(TypeError, match="groups"):
        ConvolutionalBlock2d(2, 2, 3, groups=True)
    with pytest.raises(ValueError, match="2D"):
        ConvolutionalBlock2d(2, 2, 3, pool_type="AvgPool1d")


@pytest.mark.parametrize(
    "block", [ConvolutionalBlock1d, ConvolutionalBlock2d, ConvolutionalBlock3d]
)
def test_invalid_layer_names(
    block: _Block,
) -> None:
    """Reject invalid configuration strings received from an untyped caller."""
    with pytest.raises(ValueError, match="invalid"):
        block(2, 2, 3, activ_type="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid"):
        block(2, 2, 3, pool_type="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid"):
        block(2, 2, 3, regularizer_type="invalid")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("block", "axes", "max_pool", "avg_pool"),
    [
        (ConvolutionalBlock1d, 1, "MaxPool1d", "AvgPool1d"),
        (ConvolutionalBlock2d, 2, "MaxPool2d", "AvgPool2d"),
        (ConvolutionalBlock3d, 3, "MaxPool3d", "AvgPool3d"),
    ],
)
@pytest.mark.parametrize("activation", ["prelu", "relu", "sigmoid", "tanh", "none"])
@pytest.mark.parametrize(("pool", "output_width"), [("max", 3), ("avg", 3), ("none", 6)])
@pytest.mark.parametrize(
    ("regularizer", "parameter"),
    [("none", 0.0), ("dropout", 0.5), ("batchnorm", 0.0), ("groupnorm", 2)],
)
def test_convolution_with_activation_pooling_and_regularization(
    block: _Block,
    axes: int,
    max_pool: pooling_types,
    avg_pool: pooling_types,
    activation: activ_types,
    pool: str,
    output_width: int,
    regularizer: regularizer_types,
    parameter: float | int,
) -> None:
    """Check all three ranks with the same convolution and pooling geometry."""
    # A width-three kernel leaves six positions. Pooling pairs them into three.
    pools_: dict[str, pooling_types] = {"max": max_pool, "avg": avg_pool, "none": "none"}
    layer_ = block(
        3,
        6,
        3,
        conv_padding=0,
        conv_stride=1,
        pool_kernel_size=2,
        pool_type=pools_[pool],
        activ_type=activation,
        regularizer_type=regularizer,
        regularizer_param=parameter,
    )
    output_ = layer_(torch.ones(2, 3, *((8,) * axes)))
    assert output_.shape == (2, 6, *((output_width,) * axes))
    assert torch.isfinite(output_).all()


@pytest.mark.parametrize(
    ("block", "pool", "size", "expected"),
    [
        (ConvolutionalBlock1d, "AdaptiveMaxPool1d", (2,), [1.0, 7.0]),
        (ConvolutionalBlock2d, "AdaptiveMaxPool2d", (1, 2), [1.0, 7.0]),
        (ConvolutionalBlock3d, "AdaptiveMaxPool3d", (1, 1, 2), [1.0, 7.0]),
        (ConvolutionalBlock1d, "AdaptiveAvgPool1d", (2,), [0.0, 5.0]),
        (ConvolutionalBlock2d, "AdaptiveAvgPool2d", (1, 2), [0.0, 5.0]),
        (ConvolutionalBlock3d, "AdaptiveAvgPool3d", (1, 1, 2), [0.0, 5.0]),
    ],
)
def test_adaptive_pooling(
    block: _Block,
    pool: pooling_types,
    size: tuple[int, ...],
    expected: list[float],
) -> None:
    """Split the four inputs into two pairs regardless of the spatial rank."""
    with pytest.raises(ValueError, match="output_size"):
        block(1, 1, 1, pool_type=pool, output_size=None)

    # Keep the samples and their signs through the convolution.
    layer_ = block(
        1,
        1,
        1,
        pool_type=pool,
        output_size=list(size),
        activ_type="none",
        init_method="identity",
    )
    values_ = torch.tensor([-1.0, 1.0, 3.0, 7.0]).reshape(1, 1, *size[:-1], 4)
    torch.testing.assert_close(layer_(values_), torch.tensor(expected).reshape(1, 1, *size))


@pytest.mark.parametrize(
    "block", [ConvolutionalBlock1d, ConvolutionalBlock2d, ConvolutionalBlock3d]
)
def test_group_norm_requires_whole_channels_per_group(block: _Block) -> None:
    """Reject three groups for five channels before the forward pass."""
    with pytest.raises(ValueError, match="divisible"):
        block(4, 5, 3, pool_type="none", regularizer_type="groupnorm", regularizer_param=3)


@pytest.mark.parametrize(("method", "expected"), [("zero", [0.0, 0.0]), ("identity", [-3.0, 2.0])])
def test_pointwise_initialization(method: init_methods, expected: list[float]) -> None:
    """Check both channel values after explicit initialization."""
    layer_ = ConvolutionalBlock2d(
        2,
        2,
        1,
        pool_type="none",
        activ_type="none",
        regularizer_type="none",
        init_method=method,
    )
    output_ = layer_(torch.tensor([[[[-3.0]], [[2.0]]]]))
    torch.testing.assert_close(output_.flatten(), torch.tensor(expected))


@pytest.mark.parametrize("shape", [(1, 4), (1, 1, 1, 4), (1, 1, 1, 1, 4)])
def test_resized_skip_addition(shape: tuple[int, ...]) -> None:
    """Duplicate the nearest skip sample for each pair of input positions."""
    inputs_ = torch.ones(shape)
    skip_ = torch.tensor([2.0, -3.0]).reshape(*shape[:-1], 2)
    layer_ = FeatureMapFuserConfig(1, 1, len(shape), "feature_add", mode="nearest").build()
    torch.testing.assert_close(
        layer_(inputs_, skip_).flatten(), torch.tensor([3.0, 3.0, -2.0, -2.0])
    )


def test_vector_interpolation_and_skip_bypass() -> None:
    """Keep the original endpoints and interpolate their midpoint."""
    inputs_ = torch.tensor([[2.0, 3.0, 4.0]])
    skip_ = torch.tensor([[0.0, 4.0]])
    add_ = FeatureMapFuser(2, "feature_add", 1, mode="linear")
    ignore_ = FeatureMapFuser(2, "identity", 1)
    torch.testing.assert_close(add_(inputs_, skip_), torch.tensor([[2.0, 5.0, 8.0]]))
    torch.testing.assert_close(ignore_(inputs_, skip_), inputs_)


@pytest.mark.parametrize("shape", [(1, 1, 1, 2), (1, 1, 1, 1, 2)])
def test_skip_projection(shape: tuple[int, ...]) -> None:
    """Load a 1x1 projection that averages the main and resized skip maps."""
    layer_ = FeatureMapFuser(len(shape), "channel_concat", 1, 1, mode="nearest")
    layer_.load_state_dict(
        {
            "proj.weight": torch.full((1, 2, *((1,) * (len(shape) - 2))), 0.5),
            "proj.bias": torch.zeros(1),
        },
        strict=True,
    )
    inputs_ = torch.tensor([2.0, -4.0]).reshape(shape)
    skip_ = torch.full((*shape[:-1], 1), 6.0)
    torch.testing.assert_close(layer_(inputs_, skip_).flatten(), torch.tensor([4.0, 1.0]))


@pytest.mark.parametrize("resample", [True, False])
def test_attention_uses_the_declared_skip_width(resample: bool) -> None:
    """Use one skip channel for both keys and values and two channels for queries."""
    layer_ = FeatureMapFuser(
        4,
        "multihead_attention",
        2,
        skip_channels=1,
        num_heads=1,
        resample_before_attention=resample,
        mode="nearest",
    )
    # Zero dot products give uniform attention. Return the mean and its negative.
    layer_.load_state_dict(
        {
            "_attention_fusion_multihead.q_proj_weight": torch.zeros(2, 2),
            "_attention_fusion_multihead.k_proj_weight": torch.zeros(2, 1),
            "_attention_fusion_multihead.v_proj_weight": torch.tensor([[1.0], [-1.0]]),
            "_attention_fusion_multihead.in_proj_bias": torch.zeros(6),
            "_attention_fusion_multihead.out_proj.weight": torch.eye(2),
            "_attention_fusion_multihead.out_proj.bias": torch.zeros(2),
        },
        strict=True,
    )
    output_ = layer_(torch.ones(1, 2, 1, 4), torch.tensor([[[[1.0, 3.0]]]]))
    expected_ = torch.tensor([[[[2.0, 2.0, 2.0, 2.0]], [[-2.0, -2.0, -2.0, -2.0]]]])
    torch.testing.assert_close(output_, expected_)


def test_incompatible_skip_settings() -> None:
    """Reject missing channels, incompatible ranks and impossible attention widths."""
    with pytest.raises(ValueError, match="tensor_ndim"):
        FeatureMapFuser(3, "feature_add", 1)
    with pytest.raises(ValueError, match="skip_channels"):
        FeatureMapFuser(4, "feature_add", 2, skip_channels=1)

    # A single channel or observation could otherwise broadcast silently.
    layer_ = FeatureMapFuser(4, "feature_add", 2, skip_channels=2)
    with pytest.raises(ValueError, match="channel count"):
        layer_(torch.ones(2, 2, 1, 1), torch.ones(2, 1, 1, 1))
    with pytest.raises(ValueError, match="batch size"):
        layer_(torch.ones(2, 2, 1, 1), torch.ones(1, 2, 1, 1))
    with pytest.raises(ValueError, match="4D or 5D"):
        FeatureMapFuser(2, "channel_concat", 2, 1)
    with pytest.raises(ValueError, match="skip_channels"):
        FeatureMapFuser(4, "channel_concat", 2)
    with pytest.raises(ValueError, match="num_heads"):
        FeatureMapFuser(4, "multihead_attention", 2)
    with pytest.raises(ValueError, match="divide"):
        FeatureMapFuser(4, "multihead_attention", 3, num_heads=2)
    with pytest.raises(ValueError, match="kdim"):
        FeatureMapFuser(4, "multihead_attention", 2, 1, 1, kdim=2)
    with pytest.raises(ValueError, match="fuser_type"):
        FeatureMapFuser(4, "unknown_mode", 1)  # type: ignore[arg-type]
