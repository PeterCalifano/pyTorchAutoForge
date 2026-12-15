"""Check the channel, pixel and feature layouts seen by the backbone."""

from typing import Literal, cast

import numpy as np
import pytest
import torch

from pyTorchAutoForge.datasets import NormalizeDataMatrix, NormalizationType
from pyTorchAutoForge.model_building.backbones.input_adapters import (
    BaseAdapterConfig,
    Conv2dAdapterConfig,
    ImageMaskFilterAdapterConfig,
    InputAdapterFactory,
    ResizeAdapterConfig,
    ScalerAdapter,
    ScalerAdapterConfig,
)


def test_conv2d_adapter_projects_then_averages() -> None:
    """Double the four sampled corners, then pool them into a single feature."""
    adapter_ = InputAdapterFactory(Conv2dAdapterConfig(output_size=(1, 1), channel_sizes=(1, 1)))
    adapter_.load_state_dict({"conv.weight": torch.tensor([[[[2.]]]])})
    inputs_ = torch.arange(1., 10., dtype=torch.float64).reshape(1, 1, 3, 3)

    # Stride two picks 1, 3, 7 and 9 before applying the weight.
    torch.testing.assert_close(adapter_(inputs_), torch.tensor([[[[10.]]]]))


@pytest.mark.parametrize("config", [Conv2dAdapterConfig, ResizeAdapterConfig])
def test_adapter_reports_an_extra_channel_count(
    config: type[Conv2dAdapterConfig] | type[ResizeAdapterConfig],
) -> None:
    """Identify a malformed channel pair before building a convolution or resize."""
    with pytest.raises(ValueError, match="channel_sizes"):
        config(output_size=(2, 2), channel_sizes=cast(tuple[int, int], (1, 2, 3)))


def test_resize_copies_whole_channels_after_interpolation() -> None:
    """Keep the original order in each copy of a two-channel image."""
    adapter_ = InputAdapterFactory(ResizeAdapterConfig(
        output_size=(1, 1), channel_sizes=(2, 4), mode="bilinear",
    ))
    inputs_ = torch.tensor([[[[2., 4.]], [[8., 10.]]]])
    torch.testing.assert_close(adapter_(inputs_).flatten(1), torch.tensor([[3., 9., 3., 9.]]))


def test_resize_keeps_double_precision() -> None:
    """Average 1 and 1 + 2**-40 to 1 + 2**-41, which float32 cannot represent."""
    adapter_ = InputAdapterFactory(ResizeAdapterConfig(
        output_size=(1, 1), channel_sizes=(1, 1), mode="bilinear",
    ))
    inputs_ = torch.tensor([[[[1.0, 1.0 + 2.0**-40]]]], dtype=torch.float64)
    output_ = adapter_(inputs_)
    assert output_.dtype == torch.float64
    assert output_.item() == 1.0 + 2.0**-41


@pytest.mark.parametrize("channels", [(3, 1), (2, 3)])
def test_resize_rejects_partial_channel_copies(channels: tuple[int, int]) -> None:
    """Refuse reductions and fractional repetitions before processing the first batch."""
    with pytest.raises(ValueError, match="multiple"):
        InputAdapterFactory(ResizeAdapterConfig(output_size=(2, 2), channel_sizes=channels))


@pytest.mark.parametrize(("method", "threshold", "expected"), [
    ("quantile", 0.5, [[0., 1., 1.], [0., 1., 1.], [0., 0., 0.]]),
    ("absolute", 2.0, [[0., 1., 1.], [1., 1., 1.], [0., 0., 0.]]),
])
def test_image_masks_keep_samples_separate(
    method: str, threshold: float, expected: list[list[float]],
) -> None:
    """Use medians of 2 and 20 or one absolute cutoff, leaving an empty image black."""
    adapter_ = InputAdapterFactory(ImageMaskFilterAdapterConfig(
        output_size=(1, 3), channel_sizes=(1, 2), mode="bilinear",
        threshold_method=cast(Literal["absolute", "quantile"], method),
        threshold=threshold, filters=None,
    ))
    inputs_ = torch.tensor([[1., 2., 3.], [10., 20., 30.], [0., 0., 0.]])[:, None, None, :]
    features_ = adapter_(inputs_)
    torch.testing.assert_close(features_[:, :1], inputs_)
    torch.testing.assert_close(features_[:, 1, 0], torch.tensor(expected))


@pytest.mark.parametrize("with_mask", [False, True])
def test_first_filter_follows_the_image_and_optional_mask(with_mask: bool) -> None:
    """A unit step has normalized horizontal Sobel magnitude one half at the center."""
    count_ = 3 if with_mask else 2
    adapter_ = InputAdapterFactory(ImageMaskFilterAdapterConfig(
        output_size=(3, 3), channel_sizes=(1, count_), mode="bilinear",
        threshold_method="quantile" if with_mask else None,
        threshold=0.5, filters=("sobel",),
    ))
    inputs_ = torch.tensor([[0., 0., 1.], [1., 1., 1.]])[:, None, None, :].expand(2, 1, 3, 3)
    features_ = adapter_(inputs_)
    torch.testing.assert_close(features_[:, :1], inputs_)
    torch.testing.assert_close(features_[:, -1, 1, 1], torch.tensor([0.5, 0.]))
    if with_mask:
        torch.testing.assert_close(features_[:, 1], inputs_[:, 0])


def test_image_adapter_reports_an_inconsistent_config() -> None:
    """Require one channel for each requested feature and a supported threshold."""
    with pytest.raises(ValueError, match="channels"):
        InputAdapterFactory(ImageMaskFilterAdapterConfig(
            output_size=(2, 2), channel_sizes=(1, 2), threshold_method="quantile",
            filters=("sobel",),
        ))
    with pytest.raises(ValueError, match="threshold_method"):
        ImageMaskFilterAdapterConfig(
            output_size=(4, 4), channel_sizes=(1, 2), filters=None,
            threshold_method=cast(Literal["quantile"], "invalid"),
        )
    with pytest.raises(ValueError, match="threshold_method"):
        ImageMaskFilterAdapterConfig(
            output_size=(4, 4), channel_sizes=(1, 2), filters=None,
            threshold_method=cast(Literal["quantile"], "otsu"),
        )


def test_input_adapter_factory_rejects_unknown_config() -> None:
    """Refuse unregistered configuration classes."""
    with pytest.raises(ValueError, match="No adapter registered"):
        InputAdapterFactory(BaseAdapterConfig())


@pytest.mark.parametrize(("normalization", "first", "held_out"), [
    (NormalizationType.MINMAX, 0.0, 1.5),
    (NormalizationType.ZSCORE, -1.0, 2.0),
])
def test_adapter_uses_the_same_training_rows_as_the_dataset(
    normalization: NormalizationType, first: float, held_out: float,
) -> None:
    """Scale three features from two examples and keep a constant column finite."""
    matrix_ = torch.tensor([[1., 2., 7.], [5., 8., 7.]])
    scaled_, _ = NormalizeDataMatrix(matrix_, normalization)
    adapter_ = InputAdapterFactory(ScalerAdapterConfig(
        scaling_mode="auto_compute_stats", data_matrix=matrix_, normalization_type=normalization,
    ))

    # The first columns have means 3 and 5, standard deviations 2 and 3, and ranges 4 and 6.
    expected_ = torch.tensor([[first, first, 0.], [1., 1., 0.]])
    torch.testing.assert_close(scaled_, expected_)
    torch.testing.assert_close(adapter_(matrix_), expected_)
    torch.testing.assert_close(
        adapter_(torch.tensor([[7., 11., 8.]])), torch.tensor([[held_out, held_out, 1.]]),
    )


def test_dataset_normalizes_only_requested_coordinates_and_preserves_tensor_type() -> None:
    """Convert pixels to fractions of image width and height in the requested order."""
    data_ = torch.tensor([[5., 17., 1.], [10., 19., 3.]])
    values_, _ = NormalizeDataMatrix(
        data_, NormalizationType.RESOLUTION,
        {"resx": 4, "resy": 10, "normalization_indices": [2, 0]},
    )
    torch.testing.assert_close(values_, torch.tensor([[0.25, 0.5], [0.75, 1.0]]))
    unchanged_, _ = NormalizeDataMatrix(data_, NormalizationType.NONE)
    torch.testing.assert_close(unchanged_, data_)


def test_scaler_adapter_uses_supplied_coefficients_after_reload() -> None:
    """Preserve precomputed NumPy coefficients and scalar broadcasting across a reload."""
    adapter_ = ScalerAdapter(ScalerAdapterConfig(
        scaling_mode="precomputed_stats", scale=np.array([2., 0.]), bias=-1.,
    ))
    fresh_ = ScalerAdapter(ScalerAdapterConfig(scale=[1., 1.], bias=0.))
    fresh_.load_state_dict(adapter_.state_dict())
    output_ = fresh_(torch.tensor([[5., -5.], [2., 3.]]))
    torch.testing.assert_close(output_, torch.tensor([[9., -1.], [3., -1.]]))


def test_scaler_adapter_applies_batch_norm_in_evaluation_mode() -> None:
    """Use one saved set of BatchNorm statistics for the input features."""
    adapter_ = InputAdapterFactory(ScalerAdapterConfig(scaling_mode="batchnorm", input_size=2))
    adapter_.load_state_dict({
        "batchnorm_layer.weight": torch.tensor([2., 3.]),
        "batchnorm_layer.bias": torch.tensor([5., -1.]),
        "batchnorm_layer.running_mean": torch.tensor([3., 7.]),
        "batchnorm_layer.running_var": torch.tensor([1., 4.]),
        "batchnorm_layer.num_batches_tracked": torch.tensor(5),
    })
    torch.testing.assert_close(adapter_.eval()(torch.tensor([[3., 7.]])), torch.tensor([[5., -1.]]))


@pytest.mark.parametrize("bad", ["invalid", [[1., 2.]], np.ones((2, 2)), torch.ones(2, 2)])
def test_scaler_rejects_non_numeric_or_matrix_coefficients(bad: object) -> None:
    """Require each coefficient to be a scalar or vector of numbers."""
    with pytest.raises((TypeError, ValueError), match="scale"):
        ScalerAdapter(ScalerAdapterConfig(scale=cast(float, bad)))
    with pytest.raises((TypeError, ValueError), match="bias"):
        ScalerAdapter(ScalerAdapterConfig(scale=1.0, bias=cast(float, bad)))
