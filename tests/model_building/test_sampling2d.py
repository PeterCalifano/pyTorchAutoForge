"""Check pixel values, masks, gradients and ONNX Runtime for 2D bilinear sampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from torch import Tensor, nn
from torch.nn.functional import interpolate, softplus

from pyTorchAutoForge.model_building.sampling2d import (
    Bilinear_resize2d,
    BilinearPointSampler2d,
    BilinearResize2d,
    PixelTransform2d,
    Sample_in_chunks,
)
from tests.onnx_helpers import Cpu_session, Export_opset17


def _Random_case(
    generator: torch.Generator, batch: int, channels: int, height: int, width: int, queries: int
) -> tuple[Tensor, Tensor, Tensor]:
    field_ = torch.randn(batch, channels, height, width, generator=generator)
    mask_ = torch.rand(batch, 1, height, width, generator=generator) > 0.25

    # Include points beyond each edge of the source grid.
    scale_ = torch.tensor([width + 1.0, height + 1.0])
    points_ = torch.rand(batch, queries, 2, generator=generator) * scale_ - 1.0
    if queries >= 4:
        # Exact centres, borders and integer rows/columns exercise zero-weight neighbours.
        points_[:, 0] = torch.tensor([float(width - 1), float(height - 1)])
        points_[:, 1] = torch.tensor([0.0, 0.0])
        points_[:, 2, 0] = torch.floor(points_[:, 2, 0].clamp(0, width - 1))
        points_[:, 3, 1] = torch.floor(points_[:, 3, 1].clamp(0, height - 1))
    return field_, mask_, points_


# ----------------------------------------------------------------------------
# Sparse query semantics
# ----------------------------------------------------------------------------


def test_query_checks_every_channel_and_keeps_batches_separate() -> None:
    """A missing channel invalidates that pixel but leaves the other batch unchanged."""
    field_ = torch.tensor(
        [
            [[[0.0, 2.0], [4.0, 6.0]], [[8.0, 10.0], [12.0, 14.0]]],
            [[[1.0, 3.0], [5.0, 7.0]], [[2.0, 4.0], [6.0, float("nan")]]],
        ]
    )
    points_ = torch.tensor([[[0.5, 0.5], [1.0, 0.0]], [[0.5, 0.5], [1.0, 0.0]]])
    values_, valid_ = BilinearPointSampler2d()(field_, points_)
    assert valid_.tolist() == [[True, True], [False, True]]
    assert values_.tolist() == [[[3.0, 11.0], [2.0, 10.0]], [[0.0, 0.0], [3.0, 4.0]]]


def test_zero_weight_invalid_neighbour_does_not_invalidate_integer_or_border_queries() -> None:
    field_ = torch.tensor([[[[1.0, float("nan"), 3.0], [float("inf"), 5.0, 6.0]]]])
    mask_ = torch.tensor([[[[True, False, True], [False, True, True]]]])
    points_ = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [2.0, 1.0], [2.0, 0.5]]])
    values_, validity_ = BilinearPointSampler2d()(field_, points_, mask_)
    assert validity_.tolist() == [[True, True, True, True, True]]
    assert values_[..., 0].tolist() == [[1.0, 3.0, 5.0, 6.0, 4.5]]


def test_positive_weight_invalid_corner_invalidates_without_renormalization() -> None:
    field_ = torch.tensor([[[[0.0, 10.0], [20.0, 30.0]]]])
    mask_ = torch.tensor([[[[True, True], [True, False]]]])
    points_ = torch.tensor([[[0.5, 0.5], [0.5, 0.0], [0.0, 0.5], [0.999, 0.999]]])
    values_, validity_ = BilinearPointSampler2d()(field_, points_, mask_)
    assert validity_.tolist() == [[False, True, True, False]]
    assert values_[..., 0].tolist() == [[0.0, 5.0, 10.0, 0.0]]


def test_per_axis_support_is_used_when_weight_product_underflows() -> None:
    field_ = torch.zeros(1, 1, 2, 2)
    mask_ = torch.tensor([[[[True, True], [True, False]]]])
    tiny_ = 1e-30  # float32-representable, but tiny * tiny underflows to zero.
    assert torch.tensor(tiny_) * torch.tensor(tiny_) == 0
    points_ = torch.tensor([[[tiny_, tiny_], [tiny_, 0.0], [0.0, tiny_]]])
    _, validity_ = BilinearPointSampler2d()(field_, points_, mask_)
    assert validity_.tolist() == [[False, True, True]]


def test_nonfinite_and_huge_coordinates_are_invalid_zero_and_gradient_safe() -> None:
    bad_ = [float("nan"), float("inf"), -float("inf"), 1e30, -1e30, 3.01, -0.0001]
    rows_ = [[value_, 1.0] for value_ in bad_] + [[1.0, value_] for value_ in bad_]
    for dtype_ in (torch.float16, torch.float32, torch.float64):
        field_ = torch.randn(1, 2, 3, 4, dtype=torch.float64, requires_grad=True)
        points_ = torch.tensor([rows_], dtype=dtype_).requires_grad_(True)
        values_, validity_ = BilinearPointSampler2d()(field_.to(torch.float32), points_)
        assert not validity_.any()
        assert torch.equal(values_, torch.zeros_like(values_))
        values_.sum().backward()
        assert points_.grad is not None
        assert torch.equal(points_.grad, torch.zeros_like(points_.grad))
        assert field_.grad is not None
        assert torch.equal(field_.grad, torch.zeros_like(field_.grad))


def test_nan_and_masked_sources_produce_finite_values_and_gradients() -> None:
    raw_ = torch.tensor([[[[1.0, float("nan"), 2.0], [3.0, 4.0, float("inf")]]]])
    field_ = raw_.clone().requires_grad_(True)
    mask_ = torch.tensor([[[[True, True, False], [True, True, True]]]])
    points_ = torch.tensor([[[0.5, 0.0], [0.0, 0.5], [1.5, 0.5], [2.0, 0.0]]], requires_grad=True)
    values_, validity_ = BilinearPointSampler2d()(field_, points_, mask_)
    assert validity_.tolist() == [[False, True, False, False]]
    values_.sum().backward()
    assert field_.grad is not None
    assert points_.grad is not None
    assert torch.isfinite(field_.grad).all()
    assert torch.isfinite(points_.grad).all()
    # Only the two active corners of the valid query receive value gradients.
    expected_field_grad_ = torch.zeros_like(raw_)
    expected_field_grad_[0, 0, 0, 0] = 0.5
    expected_field_grad_[0, 0, 1, 0] = 0.5
    assert torch.equal(field_.grad, expected_field_grad_)


def test_values_and_coordinate_gradients_pass_float64_gradcheck() -> None:
    generator_ = torch.Generator().manual_seed(7)
    field_ = torch.randn(2, 3, 5, 6, generator=generator_, dtype=torch.float64)
    floors_ = torch.stack(
        [
            torch.randint(0, 5, (2, 9), generator=generator_),
            torch.randint(0, 4, (2, 9), generator=generator_),
        ],
        dim=-1,
    ).double()
    # Stay inside cells (away from the integer kinks of the bilinear surface).
    fractions_ = 0.1 + 0.8 * torch.rand(2, 9, 2, generator=generator_, dtype=torch.float64)
    points_ = (floors_ + fractions_).requires_grad_(True)
    sampler_ = BilinearPointSampler2d()
    for mask in (torch.ones(2, 1, 5, 6, dtype=torch.bool), None):

        def _Run(field_input: Tensor, point_input: Tensor, mask: Tensor | None = mask) -> Tensor:
            return sampler_(field_input, point_input, mask)[0]

        assert torch.autograd.gradcheck(_Run, (field_.requires_grad_(True), points_), eps=1e-6)


def test_integer_and_border_gradient_conventions() -> None:
    field_ = torch.tensor([[[[1.0, 4.0, 9.0], [2.0, 8.0, 32.0]]]], dtype=torch.float64)
    mask_ = torch.tensor([[[[True, False, True], [True, True, True]]]])
    points_ = torch.tensor(
        [[[1.0, 1.0], [2.0, 1.0], [0.0, 0.0], [0.0, 1.0]]], dtype=torch.float64, requires_grad=True
    )
    values_, validity_ = BilinearPointSampler2d()(field_, points_, mask_)
    assert validity_.all()
    values_.sum().backward()
    assert points_.grad is not None
    # (1, 1): forward difference to supported (2, 1); y is the last row, so zero.
    # (2, 1): last column and last row, both one-sided derivatives are zero.
    # (0, 0): x-neighbour (1, 0) is unsupported -> zero; y-neighbour difference 2 - 1.
    # (0, 1): forward difference 8 - 2 along x; last row along y.
    assert points_.grad[0].tolist() == [[24.0, 0.0], [0.0, 0.0], [0.0, 1.0], [6.0, 0.0]]


def test_empty_queries_singletons_and_empty_batch() -> None:
    field_ = torch.randn(2, 3, 4, 5)
    values_, validity_ = BilinearPointSampler2d()(field_, torch.zeros(2, 0, 2))
    assert values_.shape == (2, 0, 3)
    assert validity_.shape == (2, 0)
    single_ = torch.tensor([[[[7.0]]]])
    values_, validity_ = BilinearPointSampler2d()(
        single_, torch.tensor([[[0.0, 0.0], [0.0, 1e-6]]])
    )
    assert values_[..., 0].tolist() == [[7.0, 0.0]]
    assert validity_.tolist() == [[True, False]]
    values_, validity_ = BilinearPointSampler2d()(torch.zeros(0, 2, 3, 3), torch.zeros(0, 4, 2))
    assert values_.shape == (0, 4, 2)
    assert validity_.shape == (0, 4)


def test_double_and_half_dtypes_keep_field_dtype() -> None:
    field_ = torch.arange(6.0).reshape(1, 1, 2, 3)
    points_ = torch.tensor([[[0.5, 0.5], [2.0, 1.0]]])
    for dtype_ in (torch.float16, torch.float64):
        values_, validity_ = BilinearPointSampler2d()(field_.to(dtype_), points_.to(dtype_))
        assert values_.dtype == dtype_
        assert validity_.all()
        assert values_[..., 0].double().tolist() == [[2.0, 5.0]]


def test_query_rejects_unsupported_layouts_and_dtypes() -> None:
    mask_shape_mismatch_ = torch.ones(1, 1, 3, 4, dtype=torch.bool)
    cases_ = [
        (torch.zeros(1, 3, 3), torch.zeros(1, 2, 2), None, ValueError, "B, C, H, W"),
        (torch.zeros(1, 1, 0, 3), torch.zeros(1, 2, 2), None, ValueError, "H and W"),
        (torch.zeros(1, 1, 3, 3), torch.zeros(1, 2, 3), None, ValueError, "B, Q, 2"),
        (torch.zeros(2, 1, 3, 3), torch.zeros(1, 2, 2), None, ValueError, "Batch mismatch"),
        (torch.zeros(1, 1, 3, 3), torch.zeros(1, 2, 2), mask_shape_mismatch_, ValueError, "shape"),
        (torch.zeros(1, 1, 2, 2).long(), torch.zeros(1, 1, 2), None, TypeError, "image"),
        (torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2).long(), None, TypeError, "points_xy"),
        (torch.zeros(1, 1, 2, 2), torch.zeros(1, 1, 2), torch.ones(1, 1, 2, 2), TypeError, "bool"),
    ]
    for field_, points_, mask_, error_, match_ in cases_:
        with pytest.raises(error_, match=match_):
            BilinearPointSampler2d()(field_, points_, mask_)


# ----------------------------------------------------------------------------
# Host chunking and gradients
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 8])
def test_query_values_and_gradients_across_chunks(chunk_size: int | None) -> None:
    """The plane 2x + 4y has constant slopes away from the last row and column."""
    field_ = torch.tensor([[[[0.0, 2.0], [4.0, 6.0]]]], requires_grad=True)
    points_ = torch.tensor(
        [[[0.5, 0.5], [1.0, 1.0], [0.0, 0.5], [0.25, 0.0], [2.0, 1.0]]], requires_grad=True
    )
    sampler_ = BilinearPointSampler2d()
    if chunk_size is None:
        values_, valid_ = sampler_(field_, points_)
    else:
        values_, valid_ = sampler_.forward_chunked(field_, points_, chunk_size=chunk_size)
    assert values_[0, :, 0].tolist() == [3.0, 6.0, 2.0, 0.5, 0.0]
    assert valid_.tolist() == [[True, True, True, True, False]]

    # Add a quarter for the centre to each corner. The last three valid points
    # contribute one at bottom right, halves on the left and 3/4, 1/4 at the top.
    values_.sum().backward()
    torch.testing.assert_close(field_.grad, torch.tensor([[[[1.5, 0.5], [0.75, 1.25]]]]))
    torch.testing.assert_close(
        points_.grad, torch.tensor([[[2.0, 4.0], [0.0, 0.0], [2.0, 4.0], [2.0, 4.0], [0.0, 0.0]]])
    )


def test_empty_query_chunking_and_invalid_chunk_size() -> None:
    field_ = torch.randn(1, 2, 3, 3)
    values_, validity_ = BilinearPointSampler2d().forward_chunked(
        field_, torch.zeros(1, 0, 2), chunk_size=4
    )
    assert values_.shape == (1, 0, 2)
    assert validity_.shape == (1, 0)
    with pytest.raises(ValueError, match="chunk_size"):
        BilinearPointSampler2d().forward_chunked(field_, torch.zeros(1, 2, 2), chunk_size=0)


def test_sample_in_chunks_rejects_bool_and_float_chunk_size() -> None:
    calls_: list[int] = []

    def _Count_query(chunk: Tensor) -> tuple[Tensor, Tensor]:
        calls_.append(chunk.shape[1])
        return chunk[..., :1], torch.ones(chunk.shape[:2], dtype=torch.bool)

    # True is not the size 1, and 1.5 is not a size even when there is nothing to slice.
    for num_queries_ in (0, 3):
        for chunk_size_ in (True, 1.5):
            with pytest.raises(TypeError, match="chunk_size must be an int"):
                Sample_in_chunks(
                    _Count_query,
                    torch.zeros(1, num_queries_, 2),
                    chunk_size_,  # type: ignore[arg-type]
                )

    # The check runs before the sampler is called.
    assert calls_ == []


def test_source_mutation_is_observed_by_the_next_call() -> None:
    field_ = torch.zeros(1, 1, 2, 2)
    mask_ = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    points_ = torch.tensor([[[0.5, 0.0]]])
    sampler_ = BilinearPointSampler2d()
    first_ = sampler_.forward_chunked(field_, points_, mask_, chunk_size=1)

    # Verify a later call does not reuse the previous values or validity mask.
    field_[0, 0, 0, 1] = 8.0
    second_ = sampler_.forward_chunked(field_, points_, mask_, chunk_size=1)

    # Change support independently of the source values.
    mask_[0, 0, 0, 0] = False
    third_ = sampler_(field_, points_, mask_)
    assert first_[0].item() == 0.0
    assert second_[0].item() == 4.0
    assert third_[1].tolist() == [[False]]
    assert third_[0].item() == 0.0


# ----------------------------------------------------------------------------
# Dense half-pixel resize
# ----------------------------------------------------------------------------

_RESIZE_CASES = [
    ((4, 4), (2, 2)),
    ((4, 4), (8, 8)),
    ((5, 7), (3, 11)),
    ((3, 5), (5, 3)),
    ((1, 6), (4, 6)),
    ((6, 1), (6, 5)),
    ((1, 1), (3, 2)),
    ((7, 9), (7, 9)),
    ((9, 6), (6, 4)),
]


def test_dense_resize_matches_pytorch_on_valid_pixels() -> None:
    generator_ = torch.Generator().manual_seed(2)
    for input_size_, output_size_ in _RESIZE_CASES:
        field_ = torch.randn(2, 3, *input_size_, generator=generator_)

        # Compare fully supported outputs with native bilinear interpolation.
        native_ = interpolate(field_, size=output_size_, mode="bilinear", align_corners=False)
        values_, validity_ = BilinearResize2d(output_size_)(field_)
        assert values_.shape == (2, 3, *output_size_)
        assert validity_.shape == (2, 1, *output_size_)
        assert validity_.all()
        np.testing.assert_allclose(values_.numpy(), native_.numpy(), rtol=1e-5, atol=2e-6)

        # Exercise masks and missing channel values at the same resolutions.
        mask_ = torch.rand(2, 1, *input_size_, generator=generator_) > 0.3
        field_[1, 1, 0, 0] = float("nan")
        values_, validity_ = Bilinear_resize2d(field_, output_size_, mask_)
        # Check zero fill and compare valid samples with native interpolation.
        expanded_ = validity_.expand_as(values_)
        assert torch.all(values_[~expanded_] == 0)
        sanitized_ = interpolate(
            torch.nan_to_num(field_, nan=0.0),
            size=output_size_,
            mode="bilinear",
            align_corners=False,
        )
        np.testing.assert_allclose(
            values_[expanded_].numpy(), sanitized_[expanded_].numpy(), rtol=1e-5, atol=2e-6
        )


def test_dense_resize_respects_zero_weight_neighbours_and_replicates_borders() -> None:
    """Only the last two rows and columns use the lower right pixel of a 2 by 2 image."""
    field_ = torch.tensor([[[[0.0, 2.0], [4.0, 6.0]]]])
    mask_ = torch.tensor([[[[True, True], [True, False]]]])
    values_, valid_ = Bilinear_resize2d(field_, (3, 3), mask_)
    assert values_[0, 0].tolist() == [[0.0, 1.0, 2.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]]
    assert valid_[0, 0].tolist() == [[True, True, True], [True, False, False], [True, False, False]]

    # Three valid corners cannot fill the missing fourth in a 2 by 2 average.
    centre_, valid_ = Bilinear_resize2d(field_, (1, 1), mask_)
    assert not valid_.item()
    assert centre_.item() == 0.0


def test_dense_exact_centres_ignore_float_rounding() -> None:
    # (2 * column + 1) * 3 / (2 * output_width) - 0.5 == 1 exactly, but float32
    # half-pixel arithmetic lands just above (3->21) or below (3->37) the centre.
    field_ = torch.tensor([[[[10.0, 20.0, 30.0]]]])
    for output_width_, column_, unsupported_neighbour_ in ((21, 10, 2), (37, 18, 0)):
        mask_ = torch.ones(1, 1, 1, 3, dtype=torch.bool)
        mask_[..., unsupported_neighbour_] = False
        values_, validity_ = Bilinear_resize2d(field_, (1, output_width_), mask_)
        assert validity_[0, 0, 0, column_].item()
        assert values_[0, 0, 0, column_].item() == 20.0


def test_dense_resize_supports_outputs_larger_than_input_and_dtypes() -> None:
    field_ = torch.arange(6.0, dtype=torch.float64).reshape(1, 1, 2, 3)
    values_, validity_ = BilinearResize2d((5, 8))(field_)
    reference_ = interpolate(field_, size=(5, 8), mode="bilinear", align_corners=False)
    assert values_.dtype == torch.float64
    assert validity_.all()
    np.testing.assert_allclose(values_.numpy(), reference_.numpy(), rtol=1e-12, atol=1e-12)
    half_values_, _ = BilinearResize2d((5, 8))(field_.half())
    assert half_values_.dtype == torch.float16


def test_dense_resize_gradients_match_interpolate() -> None:
    generator_ = torch.Generator().manual_seed(9)
    field_ = torch.randn(1, 2, 5, 6, generator=generator_, dtype=torch.float64)
    weights_ = torch.randn(1, 2, 7, 4, generator=generator_, dtype=torch.float64)
    ours_ = field_.clone().requires_grad_(True)
    native_ = field_.clone().requires_grad_(True)
    (BilinearResize2d((7, 4))(ours_)[0] * weights_).sum().backward()
    (
        interpolate(native_, size=(7, 4), mode="bilinear", align_corners=False) * weights_
    ).sum().backward()
    assert ours_.grad is not None
    assert native_.grad is not None
    np.testing.assert_allclose(ours_.grad.numpy(), native_.grad.numpy(), rtol=1e-10, atol=1e-12)


def test_resize_rejects_unsupported_output_sizes() -> None:
    field_ = torch.zeros(1, 1, 2, 2)
    cases_ = [((0, 3), ValueError), ((2, -1), ValueError), ((2, 3, 4), ValueError)]
    # Fractional or Boolean extents must not be silently truncated or cast.
    cases_ += [((2.9, 3.1), TypeError), ((2, 3.0), TypeError), ((True, 3), TypeError)]
    for size_, error_ in cases_:
        with pytest.raises(error_, match="output_size"):
            BilinearResize2d(size_)  # type: ignore[arg-type]
        with pytest.raises(error_, match="output_size"):
            Bilinear_resize2d(field_, size_)  # type: ignore[arg-type]
        with pytest.raises(error_, match="target_size"):
            PixelTransform2d.for_resize((2, 2), size_)  # type: ignore[arg-type]
        with pytest.raises(error_, match="source_size"):
            PixelTransform2d.for_resize(size_, (2, 2))  # type: ignore[arg-type]


# ----------------------------------------------------------------------------
# Pixel transforms
# ----------------------------------------------------------------------------


def test_pixel_transforms_compose_invert_and_match_dense_sampling() -> None:
    crop_ = PixelTransform2d.for_crop(top=3, left=5)
    resize_ = PixelTransform2d.for_resize((12, 20), (6, 40))
    combined_ = crop_.then(resize_)
    points_ = torch.tensor([[5.0, 3.0], [9.25, 7.5], [24.0, 14.0]], dtype=torch.float64)
    expected_ = torch.tensor([[0.5, -0.25], [9.0, 2.0], [38.5, 5.25]], dtype=torch.float64)
    torch.testing.assert_close(combined_.apply(points_), expected_)
    torch.testing.assert_close(combined_.inverse().apply(combined_.apply(points_)), points_)
    # Interior dense samples equal sparse queries at inverse-mapped centres.
    generator_ = torch.Generator().manual_seed(1)
    field_ = torch.randn(1, 2, 6, 10, generator=generator_, dtype=torch.float64)
    dense_, _ = BilinearResize2d((9, 4))(field_)
    to_source_ = PixelTransform2d.for_resize((6, 10), (9, 4)).inverse()
    rows_, columns_ = torch.meshgrid(
        torch.arange(9, dtype=torch.float64), torch.arange(4, dtype=torch.float64), indexing="ij"
    )
    grid_ = torch.stack([columns_, rows_], dim=-1).reshape(1, -1, 2)
    sparse_, validity_ = BilinearPointSampler2d()(field_, to_source_.apply(grid_))
    inside_ = validity_[0]
    dense_flat_ = dense_.flatten(2).transpose(1, 2)[0]
    torch.testing.assert_close(sparse_[0][inside_], dense_flat_[inside_], rtol=1e-12, atol=1e-12)
    assert not inside_.all()  # The sparse rule does not replicate borders.


def test_pixel_transform_validation() -> None:
    with pytest.raises(ValueError, match="positive"):
        PixelTransform2d(scale_x=0.0)
    with pytest.raises(ValueError, match="finite"):
        PixelTransform2d(offset_y=float("nan"))
    with pytest.raises(ValueError, match="positive"):
        PixelTransform2d.for_resize((0, 2), (2, 2))
    with pytest.raises(TypeError, match="top"):
        PixelTransform2d.for_crop(top=True, left=1)
    with pytest.raises(TypeError, match="left"):
        PixelTransform2d.for_crop(top=0, left=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="trailing axis"):
        PixelTransform2d().apply(torch.zeros(3, 3))
    with pytest.raises(ValueError, match="trailing axis"):
        PixelTransform2d().apply(torch.tensor(1.0))
    # Integer pixels would silently truncate the half-pixel offset (0.5 -> 0).
    with pytest.raises(TypeError, match="floating point"):
        PixelTransform2d.for_resize((2, 2), (4, 4)).apply(torch.tensor([[0, 1]]))


# ----------------------------------------------------------------------------
# ONNX opset 17 export and ONNX Runtime parity
# ----------------------------------------------------------------------------


class _TupleInputs(nn.Module):
    """Thin adapter for OnnxModelHandler, which passes tuple samples as one argument."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, inputs: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        return self.module(*inputs)


def _Export(
    module: nn.Module,
    sample: tuple[Tensor, ...],
    path: Path,
    names: tuple[list[str], list[str]],
    dynamic_axes: dict[str, dict[int, str]],
) -> Path:
    """Export a sampling module to opset 17 and check the saved graph.

    Args:
        module: Sampling module that takes the sample tensors as separate arguments.
        sample: Example inputs, in the order of the input names.
        path: Destination under the test's temporary directory.
        names: Input and output names in graph order.
        dynamic_axes: Symbolic dimensions by tensor name and axis.

    Returns:
        The path of the exported graph.
    """
    # The exporter passes a tuple sample as one argument. _TupleInputs unpacks it, so the
    # sampler keeps its public forward signature.
    exported_ = Export_opset17(_TupleInputs(module).eval(), sample, path, names, dynamic_axes)

    # Check the exported graph and its public input and output names.
    model_ = onnx.load(str(exported_))
    onnx.checker.check_model(model_, full_check=True)
    assert {(entry_.domain, entry_.version) for entry_ in model_.opset_import} == {("", 17)}
    assert [node_.name for node_ in model_.graph.input] == names[0]
    assert [node_.name for node_ in model_.graph.output] == names[1]
    return exported_


_QUERY_PROFILES = [
    (2, 3, 5, 7, 23),
    (1, 1, 1, 1, 5),
    (3, 2, 1, 6, 9),
    (1, 4, 6, 1, 9),
    (2, 1, 32, 48, 300),
    (1, 2, 5, 7, 0),
]


@pytest.mark.export
def test_query_graph_opset17_matches_eager_for_all_outputs(tmp_path: Path) -> None:
    for with_mask_ in (True, False):
        generator_ = torch.Generator().manual_seed(21)
        field_, mask_, points_ = _Random_case(generator_, 2, 3, 5, 7, 11)
        names_ = ["field", "points_xy", *(["mask"] if with_mask_ else [])]
        dynamic_axes_ = {
            "field": {0: "batch", 1: "channels", 2: "height", 3: "width"},
            "points_xy": {0: "batch", 1: "queries"},
            "values": {0: "batch", 1: "queries", 2: "channels"},
            "validity": {0: "batch", 1: "queries"},
        }
        if with_mask_:
            dynamic_axes_["mask"] = {0: "batch", 2: "height", 3: "width"}
        sample_ = (field_, points_, mask_) if with_mask_ else (field_, points_)
        path_ = _Export(
            BilinearPointSampler2d(),
            sample_,
            tmp_path / f"query_{with_mask_}.onnx",
            (names_, ["values", "validity"]),
            dynamic_axes_,
        )

        # Reuse the exported query graph across varying runtime profiles.
        session_ = Cpu_session(path_)
        for profile_ in _QUERY_PROFILES:
            field_, mask_, points_ = _Random_case(generator_, *profile_)
            field_[0, 0, 0, 0] = float("nan")
            if profile_[-1] >= 6:
                points_[0, 4] = torch.tensor([float("nan"), 0.0])
                points_[0, 5] = torch.tensor([1e30, -float("inf")])
            inputs_ = (field_, points_, mask_) if with_mask_ else (field_, points_)
            expected_values_, expected_validity_ = BilinearPointSampler2d()(*inputs_)

            # Pass NumPy arrays under the input names used at export.
            feed_ = {
                name_: tensor_.numpy() for name_, tensor_ in zip(names_, inputs_, strict=False)
            }
            values_, validity_ = session_.run(None, feed_)

            # Check the runtime output sizes, dtypes and mask before comparing values.
            assert values_.shape == tuple(expected_values_.shape)
            assert values_.dtype == np.float32
            assert validity_.dtype == np.bool_
            np.testing.assert_array_equal(validity_, expected_validity_.numpy())
            np.testing.assert_allclose(values_, expected_values_.numpy(), rtol=1e-6, atol=1e-6)
            assert np.all(values_[~validity_] == 0)
            assert np.isfinite(values_).all()


@pytest.mark.export
def test_resize_graph_opset17_matches_eager_for_all_outputs(tmp_path: Path) -> None:
    generator_ = torch.Generator().manual_seed(4)
    output_size_ = (9, 13)
    field_ = torch.randn(2, 3, 6, 5, generator=generator_)
    mask_ = torch.rand(2, 1, 6, 5, generator=generator_) > 0.2
    dynamic_axes_ = {
        "field": {0: "batch", 1: "channels", 2: "height", 3: "width"},
        "mask": {0: "batch", 2: "height", 3: "width"},
        "values": {0: "batch", 1: "channels"},
        "validity": {0: "batch"},
    }
    names_ = (["field", "mask"], ["values", "validity"])
    path_ = _Export(
        BilinearResize2d(output_size_),
        (field_, mask_),
        tmp_path / "resize.onnx",
        names_,
        dynamic_axes_,
    )
    session_ = Cpu_session(path_)
    for shape_ in [
        (2, 3, 6, 5),
        (1, 1, 1, 1),
        (3, 2, 1, 7),
        (1, 4, 20, 3),
        (1, 1, 9, 13),
        (2, 2, 40, 52),
    ]:
        field_ = torch.randn(*shape_, generator=generator_)
        field_[0, 0, 0, -1] = float("inf")
        mask_ = torch.rand(shape_[0], 1, *shape_[2:], generator=generator_) > 0.2
        expected_values_, expected_validity_ = BilinearResize2d(output_size_)(field_, mask_)
        values_, validity_ = session_.run(None, {"field": field_.numpy(), "mask": mask_.numpy()})
        np.testing.assert_array_equal(validity_, expected_validity_.numpy())
        np.testing.assert_allclose(values_, expected_values_.numpy(), rtol=1e-6, atol=1e-6)


class _TinyDensePredictor(nn.Module):
    """Small CNN fixture producing a positive one-channel field and a dense resize."""

    def __init__(self, output_size: tuple[int, int]) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 1, 3, stride=2, padding=1)
        )
        self.resize = BilinearResize2d(output_size)

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        field_ = softplus(self.body(image))
        resized_, validity_ = self.resize(field_)
        return field_, resized_, validity_


@pytest.mark.export
def test_separate_dense_and_query_graphs_reuse_one_field_with_host_chunks(tmp_path: Path) -> None:
    torch.manual_seed(0)
    predictor_ = _TinyDensePredictor((20, 28)).eval()
    image_ = torch.rand(1, 3, 16, 24)
    dense_path_ = _Export(
        predictor_,
        (image_,),
        tmp_path / "dense.onnx",
        (["image"], ["field", "resized", "resized_validity"]),
        {"image": {0: "batch", 2: "height", 3: "width"}, "field": {0: "batch", 2: "fh", 3: "fw"}},
    )
    query_names_ = ["field", "points_xy"]
    query_path_ = _Export(
        BilinearPointSampler2d(),
        (torch.rand(1, 1, 8, 12), torch.rand(1, 5, 2)),
        tmp_path / "query.onnx",
        (query_names_, ["values", "validity"]),
        {
            "field": {0: "batch", 2: "height", 3: "width"},
            "points_xy": {0: "batch", 1: "queries"},
            "values": {0: "batch", 1: "queries"},
            "validity": {0: "batch", 1: "queries"},
        },
    )

    # Execute each graph on the CPU using a new input size.
    dense_session_, query_session_ = Cpu_session(dense_path_), Cpu_session(query_path_)
    image_ = torch.rand(1, 3, 22, 30)
    with torch.no_grad():
        eager_field_, eager_resized_, eager_validity_ = predictor_(image_)
    field_, resized_, resized_validity_ = dense_session_.run(None, {"image": image_.numpy()})
    np.testing.assert_allclose(field_, eager_field_.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(resized_, eager_resized_.numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(resized_validity_, eager_validity_.numpy())

    # Build query points spanning the predicted field and its exterior.
    height_, width_ = field_.shape[2:]
    points_ = torch.rand(1, 37, 2) * torch.tensor([width_ + 1.0, height_ + 1.0]) - 0.5
    calls_: list[int] = []

    # Feed each slice to the same runtime session and record its length.
    def _Run_chunk(chunk: Tensor) -> tuple[Tensor, Tensor]:
        calls_.append(chunk.shape[1])
        values_, validity_ = query_session_.run(None, {"field": field_, "points_xy": chunk.numpy()})
        return torch.from_numpy(values_), torch.from_numpy(validity_)

    # Verify the results and call sizes for complete chunks and the final remainder.
    values_, validity_ = Sample_in_chunks(_Run_chunk, points_, chunk_size=10)
    expected_values_, expected_validity_ = BilinearPointSampler2d()(
        torch.from_numpy(field_), points_
    )
    assert calls_ == [10, 10, 10, 7]
    assert torch.equal(validity_, expected_validity_)
    torch.testing.assert_close(values_, expected_values_, rtol=1e-6, atol=1e-6)

    # Check that an empty runtime query preserves output metadata.
    empty_values_, empty_validity_ = Sample_in_chunks(
        _Run_chunk, torch.zeros(1, 0, 2), chunk_size=10
    )
    assert empty_values_.shape == (1, 0, 1)
    assert empty_validity_.shape == (1, 0)
