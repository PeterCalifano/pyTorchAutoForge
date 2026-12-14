"""Sample or resize a two-dimensional field and return a Boolean valid mask.

Integer coordinates in ``(x, y)`` order address pixel centres. The x axis runs
along the width and y along the height. The caller chooses the units of the
channels, such as colour or inverse depth.

* :class:`BilinearPointSampler2d` accepts points in ``[0, W - 1] x [0, H - 1]``.
* :class:`BilinearResize2d` uses the half-pixel mapping of PyTorch bilinear
  interpolation with ``align_corners=False`` and replicates the border.

Every neighbour with positive weight must be valid and finite in every
channel. Invalid outputs have value zero and a false mask. An exact pixel
centre needs only that pixel. Use :func:`Sample_in_chunks` outside exported
graphs to limit the number of queries in one call.

Both modules export to ONNX opset 17 with dynamic input sizes.
:class:`BilinearResize2d` keeps a fixed output size. The input checks are
skipped during export, so the exported graph does not check its inputs.

Example:
    >>> import torch
    >>> field = torch.arange(6.0).reshape(1, 1, 2, 3)
    >>> queries = torch.tensor([[[0.5, 0.0], [2.0, 1.0], [2.5, 0.0]]])
    >>> values, valid_mask = BilinearPointSampler2d()(field, queries)
    >>> values[..., 0].tolist(), valid_mask.tolist()
    ([[0.5, 5.0, 0.0]], [[True, True, False]])
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from pyTorchAutoForge.model_building._validation import (
    _Require_int,
    _Require_positive_int,
    _Require_positive_int_pair,
)

__all__ = [
    "BilinearPointSampler2d",
    "BilinearResize2d",
    "Bilinear_resize2d",
    "PixelTransform2d",
    "Sample_in_chunks",
]


def _Check_field(image: Tensor, mask: Tensor | None) -> None:
    """Raise informative errors for unsupported field or mask layouts.

    Args:
        image: Candidate ``[B, C, H, W]`` floating tensor.
        mask: Optional candidate ``[B, 1, H, W]`` Boolean mask.

    Raises:
        ValueError: The field rank, channel or spatial extent is invalid, or the
            mask shape does not match the field.
        TypeError: The field is not floating point or the mask is not Boolean.
    """
    # Skip eager layout checks during export to keep shape dimensions dynamic.
    if torch.onnx.is_in_onnx_export():
        return

    # Validate the field before reading its channel and spatial extents.
    if image.dim() != 4:
        raise ValueError(f"image must have shape [B, C, H, W]; got {tuple(image.shape)}.")
    if not image.is_floating_point():
        raise TypeError(f"image must be floating point; got {image.dtype}.")
    if image.shape[1] < 1 or image.shape[2] < 1 or image.shape[3] < 1:
        raise ValueError(f"image needs C, H and W >= 1; got {tuple(image.shape)}.")

    # Require one Boolean valid flag per pixel when a mask is supplied.
    if mask is None:
        return
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be torch.bool; got {mask.dtype}.")
    expected_ = (image.shape[0], 1, image.shape[2], image.shape[3])
    if tuple(mask.shape) != expected_:
        raise ValueError(f"mask must have shape {expected_}; got {tuple(mask.shape)}.")


def _Mask_invalid_values(
    image: Tensor,
    mask: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Return finite channel values and the valid pixels shared by every query."""
    _Check_field(image, mask)

    # Replace non-finite values so zero weights cannot spread NaNs.
    finite_ = torch.isfinite(image)
    values_ = torch.where(finite_, image, torch.zeros_like(image))

    # Reduce across channels to require a finite value in every channel.
    valid_mask_ = finite_.all(dim=1, keepdim=True)
    if mask is not None:
        valid_mask_ = valid_mask_ & mask
    return values_, valid_mask_


def _Check_queries(points_xy: Tensor, batch_size: int) -> None:
    """Raise informative errors for unsupported query layouts outside ONNX export.

    Args:
        points_xy: Candidate ``[B, Q, 2]`` floating query tensor.
        batch_size: Expected batch size ``B`` of the field.

    Raises:
        ValueError: The query shape or batch size is unsupported.
        TypeError: The queries are not floating point.
    """
    if torch.onnx.is_in_onnx_export():
        return
    if points_xy.dim() != 3 or points_xy.shape[2] != 2:
        raise ValueError(f"points_xy must have shape [B, Q, 2]; got {tuple(points_xy.shape)}.")
    if not points_xy.is_floating_point():
        raise TypeError(f"points_xy must be floating point; got {points_xy.dtype}.")
    if points_xy.shape[0] != batch_size:
        raise ValueError(f"Batch mismatch: field {batch_size} versus queries {points_xy.shape[0]}.")


def _Bilinear_sample(
    values: Tensor,
    valid_mask: Tensor,
    points_xy: Tensor,
) -> tuple[Tensor, Tensor]:
    """Gather and interpolate four neighbours for each sparse query.

    Args:
        values: ``[B, C, H, W]`` field with non-finite values replaced by zero.
        valid_mask: ``[B, 1, H, W]`` Boolean mask of the usable pixels.
        points_xy: ``[B, Q, 2]`` floating source-pixel ``(x, y)`` queries.

    Returns:
        ``([B, Q, C] values, [B, Q] Boolean valid mask)``.
    """
    _Check_queries(points_xy, values.shape[0])
    batch_size_, num_channels_, height_, width_ = values.shape

    # Use at least float32 for coordinate arithmetic and blending.
    coordinate_dtype_ = torch.promote_types(points_xy.dtype, torch.float32)
    blend_dtype_ = torch.promote_types(values.dtype, torch.float32)
    queries_ = points_xy.to(coordinate_dtype_)
    query_x_ = queries_[..., 0]
    query_y_ = queries_[..., 1]
    max_x_ = width_ - 1
    max_y_ = height_ - 1

    # Reject non-finite and out-of-bounds coordinates before converting to indices.
    in_domain_ = (
        torch.isfinite(query_x_)
        & torch.isfinite(query_y_)
        & (query_x_ >= 0)
        & (query_x_ <= max_x_)
        & (query_y_ >= 0)
        & (query_y_ <= max_y_)
    )

    # Substitute a safe centre for every invalid query before flooring or casting.
    safe_x_ = torch.where(in_domain_, query_x_, torch.zeros_like(query_x_))
    safe_y_ = torch.where(in_domain_, query_y_, torch.zeros_like(query_y_))

    # Split safe coordinates into integer centres and fractional offsets.
    floor_x_ = torch.floor(safe_x_)
    floor_y_ = torch.floor(safe_y_)
    fraction_x_ = safe_x_ - floor_x_
    fraction_y_ = safe_y_ - floor_y_

    # Clamp the upper corner to replicate the final centre at the border.
    x0_ = floor_x_.long()
    y0_ = floor_y_.long()
    x1_ = torch.clamp(floor_x_ + 1, max=max_x_).long()
    y1_ = torch.clamp(floor_y_ + 1, max=max_y_).long()

    # Use integer indices into flattened views to avoid float rounding.
    flat_values_ = values.reshape(batch_size_, num_channels_, height_ * width_)
    flat_mask_ = valid_mask.reshape(batch_size_, height_ * width_)

    # Gather [B, C, Q] values and [B, Q] valid flags from the same indices.
    def _Gather_corner(flat_index: Tensor) -> tuple[Tensor, Tensor]:
        """Read a corner value and its valid flag with matching flattened pixel indices."""
        corner_values_ = torch.gather(
            flat_values_, 2, flat_index.unsqueeze(1).expand(-1, num_channels_, -1)
        )
        return corner_values_.to(blend_dtype_), torch.gather(flat_mask_, 1, flat_index)

    # Convert each (x, y) corner to a row-major index y * width + x. Suffix ij names the
    # corner at row y_i and column x_j.
    value00_, valid00_ = _Gather_corner(y0_ * width_ + x0_)
    value01_, valid01_ = _Gather_corner(y0_ * width_ + x1_)
    value10_, valid10_ = _Gather_corner(y1_ * width_ + x0_)
    value11_, valid11_ = _Gather_corner(y1_ * width_ + x1_)

    # Require a valid corner wherever its per-axis weight is positive.
    has_x1_weight_ = fraction_x_ > 0
    has_y1_weight_ = fraction_y_ > 0
    validity_ = (
        in_domain_
        & valid00_
        & (valid01_ | ~has_x1_weight_)
        & (valid10_ | ~has_y1_weight_)
        & (valid11_ | ~(has_x1_weight_ & has_y1_weight_))
    )

    # Copy a used corner into each invalid neighbour, so an invalid pixel with zero weight
    # cannot change the output or its gradients.
    value01_ = torch.where(valid01_.unsqueeze(1), value01_, value00_)
    value10_ = torch.where(valid10_.unsqueeze(1), value10_, value00_)
    replicated11_ = torch.where(has_y1_weight_.unsqueeze(1), value10_, value01_)
    value11_ = torch.where(valid11_.unsqueeze(1), value11_, replicated11_)

    # Broadcast one weight across channels and blend width before height.
    weight_x_ = fraction_x_.to(blend_dtype_).unsqueeze(1)
    weight_y_ = fraction_y_.to(blend_dtype_).unsqueeze(1)
    top_ = (1 - weight_x_) * value00_ + weight_x_ * value01_
    bottom_ = (1 - weight_x_) * value10_ + weight_x_ * value11_
    blended_ = (1 - weight_y_) * top_ + weight_y_ * bottom_

    # Zero invalid queries before restoring the field dtype and [B, Q, C] layout.
    sampled_ = torch.where(validity_.unsqueeze(1), blended_, torch.zeros_like(blended_))
    return sampled_.to(values.dtype).transpose(1, 2), validity_


def Sample_in_chunks(
    sample_fn: Callable[[Tensor], tuple[Tensor, Tensor]],
    points_xy: Tensor,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Split a large query batch into ordered chunks and concatenate the outputs.

    The callable receives ``points_xy[:, start:stop]`` slices in increasing
    order and must return ``([B, q, C] values, [B, q] valid mask)``. Under
    ``torch.no_grad()`` only one chunk's temporary tensors are alive at a time.
    With autograd every chunk's intermediates stay until backward. The
    concatenated result always holds all ``Q`` outputs. An empty query calls the
    sampler once to get the correct dtype and channel count. Use this function
    in Python, not inside an exported graph, for example with an ONNX Runtime
    session.

    Args:
        sample_fn: Callable mapping one query slice to ``(values, valid_mask)``.
        points_xy: ``[B, Q, 2]`` query tensor.
        chunk_size: Positive maximum number of queries per call.

    Returns:
        ``(values, valid_mask)`` concatenated along the query axis.

    Raises:
        TypeError: ``chunk_size`` is not an ``int`` (``bool`` included).
        ValueError: ``chunk_size`` is not positive or ``points_xy`` is not
            three-dimensional.

    Example:
        >>> field = torch.arange(4.0).reshape(1, 1, 2, 2)
        >>> sampler = BilinearPointSampler2d()
        >>> queries = torch.tensor([[[0.5, 0.5], [1.0, 0.0], [3.0, 0.0]]])
        >>> values, valid_mask = Sample_in_chunks(
        ...     lambda chunk: sampler(field, chunk), queries, chunk_size=2
        ... )
        >>> values[..., 0].tolist(), valid_mask.tolist()
        ([[1.5, 1.0, 0.0]], [[True, True, False]])
    """
    # Validate the chunk size and query rank before slicing. Check the type here because
    # zero queries return before range() would reject a float.
    _Require_positive_int("chunk_size", chunk_size)
    if points_xy.dim() != 3:
        raise ValueError(f"points_xy must have shape [B, Q, 2]; got {tuple(points_xy.shape)}.")

    # Ask the sampler for dtype and channel metadata even for an empty query.
    num_queries_ = points_xy.shape[1]
    if num_queries_ == 0:
        return sample_fn(points_xy)

    # Keep chunk results in query order for concatenation.
    value_chunks_: list[Tensor] = []
    validity_chunks_: list[Tensor] = []
    for start_ in range(0, num_queries_, chunk_size):
        values_, validity_ = sample_fn(points_xy[:, start_ : start_ + chunk_size])
        value_chunks_.append(values_)
        validity_chunks_.append(validity_)
    return torch.cat(value_chunks_, dim=1), torch.cat(validity_chunks_, dim=1)


class BilinearPointSampler2d(nn.Module):
    """Sample a field at sparse pixel coordinates and report which values are valid.

    Every neighbour with nonzero weight must be finite in all channels and
    marked valid. The sampler checks each axis separately, so a product that
    underflows to zero cannot hide a missing neighbour. Non-finite or out-of-range
    coordinates are invalid. The sampler computes weights and interpolates in
    at least float32 before converting to the field dtype.

    Gradients flow to the contributing pixels and to valid query coordinates.
    At an integer centre the derivative along each axis is the forward difference
    to the next pixel. It is zero at the last centre or if the next pixel is
    invalid. Invalid queries give zero gradients for both values and coordinates.

    Example:
        >>> sampler = BilinearPointSampler2d()
        >>> field = torch.tensor([[[[0.0, 1.0], [2.0, float("nan")]]]])
        >>> queries = torch.tensor([[[1.0, 0.0], [0.25, 0.0], [0.5, 0.5], [-0.1, 0.0]]])
        >>> values, valid_mask = sampler(field, queries)
        >>> values[..., 0].tolist(), valid_mask.tolist()
        ([[1.0, 0.25, 0.0, 0.0]], [[True, True, False, False]])
        >>> list(sampler.state_dict())
        []
    """

    def forward(
        self, image: Tensor, points_xy: Tensor, mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Sample all queries in one call.

        Args:
            image: ``[B, C, H, W]`` floating source field.
            points_xy: ``[B, Q, 2]`` floating source-pixel ``(x, y)`` queries.
            mask: Optional ``[B, 1, H, W]`` Boolean source mask.

        Returns:
            ``([B, Q, C] values, [B, Q] Boolean valid mask)``.

        Raises:
            ValueError: The field, mask or query layout is invalid.
            TypeError: The field, mask or query dtype is invalid.
        """
        values_, valid_mask_ = _Mask_invalid_values(image, mask)
        return _Bilinear_sample(values_, valid_mask_, points_xy)

    def forward_chunked(
        self,
        image: Tensor,
        points_xy: Tensor,
        mask: Tensor | None = None,
        *,
        chunk_size: int,
    ) -> tuple[Tensor, Tensor]:
        """Compute the mask once and sample ordered chunks outside the exported graph.

        A later call reads the current field and mask, including any edits.

        Args:
            image: ``[B, C, H, W]`` floating source field.
            points_xy: ``[B, Q, 2]`` floating source-pixel ``(x, y)`` queries.
            mask: Optional ``[B, 1, H, W]`` Boolean source mask.
            chunk_size: Positive maximum number of queries per chunk.

        Returns:
            Results identical to :meth:`forward`.

        Raises:
            ValueError: An input layout or the chunk size is invalid.
            TypeError: The field, mask or query dtype is invalid, or the chunk size is
                not an ``int``.

        Example:
            >>> field = torch.arange(6.0).reshape(1, 1, 2, 3)
            >>> queries = torch.tensor([[[0.5, 0.5], [2.0, 1.0], [1.0, 0.0]]])
            >>> values, _ = BilinearPointSampler2d().forward_chunked(field, queries, chunk_size=2)
            >>> values[..., 0].tolist()
            [[2.0, 5.0, 1.0]]
        """
        # Share the finite values and mask across chunks from this call only.
        values_, valid_mask_ = _Mask_invalid_values(image, mask)
        return Sample_in_chunks(
            lambda chunk: _Bilinear_sample(values_, valid_mask_, chunk), points_xy, chunk_size
        )


def _Half_pixel_axis(
    input_size: int, output_size: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return exact half-pixel source indices and fractions for one axis.

    Source coordinates ``(2 * i + 1) * input_size / (2 * output_size) - 0.5``
    are evaluated as integer rationals, clamped at zero and at the last centre
    (border replication), so exact integer positions have zero fractions.

    Args:
        input_size: Source extent along the axis.
        output_size: Requested output extent along the axis.
        device: Device for the index tensors.

    Returns:
        ``(index0, index1, numerator_remainder, denominator)`` where the
        fraction equals ``numerator_remainder / denominator``.
    """
    # Write the half-pixel source coordinate as an exact int64 ratio.
    output_index_ = torch.arange(output_size, device=device, dtype=torch.int64)
    denominator_ = 2 * output_size
    numerator_ = torch.clamp((2 * output_index_ + 1) * input_size - output_size, min=0)

    # Take the quotient as the left centre and keep the exact fractional remainder.
    index0_ = torch.div(numerator_, denominator_, rounding_mode="floor")
    remainder_ = numerator_ - index0_ * denominator_

    # Replicate the last centre and clear its fractional weight.
    beyond_border_ = index0_ >= input_size - 1
    index0_ = torch.clamp(index0_, max=input_size - 1)
    remainder_ = torch.where(beyond_border_, torch.zeros_like(remainder_), remainder_)
    index1_ = torch.clamp(index0_ + 1, max=input_size - 1)
    return index0_, index1_, remainder_, torch.full_like(remainder_, denominator_)


def Bilinear_resize2d(
    image: Tensor, output_size: tuple[int, int], mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Resize a dense field and require valid pixels wherever the weight is positive.

    The mapping matches ``F.interpolate(mode="bilinear", align_corners=False)``
    and repeats border pixels. Positions use integer arithmetic, so a sample that
    lands on a source pixel centre uses only that pixel. An output pixel is valid
    when every neighbour with nonzero weight is finite and valid. Invalid outputs
    are zero. The output may be larger than the input.

    Args:
        image: ``[B, C, H, W]`` floating source field.
        output_size: Requested ``(height, width)``, both positive.
        mask: Optional ``[B, 1, H, W]`` Boolean source mask.

    Returns:
        ``([B, C, H_out, W_out] values, [B, 1, H_out, W_out] Boolean valid mask)``.

    Raises:
        ValueError: The output size or input layout is unsupported.
        TypeError: The field or mask dtype or an output size entry is unsupported.

    Example:
        >>> field = torch.tensor([[[[0.0, 4.0]]]])
        >>> values, valid_mask = Bilinear_resize2d(field, (1, 4))
        >>> values.flatten().tolist(), bool(valid_mask.all())
        ([0.0, 1.0, 3.0, 4.0], True)
    """
    # Validate the output extent and mask non-finite source pixels.
    output_height_, output_width_ = _Require_positive_int_pair("output_size", output_size)
    values_, valid_mask_ = _Mask_invalid_values(image, mask)

    # Compute axis weights in at least float32.
    height_ = image.shape[2]
    width_ = image.shape[3]
    blend_dtype_ = torch.promote_types(image.dtype, torch.float32)
    x0_, x1_, remainder_x_, denominator_x_ = _Half_pixel_axis(width_, output_width_, image.device)
    y0_, y1_, remainder_y_, denominator_y_ = _Half_pixel_axis(height_, output_height_, image.device)

    # Broadcast width and height weights across batch and channels.
    weight_x_ = remainder_x_.to(blend_dtype_) / denominator_x_.to(blend_dtype_)
    weight_y_ = (remainder_y_.to(blend_dtype_) / denominator_y_.to(blend_dtype_)).unsqueeze(1)

    # Use integer remainders to tell exact centres from interpolated positions.
    has_x1_weight_ = remainder_x_ > 0
    has_y1_weight_ = (remainder_y_ > 0).unsqueeze(1)

    # Interpolate along width, then height, in the same order as PyTorch's bilinear
    # interpolation.
    values_ = values_.to(blend_dtype_)
    left_ = values_.index_select(3, x0_)
    right_ = values_.index_select(3, x1_)
    rows_ = (1 - weight_x_) * left_ + weight_x_ * right_
    blended_ = (1 - weight_y_) * rows_.index_select(2, y0_) + weight_y_ * rows_.index_select(2, y1_)

    # Require the second centre along each axis only when its weight is positive.
    row_support_ = valid_mask_.index_select(3, x0_) & (
        valid_mask_.index_select(3, x1_) | ~has_x1_weight_
    )
    validity_ = row_support_.index_select(2, y0_) & (
        row_support_.index_select(2, y1_) | ~has_y1_weight_
    )

    # Zero invalid outputs and restore the source dtype.
    resized_ = torch.where(validity_, blended_, torch.zeros_like(blended_))
    return resized_.to(image.dtype), validity_


class BilinearResize2d(nn.Module):
    """Resize to a fixed size with ``align_corners=False`` bilinear weights and a valid mask.

    The module has no parameters.

    Args:
        output_size: Requested ``(height, width)``; fixed for the module so an
            exported graph has a constant output size and dynamic input size.

    Raises:
        TypeError: An ``output_size`` entry is not an integer.
        ValueError: ``output_size`` is not two positive integers.

    Example:
        >>> resize = BilinearResize2d((2, 2))
        >>> field = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]] * 4]])
        >>> mask = torch.ones(1, 1, 4, 4, dtype=torch.bool)
        >>> mask[..., 0, 0] = False
        >>> values, valid_mask = resize(field, mask)
        >>> values[0, 0].tolist(), valid_mask[0, 0].tolist()
        ([[0.0, 3.5], [1.5, 3.5]], [[False, True], [True, True]])
    """

    def __init__(self, output_size: tuple[int, int]) -> None:
        """Validate and store the requested output size.

        Args:
            output_size: Positive integer output height and width.

        Raises:
            TypeError: A size entry is not an integer.
            ValueError: The size does not contain two positive entries.
        """
        super().__init__()
        self.output_size: tuple[int, int] = _Require_positive_int_pair("output_size", output_size)

    def forward(self, image: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Resize ``image`` and its valid mask to :attr:`output_size`.

        Args:
            image: ``[B, C, H, W]`` floating source field.
            mask: Optional ``[B, 1, H, W]`` Boolean source mask.

        Returns:
            ``([B, C, H_out, W_out] values, [B, 1, H_out, W_out] valid mask)``.

        Raises:
            ValueError: The field or mask layout is invalid.
            TypeError: The field or mask dtype is invalid.
        """
        return Bilinear_resize2d(image, self.output_size, mask)

    def extra_repr(self) -> str:
        """Describe the fixed output size.

        Returns:
            The output size as text for the module representation.
        """
        return f"output_size={self.output_size}"


@dataclass(frozen=True)
class PixelTransform2d:
    """Per-axis affine map between pixel-centre coordinate frames.

    ``x_target = scale_x * x_source + offset_x`` and likewise for ``y``. Integer
    coordinates are pixel centres in both frames. Compose transforms to track a
    crop followed by a resize (or the reverse) and invert them to map model
    pixels back to source pixels. No camera or depth units are implied.

    Attributes:
        scale_x: Positive width scale.
        scale_y: Positive height scale.
        offset_x: Width offset in target pixels.
        offset_y: Height offset in target pixels.

    Example:
        >>> crop = PixelTransform2d.for_crop(top=10, left=20)
        >>> resize = PixelTransform2d.for_resize((100, 200), (50, 100))
        >>> crop_then_resize = crop.then(resize)
        >>> crop_then_resize.apply(torch.tensor([[20.0, 10.0], [21.5, 11.5]])).tolist()
        [[-0.25, -0.25], [0.5, 0.5]]
        >>> crop_then_resize.inverse().apply(torch.tensor([[0.5, 0.5]])).tolist()
        [[21.5, 11.5]]
    """

    scale_x: float = 1.0
    scale_y: float = 1.0
    offset_x: float = 0.0
    offset_y: float = 0.0

    def __post_init__(self) -> None:
        """Reject non-positive or non-finite scales and non-finite offsets.

        Raises:
            ValueError: A scale is not positive and finite or an offset is not finite.
        """
        values_ = (self.scale_x, self.scale_y, self.offset_x, self.offset_y)
        if not all(math.isfinite(value_) for value_ in values_):
            raise ValueError(f"Pixel transform entries must be finite; got {values_}.")
        if self.scale_x <= 0 or self.scale_y <= 0:
            raise ValueError("Pixel transform scales must be positive.")

    @classmethod
    def for_crop(cls, top: int, left: int) -> PixelTransform2d:
        """Map source pixels into a crop whose top-left source pixel is ``(left, top)``.

        Args:
            top: First source row kept by the crop.
            left: First source column kept by the crop.

        Returns:
            The translation ``x - left``, ``y - top``.

        Raises:
            TypeError: A crop offset is not an integer.

        Example:
            >>> PixelTransform2d.for_crop(top=2, left=3).apply(torch.tensor([[3.0, 2.0]])).tolist()
            [[0.0, 0.0]]
        """
        _Require_int("top", top)
        _Require_int("left", left)
        return cls(offset_x=-float(left), offset_y=-float(top))

    @classmethod
    def for_resize(
        cls, source_size: tuple[int, int], target_size: tuple[int, int]
    ) -> PixelTransform2d:
        """Half-pixel map from a ``(height, width)`` grid to a resized grid.

        Matches ``align_corners=False``: ``x_t = (x_s + 0.5) * W_t / W_s - 0.5``.

        Args:
            source_size: Source ``(height, width)``.
            target_size: Target ``(height, width)``.

        Returns:
            The half-pixel resize transform.

        Raises:
            TypeError: A size entry is not an integer.
            ValueError: A size has the wrong length or an entry is not positive.

        Example:
            >>> resize = PixelTransform2d.for_resize((2, 2), (4, 4))
            >>> resize.apply(torch.tensor([[0.0, 1.0]])).tolist()
            [[0.5, 2.5]]
        """
        # Check the sizes as Bilinear_resize2d does.
        in_height_, in_width_ = _Require_positive_int_pair("source_size", source_size)
        out_height_, out_width_ = _Require_positive_int_pair("target_size", target_size)
        scale_y_ = out_height_ / in_height_
        scale_x_ = out_width_ / in_width_
        return cls(
            scale_x=scale_x_,
            scale_y=scale_y_,
            offset_x=0.5 * scale_x_ - 0.5,
            offset_y=0.5 * scale_y_ - 0.5,
        )

    def then(self, following: PixelTransform2d) -> PixelTransform2d:
        """Compose ``self`` followed by ``following``.

        Args:
            following: Transform applied to the output of ``self``.

        Returns:
            The composed transform.

        Raises:
            ValueError: The composed entries are non-finite or a scale is zero.
        """
        return PixelTransform2d(
            scale_x=following.scale_x * self.scale_x,
            scale_y=following.scale_y * self.scale_y,
            offset_x=following.scale_x * self.offset_x + following.offset_x,
            offset_y=following.scale_y * self.offset_y + following.offset_y,
        )

    def inverse(self) -> PixelTransform2d:
        """Return the transform mapping target pixels back to source pixels.

        Returns:
            The inverse affine transform.

        Raises:
            ValueError: The inverse entries are non-finite.
        """
        return PixelTransform2d(
            scale_x=1.0 / self.scale_x,
            scale_y=1.0 / self.scale_y,
            offset_x=-self.offset_x / self.scale_x,
            offset_y=-self.offset_y / self.scale_y,
        )

    def apply(self, points_xy: Tensor) -> Tensor:
        """Transform ``[..., 2]`` pixel ``(x, y)`` points.

        Args:
            points_xy: Floating tensor whose last axis holds ``(x, y)``.

        Returns:
            Transformed points with the same shape and dtype.

        Raises:
            TypeError: The points are not floating point (integer inputs would
                silently truncate fractional pixel offsets).
            ValueError: The tensor is zero-dimensional or its last axis is not of size two.

        Example:
            >>> PixelTransform2d.for_resize((2, 2), (4, 4)).apply(torch.tensor([[0, 1]]))
            Traceback (most recent call last):
                ...
            TypeError: points_xy must be floating point; got torch.int64.
        """
        if not points_xy.is_floating_point():
            raise TypeError(f"points_xy must be floating point; got {points_xy.dtype}.")
        if points_xy.dim() == 0 or points_xy.shape[-1] != 2:
            raise ValueError(f"points_xy needs a trailing axis of 2; got {tuple(points_xy.shape)}.")

        # Match the input dtype and device so fractional offsets survive tensor creation.
        scale_ = points_xy.new_tensor((self.scale_x, self.scale_y))
        offset_ = points_xy.new_tensor((self.offset_x, self.offset_y))
        return points_xy * scale_ + offset_
