"""Integer checks shared by the model building modules.

``bool`` is a subclass of ``int``, so ``isinstance(True, int)`` holds. These checks reject
``bool`` explicitly, so ``True`` is not taken as the size 1.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

_Axis = TypeVar("_Axis", bound=int | None)


def _Require_int(name: str, value: int) -> None:
    """Reject non-``int`` values, including ``bool``, with a ``TypeError``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")


def _Require_positive_int(name: str, value: int) -> None:
    """Require a strictly positive ``int``."""
    _Require_int(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}.")


def _Ntuple(
    name: str,
    size: _Axis | Sequence[_Axis],
    ndims: int,
    *,
    allow_zero: bool = False,
    allow_none: bool = False,
) -> tuple[_Axis, ...]:
    """Expand a scalar or check one extent per axis before constructing a layer."""
    # Keep text and serialized bytes out of the integer sequence path.
    if isinstance(size, (str, bytes, bytearray)):
        raise TypeError(f"{name} requires integers for its spatial dimensions.")
    values_ = tuple(size) if isinstance(size, Sequence) else (size,) * ndims
    if len(values_) != ndims:
        raise ValueError(f"{name} must have one value for each of the {ndims} spatial dimensions.")

    # Only adaptive pooling can preserve an axis. Only padding may be zero.
    for value_ in values_:
        if value_ is None:
            if allow_none:
                continue
            raise TypeError(f"{name} must contain integers.")
        if allow_zero:
            _Require_int(name, value_)
            if value_ < 0:
                raise ValueError(f"{name} cannot be negative.")
        else:
            _Require_positive_int(name, value_)
    return values_


def _Require_positive_int_pair(name: str, value: object) -> tuple[int, int]:
    """Read a pair of positive image dimensions from a tuple or a JSON array.

    Args:
        name: Field name used in error messages.
        value: Two dimensions, such as height and width or input and output channels.

    Returns:
        Both dimensions in the order supplied.

    Raises:
        TypeError: The container or either extent has the wrong type.
        ValueError: There are not exactly two positive extents.
    """
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{name} must be a pair of integers.")

    # Unlike a convolution kernel, the image contract always names both axes.
    axes_ = _Ntuple(name, value, 2)
    return axes_[0], axes_[1]
