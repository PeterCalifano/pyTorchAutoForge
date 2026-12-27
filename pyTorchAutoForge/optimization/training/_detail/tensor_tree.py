"""Map tensor leaves without changing the structure of a batch or recurrent state."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import fields, is_dataclass
from typing import cast

from torch import Tensor


def map_tensors(value: object, transform: Callable[[Tensor], Tensor]) -> object:
    """Apply a tensor operation out of place and preserve metadata.

    Args:
        value: A batch or a recurrent state with nested tensors.
        transform: Apply this operation to each tensor leaf.

    Returns:
        The transformed tree, preserving supported container types.
    """
    # Apply the operation only to tensor leaves.
    if isinstance(value, Tensor):
        return transform(value)

    # Preserve each key and rebuild the original mapping type where possible.
    if isinstance(value, Mapping):
        entries = {key: map_tensors(item, transform) for key, item in value.items()}
        if type(value) is dict:
            return entries

        # A defaultdict takes its default factory as the first argument. Other mapping
        # types are tried with the entries alone, and fall back to a dict when their
        # constructor does not accept them.
        try:
            if isinstance(value, defaultdict):
                return type(value)(value.default_factory, entries)
            constructor = cast(Callable[[Mapping[object, object]], object], type(value))
            return constructor(entries)
        except TypeError:
            return entries

    # Named tuples take their fields as separate positional arguments, not as one
    # iterable. The _fields attribute tells them apart from plain tuples.
    if isinstance(value, tuple) and hasattr(type(value), "_fields"):
        constructor = cast(Callable[..., object], type(value))
        items = [map_tensors(item, transform) for item in value]
        return constructor(*items)

    # Skip dataclass types. Only a dataclass instance holds field values.
    if is_dataclass(value) and not isinstance(value, type):
        # Preserve frozen and init=False fields without rerunning initialization.
        result = copy(value)
        for field in fields(value):
            item = map_tensors(getattr(value, field.name), transform)
            object.__setattr__(result, field.name, item)
        return result

    # Only exact lists and tuples are rebuilt. Their subclasses may need other
    # constructor arguments, so they stay opaque.
    if type(value) is list:
        return [map_tensors(item, transform) for item in value]
    if type(value) is tuple:
        return tuple(map_tensors(item, transform) for item in value)

    # Any other value, including list and tuple subclasses, is returned unchanged.
    return value
