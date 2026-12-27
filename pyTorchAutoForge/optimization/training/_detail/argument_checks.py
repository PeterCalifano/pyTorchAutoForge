"""Validate training settings, optional step methods and request-source counters."""

import math
from collections.abc import Iterable, Mapping
from enum import Enum


def require_bools(**settings: bool) -> None:
    """Reject quoted booleans such as "false" before they enable a feature.

    Args:
        **settings: Flags keyed by their configuration names.

    Raises:
        TypeError: If a flag is not a Boolean.
    """
    for name, value in settings.items():
        if not isinstance(value, bool):
            raise TypeError(f"{name} requires a Boolean. Use true or false without quotes in YAML.")


def require_enums(**settings: tuple[object, type[Enum]]) -> None:
    """Reject strings and other values that only look like an enum member.

    Args:
        **settings: ``(value, enum class)`` pairs keyed by their configuration names.

    Raises:
        TypeError: If a value is not a member of its enum class.
    """
    for name, (value, enum_type) in settings.items():
        if not isinstance(value, enum_type):
            raise TypeError(f"{name} requires {enum_type.__name__}, got {value!r}.")


def require_registered(names: Iterable[str], registered: Iterable[str]) -> None:
    """Reject a recovery selection that names a component nobody registered.

    Args:
        names: Component names of the selection.
        registered: Names of the registered components.

    Raises:
        ValueError: If a name is not registered.
    """
    # Sort the unknown names so that the message is the same in every run.
    unknown = sorted(set(names) - set(registered))
    if unknown:
        raise ValueError(f"Recovery selection names unregistered components: {unknown}.")


def require_positive_ints(**settings: int) -> None:
    """Check that the requested work and buffering limits are positive integer counts."""
    # Reject fractional and Boolean limits before allocating workers or receiving samples.
    for name, value in settings.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")


def require_nonnegative_floats(**settings: float) -> None:
    """Check optimizer coefficients before PyTorch updates any parameter group.

    Args:
        **settings: Learning rates or momentum keyed by their configuration names.

    Raises:
        ValueError: If a rate is negative, nonfinite or Boolean.
    """
    for name, value in settings.items():
        if isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number.")


def require_methods_together(
    instance: object, names: tuple[str, ...], *, optional: bool = True
) -> None:
    """Require a group of methods to be implemented together.

    A capability such as ``reset``, ``update`` and ``compute`` only works when all of its
    methods exist. A partial implementation is rejected before the engine calls any of them.

    Args:
        instance: Object that may implement the capability.
        names: Method names that form one capability.
        optional: If True, an object that defines none of the names passes. If False, every
            name must be a callable attribute.

    Raises:
        TypeError: If some methods are missing or not callable.
    """
    # Use a private sentinel, so that an attribute set to None still counts as defined.
    missing = object()
    methods = tuple(getattr(instance, name, missing) for name in names)

    # An optional capability is checked only when at least one of its methods is defined.
    any_defined = any(method is not missing for method in methods)
    if optional and not any_defined:
        return

    # Every method of the capability must then be callable.
    if not all(callable(method) for method in methods):
        raise TypeError(f"Incomplete capability: implement callable methods {names!r} together.")


def read_counter(state: Mapping[str, object], name: str) -> int:
    """Read one integer counter from a saved source state.

    Args:
        state: State mapping restored from a checkpoint.
        name: Key of the counter.

    Returns:
        The counter value.

    Raises:
        ValueError: If the key is missing or its value is not an ``int`` or is a ``bool``.
    """
    value = state.get(name)

    # bool is a subclass of int, so reject it explicitly: a saved False is not the count 0.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Invalid source counter {name}.")
    return value
