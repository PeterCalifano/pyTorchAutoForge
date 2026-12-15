"""Validate only state carried into future forwards, never dead output graphs.

Truncated backpropagation through time (TBPTT) cuts the graph between chunks. The step detaches
its recurrent state at each cut. This module checks that no tensor in that state still holds a
graph, because a live graph would keep the previous chunks in memory and in the next backward.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass

from torch import Tensor


def require_detached_state(state: object) -> None:
    """Check the carried state in one pass without rebuilding its containers.

    Args:
        state: State returned by the step's ``detach_state``.

    Raises:
        TypeError: If the state contains an opaque object.
        RuntimeError: If a state tensor still has a ``grad_fn``.
    """
    # Skip scalar metadata because it carries no graph.
    if state is None or isinstance(state, (str, int, float, bool)):
        return

    # Stop before the next update if a carried tensor still links to earlier chunks.
    if isinstance(state, Tensor):
        if state.grad_fn is not None:
            raise RuntimeError("detach_state left a live graph in future-carried sequence state.")
        return

    # Inspect mapping values and dataclass fields without calling their constructors.
    children: Iterable[object]
    if isinstance(state, Mapping):
        children = state.values()
    elif isinstance(state, (tuple, list)):
        children = state
    elif is_dataclass(state) and not isinstance(state, type):
        children = (getattr(state, field.name) for field in fields(state))
    else:
        # Reject objects that could hide a live graph across updates.
        raise TypeError(
            f"Cannot check opaque sequence state of type {type(state).__name__}. "
            "Use tensors, scalars, mappings, tuples, lists or dataclasses for TBPTT."
        )

    # Check every nested branch before the next forward can use this state.
    for child in children:
        require_detached_state(child)
