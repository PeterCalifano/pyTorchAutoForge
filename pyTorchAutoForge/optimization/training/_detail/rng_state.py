"""Capture process-wide random generators without initializing CUDA."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import TypedDict, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor


class RngState(TypedDict):
    """States of the Python, NumPy, Torch CPU and CUDA generators.

    In-memory snapshots and checkpoint payloads use the same keys, so a checkpoint payload
    can be passed to ``restore_rng`` directly.

    Attributes:
        python_rng: State from ``random.getstate()``.
        numpy_rng: Legacy state from ``np.random.get_state()``.
        torch_rng: CPU byte tensor from ``torch.get_rng_state()``.
        cuda_rng: One byte tensor per CUDA device, or ``None`` when CUDA was not initialized.
    """

    python_rng: tuple[object, ...]
    numpy_rng: tuple[str, NDArray[np.uint32], int, int, float] | dict[str, object]
    torch_rng: Tensor
    cuda_rng: list[Tensor] | None


def capture_rng() -> RngState:
    """Snapshot the global generators before code that may draw from them.

    Returns:
        Python, NumPy and CPU Torch states, plus the CUDA states when CUDA is initialized.
    """
    # Read CUDA only when it is already initialized, because reading its state would
    # initialize it on a CPU run. The cast types is_initialized for mypy.
    cuda_initialized = cast(Callable[[], bool], torch.cuda.is_initialized)()
    cuda_rng = torch.cuda.get_rng_state_all() if cuda_initialized else None

    return {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(legacy=True),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": cuda_rng,
    }


def restore_rng(state: RngState, *, errors: list[BaseException] | None = None) -> None:
    """Restore the global generators in capture order.

    Args:
        state: Captured states, or a checkpoint payload with the same keys.
        errors: List that collects setter failures. When given, every generator is
            attempted even after a failure, as cleanup code needs. When ``None``, the
            first failure propagates and the later generators are not restored.

    Raises:
        BaseException: The first setter failure, when ``errors`` is ``None``.
    """

    def restore_cuda() -> None:
        # A snapshot from a CPU-only process has no CUDA states, so CUDA stays untouched.
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda_rng"]])

    # Read each field inside its setter, so a missing checkpoint field fails at its own
    # generator after the earlier ones are restored. The Torch setters take CPU byte
    # tensors, the CUDA setter included.
    setters: tuple[Callable[[], None], ...] = (
        lambda: random.setstate(state["python_rng"]),
        lambda: np.random.set_state(state["numpy_rng"]),
        lambda: torch.set_rng_state(state["torch_rng"].cpu()),
        restore_cuda,
    )

    # Run every setter. Collect failures when the caller asked for that, else re-raise.
    for restore in setters:
        try:
            restore()
        except BaseException as error:
            if errors is None:
                raise
            errors.append(error)
