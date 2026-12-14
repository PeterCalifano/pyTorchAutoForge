"""Export and run small ONNX graphs on the CPU."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import onnxruntime
    from torch import Tensor, nn


def Cpu_session(
    path: str | Path,
) -> onnxruntime.InferenceSession:
    """Open an independent CPU session for an exported model.

    Args:
        path: Saved ONNX graph.

    Returns:
        A fresh CPU session with a single thread per operator.
    """
    import onnxruntime

    # Avoid a thread pool per core for these small graphs.
    options_ = onnxruntime.SessionOptions()
    options_.intra_op_num_threads = 1

    return onnxruntime.InferenceSession(str(path), options_, providers=["CPUExecutionProvider"])
