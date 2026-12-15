"""Export and run small ONNX graphs on the CPU."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import onnxruntime
    from torch import Tensor, nn


def Export_opset17(
    model: nn.Module,
    sample: Tensor | tuple[Tensor, ...],
    path: Path,
    names: tuple[list[str], list[str]],
    dynamic_axes: dict[str, dict[int, str]],
) -> Path:
    """Export a model to ONNX opset 17 with the legacy exporter.

    Args:
        model: Evaluation module accepting the sample as one argument.
        sample: Example tensor or tuple of tensors.
        path: Destination under the test's temporary directory.
        names: Input and output names in graph order.
        dynamic_axes: Symbolic dimensions by tensor name and axis.

    Returns:
        The actual path reported by the exporter.

    Raises:
        OnnxOpsetMismatchError: If the exporter writes a different opset.
    """
    # Import here, so that tests without an export do not load the ONNX API module.
    from pyTorchAutoForge.api.onnx import OnnxModelHandler

    # Skip validation, reports and simplification, so the test checks the graph as exported.
    handler_ = OnnxModelHandler(
        model=model,
        dummy_input_sample=sample,
        onnx_export_path=str(path),
        opset_version=17,
        run_export_validation=False,
        generate_report=False,
        run_onnx_simplify=False,
    )

    # Export with the legacy exporter and the requested names and dynamic axes.
    exported_ = handler_.export_onnx(
        backend="torchscript",
        fallback_to_torchscript=False,
        IO_names={"input": names[0], "output": names[1]},
        dynamic_axes=dynamic_axes,
    )
    return Path(exported_)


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
