"""Check the output values and the ONNX graphs of the pooling layers."""

from pathlib import Path
from typing import Literal

import pytest
import torch
from torch import nn

from pyTorchAutoForge.api.onnx import OnnxModelHandler
from pyTorchAutoForge.model_building.poolingBlocks import (
    OnnxAdaptiveAvgPool2d,
    OnnxAdaptiveMaxPool2d,
)
from tests.onnx_helpers import Cpu_session


def test_pooling_rejects_an_empty_output_axis() -> None:
    """Reject the same zero height before division or interpolation."""
    for pool_ in (OnnxAdaptiveAvgPool2d, OnnxAdaptiveMaxPool2d):
        with pytest.raises(ValueError, match="output_size"):
            pool_((0, 2))


def test_adaptive_max_resizes_when_windows_do_not_divide_input() -> None:
    """Check the bilinear sampling locations and the gradient at each input pixel."""
    # The four samples lie at coordinates 0.25 and 1.75 on both axes.
    images_ = torch.arange(9.0).reshape(1, 1, 3, 3).requires_grad_()
    output_ = OnnxAdaptiveMaxPool2d((2, 2))(images_)
    torch.testing.assert_close(output_, torch.tensor([[[[1.0, 2.5], [5.5, 7.0]]]]))

    # Each corner contributes 3/4 on both axes, each middle pixel 1/4 twice.
    output_.sum().backward()
    torch.testing.assert_close(
        images_.grad, torch.tensor([[[[9., 6., 9.], [6., 4., 6.], [9., 6., 9.]]]]) / 16
    )


class _PooledFeatures(nn.Module):
    """Expose the mean and maximum as separate outputs so errors cannot cancel."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.mean = OnnxAdaptiveAvgPool2d(size)
        self.maximum = OnnxAdaptiveMaxPool2d(size)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool the same images with both reductions."""
        return self.mean(images), self.maximum(images)


@pytest.mark.export
@pytest.mark.parametrize(("backend", "opset"), [("torchscript", 12), ("dynamo", 18)])
@pytest.mark.parametrize(
    ("size", "mean", "maximum"),
    [(1, [7.5], [15.0]), (2, [2.5, 4.5, 10.5, 12.5], [5.0, 7.0, 13.0, 15.0])],
)
def test_global_and_window_pooling_in_pytorch_and_onnx(
    tmp_path: Path, size: int, mean: list[float], maximum: list[float],
    backend: Literal["torchscript", "dynamo"], opset: int,
) -> None:
    """Check the global result and each two-by-two window before and after export."""
    # Fill the four rows with the integers from zero to fifteen.
    images_ = torch.arange(16.0).reshape(1, 1, 4, 4)
    model_ = _PooledFeatures(size).eval()
    average_, largest_ = model_(images_)
    assert average_.shape == largest_.shape == (1, 1, size, size)
    assert average_.flatten().tolist() == mean
    assert largest_.flatten().tolist() == maximum

    # Exercise each exporter independently so a fallback cannot hide a failure.
    handler_ = OnnxModelHandler(
        model_, images_, opset_version=opset, onnx_export_path=str(tmp_path / "pool.onnx"),
        run_export_validation=False, run_onnx_simplify=False,
    )
    path_ = handler_.export_onnx(
        backend=backend, fallback_to_torchscript=False, dynamic_axes={},
        IO_names={"input": ["images"], "output": ["average", "largest"]},
    )
    session_ = Cpu_session(Path(path_))
    outputs_ = session_.run(["average", "largest"], {"images": images_.numpy()})
    assert outputs_[0].flatten().tolist() == mean
    assert outputs_[1].flatten().tolist() == maximum
