"""Compute the expected position of each feature channel on a pixel or endpoint grid."""

import math

import torch
from torch import Tensor, nn

from pyTorchAutoForge.model_building._validation import (
    _Require_positive_int,
    _Require_positive_int_pair,
)


def _Spatial_expectation(feature_map: Tensor, x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Normalize each channel over all pixels and average the corresponding coordinates."""
    # Flatten the same two dimensions for both grids, including after a permute.
    probability_ = feature_map.flatten(2).softmax(dim=-1)
    return (probability_ * x).sum(dim=-1), (probability_ * y).sum(dim=-1)


def spatial_softargmax(feature_map: Tensor) -> tuple[Tensor, Tensor]:
    """Compute expected coordinates on a grid with endpoints at −1 and 1.

    Args:
        feature_map: Logits with shape (batch, channels, height, width).

    Returns:
        The x and y coordinates as separate (batch, channels) tensors.
    """
    # Keep the normalized endpoint convention distinct from integer pixel centres.
    _, _, height_, width_ = feature_map.shape
    x_ = torch.linspace(-1, 1, width_, device=feature_map.device).repeat(height_)
    y_ = torch.linspace(-1, 1, height_, device=feature_map.device).repeat_interleave(width_)
    return _Spatial_expectation(feature_map, x_, y_)


def _Coordinate_factors(name: str, values: float | tuple[float, float]) -> Tensor:
    """Check both axes before storing coordinate scales or divisors as buffers."""
    axes_ = values if isinstance(values, tuple) else (values, values)
    if len(axes_) != 2 or any(
        isinstance(value_, bool) or not isinstance(value_, (int, float))
        or not math.isfinite(value_) or value_ <= 0 for value_ in axes_
    ):
        raise ValueError(f"{name} must be a positive finite number or an (x, y) pair.")
    return torch.tensor(axes_, dtype=torch.float32)


class SpatialSoftArgmax2d(nn.Module):
    """Compute one expected pixel position per channel, with the top-left pixel at (0, 0).

    Args:
        input_resolution: Height and width of the feature maps.
        num_input_channels: Number of maps per image.
        downsampling_res_factor: Multiplier from map indices to image pixels.
        expectation_normalization_factor: Divisor applied to the image coordinates.
            Both factors accept a scalar or an (x, y) pair.
    """

    x_coords: Tensor
    y_coords: Tensor
    downsampling_res_factor: Tensor
    expectation_normalization_factor: Tensor

    def __init__(
        self,
        input_resolution: tuple[int, int],
        num_input_channels: int = 1,
        downsampling_res_factor: float | tuple[float, float] = (1.0, 1.0),
        expectation_normalization_factor: float | tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """Store the fixed grid and scaling factors on the module's device."""
        super().__init__()
        self.height, self.width = _Require_positive_int_pair("input_resolution", input_resolution)
        _Require_positive_int("num_input_channels", num_input_channels)
        self.num_input_channels = num_input_channels

        # Retain the names and flat row-major layout of saved coordinate grids.
        x_ = torch.arange(self.width, dtype=torch.float32).repeat(self.height)
        y_ = torch.arange(self.height, dtype=torch.float32).repeat_interleave(self.width)
        self.register_buffer("x_coords", x_.view(1, 1, -1))
        self.register_buffer("y_coords", y_.view(1, 1, -1))
        self.register_buffer(
            "downsampling_res_factor",
            _Coordinate_factors("downsampling_res_factor", downsampling_res_factor),
        )
        self.register_buffer(
            "expectation_normalization_factor",
            _Coordinate_factors("expectation_normalization_factor", expectation_normalization_factor),
        )

    def forward(self, feature_map: Tensor) -> Tensor:
        """Return interleaved x, y coordinates of shape (batch, 2 * channels)."""
        # A wrong grid can have the same number of pixels with swapped height and width.
        expected_ = (self.num_input_channels, self.height, self.width)
        if not torch.jit.is_tracing() and feature_map.shape[1:] != expected_:
            raise ValueError(
                f"Expected channel, height and width {expected_}, got {tuple(feature_map.shape[1:])}."
            )

        x_, y_ = _Spatial_expectation(feature_map, self.x_coords, self.y_coords)
        xy_ = torch.stack((x_, y_), dim=-1) * self.downsampling_res_factor
        return (xy_ / self.expectation_normalization_factor).flatten(1)


# Runnable example
if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    from pyTorchAutoForge.api.onnx import OnnxModelHandler

    # Use a uniform map so each detected point lies at the grid centre (3, 2).
    sample_ = torch.zeros(1, 2, 5, 7)
    model_ = SpatialSoftArgmax2d((5, 7), num_input_channels=2).eval()
    print(model_(sample_))  # tensor([[3., 2., 3., 2.]])

    # Verify both the requested opset and the result through ONNX Runtime. Write the
    # model to a temporary folder so the example leaves no file in the working directory.
    with tempfile.TemporaryDirectory() as folder_:
        handler_ = OnnxModelHandler(
            model_, sample_, onnx_export_path=str(Path(folder_) / "spatial_softargmax.onnx"),
            opset_version=11,
        )
        handler_.export_onnx(
            backend="torchscript", IO_names={"input": ["input"], "output": ["xy_out"]},
            dynamic_axes={"input": {0: "batch"}, "xy_out": {0: "batch"}},
        )
        outputs_ = handler_.onnx_forward(model_inputs=sample_, providers=["CPUExecutionProvider"])
        print(outputs_["xy_out"])
