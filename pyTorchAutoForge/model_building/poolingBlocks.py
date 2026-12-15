import torch
from torch import nn

from pyTorchAutoForge.model_building._validation import _Ntuple
import torch.nn.functional as F

# TODO implement an optional "residual connection" feature

# TODO review and test, should be an ONNx compatible AdaptiveAvgPool2d
class OnnxAdaptiveAvgPool2d(nn.Module):
    def __init__(self, output_size : tuple[int,int] | int):
        super(OnnxAdaptiveAvgPool2d, self).__init__()
        
        # Fail before a zero extent can produce an empty map or divide by zero.
        self.output_size = _Ntuple("output_size", output_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Average globally for a single output pixel, else use area interpolation."""
        if self.output_size[0] == 1 and self.output_size[1] == 1:
            return self.forward_impl_GAP2d(x)
        return self.forward_impl_adaptive2d(x)

    def forward_impl_GAP2d(self, x: torch.Tensor) -> torch.Tensor:
        """Reduce each spatial map to its mean."""
        # For output size 1x1, i.e. Global Average Pooling
        return x.mean(dim=(2, 3), keepdim=True)

    def forward_impl_adaptive2d(self, x: torch.Tensor) -> torch.Tensor:
        # shape: (N, C, H_in, W_in) -> (N, C, H_out, W_out)
        return_tensor = F.interpolate(x, size=self.output_size, mode="area")
        assert torch.is_tensor(return_tensor)

        return return_tensor


class OnnxAdaptiveMaxPool2d(nn.Module):
    """Pool equal windows or resize bilinearly when the windows do not divide the input.

    Args:
        output_size: Height and width, or a single size for a square output.
    """

    def __init__(self, output_size: tuple[int, int] | int) -> None:
        """Build the resize used when the windows do not divide the input."""
        super(OnnxAdaptiveMaxPool2d, self).__init__()

        # Fail before a zero extent can produce an empty map or divide by zero.
        self.output_size = _Ntuple("output_size", output_size, 2)

        # Build the parameter-free resize once.
        self.resizer = nn.Upsample(size=self.output_size, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Take the global maximum for a single output pixel, else window maxima."""
        if self.output_size[0] == 1 and self.output_size[1] == 1:
            return self.forward_impl_GMP2d(x)
        return self.forward_impl_adaptive2d(x)

    def forward_impl_GMP2d(self, x: torch.Tensor) -> torch.Tensor:
        """Reduce each spatial map to its largest element."""
        return x.amax(dim=(2, 3), keepdim=True)

    def forward_impl_adaptive2d(self, x: torch.Tensor) -> torch.Tensor:
        """Take window maxima when both spatial dimensions divide evenly."""
        # Fall back to bilinear resize when a window size would not be an integer.
        batch_, channels_, height_, width_ = x.shape
        out_height_, out_width_ = self.output_size
        if height_ % out_height_ or width_ % out_width_:
            resized_: torch.Tensor = self.resizer(x)
            return resized_

        # Reduce non-overlapping windows without adding a custom ONNX operator.
        windows_ = x.reshape(batch_, channels_, out_height_, height_ // out_height_, out_width_, width_ // out_width_)
        return windows_.amax(dim=(3, 5))
