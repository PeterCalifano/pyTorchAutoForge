"""Compute single-channel feature maps for tensor batches and individual NumPy images.

Pass HW, CHW or BCHW tensors to the modules. The functions also take HW and HWC
NumPy images, including flipped views. Each returns a map of the same rank and
layout with one output channel when the input has an explicit channel axis.
"""

import math
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pyTorchAutoForge.model_building._validation import _Require_positive_int
from pyTorchAutoForge.utils.conversion_utils import ArrayOrTensor, Rgb_to_grayscale


def _Restore_shape(output: torch.Tensor, rank: int) -> torch.Tensor:
    """Remove only the batch and channel axes introduced by Rgb_to_grayscale."""
    if rank == 2:
        return output[0, 0]
    return output[0] if rank == 3 else output


class ThresholdMask(nn.Module):
    """Threshold each image by an absolute level or a quantile of its finite nonzero pixels.

    Args:
        threshold: Fixed grayscale threshold, or None to compute a quantile.
        quantile: Fraction between zero and one, inclusive.
        return_type: Return a binary mask or the corresponding masked grayscale image.
    """

    def __init__(
        self,
        threshold: float | None = None,
        quantile: float = 0.85,
        return_type: Literal["mask", "masked_image"] = "mask",
    ) -> None:
        """Check the requested threshold and result before the first image arrives."""
        super().__init__()
        if not 0 <= quantile <= 1:
            raise ValueError("quantile must be in [0, 1].")
        if threshold is not None and not math.isfinite(threshold):
            raise ValueError("threshold must be finite.")
        if return_type not in ("mask", "masked_image"):
            raise ValueError("Choose mask or masked_image.")
        self.threshold = threshold
        self.quantile = quantile
        self.return_type = return_type

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Keep pixels at or above the threshold, preserving the input rank."""
        values_ = Rgb_to_grayscale(image)
        if self.threshold is None:
            # Sort each image independently. Put missing pixels after all foreground values.
            pixels_ = values_.flatten(2)
            valid_ = (pixels_ != 0) & torch.isfinite(pixels_)
            sorted_ = pixels_.masked_fill(~valid_, torch.inf).sort(dim=-1).values

            # For an inclusive mask the first retained rank is ceil(q * (count - 1)).
            # No pixel lies strictly between adjacent ranks. Sort and gather also export to ONNX.
            last_ = (valid_.sum(dim=-1, keepdim=True) - 1).clamp_min(0)
            dtype_ = torch.float64 if pixels_.dtype == torch.float64 else torch.float32
            rank_ = (last_.to(dtype_) * self.quantile).ceil().long().minimum(last_)
            cutoff_ = sorted_.gather(-1, rank_)
            mask_ = (valid_ & (pixels_ >= cutoff_)).reshape_as(values_)
        else:
            mask_ = values_ >= self.threshold

        # Use a conditional so missing pixels in the background cannot propagate NaNs.
        result_ = mask_.float() if self.return_type == "mask" else torch.where(mask_, values_, 0.0)
        return _Restore_shape(result_, image.ndim)


class SobelGradient(nn.Module):
    """Compute normalized Sobel gradient magnitude with replicated borders."""

    kernels: torch.Tensor

    def __init__(self) -> None:
        """Keep both spatial derivatives in one fixed convolution kernel."""
        super().__init__()
        horizontal_ = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8
        self.register_buffer(
            "kernels", torch.stack((horizontal_, horizontal_.T))[:, None], persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return a single magnitude channel for each image."""
        # Replicate the edge so constant images have zero derivative everywhere.
        values_ = Rgb_to_grayscale(x)
        padded_ = F.pad(values_, (1, 1, 1, 1), mode="replicate")
        gradients_ = F.conv2d(padded_, self.kernels.to(values_))
        magnitude_ = torch.linalg.vector_norm(gradients_, dim=1, keepdim=True)
        return _Restore_shape(magnitude_, x.ndim)


def _Check_window(kernel_size: int) -> None:
    """Require a center pixel so the output size agrees with the image."""
    _Require_positive_int("kernel_size", kernel_size)
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd.")


class LaplacianOfGaussian(nn.Module):
    """Smooth by a Gaussian and then apply the four-neighbor discrete Laplacian.

    Args:
        kernel_size: Odd width and height of the Gaussian kernel in pixels.
        sigma: Positive standard deviation in pixels.
    """

    gaussian_kernel: torch.Tensor
    laplacian_kernel: torch.Tensor

    def __init__(self, kernel_size: int = 5, sigma: float = 1.0) -> None:
        """Build both fixed kernels from the requested scale."""
        super().__init__()
        _Check_window(kernel_size)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be finite and positive.")
        self.kernel_size = kernel_size
        self.sigma = sigma

        # Normalize the Gaussian to preserve constant regions before differentiation.
        positions_ = torch.arange(kernel_size, dtype=torch.float64) - kernel_size // 2
        profile_ = torch.exp(-0.5 * (positions_ / sigma).square())
        profile_ = profile_ / profile_.sum()
        gaussian_ = torch.outer(profile_, profile_).float()
        laplacian_ = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])
        self.register_buffer("gaussian_kernel", gaussian_[None, None], persistent=False)
        self.register_buffer("laplacian_kernel", laplacian_[None, None], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the signed response with the same spatial dimensions as the input."""
        # Extend the image at both operations to avoid a spurious edge at its boundary.
        values_ = Rgb_to_grayscale(x)
        pad_ = self.kernel_size // 2
        padded_ = F.pad(values_, (pad_,) * 4, mode="replicate")
        blurred_ = F.conv2d(padded_, self.gaussian_kernel.to(values_))
        edges_ = F.conv2d(F.pad(blurred_, (1,) * 4, mode="replicate"), self.laplacian_kernel.to(values_))
        return _Restore_shape(edges_, x.ndim)


class DistanceTransformMap(nn.Module):
    """Measure distance to the nearest zero pixel with OpenCV's five-pixel L2 mask."""

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        """Return non-differentiable distances in pixels on the input device."""
        import cv2

        # OpenCV needs a binary byte array. A different image's range must have no effect.
        occupied_ = (Rgb_to_grayscale(mask) > 0).to(torch.uint8).cpu().numpy()
        distances_ = np.stack([
            cv2.distanceTransform(image_[0], cv2.DIST_L2, 5) for image_ in occupied_
        ])
        result_ = torch.from_numpy(distances_).to(mask.device)[:, None]
        return _Restore_shape(result_, mask.ndim)


class LocalVarianceMap(nn.Module):
    """Compute population variance over a zero-padded square neighborhood."""

    mean_kernel: torch.Tensor

    def __init__(self, kernel_size: int = 7) -> None:
        """Use an odd window so its center is the output pixel."""
        super().__init__()
        _Check_window(kernel_size)
        self.kernel_size = kernel_size
        kernel_ = torch.ones(1, 1, kernel_size, kernel_size) / (kernel_size ** 2)
        self.register_buffer("mean_kernel", kernel_, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Subtract the squared local mean from the local second moment."""
        values_ = Rgb_to_grayscale(x)
        kernel_ = self.mean_kernel.to(values_)
        mean_ = F.conv2d(values_, kernel_, padding=self.kernel_size // 2)
        second_ = F.conv2d(values_.square(), kernel_, padding=self.kernel_size // 2)
        return _Restore_shape((second_ - mean_.square()).clamp_min(0), x.ndim)


def _Apply_image_operator(operator: nn.Module, image: ArrayOrTensor) -> ArrayOrTensor:
    """Apply a tensor operator to HW or HWC NumPy data without changing axis order."""
    if isinstance(image, torch.Tensor):
        result_: torch.Tensor = operator(image)
        return result_
    if not isinstance(image, np.ndarray):
        raise TypeError("Pass a torch tensor or a NumPy image.")
    if image.ndim != 2 and not (image.ndim == 3 and image.shape[-1] in (1, 3)):
        raise ValueError(f"Expected a grayscale or RGB NumPy image, got {image.shape}.")

    # Accept flipped NumPy views and keep the channel dimension on color inputs.
    tensor_ = torch.from_numpy(np.ascontiguousarray(image))
    if image.ndim == 3:
        tensor_ = tensor_.movedim(-1, 0)
    output_: torch.Tensor = operator(tensor_)
    return (output_.movedim(0, -1) if image.ndim == 3 else output_).numpy()


def Compute_threshold_mask(
    img: ArrayOrTensor,
    threshold: float | None = None,
    quantile: float = 0.85,
    return_type: Literal["mask", "masked_image"] = "mask",
) -> ArrayOrTensor:
    """Apply an absolute threshold or a quantile to each grayscale image.

    Args:
        img: Images to threshold independently.
        threshold: Fixed inclusive cutoff, or None to compute it from finite nonzero pixels.
        quantile: Fraction in [0, 1] used when no cutoff is supplied.
        return_type: Select a binary mask or the grayscale values of the retained pixels.

    Returns:
        The mask or masked image. An empty set of nonzero pixels gives an empty mask.
    """
    return _Apply_image_operator(ThresholdMask(threshold, quantile, return_type), img)


def Apply_sobel_gradient(img: ArrayOrTensor) -> ArrayOrTensor:
    """Compute Sobel derivatives with replicated edges.

    Args:
        img: Images to convert to grayscale before differentiation.

    Returns:
        The gradient magnitude with each derivative normalized by eight.
    """
    return _Apply_image_operator(SobelGradient(), img)


def Apply_laplacian_of_gaussian(
    img: ArrayOrTensor, kernel_size: int = 5, sigma: float = 1.0,
) -> ArrayOrTensor:
    """Apply the four-neighbor Laplacian after Gaussian smoothing.

    Args:
        img: Images to convert to grayscale before smoothing.
        kernel_size: Positive odd width of the Gaussian kernel in pixels.
        sigma: Positive standard deviation in pixels.

    Returns:
        The signed response with the same height and width as the input.
    """
    return _Apply_image_operator(LaplacianOfGaussian(kernel_size, sigma), img)


def Compute_distance_transform_map(img: ArrayOrTensor) -> ArrayOrTensor:
    """Measure foreground distances with OpenCV on the CPU.

    Args:
        img: Masks with positive grayscale values for foreground pixels.

    Returns:
        Approximate Euclidean distance to the nearest background pixel in each image.
        Tensor results return to the input device without gradient information.
    """
    return _Apply_image_operator(DistanceTransformMap(), img)


def Compute_local_variance_map(img: ArrayOrTensor, kernel_size: int = 7) -> ArrayOrTensor:
    """Measure local grayscale variance over a square window.

    Args:
        img: Images to convert to grayscale before pooling.
        kernel_size: Positive odd width of the neighborhood in pixels.

    Returns:
        The population variance at each pixel with zero padding at the image boundary.
    """
    return _Apply_image_operator(LocalVarianceMap(kernel_size), img)
