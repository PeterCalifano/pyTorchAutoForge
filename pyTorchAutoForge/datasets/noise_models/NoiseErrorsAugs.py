"""Sample shot noise and additive read noise in image intensity units."""

import math
from typing import Any

import torch
from kornia.augmentation import IntensityAugmentationBase2D


class PoissonShotNoise(IntensityAugmentationBase2D):
    """Sample pixel counts with conditional mean and variance equal to the rate.

    Args:
        p: Probability of applying shot noise to each image.
    """

    def __init__(self, p: float = 0.0) -> None:
        super().__init__(p=p)

    def apply_transform(
        self,
        input: torch.Tensor,
        params: dict[str, torch.Tensor],
        flags: dict[str, Any],
        transform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample detected counts after the intensity and optical transforms."""
        # Dimming can fall below black. The draw already includes the signal.
        return torch.poisson(input.clamp_min(0))


def _Has_bright_pixels(
    images: torch.Tensor, minimum: int, threshold: float, *, adapt_if_dim: bool = False,
) -> torch.Tensor:
    """Check each image for enough distinct bright pixel locations.

    Args:
        images: Floating point images in BCHW layout.
        minimum: Number of locations required above the threshold.
        threshold: Minimum intensity in the current image units.
        adapt_if_dim: For read noise, use five percent of an image's peak when
            none of its pixels exceed the specified threshold.

    Returns:
        One Boolean per image. A bright location in several channels counts once.
    """
    # Count locations before clipping. Negative intensities will become black.
    intensity_ = images.amax(dim=1).flatten(1)
    cutoff_: float | torch.Tensor = threshold
    if adapt_if_dim:
        peak_ = intensity_.amax(dim=1, keepdim=True).clamp_min(0)
        cutoff_ = torch.where(peak_ <= threshold, 0.05 * peak_, threshold)
    return (intensity_ > cutoff_).sum(dim=1) >= minimum


class RandomGaussianNoiseVariableSigma(IntensityAugmentationBase2D):
    """Add Gaussian read noise with a fixed or uniformly sampled standard deviation.

    Args:
        std: A fixed nonnegative standard deviation, as in Kornia
            ``RandomGaussianNoise(std=)``, or nondecreasing limits ``(low, high)``
            to draw one deviation per image.
        p: Probability of adding noise to each image.
        skip_dark_images: Skip images with too little foreground.
        min_num_bright_pixels: Minimum number of bright pixel locations.
        bright_pixel_threshold: Threshold in image units. If an image never
            exceeds it, use five percent of that image's peak.

    Raises:
        ValueError: A noise range or validation limit is invalid.
    """

    def __init__(
        self,
        std: float | tuple[float, float],
        p: float = 0.5,
        skip_dark_images: bool = True,
        min_num_bright_pixels: int = 50,
        bright_pixel_threshold: float = 5.0,
    ) -> None:
        super().__init__(p=p)

        # Reject a nonfinite deviation before it can corrupt the whole batch.
        values_ = std if isinstance(std, (tuple, list)) else (std,)
        if not all(
            isinstance(value_, (int, float)) and not isinstance(value_, bool)
            and math.isfinite(value_) and value_ >= 0 for value_ in values_
        ):
            raise ValueError("std requires finite nonnegative numbers.")
        self.sigma_gaussian_noise_dn: float | tuple[float, float]
        if isinstance(std, (tuple, list)):
            if len(std) != 2 or std[0] > std[1]:
                raise ValueError("Use two nondecreasing limits for std.")
            self.sigma_gaussian_noise_dn = (float(std[0]), float(std[1]))
        else:
            self.sigma_gaussian_noise_dn = float(std)

        # Keep foreground detection independent of the other images in the batch.
        if type(min_num_bright_pixels) is not int or min_num_bright_pixels < 0:
            raise ValueError("min_num_bright_pixels requires a nonnegative integer.")
        if not math.isfinite(bright_pixel_threshold) or bright_pixel_threshold < 0:
            raise ValueError("bright_pixel_threshold must be finite and nonnegative.")
        self.skip_dark_images = skip_dark_images
        self.min_num_bright_pixels = min_num_bright_pixels
        self.bright_pixel_threshold = bright_pixel_threshold

    def apply_transform(
        self, input: torch.Tensor, params: dict[str, torch.Tensor], flags: dict[str, Any],
        transform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Draw noise in the input precision and preserve rows with too little signal."""
        if input.ndim != 4:
            raise ValueError(f"Expected BCHW images, got {tuple(input.shape)}.")

        # Use a single draw for the deviation when the Kornia batch shares parameters.
        limits_ = self.sigma_gaussian_noise_dn
        low_, high_ = limits_ if isinstance(limits_, tuple) else (limits_, limits_)
        count_ = 1 if self.same_on_batch else input.shape[0]
        if low_ == high_:
            sigma_ = torch.full((count_,), low_, device=input.device)
        else:
            sigma_ = low_ + (high_ - low_) * torch.rand(count_, device=input.device)

        # A dark frame must not pass the subsequent image check just because of noise.
        if self.skip_dark_images:
            valid_ = _Has_bright_pixels(
                input, self.min_num_bright_pixels, self.bright_pixel_threshold,
                adapt_if_dim=True,
            )
            sigma_ = sigma_ * valid_

        # Match the image precision so AMP does not promote the entire batch.
        return input + torch.randn_like(input) * sigma_.to(input.dtype).view(-1, 1, 1, 1)
