"""Apply intensity changes before optical blur and sensor noise."""

from typing import Any

import torch
from kornia.augmentation import IntensityAugmentationBase2D

from pyTorchAutoForge.utils.conversion_utils import Rgb_to_grayscale


class RandomNoiseTexturePattern(IntensityAugmentationBase2D):
    """
    Randomly fills the masked region with structured noise. 
    Expects input tensor of shape (B, C+1, H, W):
      - first C channels: image
      - last    1 channel: binary mask (0=keep, 1=replace)
    Returns the same shape.
    """

    def __init__(self,
                 noise_texture_aug_prob: float = 0.5,
                 randomization_prob: float = 0.6,
                 masking_quantile: float = 0.85) -> None:
        super().__init__(p=noise_texture_aug_prob)

        self.randomization_prob = randomization_prob
        self.masking_quantile = masking_quantile

    def apply_transform(self,
                        input: torch.Tensor,
                        params: dict[str, torch.Tensor],
                        flags: dict[str, Any],
                        transform: torch.Tensor | None = None) -> torch.Tensor:

        img_batch = input[0]
        B = input.shape[0]
        device, dtype = img_batch.device, img_batch.dtype

        # Compute masks to select target patches
        brightness = img_batch.mean(dim=1, keepdim=True)  # B×1×H×W
        brightness_thr = (brightness.view(
            B, 1, -1)).quantile(self.masking_quantile, dim=2, keepdim=True)

        img_mask = (brightness > brightness_thr).float()

        # TODO implement noise patterns to apply to image patches
        raise NotImplementedError("RandomNoiseTexturePattern does not apply noise patterns yet.")


class RandomSoftBinarizeImage(IntensityAugmentationBase2D):
    """Threshold luminance and optionally blend the bright pixels with their input.

    Args:
        aug_prob: Probability of applying the transform to each image.
        masking_quantile: Suppress brightness at or below this per-image quantile.
        blending_factor_minmax: Range of weights for the bright reference value.
            Use None to replace each foreground pixel with that value.

    Raises:
        ValueError: A quantile or blending range is outside [0, 1].
    """

    def __init__(
        self,
        aug_prob: float = 0.5,
        masking_quantile: float = 0.01,
        blending_factor_minmax: tuple[float, float] | None = (0.3, 0.7),
    ) -> None:
        super().__init__(p=aug_prob)

        # Reject invalid quantiles and blending bounds before the first random draw.
        if not 0 <= masking_quantile <= 1:
            raise ValueError("masking_quantile must be in [0, 1].")
        if blending_factor_minmax is not None:
            low_, high_ = blending_factor_minmax
            if not 0 <= low_ < high_ <= 1:
                raise ValueError("blending_factor_minmax requires 0 <= minimum < maximum <= 1.")
        self.masking_quantile = masking_quantile
        self.blending_factor_minmax = blending_factor_minmax

    def apply_transform(
        self,
        input: torch.Tensor,
        params: dict[str, torch.Tensor],
        flags: dict[str, Any],
        transform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the same number of channels even for an all-black RGB frame."""
        # Compute both quantiles together in a dtype supported by torch.nanquantile.
        gray_ = Rgb_to_grayscale(input)
        flat_ = gray_.flatten(2)
        if flat_.dtype in (torch.float16, torch.bfloat16):
            flat_ = flat_.float()
        quantiles_ = flat_.new_tensor([self.masking_quantile, 0.999])

        # Keep each row independent. Exclude sub-unit values in raw intensity units.
        # An empty foreground needs a zero reference to keep black pixels finite.
        floor_ = (flat_.abs().amax(dim=2, keepdim=True) > 1).to(flat_.dtype)
        valid_ = flat_ >= floor_
        foreground_ = flat_.masked_fill(~valid_, torch.nan)
        foreground_ = torch.where(valid_.any(dim=2, keepdim=True), foreground_, 0.0)
        threshold_, bright_ = torch.nanquantile(
            foreground_, quantiles_, dim=2, keepdim=True,
        ).unsqueeze(-1).to(gray_.dtype)

        # Apply the same monochrome result to every channel of the source frame.
        if self.blending_factor_minmax is not None:
            count_ = 1 if self.same_on_batch else input.shape[0]
            blend_ = gray_.new_empty((count_, 1, 1, 1)).uniform_(*self.blending_factor_minmax)
            bright_ = torch.lerp(gray_, bright_, blend_)
        # Give each output channel its own storage for later in-place transforms.
        binary_ = torch.where(gray_ > threshold_, bright_, 0.0)
        return binary_ if input.shape[1] == 1 else binary_.repeat(1, input.shape[1], 1, 1)


class RandomConvertTextureToShadingLaw(IntensityAugmentationBase2D):
    """
    RandomConvertTextureToShadingLaw Random augmentation that replaces textured regions with smooth shading based on selected shading law.

    _extended_summary_

    :param IntensityAugmentationBase2D: _description_
    :type IntensityAugmentationBase2D: _type_
    """

    def __init__(self,
                 aug_prob: float = 0.5):
        super().__init__(p=aug_prob)

    def apply_transform(self,
                        input: torch.Tensor,
                        params: dict[str, torch.Tensor],
                        flags: dict[str, Any],
                        transform: torch.Tensor | None = None) -> torch.Tensor:
        pass
