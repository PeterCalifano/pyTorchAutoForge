"""Apply affine image transforms subject to detected border crossings."""

from typing import Any

import kornia.augmentation as K
import torch
import torch.nn.functional as F
from kornia.augmentation import GeometricAugmentationBase2D

# Kornia works on float images in [0, 1]. This is 2 on an 8-bit scale, the
# threshold that ImagesAugmentation uses for bright borders.
_DEFAULT_INTENSITY_THRESHOLD = 2.0 / 255.0


class BorderAwareRandomAffine(GeometricAugmentationBase2D):
    """Limit affine motion at bright image borders to avoid exposing missing pixels."""

    def __init__(
        self,
        base_random_affine: K.RandomAffine,
        min_run_length: int = 10,
        intensity_threshold: float = _DEFAULT_INTENSITY_THRESHOLD,
        *,
        rotation_probability: float = 1.0,
        translation_probability: float = 1.0,
    ) -> None:
        """Draw rotation and translation independently and warp the image once.

        Args:
            base_random_affine: Kornia affine ranges and overall application probability.
            min_run_length: Length of the bright run that constrains motion.
            intensity_threshold: Pixel threshold used to detect a crossing, in the
                units of the input images. The default suits images in [0, 1]; pass
                2.0 for images in [0, 255].
            rotation_probability: Probability of including the configured rotation.
            translation_probability: Probability of including the configured shift.

        Raises:
            TypeError: ``base_random_affine`` is not a Kornia ``RandomAffine``.
            ValueError: A probability is outside [0, 1], ``min_run_length`` is not a
                positive integer or ``intensity_threshold`` is negative.
        """
        if not isinstance(base_random_affine, K.RandomAffine):
            raise TypeError("base_random_affine must be a Kornia RandomAffine.")
        if not (0 <= rotation_probability <= 1 and 0 <= translation_probability <= 1):
            raise ValueError("Rotation and translation probabilities must be in [0, 1].")
        if type(min_run_length) is not int or min_run_length <= 0:
            raise ValueError("min_run_length must be a positive integer.")
        if intensity_threshold < 0:
            raise ValueError("intensity_threshold must be a non-negative float.")

        # Let Kornia skip samples with neither motion, including the interpolation.
        either_ = rotation_probability + (1 - rotation_probability) * translation_probability
        super().__init__(
            p=base_random_affine.p * either_,
            same_on_batch=base_random_affine.same_on_batch,
            keepdim=base_random_affine.keepdim,
        )
        self.rotation_probability = rotation_probability
        self.translation_probability = translation_probability
        self._any_motion_probability = either_

        # Delegate sampling, interpolation and inversion to the same Kornia affine.
        self.base_random_affine = base_random_affine
        self._param_generator = base_random_affine._param_generator
        self.flags = base_random_affine.flags.copy()

        # Keep the threshold in the image units used during augmentation.
        self.min_run_length = min_run_length
        self.intensity_threshold = intensity_threshold

    def generate_parameters(self, batch_shape: tuple[int, ...]) -> dict[str, torch.Tensor]:
        """Keep sampled angles and shifts in Kornia's replayable parameter record."""
        params_ = super().generate_parameters(batch_shape)
        rotation_ = self.rotation_probability
        shift_ = self.translation_probability
        if rotation_ == shift_ == 1 or not batch_shape[0]:
            return params_

        # When only one motion is possible, Kornia already drew its probability.
        if not rotation_ or not shift_:
            if not rotation_:
                params_["angle"] = torch.zeros_like(params_["angle"])
            if not shift_:
                params_["translations"] = torch.zeros_like(params_["translations"])
            return params_

        # Given that at least one motion occurs, split the interval into rotation
        # only, both, and translation only. Their lengths are r(1-s), rs and (1-r)s.
        count_ = 1 if self.same_on_batch else batch_shape[0]
        draw_ = torch.rand(count_, device=params_["angle"].device) * self._any_motion_probability
        params_["angle"] = params_["angle"].masked_fill(draw_ >= rotation_, 0)
        params_["translations"] = params_["translations"].masked_fill(
            (draw_ < rotation_ * (1 - shift_)).unsqueeze(1), 0
        )
        return params_

    def compute_transformation(
        self, input: torch.Tensor, params: dict[str, torch.Tensor], flags: dict[str, Any],
    ) -> torch.Tensor:
        """Allow only motion parallel to an edge crossed by the foreground."""
        # Save the crossings with the draw to replay the same geometry on paired data.
        if "crossing_types" not in params:
            params["crossing_types"], _, _ = self.Detect_border_crossing(
                input, self.min_run_length, self.intensity_threshold,
            )

        # A left or right crossing blocks x. A top or bottom crossing blocks y.
        translations_ = params["translations"]
        crossings_ = params["crossing_types"].to(translations_.device)
        blocked_ = torch.stack((crossings_ & 1, crossings_ & 2), dim=-1).bool()
        params["translations"] = translations_.masked_fill(blocked_, 0)

        # Any crossing excludes rotation, scale and shear, including at a corner.
        constrained_ = crossings_ != 0
        for key_ in ("angle", "shear_x", "shear_y"):
            params[key_] = params[key_].masked_fill(constrained_, 0)
        params["scale"] = params["scale"].masked_fill(constrained_[:, None], 1)
        return self.base_random_affine.compute_transformation(input, params, flags)

    def apply_transform(
        self, input: torch.Tensor, params: dict[str, torch.Tensor], flags: dict[str, Any],
        transform: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Warp once with the interpolation and padding set on the base affine."""
        return self.base_random_affine.apply_transform(input, params, flags, transform)

    def inverse_transform(
        self, input: torch.Tensor, flags: dict[str, Any], transform: torch.Tensor | None = None,
        size: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Use Kornia's inverse warp for the constrained transform."""
        return self.base_random_affine.inverse_transform(input, flags, transform, size)

    @staticmethod
    def Detect_border_crossing(
        img_batch: torch.Tensor,
        min_run_length: int = 10,
        intensity_threshold: float = _DEFAULT_INTENSITY_THRESHOLD,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Detect bright runs along image borders.

        Args:
            img_batch: BCHW image batch.
            min_run_length: Required length of a contiguous run.
            intensity_threshold: Threshold in the units of the input images. The
                default suits images in [0, 1]; pass 2.0 for images in [0, 255].

        Returns:
            A code per image, followed by two [B, 1] masks. Bit 0 and the first mask
            indicate a run on a vertical edge. Bit 1 and the second mask indicate
            a run on a horizontal edge.

        Raises:
            ValueError: The image batch has the wrong rank or run length is invalid.
        """
        if img_batch.ndim != 4:
            raise ValueError(
                f"Expected BCHW tensor, got shape {tuple(img_batch.shape)}")

        # Mark the pixels above the threshold in any channel.
        binarized_img_mask = (img_batch > intensity_threshold).any(dim=1)

        # Check opposite edges together, then reduce them per image.
        horizontal_ = torch.cat((binarized_img_mask[:, 0], binarized_img_mask[:, -1]))
        vertical_ = torch.cat((binarized_img_mask[:, :, 0], binarized_img_mask[:, :, -1]))
        masks_ = []
        for edges_ in (vertical_, horizontal_):
            runs_ = BorderAwareRandomAffine.Has_true_run(edges_, min_run_length)
            first_, last_ = runs_.chunk(2)
            masks_.append(first_ | last_)
        vertical_crossing_, horizontal_crossing_ = masks_

        # Encode crossing on both axes with the two bits set.
        codes_ = vertical_crossing_.long() + 2 * horizontal_crossing_.long()
        return codes_.squeeze(-1), vertical_crossing_, horizontal_crossing_

    @staticmethod
    def Has_true_run(
        mask: torch.Tensor,
        min_run_length: int,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Return a [B, 1] mask of lines containing a run of true values.

        Args:
            mask: Binary lines of shape [B, length].
            min_run_length: Number of contiguous pixels required for a crossing.
            device: Device for the count, or the input device if omitted.

        Raises:
            ValueError: ``min_run_length`` is not a positive integer.
        """
        # Keep the batch and mask dimensions even for the short side of a rectangle.
        if type(min_run_length) is not int or min_run_length < 1:
            raise ValueError("min_run_length must be a positive integer.")
        if device is None:
            device = mask.device
        if mask.shape[-1] < min_run_length:
            return torch.zeros((mask.shape[0], 1), device=device, dtype=torch.bool)

        # Count each window and require every pixel in at least one of them.
        kernel_ = torch.ones((1, 1, min_run_length), device=device, dtype=torch.float32)
        lines_ = mask.to(device=device, dtype=torch.float32).unsqueeze(1)
        return F.conv1d(lines_, kernel_).amax(dim=-1) >= min_run_length
