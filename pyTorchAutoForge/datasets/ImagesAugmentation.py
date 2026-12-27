"""Apply ordered image effects and record their geometric transforms."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal, TypeAlias
from warnings import warn

import kornia.augmentation as K
import numpy as np
import torch
from kornia.augmentation import AugmentationSequential, GeometricAugmentationBase2D
from kornia.constants import DataKey, Resample
from torch import nn

from pyTorchAutoForge.datasets.noise_models.GeometricAugs import BorderAwareRandomAffine
from pyTorchAutoForge.datasets.noise_models.IntensityAugs import RandomSoftBinarizeImage
from pyTorchAutoForge.datasets.noise_models.NoiseErrorsAugs import (
    PoissonShotNoise,
    RandomGaussianNoiseVariableSigma,
    _Has_bright_pixels,
)
from pyTorchAutoForge.utils.conversion_utils import (
    ArrayOrTensor,
    Divide_targets_by_scale,
    numpy_to_torch,
    torch_to_numpy,
)

GeometricAugmentationKey: TypeAlias = tuple[type[GeometricAugmentationBase2D], int]


# Express the detector thresholds in 8-bit intensity units before rescaling.
_MIN_BORDER_RUN_LENGTH = 10
_BORDER_THRESHOLD_UINT8 = 2.0
_READ_NOISE_THRESHOLD_UINT8 = 5.0
_CLIPPING_WARNING_THRESHOLD = 10.0


class _OrderedImageSequential(K.ImageSequential):
    """Select groups with Kornia and execute them in their physical order."""

    def get_random_forward_sequence(
        self, with_mix: bool = True,
    ) -> tuple[Iterator[tuple[str, nn.Module]], bool]:
        """Keep intensity before blur and noise, regardless of the order of the draw."""
        # Let Kornia select the subset and retain its usual parameter replay.
        sampled_, mixed_ = super().get_random_forward_sequence(with_mix)
        selected_ = {name_ for name_, _ in sampled_}
        return (
            ((name_, module_) for name_, module_ in self.named_children() if name_ in selected_),
            mixed_,
        )


@dataclass
class AugmentationConfig:
    """Specify Kornia data keys, motion, image effects and intensity units.

    Use ``random_apply_photometric`` to draw a subset of active intensity, optics
    and sensor groups. ``random_apply_minmax`` gives inclusive group counts. An
    upper bound of -1 includes every configured group. Geometry is independent.
    """

    # Input specification
    data_keys: list[DataKey]
    same_on_batch: bool = False
    random_apply_photometric: bool = False
    random_apply_minmax: tuple[int, int] = (1, -1)
    device: str | None = None  # Device to run augmentations on, if None, uses torch default
    enable_cache_transforms: bool = False

    # Affine roto-translation augmentation (border aware)
    affine_align_corners: bool = False

    rotation_angle: float | tuple[float, float] = (0.0, 360.0)
    rotation_aug_prob: float = 0.0

    # Express displacements as fractions of image width and height.
    translate_prob: float = 0.0
    max_translate_fraction: float | tuple[float, float] = (0.5, 0.5)

    # Flip augmentation probability
    hflip_prob: float = 0.0
    vflip_prob: float = 0.0

    # Optional flag to specify if image is already in the torch layout (overrides guess)
    is_torch_layout: bool | None = None

    # Poisson shot noise
    poisson_shot_noise_aug_prob: float = 0.0

    # Gaussian noise: a fixed standard deviation, or limits to draw one per image
    sigma_gaussian_noise_dn: float | tuple[float, float] = (0.0, 1.0)
    gaussian_noise_aug_prob: float = 0.0

    # Gaussian blur
    kernel_size: tuple[int, int] = (5, 5)
    sigma_gaussian_blur: tuple[float, float] = (0.1, 2.0)
    gaussian_blur_aug_prob: float = 0.0

    # Brightness & contrast
    min_max_brightness_factor: tuple[float, float] = (0.8, 1.2)
    min_max_contrast_factor: tuple[float, float] = (0.8, 1.2)
    brightness_aug_prob: float = 0.0
    contrast_aug_prob: float = 0.0

    # Random binarization
    softbinarize_aug_prob: float = 0.0
    softbinarize_thr_quantile: float = 0.01
    softbinarize_blending_factor_minmax: None | tuple[float, float] = (
        0.3, 0.7)

    # Scaling factors for labels
    target_scale: ArrayOrTensor | None = None
    datakey_to_scale: DataKey | None = None

    # Whether image is normalized (0–1) or raw (0–255)
    is_normalized: bool = True
    # Optional scaling factor. If None, inference attempt based on dtype
    input_normalization_factor: float | None = None
    # Automatic normalization based on input dtype (for images). No scaling for floating point arrays.
    enable_auto_input_normalization: bool = False
    # Input validation module settings
    check_bright_pixels: bool = False
    on_invalid_image: Literal["discard", "resample", "original"] = "original"
    # Max attempts to resample invalid images
    max_invalid_resample_attempts: int = 10
    min_num_bright_pixels: int = 500

    def __post_init__(self) -> None:
        """Check the data keys and the units of the paired labels."""

        # Check the policy now even when every image in the first batch is valid.
        if self.on_invalid_image not in ("discard", "resample", "original"):
            raise ValueError("on_invalid_image must be 'discard', 'resample' or 'original'.")
        if type(self.max_invalid_resample_attempts) is not int or self.max_invalid_resample_attempts < 0:
            raise ValueError("max_invalid_resample_attempts must be a nonnegative integer.")

        if self.target_scale is not None and self.is_torch_layout:
            self.target_scale = numpy_to_torch(self.target_scale)

        if self.target_scale is not None and self.datakey_to_scale is None:
            raise ValueError(
                "Set datakey_to_scale when providing target_scale.")

        # Match the order of the caller's data keys, including image-only batches.
        if not all(isinstance(key_, DataKey) for key_ in self.data_keys):
            raise ValueError("All data_keys must be instances of DataKey.")
        if not self.data_keys or self.data_keys[0] != DataKey.IMAGE:
            raise ValueError("Kornia needs DataKey.IMAGE as the first input.")
        if self.datakey_to_scale is not None and self.datakey_to_scale not in self.data_keys:
            raise ValueError("datakey_to_scale must be one of the data_keys.")
        factor_ = self.input_normalization_factor
        if factor_ is not None and (not np.isfinite(factor_) or factor_ <= 0):
            raise ValueError("input_normalization_factor must be finite and positive.")

        if type(self.min_num_bright_pixels) is not int or self.min_num_bright_pixels < 0:
            raise ValueError("min_num_bright_pixels requires a nonnegative integer.")

        # Accept a common bound or one bound along each image axis.
        fraction_ = self.max_translate_fraction
        if isinstance(fraction_, (tuple, list)):
            if len(fraction_) != 2 or not all(0 <= value_ <= 1 for value_ in fraction_):
                raise ValueError("max_translate_fraction requires two fractions in [0, 1].")
        elif not 0 <= fraction_ <= 1:
            raise ValueError("max_translate_fraction must be in [0, 1].")



@dataclass
class GeometricTransformMetadata:
    """Store the geometric maps for the returned rows.

    The manager checks extra labels against ``input_batch_size`` before using
    ``kept_indices``. The returned ``batch_size`` can be smaller after discards.
    """

    combined_matrix_3x3: torch.Tensor
    per_op_matrices_3x3: dict[GeometricAugmentationKey, torch.Tensor]
    geometric_ops_order: tuple[GeometricAugmentationKey, ...]
    batch_size: int
    input_batch_size: int
    device: str
    kept_indices: torch.Tensor | None = None


class ImageAugmentationsHelper(nn.Module):
    """Apply the same geometry to images, masks and keypoints."""

    def __init__(self, augs_cfg: AugmentationConfig) -> None:
        """Build the geometric, intensity, optical and sensor effects in that order.

        Args:
            augs_cfg: Data keys, probabilities, ranges and image normalization.

        Raises:
            ValueError: The requested number of photometric groups is unavailable.
        """
        super().__init__()
        self.augs_cfg = augs_cfg
        self.device = torch.device(augs_cfg.device) if augs_cfg.device is not None else None
        self.enable_cache_transforms = augs_cfg.enable_cache_transforms
        self._last_batch_transform_metadata: GeometricTransformMetadata | None = None

        # Express the 8-bit camera thresholds in the range used by the transforms.
        # Raw images already use detector counts. Normalized images may stay in [0, 1].
        self._intensity_unit = 1.0
        if augs_cfg.is_normalized:
            scale_ = augs_cfg.input_normalization_factor or 1.0
            self._intensity_unit = scale_ / _Image_scale(torch.uint8)

        # Always include the requested geometry, even when sampling image effects.
        geometry_: list[GeometricAugmentationBase2D] = []
        if augs_cfg.hflip_prob > 0:
            geometry_.append(K.RandomHorizontalFlip(p=augs_cfg.hflip_prob))
        if augs_cfg.vflip_prob > 0:
            geometry_.append(K.RandomVerticalFlip(p=augs_cfg.vflip_prob))

        # Rotate and translate in one warp to avoid resampling the image twice.
        rotation_ = augs_cfg.rotation_aug_prob
        shift_ = augs_cfg.translate_prob
        if rotation_ or shift_:
            fraction_ = augs_cfg.max_translate_fraction
            translate_ = (fraction_[0], fraction_[1]) if isinstance(fraction_, (tuple, list)) else (fraction_, fraction_)
            affine_ = K.RandomAffine(
                degrees=augs_cfg.rotation_angle if rotation_ else 0.0,
                translate=translate_ if shift_ else None,
                keepdim=True,
                align_corners=augs_cfg.affine_align_corners,
                same_on_batch=augs_cfg.same_on_batch,
                p=1.0,
            )
            geometry_.append(
                BorderAwareRandomAffine(
                    base_random_affine=affine_,
                    min_run_length=_MIN_BORDER_RUN_LENGTH,
                    intensity_threshold=_BORDER_THRESHOLD_UINT8 * self._intensity_unit,
                    rotation_probability=rotation_,
                    translation_probability=shift_,
                )
            )

        # Apply the intensity changes before simulating optics and sensor noise.
        intensity_: list[K.IntensityAugmentationBase2D] = []
        if augs_cfg.brightness_aug_prob > 0:
            intensity_.append(
                K.RandomBrightness(
                    brightness=augs_cfg.min_max_brightness_factor, p=augs_cfg.brightness_aug_prob,
                    keepdim=True, clip_output=False,
                )
            )
        if augs_cfg.contrast_aug_prob > 0:
            intensity_.append(
                K.RandomContrast(
                    contrast=augs_cfg.min_max_contrast_factor, p=augs_cfg.contrast_aug_prob,
                    keepdim=True, clip_output=False,
                )
            )
        if augs_cfg.softbinarize_aug_prob > 0:
            intensity_.append(
                RandomSoftBinarizeImage(
                    aug_prob=augs_cfg.softbinarize_aug_prob,
                    masking_quantile=augs_cfg.softbinarize_thr_quantile,
                    blending_factor_minmax=augs_cfg.softbinarize_blending_factor_minmax,
                )
            )

        # Blur the signal before adding the independent sensor errors.
        optics_: list[K.IntensityAugmentationBase2D] = []
        if augs_cfg.gaussian_blur_aug_prob > 0:
            optics_.append(
                K.RandomGaussianBlur(
                    kernel_size=augs_cfg.kernel_size, sigma=augs_cfg.sigma_gaussian_blur,
                    p=augs_cfg.gaussian_blur_aug_prob, keepdim=True,
                )
            )
        noise_: list[K.IntensityAugmentationBase2D] = []
        if augs_cfg.poisson_shot_noise_aug_prob > 0:
            noise_.append(PoissonShotNoise(p=augs_cfg.poisson_shot_noise_aug_prob))
        if augs_cfg.gaussian_noise_aug_prob > 0:
            noise_.append(
                RandomGaussianNoiseVariableSigma(
                    std=augs_cfg.sigma_gaussian_noise_dn,
                    p=augs_cfg.gaussian_noise_aug_prob,
                    skip_dark_images=augs_cfg.check_bright_pixels,
                    min_num_bright_pixels=augs_cfg.min_num_bright_pixels,
                    bright_pixel_threshold=_READ_NOISE_THRESHOLD_UINT8 * self._intensity_unit,
                )
            )

        # Sample only nonempty groups. A single effect needs no placeholder.
        groups_ = [group_ for group_ in (intensity_, optics_, noise_) if group_]
        self.num_aug_ops = len(geometry_) + sum(map(len, groups_))
        effects_: list[K.IntensityAugmentationBase2D | K.ImageSequential] = []
        if groups_ and augs_cfg.random_apply_photometric:
            minimum_, maximum_ = augs_cfg.random_apply_minmax
            if maximum_ == -1:
                maximum_ = len(groups_)
            if (type(minimum_) is not int or type(maximum_) is not int
                    or not 1 <= minimum_ <= maximum_ <= len(groups_)):
                raise ValueError(
                    f"random_apply_minmax must select 1 to {len(groups_)} active image groups."
                )
            effects_.append(
                _OrderedImageSequential(
                    *(K.ImageSequential(*group_) for group_ in groups_),
                    random_apply=(minimum_, maximum_),
                )
            )
        else:
            effects_.extend(module_ for group_ in groups_ for module_ in group_)

        # Keep the public per-operation transform keys in execution order.
        self._geometric_aug_modules = [
            ((type(op_), index_), op_) for index_, op_ in enumerate(geometry_)
        ]
        self.kornia_augs_module = AugmentationSequential(
            *geometry_, *effects_, data_keys=augs_cfg.data_keys,
            same_on_batch=augs_cfg.same_on_batch, keepdim=False,
            # Use image pixel centers for class IDs even when corners are aligned.
            extra_args={DataKey.MASK: {
                "resample": Resample.NEAREST, "align_corners": augs_cfg.affine_align_corners,
            }},
        )
        if self.device is not None:
            self.kornia_augs_module.to(self.device)

    @staticmethod
    def _build_identity_transform_matrix(batch_size: int,
                                         device: torch.device,
                                         dtype: torch.dtype) -> torch.Tensor:
        """Build a batch of identity 3x3 homogeneous transforms."""
        return torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(batch_size, 1, 1)

    def _build_geometric_transform_metadata(
        self,
        images: torch.Tensor,
        matrices: Sequence[torch.Tensor],
        kept_indices: torch.Tensor | None,
        input_batch_size: int,
    ) -> GeometricTransformMetadata:
        """Compose the saved operations in execution order for the returned samples."""
        # Pair each operation with its matrix after any invalid rows were handled.
        order_ = tuple(key_ for key_, _ in self._geometric_aug_modules)
        combined_ = self._build_identity_transform_matrix(
            images.shape[0], images.device, images.dtype,
        )
        for matrix_ in matrices:
            combined_ = matrix_ @ combined_
        return GeometricTransformMetadata(
            combined_matrix_3x3=combined_,
            per_op_matrices_3x3=dict(zip(order_, matrices, strict=True)),
            geometric_ops_order=order_,
            batch_size=images.shape[0],
            input_batch_size=input_batch_size,
            device=str(images.device),
            kept_indices=kept_indices,
        )

    def _label_scaling(self) -> tuple[int, torch.Tensor] | None:
        """Resolve the input and divisor used by the transform and the trainer."""
        cfg_ = self.augs_cfg
        if cfg_.target_scale is None or cfg_.datakey_to_scale is None:
            return None
        index_ = cfg_.data_keys.index(cfg_.datakey_to_scale)
        return index_, torch.as_tensor(cfg_.target_scale)

    @property
    def target_scale(self) -> torch.Tensor | None:
        """Return the divisor applied to the second tensor of a paired batch."""
        scaling_ = self._label_scaling()
        return scaling_[1] if scaling_ is not None and scaling_[0] == 1 else None

    def forward(
        self,
        *inputs: ArrayOrTensor,
        return_transform_metadata: bool = False,
    ) -> list[ArrayOrTensor] | tuple[list[ArrayOrTensor], GeometricTransformMetadata]:
        """Transform the inputs in the order of the configured Kornia data keys.

        Args:
            *inputs: An image batch and one array or tensor per additional data key.
                Put the reference image first. Pass masks as BHW, BCHW or BHWC
                with the same spatial size. Keypoints have shape [B, 2] or
                [B, N, 2] with optional extra columns.
            return_transform_metadata: Also return the geometric map of each sample.

        Returns:
            A list in input order. Images are clipped to [0, 1] and returned in
            BCHW for tensors or BHWC for NumPy. Masks keep their original layout.
            With metadata, return that list and the applied geometric transforms.

        Raises:
            ValueError: The inputs do not match the data keys or image layout.
            RuntimeError: Repeated augmentation could not supply a valid batch.
        """
        # Invalidate the previous metadata even if this batch fails a shape check.
        self._last_batch_transform_metadata = None
        tensors_, scales_, mask_axes_ = self._prepare_inputs(inputs)

        # Use the first image to decide which rows to keep for all paired inputs.
        capture_ = return_transform_metadata or self.enable_cache_transforms
        results_ = self._apply_transforms(tensors_, capture_)
        kept_indices_ = None
        if self.num_aug_ops and self.augs_cfg.check_bright_pixels:
            results_, kept_indices_ = self._replace_invalid_rows(
                results_, tensors_, capture_,
            )

        # Keep the actual transform for each surviving or resampled image.
        count_ = len(tensors_)
        outputs_ = results_[:count_]
        if capture_:
            self._last_batch_transform_metadata = self._build_geometric_transform_metadata(
                outputs_[0], results_[count_:], kept_indices_, tensors_[0].shape[0],
            )
        returned_ = self._restore_outputs(inputs, outputs_, scales_, mask_axes_)
        if return_transform_metadata:
            assert self._last_batch_transform_metadata is not None
            return returned_, self._last_batch_transform_metadata
        return returned_

    def _prepare_inputs(
        self, inputs: tuple[ArrayOrTensor, ...],
    ) -> tuple[list[torch.Tensor], dict[int, float], dict[int, int | None]]:
        """Align input tensors and record the scale and layout needed after augmentation."""
        # Move the batch together and leave gradient control to the caller.
        keys_ = self.augs_cfg.data_keys
        if len(inputs) != len(keys_):
            raise ValueError(f"Expected {len(keys_)} augmentation inputs, received {len(inputs)}.")
        tensors_ = [numpy_to_torch(value_) for value_ in inputs]
        device_ = self.device or tensors_[0].device

        # Give every paired image the same layout and preserve its own intensity range.
        scales_: dict[int, float] = {}
        mask_axes_: dict[int, int | None] = {}
        for index_, key_ in enumerate(keys_):
            value_ = tensors_[index_].to(device_)
            if key_ == DataKey.IMAGE:
                scale_ = self.augs_cfg.input_normalization_factor or _Image_scale(value_.dtype)
                scales_[index_] = scale_
                value_ = self._preprocess_images(value_)
                if self.augs_cfg.is_normalized:
                    value_ = value_ * scale_
                if index_ and value_.shape[-2:] != tensors_[0].shape[-2:]:
                    raise ValueError("Paired images must have the same spatial size.")
            elif key_ == DataKey.MASK:
                # Warp class IDs with the image and restore their layout after row selection.
                axis_ = self._mask_channel_axis(value_, tensors_[0].shape[-2:])
                mask_axes_[index_] = axis_
                value_ = value_.unsqueeze(1) if axis_ is None else value_.movedim(axis_, 1)
            tensors_[index_] = value_

            # Prevent broadcasting unrelated rows even when no transform is active.
            if value_.ndim == 0 or value_.shape[0] != tensors_[0].shape[0]:
                raise ValueError(
                    f"{key_.name} requires one row per image. Received {tuple(value_.shape)} "
                    f"for {tensors_[0].shape[0]} images. Use BCHW or BHWC for grayscale batches."
                )
        return tensors_, scales_, mask_axes_

    def _restore_outputs(
        self,
        inputs: tuple[ArrayOrTensor, ...],
        outputs: list[torch.Tensor],
        scales: dict[int, float],
        mask_axes: dict[int, int | None],
    ) -> list[ArrayOrTensor]:
        """Restore image units and mask axes before converting each result to its input type."""
        # Normalize each paired image by the scale inferred from its own source dtype.
        for index_, scale_ in scales.items():
            image_ = outputs[index_]
            if self.augs_cfg.is_normalized or self.augs_cfg.enable_auto_input_normalization:
                image_ = image_ / scale_
            if image_.numel() and image_.max().item() > _CLIPPING_WARNING_THRESHOLD:
                warn(
                    f"Image values exceed {_CLIPPING_WARNING_THRESHOLD:g} before clipping. "
                    "Check the normalization settings.",
                    UserWarning, stacklevel=3,
                )
            outputs[index_] = image_.clamp(0, 1)
        for index_, axis_ in mask_axes.items():
            mask_ = outputs[index_]
            outputs[index_] = mask_.squeeze(1) if axis_ is None else mask_.movedim(1, axis_)

        # Convert the target to training units only after transforming the coordinates.
        scaling_ = self._label_scaling()
        if scaling_ is not None:
            index_, divisor_ = scaling_
            labels_ = outputs[index_]
            outputs[index_] = Divide_targets_by_scale(labels_, divisor_)

        # Preserve the type of each input, including mixed NumPy and tensor batches.
        returned_: list[ArrayOrTensor] = []
        for index_, output_ in enumerate(outputs):
            if isinstance(inputs[index_], np.ndarray):
                if self.augs_cfg.data_keys[index_] == DataKey.IMAGE:
                    output_ = output_.permute(0, 2, 3, 1)
                returned_.append(torch_to_numpy(output_))
            else:
                returned_.append(output_)
        return returned_

    def _apply_transforms(
        self, inputs: list[torch.Tensor], capture: bool,
    ) -> list[torch.Tensor]:
        """Run Kornia once and carry per-sample matrices through batch validation."""
        if not self.num_aug_ops:
            return inputs.copy()

        # Send only coordinate pairs to Kornia. Keep range and other columns unchanged.
        keys_ = self.augs_cfg.data_keys
        point_indices_ = [i_ for i_, key_ in enumerate(keys_) if key_ == DataKey.KEYPOINTS]
        arguments_ = inputs.copy()
        for points_ in point_indices_:
            labels_ = inputs[points_]
            if labels_.ndim not in (2, 3) or labels_.shape[-1] < 2:
                raise ValueError("Keypoints require [B, 2] or [B, N, 2] and optional extra columns.")
            coordinates_ = labels_[..., :2]
            arguments_[points_] = coordinates_.unsqueeze(1) if labels_.ndim == 2 else coordinates_
        transformed_ = self.kornia_augs_module(*arguments_)
        outputs_ = [transformed_] if isinstance(transformed_, torch.Tensor) else list(transformed_)
        for points_ in point_indices_:
            labels_ = inputs[points_]
            xy_ = outputs_[points_]
            if labels_.ndim == 2:
                xy_ = xy_.squeeze(1)
            if labels_.shape[-1] > 2:
                xy_ = torch.cat((xy_, labels_[..., 2:]), dim=-1)
            outputs_[points_] = xy_

        # Treat matrices like any other per-sample output when replacing invalid rows.
        if capture:
            images_ = outputs_[0]
            for _, module_ in self._geometric_aug_modules:
                # Every geometric operation exposes its full homogeneous batch in Kornia.
                matrix_ = module_.transform_matrix
                if matrix_ is None or matrix_.shape != (images_.shape[0], 3, 3):
                    raise RuntimeError(f"Missing [B, 3, 3] transform from {type(module_).__name__}.")
                outputs_.append(matrix_.to(images_))
        return outputs_

    def Get_last_batch_transform_metadata(self) -> GeometricTransformMetadata | None:
        """Return transform metadata for the latest forward pass."""
        return self._last_batch_transform_metadata

    def Get_last_batch_transform_matrix_3x3(self) -> torch.Tensor | None:
        """Return only the combined geometric transform matrix for the latest batch."""
        if self._last_batch_transform_metadata is None:
            return None
        return self._last_batch_transform_metadata.combined_matrix_3x3

    def _preprocess_images(self, images: torch.Tensor) -> torch.Tensor:
        """Convert a single image or batch to floating point BCHW exactly once."""
        # Respect an explicit layout even for width 1 or 3, which look like channels.
        layout_ = self.augs_cfg.is_torch_layout
        if not 2 <= images.ndim <= 4:
            raise ValueError("Expected an image or batch with two, three or four dimensions.")
        channels_last_ = images.shape[-1] in (1, 3) if layout_ is None else not layout_
        images_ = images.to(torch.float32)
        if images_.ndim == 2:
            return images_[None, None]
        if images_.ndim == 3:
            if channels_last_:
                return images_.permute(2, 0, 1)[None]
            return images_[None] if images_.shape[0] in (1, 3) else images_[:, None]
        return images_.permute(0, 3, 1, 2) if channels_last_ else images_

    def _mask_channel_axis(self, mask: torch.Tensor, size: torch.Size) -> int | None:
        """Find the mask channel axis from the reference image or return None for BHW."""
        # Keep class-index targets distinct from multi-channel masks.
        if mask.ndim == 3 and mask.shape[-2:] == size:
            return None
        if mask.ndim == 4:
            # Use the explicit layout to break ties on square masks with as many classes.
            if mask.shape[1:3] == size and (
                mask.shape[-2:] != size or self.augs_cfg.is_torch_layout is False
            ):
                return 3
            if mask.shape[-2:] == size:
                return 1
        raise ValueError(
            f"Expected a BHW, BCHW or BHWC mask with spatial size {tuple(size)}, "
            f"received {tuple(mask.shape)}."
        )

    def _replace_invalid_rows(
        self,
        outputs: list[torch.Tensor],
        original: list[torch.Tensor],
        capture: bool,
    ) -> tuple[list[torch.Tensor], torch.Tensor | None]:
        """Discard, replace or resample invalid rows with all labels and maps aligned."""
        valid_ = self._is_valid_image(outputs[0])
        if bool(valid_.all()):
            return outputs, None
        action_ = self.augs_cfg.on_invalid_image
        if action_ == "discard":
            # Share the row selection with the manager for labels outside Kornia.
            kept_ = valid_.nonzero(as_tuple=True)[0]
            return [value_[kept_] for value_ in outputs], kept_

        # Restore the original pixels, targets and identity transforms without retrying.
        invalid_ = (~valid_).nonzero(as_tuple=True)[0]
        if action_ == "original":
            replacements_ = [value_[invalid_] for value_ in original]
            for matrix_ in outputs[len(original):]:
                replacements_.append(self._build_identity_transform_matrix(
                    len(invalid_), matrix_.device, matrix_.dtype,
                ))
            return self._replace_rows(outputs, invalid_, replacements_), None

        # Draw new transforms only for rows that failed on the previous attempt.
        for _ in range(self.augs_cfg.max_invalid_resample_attempts):
            replacements_ = self._apply_transforms([value_[invalid_] for value_ in original], capture)
            outputs = self._replace_rows(outputs, invalid_, replacements_)
            failed_ = ~self._is_valid_image(replacements_[0])
            invalid_ = invalid_[failed_]
            if invalid_.numel() == 0:
                return outputs, None
        raise RuntimeError("Could not resample valid images within max_invalid_resample_attempts.")

    @staticmethod
    def _replace_rows(
        outputs: list[torch.Tensor], indices: torch.Tensor, replacements: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Replace aligned rows and keep gradients through both paths."""
        # Kornia may have converted integer keypoints to the image dtype.
        return [
            value_.index_copy(0, indices, replacement_.to(value_))
            for value_, replacement_ in zip(outputs, replacements, strict=True)
        ]

    def _is_valid_image(self, images: torch.Tensor) -> torch.Tensor:
        """Check the final image in the same intensity units as the noise filter."""
        return _Has_bright_pixels(images, self.augs_cfg.min_num_bright_pixels, self._intensity_unit)

    # Overload "to" method
    def to(self, *args, **kwargs):
        """Overload to method to apply to all submodules."""
        device, _, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self.device = device
            self.augs_cfg.device = str(device)

        super().to(*args, **kwargs)

        return self

    # STATIC METHODS
    @staticmethod
    def Update_clockwise_angle_from_positive_x_using_geometric_transform(
        clockwise_angle_from_positive_x_rad_batch: torch.Tensor,
        geometric_transform_matrix_batch: torch.Tensor,
        wrap_output_to_0_2pi: bool = True,
        eps: float = 1e-12,
    ) -> torch.Tensor:
        """Update clockwise angles from +X using the full geometric affine transform.

        The affine translation component is ignored because directions are affected
        only by the linear part of the transform.

        Args:
            clockwise_angle_from_positive_x_rad_batch: Angle tensor with shape
                ``[B]`` or ``[B, 1]`` in radians.
            geometric_transform_matrix_batch: Affine transform matrix with shape
                ``[B, 3, 3]``, ``[B, 2, 3]``, ``[3, 3]`` or ``[2, 3]``.
            wrap_output_to_0_2pi: If True, wrap output angles to ``[0, 2*pi)``.
            eps: Threshold used to detect degenerate transformed direction vectors.

        Returns:
            Updated angle tensor with the same shape as input.
        """

        # Get label shape
        original_angle_tensor_shape = clockwise_angle_from_positive_x_rad_batch.shape
        clockwise_angle_from_positive_x_rad_batch = clockwise_angle_from_positive_x_rad_batch.reshape(
            -1)

        # Extract affine transform data
        if geometric_transform_matrix_batch.ndim == 2:
            geometric_transform_matrix_batch = geometric_transform_matrix_batch.unsqueeze(
                0)

        if geometric_transform_matrix_batch.ndim != 3:
            raise ValueError(
                "geometric_transform_matrix_batch must have shape [B,3,3], [B,2,3], [3,3] or [2,3]."
            )

        if geometric_transform_matrix_batch.shape[-2:] == (3, 3):
            geometric_linear_component_batch_2x2 = geometric_transform_matrix_batch[:, :2, :2]
        elif geometric_transform_matrix_batch.shape[-2:] == (2, 3):
            geometric_linear_component_batch_2x2 = geometric_transform_matrix_batch[:, :2, :2]
        else:
            raise ValueError(
                f"Unsupported transform matrix shape: {tuple(geometric_transform_matrix_batch.shape)}."
            )

        # Compose 2x2 rotation matrix from affine transform
        num_angle_samples = clockwise_angle_from_positive_x_rad_batch.shape[0]
        num_transform_samples = geometric_linear_component_batch_2x2.shape[0]

        if num_transform_samples == 1 and num_angle_samples > 1:
            geometric_linear_component_batch_2x2 = geometric_linear_component_batch_2x2.expand(
                num_angle_samples, -1, -1
            )
        elif num_transform_samples != num_angle_samples:
            raise ValueError(
                f"Mismatch between number of angles ({num_angle_samples}) and transforms ({num_transform_samples})."
            )

        geometric_linear_component_batch_2x2 = geometric_linear_component_batch_2x2.to(
            device=clockwise_angle_from_positive_x_rad_batch.device,
            dtype=clockwise_angle_from_positive_x_rad_batch.dtype,
        )

        # Apply linear part of affine transform to input direction vectors
        input_direction_x_component_batch = torch.cos(
            clockwise_angle_from_positive_x_rad_batch)
        input_direction_y_component_batch = torch.sin(
            clockwise_angle_from_positive_x_rad_batch)

        transformed_direction_x_component_batch = (
            geometric_linear_component_batch_2x2[:, 0,
                                                 0] * input_direction_x_component_batch
            + geometric_linear_component_batch_2x2[:,
                                                   0, 1] * input_direction_y_component_batch
        )
        transformed_direction_y_component_batch = (
            geometric_linear_component_batch_2x2[:, 1,
                                                 0] * input_direction_x_component_batch
            + geometric_linear_component_batch_2x2[:,
                                                   1, 1] * input_direction_y_component_batch
        )

        transformed_direction_squared_norm_batch = (
            transformed_direction_x_component_batch.square()
            + transformed_direction_y_component_batch.square()
        )

        # Check for degenerate transformed directions and replace with input direction if needed to avoid NaNs in angle computation
        is_degenerate_transform_sample_batch = transformed_direction_squared_norm_batch <= eps

        if torch.any(is_degenerate_transform_sample_batch):
            transformed_direction_x_component_batch = torch.where(
                is_degenerate_transform_sample_batch,
                input_direction_x_component_batch,
                transformed_direction_x_component_batch,
            )
            transformed_direction_y_component_batch = torch.where(
                is_degenerate_transform_sample_batch,
                input_direction_y_component_batch,
                transformed_direction_y_component_batch,
            )

        updated_clockwise_angle_from_positive_x_rad_batch = torch.atan2(
            transformed_direction_y_component_batch,
            transformed_direction_x_component_batch,
        )

        # Wrap output angles to [0, 2*pi) if requested
        if wrap_output_to_0_2pi:
            updated_clockwise_angle_from_positive_x_rad_batch = torch.remainder(
                updated_clockwise_angle_from_positive_x_rad_batch,
                2 * torch.pi,
            )

        return updated_clockwise_angle_from_positive_x_rad_batch.reshape(original_angle_tensor_shape)


class ImageNormalizationCoeff(Enum):
    """Select the scale of the source image or leave values in their original units."""
    SOURCE = -1.0
    NONE = 1.0


def _Image_scale(dtype: torch.dtype) -> float:
    """Return the full-scale value for an unsigned image or one for floating point."""
    if dtype in (torch.uint8, torch.uint16, torch.uint32):
        return float(torch.iinfo(dtype).max)
    return 1.0


class ImageNormalization:
    """Divide by a fixed scale or the current image's unsigned integer range."""

    def __init__(
        self, normalization_type: ImageNormalizationCoeff | torch.dtype = ImageNormalizationCoeff.NONE,
    ) -> None:
        """Select SOURCE, NONE or the unsigned dtype of a fixed sensor range."""
        if not isinstance(normalization_type, ImageNormalizationCoeff) and (
            normalization_type not in (torch.uint8, torch.uint16, torch.uint32)
        ):
            raise ValueError("Choose SOURCE, NONE or an unsigned 8-, 16- or 32-bit dtype.")
        self.normalization_type = normalization_type

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Read the input dtype on every call when using SOURCE."""
        # A previous image's dtype must not affect normalization of the next batch.
        if self.normalization_type is ImageNormalizationCoeff.SOURCE:
            scale_ = _Image_scale(image.dtype)
            if scale_ == 1 and not image.is_floating_point():
                raise ValueError("SOURCE needs uint8, uint16, uint32 or floating point images.")
            return image / scale_
        if isinstance(self.normalization_type, torch.dtype):
            return image / _Image_scale(self.normalization_type)
        return image / float(self.normalization_type.value)
