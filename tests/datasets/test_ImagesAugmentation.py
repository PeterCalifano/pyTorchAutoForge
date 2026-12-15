"""Check image transformations, paired labels and optional device behavior."""

import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Literal, cast

import kornia.augmentation as K
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from kornia.constants import DataKey
from PIL import Image

from pyTorchAutoForge.datasets import AugmentationConfig, ImageAugmentationsHelper
from pyTorchAutoForge.datasets.ImagesAugmentation import ImageNormalization, ImageNormalizationCoeff
from pyTorchAutoForge.datasets.noise_models.GeometricAugs import BorderAwareRandomAffine
from pyTorchAutoForge.datasets.noise_models.IntensityAugs import RandomSoftBinarizeImage
from pyTorchAutoForge.datasets.noise_models.NoiseErrorsAugs import RandomGaussianNoiseVariableSigma
from tests.helpers import CudaIsUsable, RequireCudaUsable


def _Load_grayscale_images() -> np.ndarray:
    """Load a repeatable grayscale batch for the three headless plot checks."""
    folder_ = Path(__file__).parent.parent / ".test_samples" / "test_images"
    images_ = []
    for path_ in sorted(folder_.glob("*.png"))[:5]:
        # Match the coordinate system of the test keypoints before batching.
        with Image.open(path_) as image_:
            gray_ = image_.convert("L").resize((1024, 1024), Image.Resampling.LANCZOS)
            images_.append(np.asarray(gray_))
    return np.stack(images_)


def _Assert_device(helper: ImageAugmentationsHelper, device: torch.device) -> None:
    """Check all registered parameters and buffers through the public module interface."""
    for tensor_ in (*helper.parameters(), *helper.buffers()):
        assert tensor_.device.type == device.type


def _Time_augmentation_helper(
    helper: ImageAugmentationsHelper, images: torch.Tensor, labels: torch.Tensor, iterations: int,
) -> float:
    """Measure elapsed time after warming both CPU and device kernels."""
    for _ in range(3):
        helper(images, labels)

    # Count completed device operations, excluding asynchronous warmup work.
    if images.is_cuda:
        torch.cuda.synchronize(images.device)
    start_ = perf_counter()
    for _ in range(iterations):
        helper(images, labels)
    if images.is_cuda:
        torch.cuda.synchronize(images.device)
    return perf_counter() - start_


@pytest.mark.parametrize(("sigma", "probability"), [(2.0, 0.0), (0.0, 1.0)])
def test_zero_probability_or_deviation_preserves_pixels(sigma: float, probability: float) -> None:
    """Disable the noise source by either of its two physical controls."""
    pixels_ = torch.tensor([[[[0.0, 0.5, 1.0]]]])
    add_noise_ = RandomGaussianNoiseVariableSigma(
        std=sigma, p=probability,
    )
    torch.testing.assert_close(add_noise_(pixels_), pixels_)


@pytest.mark.parametrize("std", [2.0, (2.0, 2.0)])
def test_scalar_or_equal_limits_give_a_fixed_noise_deviation(
    std: float | tuple[float, float],
) -> None:
    """Measure a deviation of 2 over 40,000 pixels. The estimate's relative error is near 0.4%."""
    torch.manual_seed(0)
    image_ = torch.zeros(1, 1, 200, 200)
    noise_ = RandomGaussianNoiseVariableSigma(std=std, p=1.0, skip_dark_images=False)(image_)
    assert noise_.std().item() == pytest.approx(2.0, rel=0.03)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_gaussian_noise_preserves_precision(dtype: torch.dtype) -> None:
    """Keep the original image precision when drawing a per-image deviation."""
    signal_ = torch.ones(3, 1, 5, 5, dtype=dtype)
    noisy_ = RandomGaussianNoiseVariableSigma(
        std=(0.1, 0.5), p=1.0, skip_dark_images=False,
    )(signal_)
    assert noisy_.shape == signal_.shape and noisy_.dtype == dtype
    assert torch.isfinite(noisy_).all() and torch.any(noisy_ != signal_)


def test_gaussian_noise_threshold_depends_only_on_the_current_image() -> None:
    """Recognize dim foreground regardless of the other images in the batch."""
    # The first and last rows have four bright pixels. A single white RGB
    # location is still one pixel. Negative intensities clip to black.
    images_ = torch.zeros(4, 3, 5, 6)
    images_[0, :, 1:3, 1:3] = 1.0
    images_[1, :, 2, 1] = 1.0
    images_[2] = -20.0
    images_[3, 0, 1:3, 1:3] = 20.0
    noise_ = RandomGaussianNoiseVariableSigma(
        std=1.0, p=1.0,
        skip_dark_images=True, min_num_bright_pixels=4,
        bright_pixel_threshold=5.0,
    )
    torch.manual_seed(0)
    changed_ = (noise_(images_) != images_).flatten(1).any(1)
    assert changed_.tolist() == [True, False, False, True]

    # Reject a nonfinite deviation before corrupting any training input.
    for sigma_ in (float("nan"), float("inf"), (0.0, float("inf"))):
        with pytest.raises(ValueError, match="std"):
            RandomGaussianNoiseVariableSigma(std=sigma_, p=1.0)


@pytest.mark.parametrize("scale", [1.0, 255.0])
def test_bright_pixels_and_border_constraints_share_image_units(scale: float) -> None:
    """Keep the same two lines in normalized and 8-bit intensity units."""
    # One white RGB location fails a two-pixel minimum. The left border line
    # must stay fixed. A quarter turn takes the interior line at x=3 to y=3.
    images_ = torch.zeros(3, 3, 16, 16)
    images_[0, :, 8, 8] = 1
    images_[1, :, 2:14, 0] = 1
    images_[2, :, 2:14, 3] = 1
    transform_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE], rotation_aug_prob=1.0, rotation_angle=(90.0, 90.0),
        is_torch_layout=True, is_normalized=True, input_normalization_factor=scale,
        check_bright_pixels=True, min_num_bright_pixels=2,
        on_invalid_image="discard",
    ))
    results_, metadata_ = transform_(images_, return_transform_metadata=True)
    expected_ = torch.zeros(2, 3, 16, 16)
    expected_[0, :, 2:14, 0] = 1
    expected_[1, :, 3, 2:14] = 1
    torch.testing.assert_close(results_[0], expected_, atol=3e-6, rtol=0.0)
    torch.testing.assert_close(metadata_.kept_indices, torch.tensor([1, 2]))


def test_detect_border_crossing_white_masks():
    imgs = torch.zeros((4, 1, 16, 16), dtype=torch.float32)

    # No crossing: bright square away from borders
    imgs[0, 0, 6:10, 6:10] = 255.0

    # Vertical crossing: left border run
    imgs[1, 0, 3:9, 0] = 255.0

    # Horizontal crossing: top border run
    imgs[2, 0, 0, 4:10] = 255.0

    # Both crossings: top + left
    imgs[3, 0, 0, 2:8] = 255.0
    imgs[3, 0, 2:8, 0] = 255.0

    crossing_type, vertical, horizontal = BorderAwareRandomAffine.Detect_border_crossing(
        imgs, min_run_length=4, intensity_threshold=7.0)

    assert crossing_type.tolist() == [0, 1, 2, 3]
    assert vertical.squeeze(-1).tolist() == [False, True, False, True]
    assert horizontal.squeeze(-1).tolist() == [False, False, True, True]


def test_border_affine_blocks_rotation_of_a_unit_range_image_without_a_threshold() -> None:
    # A half-bright run of 12 pixels on the left border of an image in [0, 1] is a
    # crossing, so the quarter turn is dropped and the image comes back unchanged.
    images_ = torch.zeros(1, 1, 16, 16)
    images_[0, 0, 2:14, 0] = 0.5
    affine_ = BorderAwareRandomAffine(K.RandomAffine(degrees=(90.0, 90.0), p=1.0))

    torch.testing.assert_close(affine_(images_), images_, atol=1e-5, rtol=0.0)


def _Plot_augmented_images(
    title: str, images: np.ndarray, outputs: np.ndarray,
    points: np.ndarray | None = None, moved: np.ndarray | None = None,
) -> None:
    """Show grayscale image pairs on a common scale with their own keypoints."""
    figure_, axes_ = plt.subplots(2, len(images), figsize=(4 * len(images), 8), squeeze=False)
    figure_.suptitle(title)
    try:
        # Keep the pixel coordinates of each row on the image they describe.
        for row_, (batch_, labels_) in enumerate(((images, points), (outputs, moved))):
            for axis_, index_ in zip(axes_[row_], range(len(images)), strict=True):
                axis_.imshow(batch_[index_], cmap="gray", vmin=0, vmax=255)
                if labels_ is not None:
                    xy_ = labels_[index_].reshape(-1, 2)
                    axis_.scatter(xy_[:, 0], xy_[:, 1], c="r", s=20)
                axis_.axis("off")
        figure_.tight_layout()
        if os.getenv("PTAF_ENABLE_TEST_PLOTS") == "1" and plt.get_backend().lower() != "agg":
            plt.show()
    finally:
        plt.close(figure_)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.visual
@pytest.mark.parametrize("synthetic", [True, False], ids=["ellipses", "sample-images"])
def test_all_effects_keep_shapes_and_range_on_tensor_and_numpy(synthetic: bool) -> None:
    """Exercise all effects on tensor ellipses and on grayscale NumPy images."""
    # Vary intensity across the batch without changing the ellipse center.
    if synthetic:
        y_, x_ = np.ogrid[:1024, :1024]
        ellipse_ = ((x_ - 512) / 200) ** 2 + ((y_ - 512) / 100) ** 2 <= 1
        images_ = np.array([25, 50, 100, 150, 200, 250], np.uint8)[:, None, None] * ellipse_
    else:
        images_ = _Load_grayscale_images()
    points_ = np.tile(np.array([512, 512], dtype=np.float32), (len(images_), 1))

    # Use a fixed draw so a failed visual check is reproducible.
    torch.manual_seed(11)
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        max_translate_fraction=(0.5, 0.5), translate_prob=0.35,
        rotation_angle=(-180, 180), rotation_aug_prob=1.0,
        sigma_gaussian_noise_dn=(0.0, 15.0), gaussian_noise_aug_prob=1.0,
        gaussian_blur_aug_prob=1.0, softbinarize_aug_prob=0.5,
        softbinarize_thr_quantile=0.005 if synthetic else 0.01,
        min_max_brightness_factor=(0.6, 1.2), brightness_aug_prob=1.0,
        min_max_contrast_factor=(0.6, 1.2), contrast_aug_prob=1.0,
        is_torch_layout=False, is_normalized=False, input_normalization_factor=255.0,
        enable_auto_input_normalization=True, check_bright_pixels=not synthetic,
        device="cuda" if CudaIsUsable() else "cpu",
    ))

    # Compare both return layouts on the same display grid.
    if synthetic:
        result_, xy_ = helper_(torch.from_numpy(images_[..., None]), torch.from_numpy(points_))
        outputs_, moved_ = result_[:, 0].cpu().numpy(), xy_.cpu().numpy()
    else:
        result_, moved_ = helper_(images_[..., None], points_)
        outputs_ = result_[..., 0]
    assert outputs_.shape == images_.shape and moved_.shape == points_.shape
    assert np.isfinite(moved_).all() and 0 <= outputs_.min() <= outputs_.max() <= 1
    _Plot_augmented_images("Augmented images", images_, outputs_ * 255, points_, moved_)


@pytest.mark.visual
def test_soft_binarization_on_sample_images() -> None:
    """Check that the foreground changes before comparing the two renders."""
    torch.manual_seed(0)
    images_ = _Load_grayscale_images()
    images_[images_ < 2] = 0

    # Keep the black background out of the foreground quantile.
    pixels_ = torch.from_numpy(images_).float().unsqueeze(1)
    outputs_ = RandomSoftBinarizeImage(
        aug_prob=1.0, masking_quantile=0.01, blending_factor_minmax=(0.1, 0.9),
    )(pixels_)
    assert outputs_.shape == pixels_.shape and outputs_.dtype == pixels_.dtype
    assert torch.isfinite(outputs_).all() and torch.any(outputs_ != pixels_)
    _Plot_augmented_images("Soft binarization", images_, outputs_[:, 0].numpy())


@pytest.mark.integration
@pytest.mark.visual
def test_horizontal_flip_of_a_mask_and_two_points() -> None:
    """Move the leftmost column to the right while keeping both point heights."""
    images_ = _Load_grayscale_images()[1:2]
    points_ = np.array([[[0.0, 16.0], [750.0, 610.0]]], dtype=np.float32)
    masks_ = np.zeros_like(images_, dtype=bool)
    masks_[0, 16, 0] = masks_[0, 610, 750] = True

    # Check the public pipeline including its type conversions for paired inputs.
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.MASK, DataKey.KEYPOINTS],
        is_torch_layout=False, is_normalized=False, enable_auto_input_normalization=True,
        hflip_prob=1.0,
    ))
    outputs_, flipped_, moved_ = helper_(images_[..., None], masks_, points_)
    assert flipped_.dtype == bool
    assert np.argwhere(flipped_).tolist() == [[0, 16, 1023], [0, 610, 273]]
    np.testing.assert_allclose(moved_, [[[1023, 16], [273, 610]]])
    _Plot_augmented_images("Horizontal flip", images_, outputs_[..., 0] * 255, points_, moved_)


def test_flips_keep_numpy_masks_images_and_points_aligned() -> None:
    """Flip a rectangle around both axes without swapping height and channels."""
    # Give each point a distinct class and a range that geometry must preserve.
    images_ = np.zeros((2, 7, 9, 1), dtype=np.float32)
    images_[0, 2, 1, 0] = images_[1, 6, 8, 0] = 1
    masks_ = np.zeros_like(images_, dtype=np.uint8)
    masks_[0, 2, 1, 0], masks_[1, 6, 8, 0] = 5, 11
    points_ = np.array([[1, 2, 7], [8, 6, 9]], dtype=np.float32)
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.MASK, DataKey.KEYPOINTS],
        is_torch_layout=False, hflip_prob=1.0, vflip_prob=1.0,
    ))

    # The last column moves to x=0 and the last row moves to y=0.
    flipped_, classes_, moved_ = helper_(images_, masks_, points_)
    assert np.argwhere(flipped_).tolist() == [[0, 4, 7, 0], [1, 0, 0, 0]]
    assert classes_.shape == (2, 7, 9, 1) and classes_.dtype == np.uint8
    assert np.argwhere(classes_).tolist() == [[0, 4, 7, 0], [1, 0, 0, 0]]
    assert classes_[0, 4, 7, 0] == 5 and classes_[1, 0, 0, 0] == 11
    np.testing.assert_allclose(moved_, [[7, 4, 7], [0, 0, 9]], atol=1e-6)


def test_affine_uses_the_same_pixel_centers_for_image_and_mask() -> None:
    """Rotate a rectangular image using corner-aligned sampling for both inputs."""
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.MASK],
        is_torch_layout=True, affine_align_corners=True,
        rotation_angle=(30.0, 30.0), rotation_aug_prob=1.0,
    ))
    image_ = torch.zeros(1, 1, 3, 9)
    image_[0, 0, 2, 0] = 1
    mask_ = torch.zeros(1, 3, 9, dtype=torch.long)
    mask_[0, 2, 0] = 19

    # About (4, 1), the upper left samples (0.036, 2.134). Its nearest class is 19.
    rotated_, classes_ = helper_(image_, mask_)
    assert float(rotated_[0, 0, 0, 0]) == pytest.approx(0.835, abs=1e-3)
    assert classes_[0, 0, 0] == 19


def test_class_index_masks_keep_their_rank_when_restoring_dark_rows() -> None:
    """Restore the second label with its source image after the flip."""
    # Keep one bright row. The second image fails the intensity check.
    images_ = torch.zeros(2, 1, 7, 9)
    images_[0, 0, 2, 1] = 1
    masks_ = torch.zeros(2, 7, 9, dtype=torch.long)
    masks_[0, 2, 1], masks_[1, 6, 8] = 5, 11
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.MASK],
        is_torch_layout=True, hflip_prob=1.0, input_normalization_factor=255.0,
        check_bright_pixels=True, min_num_bright_pixels=1,
        on_invalid_image="original",
    ))

    # A class-index loss needs a long target with no channel axis.
    flipped_, classes_ = helper_(images_, masks_)
    assert flipped_.nonzero().tolist() == [[0, 0, 2, 7]]
    assert classes_.shape == (2, 7, 9) and classes_.dtype == torch.long
    assert classes_.nonzero().tolist() == [[0, 2, 7], [1, 6, 8]]
    assert classes_[0, 2, 7] == 5 and classes_[1, 6, 8] == 11
    with pytest.raises(ValueError, match="mask.*spatial"):
        helper_(images_, masks_[:, :5, :])


# Chain parametrize to test combinations


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("translate_prob", [0, 1])
@pytest.mark.parametrize("rotation_aug_prob", [0, 1])
@pytest.mark.parametrize("gaussian_noise_aug_prob", [0, 1])
@pytest.mark.parametrize("gaussian_blur_aug_prob", [0, 1])
@pytest.mark.parametrize("brightness_aug_prob", [0, 1])
@pytest.mark.parametrize("contrast_aug_prob", [0, 1])
def test_augmentation_helper_preserves_device(device,
                                              translate_prob,
                                              rotation_aug_prob,
                                              gaussian_noise_aug_prob,
                                              gaussian_blur_aug_prob,
                                              brightness_aug_prob,
                                              contrast_aug_prob) -> None:

    if device == "cuda":
        RequireCudaUsable()

    # Create a minimal configuration for the augmentations helper.
    cfg = AugmentationConfig(
        max_translate_fraction=(0.8, 0.8),
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        translate_prob=translate_prob,
        is_normalized=False,
        rotation_angle=(-10, 10),
        rotation_aug_prob=rotation_aug_prob,
        sigma_gaussian_noise_dn=0.0,       # Disable noise for simplicity
        gaussian_noise_aug_prob=gaussian_noise_aug_prob,
        gaussian_blur_aug_prob=gaussian_blur_aug_prob,
        softbinarize_aug_prob=0.5,
        softbinarize_thr_quantile=0.01,
        softbinarize_blending_factor_minmax=(0.3, 0.7),
        is_torch_layout=True,
        min_max_brightness_factor=(1.0, 1.0),
        min_max_contrast_factor=(1.0, 1.0),
        brightness_aug_prob=brightness_aug_prob,
        contrast_aug_prob=contrast_aug_prob,
        input_normalization_factor=255.0,
        enable_auto_input_normalization=False,
        device=device
    )

    augs_helper = ImageAugmentationsHelper(cfg)

    device_t = torch.device(device)
    _Assert_device(augs_helper, device_t)

    # Create dummy inputs on the target device
    x = torch.randn(1, 1, 64, 64, device=device)
    lbl = torch.tensor([[32, 32]], dtype=torch.float32, device=device)

    out_img, out_lbl = augs_helper(x, lbl)

    # Verify that outputs remain on the target device
    assert out_img.shape == (1, 1, 64, 64)
    assert out_img.device.type == device
    assert out_lbl.device.type == device
    _Assert_device(augs_helper, device_t)


@pytest.mark.gpu
@pytest.mark.slow
def test_augmentation_helper_timing_cpu_vs_cuda() -> None:
    """Time the same paired augmentation on CPU and CUDA."""
    RequireCudaUsable()
    num_iters_ = 500
    config_ = AugmentationConfig(
        max_translate_fraction=(0.2, 0.2),
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        translate_prob=1.0,
        is_normalized=True,
        rotation_angle=(-10, 10),
        rotation_aug_prob=1.0,
        sigma_gaussian_noise_dn=(0.0, 0.2),
        gaussian_noise_aug_prob=1.0,
        gaussian_blur_aug_prob=1.0,
        softbinarize_aug_prob=1.0,
        softbinarize_thr_quantile=0.01,
        softbinarize_blending_factor_minmax=(0.3, 0.7),
        is_torch_layout=True,
        min_max_brightness_factor=(0.8, 1.2),
        min_max_contrast_factor=(0.8, 1.2),
        brightness_aug_prob=1.0,
        contrast_aug_prob=1.0,
        input_normalization_factor=1.0,
        enable_auto_input_normalization=False,
    )

    # Give each helper its own config since module.to changes the selected device.
    images_ = torch.rand(64, 1, 256, 256)
    labels_ = torch.tensor([[128.0, 128.0]]).repeat(64, 1)
    for device_ in ("cpu", "cuda"):
        helper_ = ImageAugmentationsHelper(replace(config_)).to(device_)
        elapsed_ = _Time_augmentation_helper(
            helper_, images_.to(device_), labels_.to(device_), num_iters_,
        )
        assert elapsed_ > 0
        print(f"{device_} took {elapsed_:.4f}s overall and {elapsed_ / num_iters_:.6f}s per call")


def test_images_and_transform_are_unchanged_with_geometry_disabled() -> None:
    """Preserve both the data and the identity transform of a two-image batch."""
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        translate_prob=0.0, rotation_aug_prob=0.0, hflip_prob=0.0, vflip_prob=0.0,
        is_torch_layout=True, is_normalized=True, input_normalization_factor=1.0,
    ))
    images_ = torch.tensor([[[[0.0, 0.25]]], [[[0.5, 1.0]]]])
    points_ = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    (unchanged_, labels_), geometry_ = helper_(images_, points_, return_transform_metadata=True)
    torch.testing.assert_close(unchanged_, images_)
    torch.testing.assert_close(labels_, points_)
    assert geometry_.batch_size == 2 and geometry_.geometric_ops_order == ()
    assert geometry_.per_op_matrices_3x3 == {}
    torch.testing.assert_close(geometry_.combined_matrix_3x3, torch.stack([torch.eye(3)] * 2))


def test_metadata_maps_a_flipped_point_through_a_quarter_turn() -> None:
    """Map (1, 2) to (5, 2) and then to (4, 5) about the center (3, 3)."""
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS], is_torch_layout=True,
        rotation_angle=(90.0, 90.0), rotation_aug_prob=1.0, hflip_prob=1.0,
    ))
    (_, moved_), metadata_ = helper_(
        torch.zeros(1, 1, 7, 7), torch.tensor([[1.0, 2.0]]), return_transform_metadata=True,
    )

    # Read each transform separately so a reversed product cannot pass.
    flip_, turn_ = metadata_.geometric_ops_order
    torch.testing.assert_close(metadata_.per_op_matrices_3x3[flip_], torch.tensor([
        [[-1., 0., 6.], [0., 1., 0.], [0., 0., 1.]],
    ]))
    torch.testing.assert_close(metadata_.per_op_matrices_3x3[turn_], torch.tensor([
        [[0., -1., 6.], [1., 0., 0.], [0., 0., 1.]],
    ]))
    combined_ = torch.tensor([[[0., -1., 6.], [-1., 0., 6.], [0., 0., 1.]]])
    torch.testing.assert_close(moved_, torch.tensor([[4.0, 5.0]]))
    torch.testing.assert_close(metadata_.combined_matrix_3x3, combined_)
    assert helper_.Get_last_batch_transform_metadata() is metadata_
    torch.testing.assert_close(helper_.Get_last_batch_transform_matrix_3x3(), combined_)


def test_one_intensity_group_with_required_geometry_and_numpy_keypoints() -> None:
    """Apply a flip, then brightness and contrast, to a single NumPy batch."""
    config_ = AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        is_torch_layout=False, is_normalized=True, input_normalization_factor=1.0,
        hflip_prob=1.0, random_apply_photometric=True, random_apply_minmax=(1, 1),
        brightness_aug_prob=1.0, min_max_brightness_factor=(1.25, 1.25),
        contrast_aug_prob=1.0, min_max_contrast_factor=(0.5, 0.5),
    )
    images_ = np.array([[[[0.0], [0.25], [0.5], [0.75]]]], dtype=np.float32)
    points_ = np.array([[0.0, 0.0, 6.0]], dtype=np.float32)
    (output_, labels_), geometry_ = ImageAugmentationsHelper(config_)(
        images_, points_, return_transform_metadata=True,
    )

    # Reverse the four pixels, add 1/4 and halve. Keep the third label column.
    np.testing.assert_allclose(output_.ravel(), [0.5, 0.375, 0.25, 0.125])
    np.testing.assert_allclose(labels_, [[3.0, 0.0, 6.0]])
    torch.testing.assert_close(
        geometry_.combined_matrix_3x3,
        torch.tensor([[[-1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]),
    )


def test_grayscale_batch_needs_one_target_row_per_image() -> None:
    """Reject accidental broadcasting even when the transform is disabled."""
    config_ = AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        is_torch_layout=False, is_normalized=True, input_normalization_factor=1.0,
    )
    images_ = torch.tensor([[[[1.0], [0.0], [0.0]]], [[[0.0], [1.0], [0.0]]]])
    points_ = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="one row per image"):
        ImageAugmentationsHelper(config_)(images_, points_[:1])

    # The left pixel moves to x=2 while the central pixel stays at x=1.
    config_.hflip_prob = 1.0
    flipped_, targets_ = ImageAugmentationsHelper(config_)(images_, points_)
    torch.testing.assert_close(flipped_[:, 0, 0], torch.tensor([[0., 0., 1.], [0., 1., 0.]]))
    torch.testing.assert_close(targets_, torch.tensor([[2., 0.], [1., 0.]]))


def test_binarization_keeps_rgb_channels_independently_writable() -> None:
    """Writing red in a black frame must leave both other channels black."""
    transform_ = RandomSoftBinarizeImage(
        aug_prob=1.0, masking_quantile=0.5, blending_factor_minmax=None,
    )
    image_ = transform_(torch.zeros(1, 3, 2, 2))
    image_[0, 0, 0, 0] = 1.0
    torch.testing.assert_close(image_[0, :, 0, 0], torch.tensor([1.0, 0.0, 0.0]))


@pytest.mark.parametrize("restore_dark_rows", [False, True])
def test_binarization_keeps_a_black_rgb_frame_finite(restore_dark_rows: bool) -> None:
    """Preserve the three input channels beside a completely black image."""
    # Use two equal highlights so the upper quantile is exactly their intensity.
    frames_ = torch.zeros(2, 3, 1, 3, dtype=torch.uint8)
    frames_[0, 1, 0] = torch.tensor([10, 200, 200])
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE], is_torch_layout=True,
        is_normalized=False, enable_auto_input_normalization=True,
        softbinarize_aug_prob=1.0, softbinarize_thr_quantile=0.0,
        softbinarize_blending_factor_minmax=None, min_num_bright_pixels=1,
        check_bright_pixels=restore_dark_rows, on_invalid_image="original",
    ))

    # Green at 200 contributes 117.4 units of luminance to each output channel.
    (output_,) = helper_(frames_)
    assert output_.shape == (2, 3, 1, 3) and torch.isfinite(output_).all()
    torch.testing.assert_close(output_[1], torch.zeros(3, 1, 3))
    for channel_ in output_[0]:
        torch.testing.assert_close(channel_, torch.tensor([[0.0, 117.4 / 255, 117.4 / 255]]))


def test_dimming_and_shot_noise_in_order_leave_black_pixels_black() -> None:
    """Clamp negative intensities at the sensor even when both groups are drawn."""
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE], is_torch_layout=True,
        is_normalized=True, input_normalization_factor=1.0,
        brightness_aug_prob=1.0, min_max_brightness_factor=(0.5, 0.5),
        poisson_shot_noise_aug_prob=1.0, random_apply_photometric=True,
        random_apply_minmax=(2, 2),
    ))

    # Dimming by 1/2 takes both pixels below zero. A zero rate always draws zero.
    (output_,) = helper_(torch.tensor([[[[0.0, 0.25]]]]))
    torch.testing.assert_close(output_, torch.zeros(1, 1, 1, 2))


def test_horizontal_shift_without_rotation_moves_only_the_x_coordinate() -> None:
    """Expose the shift even with rotation probability zero."""
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        translate_prob=1.0, max_translate_fraction=(0.25, 0.0), rotation_aug_prob=0.0,
        is_torch_layout=True, is_normalized=True, input_normalization_factor=1.0,
    ))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        (_, keypoints_), metadata_ = helper_(
            torch.zeros(1, 1, 8, 16), torch.tensor([[6.0, 4.0]]), return_transform_metadata=True,
        )

    # The displacement fits in one quarter of 16 pixels. Neither axis rotates.
    dx_ = metadata_.combined_matrix_3x3[0, 0, 2].item()
    assert 0 < abs(dx_) <= 4
    torch.testing.assert_close(metadata_.combined_matrix_3x3[0, :2, :2], torch.eye(2))
    torch.testing.assert_close(keypoints_, torch.tensor([[6.0 + dx_, 4.0]]))


def test_restoring_a_dark_image_also_restores_its_keypoint_and_transform() -> None:
    """Keep the original coordinates only on the row that failed validation."""
    config_ = AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        is_torch_layout=True, is_normalized=True, input_normalization_factor=255.0,
        hflip_prob=1.0, check_bright_pixels=True, min_num_bright_pixels=1,
        on_invalid_image="original", max_invalid_resample_attempts=0,
    )
    images_ = torch.zeros(2, 1, 1, 4)
    images_[1, 0, 0, 0] = 1.0
    (outputs_, points_), metadata_ = ImageAugmentationsHelper(config_)(
        images_, torch.tensor([[0, 0, 6], [0, 0, 9]]), return_transform_metadata=True,
    )

    # The dark row stays put. The bright pixel and its keypoint move from x=0 to x=3.
    torch.testing.assert_close(outputs_[:, 0, 0], torch.tensor([[0., 0., 0., 0.], [0., 0., 0., 1.]]))
    torch.testing.assert_close(points_, torch.tensor([[0., 0., 6.], [3., 0., 9.]]))
    torch.testing.assert_close(
        metadata_.combined_matrix_3x3[:, 0], torch.tensor([[1., 0., 0.], [-1., 0., 3.]]),
    )


def test_resampling_a_dark_frame_stops_when_the_attempts_run_out() -> None:
    """A flip cannot recover any bright pixels in a black frame."""
    settings_ = AugmentationConfig(
        data_keys=[DataKey.IMAGE], hflip_prob=1.0, is_torch_layout=True,
        check_bright_pixels=True, min_num_bright_pixels=1, on_invalid_image="resample",
        max_invalid_resample_attempts=2,
    )
    with pytest.raises(RuntimeError, match="resample"):
        ImageAugmentationsHelper(settings_)(torch.zeros(1, 1, 3, 5))
    with pytest.raises(ValueError, match="on_invalid_image"):
        replace(settings_, on_invalid_image=cast(Literal["discard", "resample", "original"], "skip"))


def test_source_normalization_tracks_the_current_integer_range() -> None:
    """Normalize consecutive 8-bit and 16-bit frames with the same callable."""
    normalize_ = ImageNormalization(ImageNormalizationCoeff.SOURCE)
    torch.testing.assert_close(normalize_(torch.tensor([255], dtype=torch.uint8)), torch.ones(1))
    torch.testing.assert_close(normalize_(torch.tensor([65535], dtype=torch.uint16)), torch.ones(1))

    # A sensor can supply raw counts in a floating-point container.
    fixed_ = ImageNormalization(torch.uint8)
    torch.testing.assert_close(fixed_(torch.tensor([127.5])), torch.tensor([0.5]))


def test_clockwise_directions_for_different_affine_orders() -> None:
    """Check clockwise image angles on five independent linear maps."""
    # Read the first column for a vector pointing along +X. Ignore translation.
    maps_ = torch.tensor([
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],    # identity
        [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]],   # clockwise quarter turn
        [[0., -1., 0.], [-1., 0., 0.], [0., 0., 1.]],  # flip, then turn
        [[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]],    # turn, then flip
        [[-1., 2., 13.], [-1., 0., -9.], [0., 0., 1.]],  # shear and translate
    ])
    result_ = ImageAugmentationsHelper.Update_clockwise_angle_from_positive_x_using_geometric_transform(
        torch.zeros(5), maps_, wrap_output_to_0_2pi=True,
    )
    torch.testing.assert_close(
        result_, torch.tensor([0., torch.pi / 2, 3 * torch.pi / 2, torch.pi / 2, 5 * torch.pi / 4]),
    )


def test_single_degenerate_affine_preserves_signed_column_angles() -> None:
    """A zero linear part gives no new direction to either sample."""
    angles_ = torch.tensor([[0.5], [-1.25]])
    result_ = ImageAugmentationsHelper.Update_clockwise_angle_from_positive_x_using_geometric_transform(
        angles_, torch.zeros(2, 3), wrap_output_to_0_2pi=False,
    )
    torch.testing.assert_close(result_, angles_)


def test_update_sun_direction_separately_from_position_and_range() -> None:
    """A left-right flip maps a southeast direction to southwest."""
    labels_ = torch.tensor([[2., 1., 45., torch.pi / 4], [6., 3., 90., torch.pi]])
    helper_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS], is_torch_layout=True, hflip_prob=1.0,
    ))
    (_, moved_), metadata_ = helper_(torch.zeros(2, 1, 4, 8), labels_, return_transform_metadata=True)
    torch.testing.assert_close(
        moved_, torch.tensor([[5., 1., 45., torch.pi / 4], [1., 3., 90., torch.pi]]),
    )

    # The caller chooses which extra columns describe directions.
    result_ = helper_.Update_clockwise_angle_from_positive_x_using_geometric_transform(
        moved_[:, 3], metadata_.combined_matrix_3x3, wrap_output_to_0_2pi=False,
    )
    torch.testing.assert_close(result_, torch.tensor([3 * torch.pi / 4, 0.0]))
