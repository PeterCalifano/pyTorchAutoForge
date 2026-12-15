"""Check image operators against small pixel patterns with known filter responses."""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from pyTorchAutoForge.model_building.backbones.image_processing_operators import (
    Apply_laplacian_of_gaussian,
    Apply_sobel_gradient,
    Compute_distance_transform_map,
    Compute_local_variance_map,
    Compute_threshold_mask,
    LocalVarianceMap,
    ThresholdMask,
)
from pyTorchAutoForge.utils import Rgb_to_grayscale
from tests.onnx_helpers import Cpu_session, Export_opset17


def test_luminance_uses_channels_for_both_a_batch_and_a_single_image() -> None:
    """Put one pure primary in each pixel and check all three brightness values."""
    rgb_ = torch.tensor([[[100., 0., 0.]], [[0., 100., 0.]], [[0., 0., 100.]]])
    expected_ = torch.tensor([[[[29.9, 58.7, 11.4]]]])
    torch.testing.assert_close(Rgb_to_grayscale(rgb_), expected_)
    torch.testing.assert_close(Rgb_to_grayscale(rgb_[None]), expected_)

    # A single channel in CHW must not be sliced as a triplet of primaries.
    gray_ = torch.tensor([[[7., 9.]]])
    torch.testing.assert_close(Rgb_to_grayscale(gray_), torch.tensor([[[[7., 9.]]]]))


def test_threshold_treats_zero_foreground_and_color_channels_separately() -> None:
    """Threshold the nonzero median in each image, including a completely empty row."""
    gray_ = torch.tensor([[0, 1, 3], [0, 0, 0]], dtype=torch.uint8)[:, None, None, :]
    expected_ = torch.tensor([[0., 0., 1.], [0., 0., 0.]])[:, None, None, :]
    torch.testing.assert_close(Compute_threshold_mask(gray_, quantile=0.5), expected_)

    # At intensity 100 only green has luminance above 50.
    rgb_ = np.eye(3, dtype=np.float32)[None, ...] * 100
    actual_ = Compute_threshold_mask(rgb_, threshold=50.0, return_type="masked_image")
    np.testing.assert_allclose(actual_, np.array([[[0.], [58.7], [0.]]]), atol=1e-5)


@pytest.mark.export
def test_quantile_mask_excludes_zero_even_when_the_median_is_negative(tmp_path: Path) -> None:
    """Use independent foreground medians for signed pixels, ties and empty images."""
    model_ = ThresholdMask(quantile=0.5, return_type="mask").eval()
    source_ = torch.tensor([[0., -3., -1., -2.], [1., 3., 3., 8.], [0., 0., 0., 0.]])
    images_ = source_[:, None, None, :]

    # The medians are -2 and 3. Empty foreground has no selected pixels.
    expected_ = torch.tensor([[0., 0., 1., 1.], [0., 1., 1., 1.], [0., 0., 0., 0.]])
    torch.testing.assert_close(model_(images_), expected_[:, None, None, :])
    path_ = Export_opset17(model_, images_, tmp_path / "mask.onnx", (["image"], ["mask"]), {})
    result_ = Cpu_session(path_).run(["mask"], {"image": images_.numpy()})
    np.testing.assert_array_equal(result_[0], expected_[:, None, None, :].numpy())


def test_gaussian_spreads_an_impulse_before_the_laplacian() -> None:
    """Use a three-tap Gaussian with exact weights 1/4, 1/2, 1/4."""
    image_ = torch.zeros(1, 1, 7, 7)
    image_[0, 0, 3, 3] = 1
    sigma_ = 1 / math.sqrt(2 * math.log(2))

    # The center has mass 1/4 and the four direct neighbors 1/8 each.
    result_ = Apply_laplacian_of_gaussian(image_, kernel_size=3, sigma=sigma_)
    assert isinstance(result_, torch.Tensor)
    assert result_[0, 0, 3, 3].item() == pytest.approx(-0.5)
    assert result_[0, 0, 3, 4].item() == pytest.approx(-0.125)
    with pytest.raises(ValueError, match="sigma"):
        Apply_laplacian_of_gaussian(image_, kernel_size=3, sigma=0.0)


def test_single_image_wrappers_keep_the_detected_pixel_in_each_layout() -> None:
    """Return one channel per color image and a matrix for a grayscale input."""
    pytest.importorskip("cv2")
    color_ = np.zeros((3, 3, 3), dtype=np.uint8)
    color_[1, 1, 1] = 255
    distances_ = Compute_distance_transform_map(color_)
    expected_ = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
    np.testing.assert_array_equal(distances_, expected_[..., None])

    # In a three-by-three window, one value of 9 gives mean 1 and variance 8.
    impulse_ = expected_.astype(np.float32) * 9
    variance_ = Compute_local_variance_map(impulse_, kernel_size=3)
    np.testing.assert_allclose(variance_, np.full((3, 3), 8.), atol=1e-6)
    edge_ = np.array([[0., 0., 1.]] * 3, dtype=np.float32)
    gradient_ = Apply_sobel_gradient(edge_)
    assert gradient_[1, 1] == pytest.approx(0.5)


def test_local_variance_map_saves_no_kernel() -> None:
    """kernel_size fixes the averaging window, so a checkpoint carries no tensor for it."""
    assert LocalVarianceMap(kernel_size=3).state_dict() == {}


@pytest.mark.integration
@pytest.mark.visual
def test_feature_maps_are_finite_for_augmented_images(tmp_path: Path) -> None:
    """Show the same five feature maps for two augmented images in one batch."""
    import matplotlib.pyplot as plt
    from kornia.constants import DataKey
    from PIL import Image

    from pyTorchAutoForge.datasets import AugmentationConfig, ImageAugmentationsHelper

    # Load both supplied frames as normalized grayscale images.
    folder_ = Path(__file__).parents[1] / ".test_samples/test_images"
    images_ = []
    for name_ in ("000002.png", "000003.png"):
        with Image.open(folder_ / name_) as image_:
            images_.append(torch.tensor(np.array(image_.convert("L")), dtype=torch.float32))
    batch_ = torch.stack(images_)[:, None] / 255
    height_, width_ = batch_.shape[-2:]
    centers_ = torch.tensor([[width_ / 2, height_ / 2]] * 2)
    transform_ = ImageAugmentationsHelper(AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS], is_normalized=True,
        rotation_angle=(-15., 15.), rotation_aug_prob=1., is_torch_layout=True,
    ))
    torch.manual_seed(7)
    transformed_, _ = transform_(batch_, centers_)

    # Preserve the sample order across all columns of the visual check.
    mask_ = Compute_threshold_mask(transformed_, quantile=0.85)
    maps_ = {
        "Input": transformed_, "Mask": mask_, "Sobel": Apply_sobel_gradient(transformed_),
        "LoG": Apply_laplacian_of_gaussian(transformed_),
        "Distance": Compute_distance_transform_map(mask_),
        "Variance": Compute_local_variance_map(transformed_),
    }
    fig_, axes_ = plt.subplots(2, len(maps_), figsize=(16, 6), layout="constrained")
    for column_, (name_, values_) in enumerate(maps_.items()):
        assert isinstance(values_, torch.Tensor)
        assert values_.shape == (2, 1, height_, width_)
        assert torch.isfinite(values_).all()
        axes_[0, column_].set_title(name_)
        for row_ in range(2):
            axes_[row_, column_].imshow(values_[row_, 0].cpu().numpy(), cmap="gray")
            axes_[row_, column_].axis("off")
    fig_.savefig(tmp_path / "feature_maps.png")
    plt.close(fig_)
