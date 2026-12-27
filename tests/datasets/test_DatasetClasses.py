"""Check paired image and label loading from small local files and cached arrays."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from pyTorchAutoForge.datasets.DatasetClasses import (
    PTAF_Datakey,
    DatasetLoaderConfig,
    DatasetPathsContainer,
    FetchDatasetPaths,
    ImagesDatasetConfig,
    ImagesLabelsCachedDataset,
    ImagesLabelsContainer,
    ImagesLabelsDatasetBase,
    SamplesSelectionCriteria,
)
from pyTorchAutoForge.datasets.LabelsClasses import LabelsContainer


def _Write_pairs(
    root: Path,
    name: str,
    stems: list[str],
    *,
    sizes: dict[str, float] | None = None,
    boxes: dict[str, tuple[float, float, float, float]] | None = None,
    pixels: dict[str, np.ndarray] | None = None,
) -> None:
    """Write pairs with distinct centre and range labels in source order."""
    images_ = root / name / "images"
    labels_ = root / name / "labels"
    images_.mkdir(parents=True)
    labels_.mkdir()

    # Avoid encoding pixels for the path and label filters that never open the images.
    for index_, stem_ in enumerate(stems, start=1):
        path_ = images_ / f"{stem_}.png"
        if pixels is None:
            path_.touch()
        else:
            Image.fromarray(pixels[stem_]).save(path_)

        # Let both worker modes read the same label values from disk.
        label_ = LabelsContainer()
        label_.geometric.centre_of_figure = (float(index_), 2.0)
        label_.geometric.distance_to_obj_centre = 10.0 * index_
        label_.geometric.obj_apparent_size_in_pix = sizes[stem_] if sizes else 1.0
        if boxes:
            label_.geometric.bbox_coords_order = "xywh"
            label_.geometric.bound_box_coordinates = boxes[stem_]
        label_.save_to_yaml(str(labels_ / f"{stem_}.yml"))


def _Check_pairs(result: DatasetPathsContainer, expected: list[str]) -> None:
    """Check that the labels still follow their image after filtering and limiting."""
    assert result.total_num_entries == len(expected)
    assert [Path(path_).stem for path_ in result.img_filepaths] == expected
    assert [Path(path_).stem for path_ in result.lbl_filepaths] == expected


def test_loader_config_accepts_strings_paths_and_several_roots(tmp_path: Path) -> None:
    """Accept strings, paths and multiple roots and validate each label key."""
    keys_ = (PTAF_Datakey.CENTRE_OF_FIGURE, PTAF_Datakey.RANGE_TO_COM)
    single_ = DatasetLoaderConfig("A", str(tmp_path), ("centre_of_figure", "RANGE_TO_COM"))
    assert single_.dataset_names_list == ("A",)
    assert single_.datasets_root_folder == (str(tmp_path),)
    assert single_.lbl_vector_data_keys == keys_

    # Pass paths directly and allow an ordered search across multiple roots.
    path_ = DatasetLoaderConfig(Path("B"), tmp_path, keys_)
    assert path_.dataset_names_list == (Path("B"),)
    assert path_.datasets_root_folder == (tmp_path,)
    roots_ = (tmp_path, tmp_path / "second")
    roots_[1].mkdir()
    multiple_ = ImagesDatasetConfig(["A", "B"], roots_, keys_, num_workers=4)
    assert multiple_.datasets_root_folder == roots_
    assert multiple_.dataset_names_list == ["A", "B"]
    assert multiple_.num_workers == 4

    # Reject an invalid second root even if the first one exists.
    with pytest.raises(FileNotFoundError, match="Dataset root folder.*does not exist"):
        ImagesDatasetConfig("A", (tmp_path, tmp_path / "missing"), keys_)
    with pytest.raises(ValueError, match="Invalid label data key string"):
        DatasetLoaderConfig("A", tmp_path, ("MISSING",))
    with pytest.raises(TypeError, match="lbl_vector_data_keys"):
        DatasetLoaderConfig("A", tmp_path, (123,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="num_workers"):
        DatasetLoaderConfig("A", tmp_path, keys_, num_workers=-1)
    with pytest.raises(TypeError, match="num_workers"):
        DatasetLoaderConfig("A", tmp_path, keys_, num_workers=1.5)  # type: ignore[arg-type]


def test_path_limit_applies_per_dataset(tmp_path: Path) -> None:
    """Keep the first two pairs of each dataset when the limit is two."""
    _Write_pairs(tmp_path, "A", ["000001", "000002", "000003"])
    _Write_pairs(tmp_path, "B", ["000004", "000005", "000006"])

    _Check_pairs(FetchDatasetPaths("A", str(tmp_path)), ["000001", "000002", "000003"])
    _Check_pairs(FetchDatasetPaths("A", (tmp_path,), 2), ["000001", "000002"])
    both_ = FetchDatasetPaths(["A", "B"], (tmp_path,), 2)
    assert both_.num_of_entries_in_set == [2, 2]
    _Check_pairs(both_, ["000001", "000002", "000004", "000005"])


@pytest.mark.parametrize("workers", [0, 4])
def test_selection_criteria_filter_by_apparent_size_and_bbox(tmp_path: Path, workers: int) -> None:
    """Filter the same three labels by two different criteria."""
    sizes_ = {"000001": 1.0, "000002": 20.0, "000003": 5.0}
    boxes_ = {
        "000001": (0.0, 0.0, 2.0, 2.0),
        "000002": (0.0, 0.0, 10.0, 1.0),
        "000003": (0.0, 0.0, 6.0, 8.0),
    }
    _Write_pairs(tmp_path, "A", list(sizes_), sizes=sizes_, boxes=boxes_)
    small_ = SamplesSelectionCriteria(max_apparent_size=10.0)
    _Check_pairs(
        FetchDatasetPaths("A", tmp_path, selection_criteria=small_, num_workers=workers),
        ["000001", "000003"],
    )

    # Keep a box when at least one of its dimensions reaches the minimum.
    large_ = SamplesSelectionCriteria(min_bbox_width_height=(4.0, 4.0))
    _Check_pairs(
        FetchDatasetPaths("A", tmp_path, selection_criteria=large_, num_workers=workers),
        ["000002", "000003"],
    )


@pytest.mark.parametrize("workers", [0, 4])
def test_order_after_filtering_and_limiting(tmp_path: Path, workers: int) -> None:
    """Stop at the requested number of accepted pairs, even for sparse matches."""
    stems_ = [f"{i:06d}" for i in range(1, 801)]
    sizes_ = {stem_: (1.0 if i % 3 == 0 else 5.0) for i, stem_ in enumerate(stems_)}
    _Write_pairs(tmp_path, "A", stems_, sizes=sizes_)

    # Every sample passes the larger limit. The smaller limit keeps one in three.
    all_ = SamplesSelectionCriteria(max_apparent_size=10.0)
    sparse_ = SamplesSelectionCriteria(max_apparent_size=1.0)
    _Check_pairs(FetchDatasetPaths("A", tmp_path, 300, all_, workers), stems_[:300])
    _Check_pairs(FetchDatasetPaths("A", tmp_path, 260, sparse_, workers), stems_[:780:3])


@pytest.mark.parametrize("workers", [0, 4])
def test_intensity_filter_keeps_bright_images_in_source_order(tmp_path: Path, workers: int) -> None:
    """Keep the 160 uniformly bright images and their labels in source order."""
    pytest.importorskip("cv2")
    stems_ = [f"{i:06d}" for i in range(1, 321)]
    bright_ = np.full((16, 16), 32, dtype=np.uint8)
    dark_ = np.zeros_like(bright_)
    pixels_ = {stem_: dark_ if i % 2 else bright_ for i, stem_ in enumerate(stems_)}
    _Write_pairs(tmp_path, "A", stems_, pixels=pixels_)

    # Run the filter through the dataset so its configured worker count reaches selection.
    config_ = ImagesDatasetConfig(
        "A", tmp_path, ("RANGE_TO_COM",), num_workers=workers, image_backend="cv2"
    )
    dataset_ = ImagesLabelsDatasetBase(
        config_, selection_criteria=SamplesSelectionCriteria(min_Q75_intensity=10.0)
    )
    _Check_pairs(dataset_.dataset_paths_container, stems_[::2])
    assert dataset_[159][1].tolist() == [3190.0]


@pytest.mark.parametrize("workers", [0, 2])
def test_mixed_channels_and_labels_in_one_batch(tmp_path: Path, workers: int) -> None:
    """Load grayscale, RGB and RGBA pixels together and keep each three-value label."""
    pytest.importorskip("cv2")
    pixels_ = {
        "000001": np.full((4, 4), 35, dtype=np.uint8),
        "000002": np.full((4, 4, 3), [255, 0, 0], dtype=np.uint8),
        "000003": np.full((4, 4, 4), [0, 255, 0, 128], dtype=np.uint8),
    }
    _Write_pairs(tmp_path, "A", list(pixels_), pixels=pixels_)
    config_ = ImagesDatasetConfig(
        "A",
        tmp_path,
        ("CENTRE_OF_FIGURE", "RANGE_TO_COM"),
        image_backend="cv2",
        intensity_scaling_mode="none",
        convert_rgb_to_grayscale=True,
    )
    dataset_ = ImagesLabelsDatasetBase(config_)
    loader_ = DataLoader(dataset_, batch_size=3, shuffle=False, num_workers=workers)
    try:
        images_, labels_ = next(iter(loader_))
    except PermissionError as exc:
        if not workers:
            raise
        pytest.skip(f"Multiprocessing semaphores unavailable: {exc}")

    # OpenCV uses luminance coefficients 0.299 for red and 0.587 for green.
    assert images_.shape == (3, 1, 4, 4)
    assert images_[:, 0, 0, 0].tolist() == [35, 76, 150]
    assert labels_.tolist() == [[1, 2, 10], [2, 2, 20], [3, 2, 30]]


@pytest.mark.parametrize("backend", ["pil", "cv2"])
def test_backends_read_colour_order_and_luminance(tmp_path: Path, backend: Literal["pil", "cv2"]) -> None:
    """Read the same red PNG in the backend's color order and as a luminance image."""
    if backend == "cv2":
        pytest.importorskip("cv2")
    red_ = np.full((4, 4, 3), [255, 0, 0], dtype=np.uint8)
    _Write_pairs(tmp_path, "red", ["000001"], pixels={"000001": red_})

    # Preserve RGB for Pillow and BGR for OpenCV. Both yield the same luminance.
    color_ = [255, 0, 0] if backend == "pil" else [0, 0, 255]
    for grayscale_, expected_ in ((False, color_), (True, [76])):
        config_ = ImagesDatasetConfig(
            "red",
            tmp_path,
            ("RANGE_TO_COM",),
            image_backend=backend,
            intensity_scaling_mode="none",
            convert_rgb_to_grayscale=grayscale_,
            load_as_tensor=True,
        )
        image_, _ = ImagesLabelsDatasetBase(config_)[0]
        assert image_.shape == (len(expected_), 4, 4)
        assert image_[:, 0, 0].tolist() == expected_


def test_pillow_decodes_palette_values_and_retains_grayscale_precision(tmp_path: Path) -> None:
    """Check a palette entry with transparency and a gray sample outside the 8-bit range."""
    _Write_pairs(tmp_path, "pixels", ["000001"])
    path_ = tmp_path / "pixels" / "images" / "000001.png"
    config_ = ImagesDatasetConfig(
        "pixels", tmp_path, ("RANGE_TO_COM",), image_backend="pil",
        intensity_scaling_mode="none", convert_rgb_to_grayscale=False, load_as_tensor=True,
    )

    # Palette index one selects red with an alpha of 64.
    palette_ = Image.new("P", (4, 4), 1)
    palette_.putpalette([0, 0, 0, 255, 0, 0])
    palette_.save(path_, transparency=bytes([0, 64]))
    image_, _ = ImagesLabelsDatasetBase(config_)[0]
    assert image_[:, 0, 0].tolist() == [255, 0, 0, 64]

    # A grayscale conversion must leave an existing 16-bit pixel unchanged.
    Image.fromarray(np.full((4, 4), 1000, dtype=np.uint16)).save(path_)
    config_.convert_rgb_to_grayscale = True
    image_, _ = ImagesLabelsDatasetBase(config_)[0]
    assert image_.dtype == torch.uint16 and image_[0, 0, 0].item() == 1000


def test_five_channel_image_raises_before_grayscale_conversion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a decoded five-channel image before grayscale conversion."""
    cv2_ = pytest.importorskip("cv2")
    _Write_pairs(tmp_path, "A", ["000001"])

    # Simulate the invalid decoder output that a PNG cannot store.
    monkeypatch.setattr(cv2_, "imread", lambda path, flags: np.zeros((4, 4, 5), dtype=np.uint8))
    config_ = ImagesDatasetConfig(
        "A", tmp_path, ("RANGE_TO_COM",), image_backend="cv2", convert_rgb_to_grayscale=True
    )
    with pytest.raises(ValueError, match="Unsupported image shape for grayscale conversion"):
        ImagesLabelsDatasetBase(config_)[0]


def test_intensity_scaling_of_known_pixels(tmp_path: Path) -> None:
    """Scale known pixels, rejecting inconsistent options before returning a sample."""
    keys_ = (PTAF_Datakey.RANGE_TO_COM,)
    pixels_ = np.array([[0, 2], [4, 6]], dtype=np.uint8)
    _Write_pairs(tmp_path, "A", ["000001"], pixels={"000001": pixels_})
    scaled_ = ImagesDatasetConfig(
        "A",
        tmp_path,
        keys_,
        image_backend="pil",
        intensity_scaling_mode="custom",
        intensity_scale_value=0.5,
    )
    image_, _ = ImagesLabelsDatasetBase(scaled_)[0]
    assert image_.tolist() == [[[0, 1], [2, 3]]]

    # Validate the option combination at construction and the required scale on use.
    with pytest.raises(ValueError, match="Unsupported intensity scaling mode"):
        ImagesDatasetConfig("A", tmp_path, keys_, intensity_scaling_mode="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="intensity_scale_value must be None"):
        ImagesDatasetConfig(
            "A", tmp_path, keys_, intensity_scaling_mode="dtype", intensity_scale_value=0.5
        )
    missing_ = ImagesDatasetConfig(
        "A",
        tmp_path,
        keys_,
        image_backend="pil",
        intensity_scaling_mode="custom",
        intensity_scale_value=None,
    )
    with pytest.raises(ValueError, match="intensity_scale_value must be set"):
        ImagesLabelsDatasetBase(missing_)[0]


@pytest.mark.parametrize("as_tensor", [False, True])
def test_cached_dataset_returns_normalized_grayscale_with_channel_axis(as_tensor: bool) -> None:
    """Read normalized uint8 images with a channel axis from either cache format."""
    images_ = np.array([[[0, 255]], [[255, 0]]], dtype=np.uint8)
    labels_ = np.array([[4.0], [8.0]], dtype=np.float32)
    pairs_ = ImagesLabelsContainer(
        torch.from_numpy(images_) if as_tensor else images_,
        torch.from_numpy(labels_) if as_tensor else labels_,
    )

    # Check the returned values after normalization and after the caller's transform.
    cached_ = ImagesLabelsCachedDataset(pairs_)
    assert len(cached_) == 2
    image_, label_ = cached_[0]
    assert image_.dtype == torch.float32
    assert image_.tolist() == [[[0, 1]]]
    assert label_.tolist() == [4.0]
    transformed_ = ImagesLabelsCachedDataset(pairs_, transforms=torch.neg)
    assert transformed_[1][0].tolist() == [[[-1, 0]]]


def test_cached_dataset_rejects_missing_or_unpaired_inputs() -> None:
    """Reject missing, unsupported or unpaired inputs."""
    with pytest.raises(TypeError, match="ImagesLabelsContainer"):
        ImagesLabelsCachedDataset(images_labels="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be provided"):
        ImagesLabelsCachedDataset(images_labels=None)
    with pytest.raises(NotImplementedError, match="Loading from paths"):
        ImagesLabelsCachedDataset(images_path="images", labels_path="labels")
    with pytest.raises(ValueError, match="alignment"):
        ImagesLabelsCachedDataset(ImagesLabelsContainer(torch.zeros(10, 4, 4), torch.zeros(8, 5)))
