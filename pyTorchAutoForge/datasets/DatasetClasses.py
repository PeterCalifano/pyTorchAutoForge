import enum
# Import torch before its submodules. Otherwise two threads that import at the same time can each load half of it.
import torch
from torch.utils.data import Dataset
import numpy as np
import os
from dataclasses import dataclass, field
import copy

from torch.utils.data.dataset import TensorDataset
from pathlib import Path
from pyTorchAutoForge.utils import numpy_to_torch, Align_batch_dim, torch_to_numpy

from typing import TYPE_CHECKING, Any, Literal
from collections.abc import Callable
import yaml
from functools import partial
import concurrent.futures
import time
from pyTorchAutoForge.datasets.LabelsClasses import PTAF_Datakey, LabelsContainer

if TYPE_CHECKING:
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

try:
    import cv2 as ocv
    hasOpenCV: bool = True

except ImportError:
    hasOpenCV: bool = False


_SAMPLE_SELECTION_WORKER_CONTEXT: dict[str, Any] | None = None
_PROCESS_POOL_AVAILABLE_CACHE: bool | None = None

# DEVNOTE (PC) this is an attempt to define a configuration class that allows a user to specify dataset structure to drive the loader, in order to ease the use of diverse dataset formats

# %% Types and aliases


class ImagesDatasetType(enum.Enum):
    """
    Enumeration class for dataset types.
    """
    SEQUENCED = "ScatteredSequences"
    POINT_CLOUD = "point_cloud"  # TODO modify
    TRAJECTORY = "trajectory"  # TODO modify


class NormalizationType(enum.Enum):
    NONE = "None"
    ZSCORE = "ZScore"
    RESOLUTION = "Resolution"
    MINMAX = "MinMax"


class DatasetScope(enum.Enum):
    """
    DatasetScope class to define the scope of a dataset.
    Attributes:
        TRAINING (str): Represents the training dataset.
        TEST (str): Represents the test dataset.
        VALIDATION (str): Represents the validation dataset.
    """
    TRAINING = 'train'
    TEST = 'test'
    VALIDATION = 'validation'

    def __str__(self):
        return self.value

    def __repr__(self):
        return self.value

    def __eq__(self, other):
        if isinstance(other, DatasetScope):
            return self.value == other.value


class ptaf_dtype(enum.Enum):
    INT8 = "int8"
    UINT8 = "uint8"
    INT16 = "int16"
    UINT16 = "uint16"
    INT32 = "int32"
    UINT32 = "uint32"
    FLOAT32 = "single"
    FLOAT64 = "double"

    # DOUBT (PC) can it be convertible to torch and numpy types directly?


# %% Configuration classes
@dataclass
class DatasetLoaderConfig():
    """
    DatasetStructureConfig _summary_

    _extended_summary_
    """
    # Required fields
    # Generics
    dataset_names_list: Path | str | list[str | Path] | tuple[str | Path, ...]
    datasets_root_folder: Path | str | tuple[str | Path, ...]
    lbl_vector_data_keys: tuple[PTAF_Datakey | str, ...]

    # Labels
    # label_size: int = 0
    # num_samples: int = 0
    # label_folder_name: str = ""

    # Optional (defaults)
    hostname: str = os.uname()[1]  # Default is local machine
    labels_folder_name: str = "labels"
    lbl_dtype: type | torch.dtype = torch.float32

    # Additional details/options
    samples_limit_per_dataset: int | tuple[int, ...] = -1
    num_workers: int = 0

    def __post_init__(self):
        """
        Post-initialization checks for the DatasetLoaderConfig.
        """
        # Convert all strings to tuple if not already
        if isinstance(self.datasets_root_folder, (str, Path)):
            self.datasets_root_folder = (self.datasets_root_folder,)
        if isinstance(self.dataset_names_list, (str, Path)):
            self.dataset_names_list = (self.dataset_names_list,)

        # Check all roots exist
        for root in self.datasets_root_folder:
            if not os.path.exists(root):
                raise FileNotFoundError(
                    f"Dataset root folder '{root}' does not exist.")

        # Check all datakeys are valid PTAF_Datakey
        lbl_vector_data_keys_checked = []
        for key in self.lbl_vector_data_keys:

            if isinstance(key, str):
                # Convert string to PTAF_Datakey if possible
                try:
                    key = PTAF_Datakey[key.upper()]
                except KeyError:
                    raise ValueError(
                        f"Invalid label data key string: {key}. Must be a valid PTAF_Datakey or a recognized string.")

            if not isinstance(key, (PTAF_Datakey)):
                raise TypeError(
                    f"lbl_vector_data_keys must be of type PTAF_Datakey or str, got {type(key)}")

            lbl_vector_data_keys_checked.append(key)

        # Reassign lbl_vector_data_keys to ensure they are PTAF_Datakey instances
        self.lbl_vector_data_keys = tuple(lbl_vector_data_keys_checked)

        if not isinstance(self.num_workers, int):
            raise TypeError(
                f"num_workers must be an integer, got {type(self.num_workers)}")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")


@dataclass
class ImagesDatasetConfig(DatasetLoaderConfig):
    # Default options
    binary_masks_folder_name: str = "binary_masks"
    images_folder_name: str = "images"
    camera_filepath: str | None = None

    image_format: str = "png"
    image_dtype: type | torch.dtype = torch.uint8
    image_backend: Literal['pil', 'cv2'] = 'cv2'
    load_as_tensor: bool = True
    convert_rgb_to_grayscale: bool = False

    # Additional options
    intensity_scaling_mode: Literal['none', 'dtype', 'custom'] = 'dtype'
    # Used only if intensity_scaling is 'custom'
    intensity_scale_value: float | None = None
    output_size_limit: int = -1

    def __post_init__(self):
        super().__post_init__()

        if self.intensity_scaling_mode not in ['none', 'dtype', 'custom']:
            raise ValueError(
                f"Unsupported intensity scaling mode: {self.intensity_scaling_mode}. Supported modes are 'none', 'dtype', and 'custom'.")
        else:
            print('Selected intensity scaling mode:',
                  self.intensity_scaling_mode)

        if self.intensity_scale_value is not None and self.intensity_scaling_mode != 'custom':
            raise ValueError(
                "intensity_scale_value must be None unless intensity_scaling_mode is 'custom'.")


######################## DEVNOTE Relatively stable code BELOW ########################
@dataclass
class DatasetPathsContainer():
    """
    Container for storing and accessing image and label file paths.

    This class manages collections of paired image and label file paths for one or more
    datasets. It ensures the paths are properly matched and provides indexed access to
    retrieve image-label path pairs.

    Attributes:
        img_filepaths: List of file paths to images.
        lbl_filepaths: List of file paths to corresponding labels.
        total_num_entries: Total number of image-label pairs across all datasets.
        num_of_entries_in_set: Number of entries in each dataset, as list or single int.

    Raises:
        ValueError: If image and label file paths are None or don't have matching lengths.
        IndexError: If an index is out of bounds when accessing items.
    """
    img_filepaths: list[str]
    lbl_filepaths: list[str]

    total_num_entries: int | None = field(default=None, init=True)
    num_of_entries_in_set: list[int] | int | None = field(
        default=None, init=True)

    def __post_init__(self):
        if self.img_filepaths is None or self.lbl_filepaths is None:
            raise ValueError("Image and label file paths cannot be None.")

        if len(self.img_filepaths) != len(self.lbl_filepaths):
            raise ValueError(
                "Number of image and label file paths must match.")

        self.total_num_entries = len(self.img_filepaths)

    def __len__(self):
        """Return the total number of entries in the dataset."""
        return self.total_num_entries

    def __getitem__(self, index: int | list[int]) -> list[tuple[str, str]] | tuple[str, str]:
        """Get the image and label file paths for a given index."""

        if isinstance(index, (list, tuple)):
            # Return list of tuple pairs [(img_i, lbl_i)]
            return [(self.img_filepaths[i], self.lbl_filepaths[i]) for i in index]

        if self.total_num_entries is not None:
            if index < 0 or index >= self.total_num_entries:
                raise IndexError("Index out of range.")
        else:
            print("Warning: total_num_entries is None, index check skipped.")

        # Return tuple pair (img, lbl)
        return self.img_filepaths[index], self.lbl_filepaths[index]

    def dump_as_tuple(self) -> tuple[list[str], list[str], int | None]:
        """Return the image and label file paths as a tuple."""
        return self.img_filepaths, self.lbl_filepaths, self.total_num_entries


@dataclass
class SamplesSelectionCriteria():
    max_apparent_size: float | int | None = None
    min_bbox_width_height: tuple[float,
                                 float] | tuple[int, int] | float | int | None = None
    min_Q75_intensity: int | float | None = None

    def __post_init__(self):
        # Handle scalars to tuple
        if isinstance(self.min_bbox_width_height, (float, int)):
            self.min_bbox_width_height = (
                self.min_bbox_width_height, self.min_bbox_width_height)

        # Check type and values validity
        if not isinstance(self.min_bbox_width_height, (tuple, list)) and \
                not self.min_bbox_width_height is None:
            raise TypeError(
                "min_bbox_width_height must be a tuple, list, float, or int.")
        elif self.min_bbox_width_height is not None:
            # Check size
            if len(self.min_bbox_width_height) != 2:
                raise ValueError(
                    "min_bbox_width_height must be a tuple or list of two elements.")

            if not self.min_bbox_width_height[0] >= 0.0 and self.min_bbox_width_height[1] >= 0.0:
                raise ValueError(
                    "min_bbox_width_height values must be non-negative.")

        if self.min_Q75_intensity is not None and self.min_Q75_intensity < 0:
            raise ValueError(
                "min_Q75_intensity must be a non-negative value.")

        if self.max_apparent_size is not None and self.max_apparent_size < 0:
            raise ValueError("max_apparent_size must be a non-negative value.")

    def is_valid_img_lbl(self, img_path, lbl_path) -> bool:
        # Function to check whether (img, lbl) pair is a valid one based on selection criteria
        # TODO copy and adapt code from FetchDatasetPaths
        raise NotImplementedError('TODO')
        return False


def _EvaluateSampleSelectionWorker(worker_args: tuple[int,
                                                      str,
                                                      str]) -> tuple[int, str | None, str | None]:
    """Evaluates whether a sample meets selection criteria for dataset inclusion.

    Worker function evaluating a single image-label pair against the specified
    selection criteria (e.g., apparent size, bounding box dimensions, image intensity).
    Designed to be called by concurrent workers during dataset path fetching.

    Args:
        worker_args: Tuple containing:
            - idx (int): Sample index.
            - image_path (str): Full path to the image file.
            - label_path (str): Full path to the label file.

    Returns:
        Tuple of (idx, image_path, label_path) where image_path and label_path are None
        if the sample fails selection criteria, otherwise valid paths are returned.

    Raises:
        FileNotFoundError: If label file cannot be found for the image stem or if image
            file cannot be read when intensity filtering is applied.
        TypeError: If image data type is neither uint8 nor uint16 when applying intensity filters.
    """

    context_ = _SAMPLE_SELECTION_WORKER_CONTEXT
    if context_ is None:
        raise RuntimeError("Worker context is not initialized.")

    # Unpack worker arguments
    idx_, tmp_img_path_, tmp_lbl_path_ = worker_args

    has_label_filters_ = context_["has_label_filters"]
    has_max_apparent_size_filter_ = context_["has_max_apparent_size_filter"]
    min_bbox_wh_ = context_["min_bbox_wh"]
    max_apparent_size_ = context_["max_apparent_size"]
    has_intensity_filter_ = context_["has_intensity_filter"]
    uint16_to_uint8_scale_ = context_["uint16_to_uint8_scale"]
    min_q75_intensity_ = context_["min_q75_intensity"]

    # Check label-based filters first to avoid unnecessary image loading
    if has_label_filters_:
        label_file_ = LabelsContainer.load_from_yaml(tmp_lbl_path_)

        if has_max_apparent_size_filter_:
            lbl_check_val_ = label_file_.get_labels(
                data_keys=PTAF_Datakey.APPARENT_SIZE)
            if lbl_check_val_ is not None and lbl_check_val_[0] > max_apparent_size_:
                return idx_, None, None

        if min_bbox_wh_ is not None:
            lbl_check_val_ = label_file_.get_labels(
                data_keys=PTAF_Datakey.BBOX_XYWH)
            if lbl_check_val_ is not None and lbl_check_val_[2] < min_bbox_wh_[0] and \
                    lbl_check_val_[3] < min_bbox_wh_[1]:
                return idx_, None, None

    # Apply intensity-based filtering if enabled
    if has_intensity_filter_ and hasOpenCV:
        img_ = ocv.imread(tmp_img_path_, ocv.IMREAD_UNCHANGED)
        if img_ is None:
            raise FileNotFoundError(
                f"Could not read image '{tmp_img_path_}' while applying selection criteria.")

        image_scaling_coeff_ = 1.0
        if img_.dtype == 'uint8':
            img_[img_ == 1.0] = 0.0
        elif img_.dtype == 'uint16':
            image_scaling_coeff_ = uint16_to_uint8_scale_
            img_[img_ == 1.0] = 0.0
        elif img_.dtype != 'uint8' and img_.dtype != 'uint16':
            raise TypeError(
                "Image data type is neither uint8 nor uint16. This dataset loader only supports these two data types.")

        # Compute stats and apply intensity-based selection criteria
        scaled_img_ = image_scaling_coeff_ * img_.astype(np.float32)
        nonzero_pixels_ = scaled_img_[scaled_img_ > 0]
        perc75_intensity_ = np.percentile(
            nonzero_pixels_, 75) if nonzero_pixels_.size > 0 else 0
        nz_sum_ = nonzero_pixels_.sum()

        # TODO generalize and allow user specification
        if perc75_intensity_ < 5 or \
            (perc75_intensity_ < min_q75_intensity_ and nz_sum_ < 2E3) or \
                (perc75_intensity_ < 1.2 * min_q75_intensity_ and nz_sum_ < 5E3):
            return idx_, None, None

    return idx_, tmp_img_path_, tmp_lbl_path_


def _InitializeSampleSelectionWorker(worker_context: dict[str, Any]) -> None:
    global _SAMPLE_SELECTION_WORKER_CONTEXT
    _SAMPLE_SELECTION_WORKER_CONTEXT = worker_context


def _ShouldUseParallelSelection(num_workers: int,
                                candidate_count: int,
                                samples_limit: int,
                                min_parallel_work_items: int = 256) -> bool:
    if num_workers <= 1:
        return False

    effective_limit = samples_limit if samples_limit > 0 else candidate_count
    return candidate_count >= min_parallel_work_items and effective_limit >= min_parallel_work_items


def _CheckProcessPoolAvailability(num_workers: int) -> bool:
    global _PROCESS_POOL_AVAILABLE_CACHE

    if num_workers <= 1:
        return False

    if _PROCESS_POOL_AVAILABLE_CACHE is not None:
        return _PROCESS_POOL_AVAILABLE_CACHE

    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=1) as preflight_executor:
            preflight_future = preflight_executor.submit(int, 1)
            _ = preflight_future.result(timeout=2.0)
        _PROCESS_POOL_AVAILABLE_CACHE = True
    except Exception:
        _PROCESS_POOL_AVAILABLE_CACHE = False

    return _PROCESS_POOL_AVAILABLE_CACHE


def _PrintSelectionProgress(dataset_name: str | Path,
                            processed_samples: int,
                            total_samples: int,
                            accepted_samples: int,
                            last_print_time: float,
                            update_period_s: float = 0.5,
                            force: bool = False) -> float:
    """Function to print info about pre-processing execution"""
    
    now = time.monotonic()
    if force or (now - last_print_time) >= update_period_s:
        print(
            f"\r[{dataset_name}] selection progress: {processed_samples}/{total_samples} processed, "
            f"{accepted_samples} kept",
            end='',
            flush=True,
        )
        return now
    return last_print_time


def FetchDatasetPaths(dataset_name: Path | str | list[str | Path] | tuple[str | Path, ...],
                      datasets_root_folder: Path | str | tuple[str | Path, ...],
                      samples_limit_per_dataset: int | tuple[int, ...] = 0,
                      selection_criteria: SamplesSelectionCriteria | None = None,
                      num_workers: int = 0) -> DatasetPathsContainer:
    """Fetches file paths for images and labels from specified datasets.

    Locates and builds paths to image and label files from one or more datasets,
    handling various naming conventions and optional sample limiting.

    Args:
        dataset_name: Name(s) of dataset folder(s) to fetch paths from. Can be a single
            string/Path or a collection of strings/Paths.
        datasets_root_folder: Root folder(s) containing the dataset folders. Can be a 
            single string/Path or a collection of strings/Paths.
        samples_limit_per_dataset: Maximum number of samples to include from each dataset.
            If > 0, limits the dataset size. Can be a single integer applied to all datasets
            or a collection of integers with one limit per dataset. Defaults to 0 (no limit).

    Raises:
        TypeError: If dataset_name is not a string or a list/tuple of strings.
        FileNotFoundError: If a dataset folder is not found in any of the provided root folders.
        ValueError: If automatic resolution of dataset root folder fails or if image/label 
            naming convention is not supported.

    Returns:
        DatasetPathsContainer: Container with paths to images and labels, along with dataset size info.
    """

    # Select loading mode (single or multiple datasets)
    if isinstance(dataset_name, (str, Path)):
        dataset_names_array: list | tuple = (dataset_name,)

    elif isinstance(dataset_name, (list, tuple)):
        dataset_names_array: list | tuple = dataset_name
    else:
        raise TypeError(
            "dataset_name must be a string or a list of strings")

    if isinstance(datasets_root_folder, (str, Path)):
        datasets_root_folder = (datasets_root_folder,)
    elif not isinstance(datasets_root_folder, (list, tuple)):
        raise TypeError(
            "datasets_root_folder must be a string/Path or a list/tuple of strings/Paths")

    # Initialize list index of datasets to load
    image_folder = []
    label_folder = []
    num_of_imags_in_set = []

    img_filepaths = []
    lbl_filepaths = []

    # Loop over index entries (1 per dataset folder to fetch)
    for dset_count, _dataset_name in enumerate(dataset_names_array):

        datasets_root_folder_ = None
        # Resolve correct root by check folder existence
        for root_count, datasets_root_folder_ in enumerate(datasets_root_folder):

            if os.path.exists(os.path.join(datasets_root_folder_, _dataset_name)):
                break

            elif root_count == len(datasets_root_folder) - 1:
                raise FileNotFoundError(
                    f"\033[91mDataset folder '{_dataset_name}' not found in any of the provided root folders: {datasets_root_folder}\033[0m")

        if datasets_root_folder_ is None:
            raise ValueError(
                "\033[91mDataset folder cannot be None: automatic resolution of dataset root folder failed silently. Please check your configuration and report issue.\033[0m")

        print(
            f"Fetching dataset '{_dataset_name}' with root folder {datasets_root_folder_}...")

        # Append dataset paths
        image_folder.append(os.path.join(
            datasets_root_folder_, _dataset_name, "images"))

        label_folder.append(os.path.join(
            datasets_root_folder_, _dataset_name, "labels"))

        # Read image/label file names directly from disk instead of inferring templates.
        supported_image_exts = {'.png', '.jpg',
                                '.jpeg', '.bmp', '.tif', '.tiff'}
        image_filenames = sorted(
            f for f in os.listdir(image_folder[dset_count])
            if os.path.isfile(os.path.join(image_folder[dset_count], f))
            and os.path.splitext(f)[1].lower() in supported_image_exts
        )
        label_filenames = sorted(
            f for f in os.listdir(label_folder[dset_count])
            if os.path.isfile(os.path.join(label_folder[dset_count], f))
            and os.path.splitext(f)[1].lower() in {'.yml', '.yaml'}
        )

        # Check size of names in the folder
        sample_file = image_filenames[0] if image_filenames else None

        if sample_file:
            name_size = len(os.path.splitext(sample_file)[0])
            print(f"\tDataset name size: {name_size}. Example: {sample_file}")
        else:
            print("\033[38;5;208mNo files found in this folder!\033[0m")
            continue

        # Append number of images in the set
        num_of_imags_in_set.append(len(image_filenames))

        # Keep informational print for existing naming schemes
        if not (name_size == 6 or name_size == 8):
            print(
                "\033[38;5;208mWARNING: image stem is not 6/8 digits. Continuing by direct filename matching.\033[0m")

        if len(label_filenames) == 0:
            raise FileNotFoundError(
                f"No .yml/.yaml labels found in folder: {label_folder[dset_count]}")

        file_ext = os.path.splitext(label_filenames[0])[1]
        label_paths_by_stem = {
            os.path.splitext(lbl_name)[0]: os.path.join(
                label_folder[dset_count], lbl_name)
            for lbl_name in label_filenames
        }

        if isinstance(samples_limit_per_dataset, (list, tuple)):
            _limit = samples_limit_per_dataset[dset_count]
        else:
            _limit = samples_limit_per_dataset

        # Get selection criteria flags and parameters
        has_max_apparent_size_filter = bool(
            selection_criteria is not None and selection_criteria.max_apparent_size is not None)
        has_intensity_filter = bool(
            selection_criteria is not None and selection_criteria.min_Q75_intensity is not None)

        min_bbox_wh = selection_criteria.min_bbox_width_height if selection_criteria is not None else None

        if isinstance(min_bbox_wh, (float, int)):
            min_bbox_wh = (min_bbox_wh, min_bbox_wh)

        has_bbox_filter = min_bbox_wh is not None
        has_label_filters = has_max_apparent_size_filter or has_bbox_filter
        has_active_selection = bool(
            selection_criteria is not None and (has_label_filters or has_intensity_filter))

        # Precompute quantities for prepro
        uint16_to_uint8_scale = 1.0 / 257.01

        # Fetch sample paths and select if required
        # Align image and label paths once to avoid repeated dict serialization in workers
        sample_path_triplets: list[tuple[int, str, str]] = []
        for sample_idx, image_filename in enumerate(image_filenames):
            image_stem = os.path.splitext(image_filename)[0]
            tmp_lbl_path = label_paths_by_stem.get(image_stem, "")
            if not tmp_lbl_path:
                raise FileNotFoundError(
                    f"Label file not found for image stem '{image_stem}' in {label_folder[dset_count]}")

            tmp_img_path = os.path.join(
                image_folder[dset_count], image_filename)
            sample_path_triplets.append(
                (sample_idx, tmp_img_path, tmp_lbl_path))

        if has_active_selection:
            # Determine limit early to allow early exit inside the loop

            # Warn once outside the loop if OpenCV is unavailable
            if selection_criteria.min_Q75_intensity is not None and not hasOpenCV:
                print("\033[38;5;208mWARNING: OpenCV is not installed, cannot check image intensity. Skipping selection based on min_Q75_intensity.\033[0m")

            tmp_img_filepaths = []
            tmp_lbl_filepaths = []
            max_apparent_size = selection_criteria.max_apparent_size if selection_criteria is not None else None
            min_q75_intensity = selection_criteria.min_Q75_intensity if selection_criteria is not None else None

            # Attempt to use parallel pre-processing
            run_parallel = _ShouldUseParallelSelection(num_workers=num_workers,
                                                       candidate_count=len(
                                                           sample_path_triplets),
                                                       samples_limit=_limit,
                                                       )

            if run_parallel and not _CheckProcessPoolAvailability(num_workers=num_workers):
                print(
                    "\033[38;5;208mWARNING: Process-pool selection is unavailable in this environment. "
                    "Falling back to serial selection.\033[0m"
                )
                run_parallel = False

            processed_samples_count = 0
            total_samples_count = len(sample_path_triplets)
            last_progress_print_time = time.monotonic()
            mode_name = "parallel" if run_parallel else "serial"
            print(
                f"\tSelection mode: {mode_name} ({num_workers=}, {total_samples_count=}, {_limit=})")

            if run_parallel:
                worker_context = {
                    "label_folder_path": label_folder[dset_count],
                    "has_label_filters": has_label_filters,
                    "has_max_apparent_size_filter": has_max_apparent_size_filter,
                    "min_bbox_wh": min_bbox_wh,
                    "max_apparent_size": max_apparent_size,
                    "has_intensity_filter": has_intensity_filter,
                    "uint16_to_uint8_scale": uint16_to_uint8_scale,
                    "min_q75_intensity": min_q75_intensity,
                }

                max_inflight = max(num_workers * 2, 8)
                selected_by_idx: dict[int, tuple[str, str]] = {}
                triplets_iterator = iter(sample_path_triplets)
                pending_futures: dict[concurrent.futures.Future[tuple[int,
                                                                      str | None, str | None]], None] = {}
                early_stop_requested = False
                executor: concurrent.futures.ProcessPoolExecutor | None = None

                try:
                    executor = concurrent.futures.ProcessPoolExecutor(
                        max_workers=num_workers,
                        initializer=_InitializeSampleSelectionWorker,
                        initargs=(worker_context,),
                    )
                    while len(pending_futures) < max_inflight:
                        try:
                            worker_args = next(triplets_iterator)
                        except StopIteration:
                            break
                        pending_futures[executor.submit(
                            _EvaluateSampleSelectionWorker, worker_args)] = None

                    while pending_futures:
                        done_futures, _ = concurrent.futures.wait(
                            pending_futures,
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )

                        for done_future in done_futures:
                            pending_futures.pop(done_future, None)
                            sample_idx, tmp_img_path, tmp_lbl_path = done_future.result()
                            processed_samples_count += 1

                            if tmp_img_path is not None and tmp_lbl_path is not None:
                                selected_by_idx[sample_idx] = (
                                    tmp_img_path, tmp_lbl_path)

                            last_progress_print_time = _PrintSelectionProgress(dataset_name=_dataset_name,
                                                                               processed_samples=processed_samples_count,
                                                                               total_samples=total_samples_count,
                                                                               accepted_samples=len(
                                                                                   selected_by_idx),
                                                                               last_print_time=last_progress_print_time,
                                                                               )

                        while len(pending_futures) < max_inflight:
                            try:
                                worker_args = next(triplets_iterator)
                            except StopIteration:
                                break
                            pending_futures[executor.submit(
                                _EvaluateSampleSelectionWorker, worker_args)] = None
                except (PermissionError, OSError) as pool_error_:
                    print(
                        "\033[38;5;208mWARNING: Process-pool selection failed at runtime "
                        f"({pool_error_}). Falling back to serial selection.\033[0m"
                    )
                    run_parallel = False
                finally:
                    if executor is not None:
                        executor.shutdown(
                            wait=not early_stop_requested, cancel_futures=early_stop_requested)

                if run_parallel:
                    selected_indexes = sorted(selected_by_idx.keys())
                    if _limit > 0:
                        selected_indexes = selected_indexes[:_limit]

                    for selected_idx in selected_indexes:
                        selected_img_path, selected_lbl_path = selected_by_idx[selected_idx]
                        tmp_img_filepaths.append(selected_img_path)
                        tmp_lbl_filepaths.append(selected_lbl_path)

            # Serial execution (also working as fallback if parallel fails)
            if not run_parallel:
                _InitializeSampleSelectionWorker({
                    "label_folder_path": label_folder[dset_count],
                    "has_label_filters": has_label_filters,
                    "has_max_apparent_size_filter": has_max_apparent_size_filter,
                    "min_bbox_wh": min_bbox_wh,
                    "max_apparent_size": max_apparent_size,
                    "has_intensity_filter": has_intensity_filter,
                    "uint16_to_uint8_scale": uint16_to_uint8_scale,
                    "min_q75_intensity": min_q75_intensity,
                })

                for worker_args in sample_path_triplets:
                    _, tmp_img_path, tmp_lbl_path = _EvaluateSampleSelectionWorker(
                        worker_args)
                    processed_samples_count += 1

                    if tmp_img_path is not None and tmp_lbl_path is not None:
                        tmp_img_filepaths.append(tmp_img_path)
                        tmp_lbl_filepaths.append(tmp_lbl_path)
                        if _limit > 0 and len(tmp_img_filepaths) >= _limit:
                            break

                    last_progress_print_time = _PrintSelectionProgress(dataset_name=_dataset_name,
                                                                       processed_samples=processed_samples_count,
                                                                       total_samples=total_samples_count,
                                                                       accepted_samples=len(
                                                                           tmp_img_filepaths),
                                                                       last_print_time=last_progress_print_time,
                                                                       )

            _PrintSelectionProgress(dataset_name=_dataset_name,
                                    processed_samples=processed_samples_count,
                                    total_samples=total_samples_count,
                                    accepted_samples=len(tmp_img_filepaths),
                                    last_print_time=last_progress_print_time,
                                    force=True,
                                    )
            print()

            if _limit > 0:
                tmp_img_filepaths = tmp_img_filepaths[:_limit]
                tmp_lbl_filepaths = tmp_lbl_filepaths[:_limit]

            valid_count = len(tmp_img_filepaths)

            # Update count of images
            prev_size = num_of_imags_in_set[dset_count]
            num_of_imags_in_set[dset_count] = valid_count

        else:
            # Build paths WITHOUT selection based on samples content

            tmp_img_filepaths = [tmp_img_path for _,
                                 tmp_img_path, _ in sample_path_triplets]
            tmp_lbl_filepaths = [tmp_lbl_path for _, _,
                                 tmp_lbl_path in sample_path_triplets]

            if _limit > 0:
                tmp_img_filepaths = tmp_img_filepaths[:_limit]
                tmp_lbl_filepaths = tmp_lbl_filepaths[:_limit]

            prev_size = num_of_imags_in_set[dset_count]
            num_of_imags_in_set[dset_count] = len(tmp_img_filepaths)

        # Append paths to filepaths lists
        img_filepaths.extend(tmp_img_filepaths)
        lbl_filepaths.extend(tmp_lbl_filepaths)

        print(
            f"Dataset '{_dataset_name}' contains {num_of_imags_in_set[dset_count]} valid images and labels in {file_ext} format. Not retained after filtering/sample limit: {prev_size - num_of_imags_in_set[dset_count]}.")

    total_num_imgs = sum(num_of_imags_in_set)

    # Return paths container
    return DatasetPathsContainer(img_filepaths=img_filepaths,
                                 lbl_filepaths=lbl_filepaths,
                                 num_of_entries_in_set=num_of_imags_in_set,
                                 total_num_entries=total_num_imgs)

# %% Data containers


@dataclass
class ImagesLabelsContainer:
    """
    Container for storing images and their corresponding labels.

    Attributes:
        images (np.ndarray | torch.Tensor): Array or tensor containing image data.
        labels (np.ndarray | torch.Tensor): Array or tensor containing label data.
        labels_datakeys (tuple[PTAF_Datakey, ...] | None): Optional tuple specifying the data keys for the labels.
    """
    images: np.ndarray | torch.Tensor
    labels: np.ndarray | torch.Tensor

    labels_datakeys: tuple[PTAF_Datakey | str, ...] | None = None
    labels_sizes: dict[str, int] | None = None

    def __iter__(self):
        """
        Iterate over the images and labels.
        """
        for img, lbl in zip(self.images, self.labels):
            yield img, lbl

    def __copy__(self):
        """
        Create a deep copy of the container.
        """
        return ImagesLabelsContainer(
            images=copy.deepcopy(self.images),
            labels=copy.deepcopy(self.labels),
            labels_datakeys=copy.deepcopy(self.labels_datakeys),
            labels_sizes=copy.deepcopy(self.labels_sizes)
        )


# TODO Update/remove
@dataclass
class TupledImagesLabelsContainer:
    """
     _summary_

    _extended_summary_
    """
    input_tuple: tuple[np.ndarray | torch.Tensor]
    labels: np.ndarray | torch.Tensor

    def __iter__(self, idx):
        pass

    def __getitem__(self, idx):
        pass

    def images(self):
        """
        Return the images from the input tuple.
        """
        return self.input_tuple[0] if len(self.input_tuple) > 0 else None


# %% Dataset base classes
class ImagesLabelsDatasetBase(Dataset):
    def __init__(self,
                 dset_cfg: ImagesDatasetConfig,
                 transform: torch.nn.Module | None = None,
                 lbl_transform: torch.nn.Module | None = None,
                 skip_output_slicing: bool = False,
                 selection_criteria: SamplesSelectionCriteria | None = None):
        """
        Initialize a base dataset for images and labels.

        Sets up the dataset configuration, image loading backend, and transforms for 
        both images and labels. Fetches dataset paths and prepares for data loading.

        Args:
            dset_cfg: Configuration object containing dataset paths, file formats, 
                and loading parameters.
            transform: Optional transformation module to apply to loaded images.
            lbl_transform: Optional transformation module to apply to loaded labels.

        Raises:
            ImportError: If the requested image backend (cv2 or PIL) is not installed.
            ValueError: If an unsupported image backend is specified.
        """
        super().__init__()
        # Store configuration
        self.dset_cfg = dset_cfg
        self.skip_output_slicing = skip_output_slicing

        if selection_criteria is not None and not isinstance(selection_criteria, SamplesSelectionCriteria):
            raise TypeError(
                f'selection_criteria must be either None or a SamplesSelectionCriteria instance. Got {type(selection_criteria)}.')

        self.selection_criteria = selection_criteria

        # Setup backend loader
        if self.dset_cfg.image_backend == 'cv2':
            try:
                import cv2
            except ImportError:
                raise ImportError(
                    "OpenCV (cv2) backend requested, but not installed")

            self._load_img_from_file: Callable = partial(cv2.imread,
                                                         flags=cv2.IMREAD_UNCHANGED)

        elif self.dset_cfg.image_backend == 'pil':
            try:
                from PIL import Image
            except ImportError:
                raise ImportError("PIL backend requested, but not installed")

            self._load_img_from_file = Image.open
        else:
            raise ValueError(
                f"Unsupported image_backend: {self.dset_cfg.image_backend}")

        # Store paths to images
        if self.dset_cfg.camera_filepath is not None:
            # Load camera parameters
            self.camera_params = self._load_yaml(self.dset_cfg.camera_filepath)
        else:
            # Initialize camera parameters as empty dict
            self.camera_params = {}

        # Store transform function
        # TODO input is a PIL image, but may not be the best format to load
        self.transform = transform
        self.lbl_transform = lbl_transform

        # Cache attribute for processed labels
        self._label_cache: dict[str, Any] = {}

        # Build paths index
        self.dataset_paths_container = FetchDatasetPaths(dataset_name=self.dset_cfg.dataset_names_list,
                                                         datasets_root_folder=self.dset_cfg.datasets_root_folder,
                                                         samples_limit_per_dataset=self.dset_cfg.samples_limit_per_dataset,
                                                         selection_criteria=self.selection_criteria,
                                                         num_workers=self.dset_cfg.num_workers)

        self.dataset_size = len(self.dataset_paths_container)

        # TODO add code to determine input scale factor based on dtype
        # self.input_scale_factor

    def _load_yaml(self, path: str) -> dict[str, Any]:
        """
        Load and return YAML content as dict.
        """
        with open(path, 'r') as f:
            try:
                return yaml.safe_load(f) or {}
            except yaml.YAMLError as e:
                raise ValueError(f"Failed to load YAML file {path}: {e}")

    def __len__(self) -> int:
        return self.dataset_size

    def _load_image(self, img_path: str) -> np.ndarray | torch.Tensor:
        """
        Load image via selected backend.
        """

        # Image loading (call backend method)
        img = self._load_img_from_file(img_path)

        if img is None:
            raise FileNotFoundError(
                f"Failed to load image {img_path} with backend {self.dset_cfg.image_backend}"
            )

        # Decode PIL pixels while the file is open. Give torch writable storage
        # independent of the image, whether or not a grayscale conversion was requested.
        if self.dset_cfg.image_backend == "pil":
            with img as source_:
                # Resolve palette indices and bilevel pixels before interpreting their dtype.
                pixels_ = source_
                if source_.mode in ("P", "PA"):
                    alpha_ = source_.mode == "PA" or "transparency" in source_.info
                    pixels_ = source_.convert("RGBA" if alpha_ else "RGB")

                # Preserve the precision of existing grayscale data, including 16-bit PNGs.
                if pixels_.mode == "1" or (
                    self.dset_cfg.convert_rgb_to_grayscale and len(pixels_.getbands()) > 1
                ):
                    pixels_ = pixels_.convert("L")
                img = np.array(pixels_, copy=True)
        elif self.dset_cfg.convert_rgb_to_grayscale:
            # Conversion to grayscale using cv2 backend
            if not isinstance(img, np.ndarray):
                raise TypeError(
                    f"cv2 backend must return a numpy.ndarray, got {type(img)} for image {img_path}."
                )
            if img.ndim == 2:
                pass

            elif img.ndim == 3 and img.shape[2] == 1:
                img = img[:, :, 0]

            elif img.ndim == 3 and img.shape[2] == 3:
                img = ocv.cvtColor(img, ocv.COLOR_BGR2GRAY)

            elif img.ndim == 3 and img.shape[2] == 4:
                img = ocv.cvtColor(img, ocv.COLOR_BGRA2GRAY)

            else:
                raise ValueError(
                    f"Unsupported image shape for grayscale conversion at {img_path}: {img.shape}. "
                    "Supported layouts are HxW, HxWx1, HxWx3, HxWx4."
                )

        if self.dset_cfg.load_as_tensor:
            img = numpy_to_torch(img)

            if len(img.shape) == 2:
                img = img.unsqueeze(0)  # Unsqueeze from (H,W) to (C,H,W))

            elif img.ndim == 3:
                # Move all channels, including an optional alpha channel, before height and width.
                img = img.permute(2, 0, 1)

        return self._scale_image(img)

    def _scale_image(self, img: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        """
        Scale image data based on dtype or custom scaling.
        """

        if not isinstance(img, (np.ndarray, torch.Tensor)):
            raise TypeError("Image must be a numpy array or a torch tensor.")

        if self.dset_cfg.intensity_scaling_mode not in ['none', 'dtype', 'custom']:
            raise ValueError(
                f"Unsupported intensity scaling mode: {self.dset_cfg.intensity_scaling_mode}")

        if self.dset_cfg.intensity_scaling_mode == 'none':
            return img

        elif self.dset_cfg.intensity_scaling_mode == 'dtype':
            # Apply the full range of the decoded pixel type in either output layout.
            if isinstance(img, np.ndarray) and img.dtype in (np.uint8, np.uint16):
                return img.astype(np.float32) / float(np.iinfo(img.dtype).max)
            if isinstance(img, torch.Tensor) and img.dtype in (torch.uint8, torch.uint16):
                return img.float() / torch.iinfo(img.dtype).max
            raise TypeError("Image dtype scaling requires uint8 or uint16 pixels.")

        elif self.dset_cfg.intensity_scaling_mode == 'custom':
            if self.dset_cfg.intensity_scale_value is None:
                raise ValueError(
                    "intensity_scale_value must be set when intensity_scaling_mode is 'custom'.")

            return img * self.dset_cfg.intensity_scale_value

    # TODO review/rework

    def load_labels(self, image_path: str) -> Any:
        """
        Load and process labels with caching. Override _process_labels in subclasses.
        """
        if image_path in self._label_cache:
            return self._label_cache[image_path]

        base, _ = os.path.splitext(image_path)
        raw_label_path = f"{base}_label.yml"

        if not os.path.exists(raw_label_path):
            raise FileNotFoundError(f"Label file not found: {raw_label_path}")

        with open(raw_label_path, 'r') as f:
            raw_labels = yaml.safe_load(f) or {}

        processed = self._process_labels(raw_labels)
        self._label_cache[image_path] = processed
        return processed

    def __getitem__(self, idx: int):
        # Check index is not out of bounds
        if idx < 0 or idx >= self.dataset_size:
            raise IndexError(
                f"Index {idx} out of bounds for dataset of size {self.dataset_size}")

        # Get paths
        image_path, label_path = self.dataset_paths_container[idx]

        # Load image
        img = numpy_to_torch(self._load_image(image_path))  # type:ignore

        # Load labels from YAML file
        lbl = LabelsContainer.load_from_yaml(label_path)

        # Extract lbl data based on datakeys
        lbl = torch.tensor(lbl.get_labels(data_keys=self.dset_cfg.lbl_vector_data_keys),
                           dtype=self.dset_cfg.lbl_dtype)  # type:ignore

        if self.transform is not None:
            # Apply transform to the image and label
            img = self.transform(img)

        if self.lbl_transform is not None:
            # Apply target transform to the label
            lbl = self.lbl_transform(lbl)

        if isinstance(img, torch.Tensor):
            img = img.contiguous().clone()

        # Slice lbl if output_size_limit is set
        if self.dset_cfg.output_size_limit > 0 and not (self.skip_output_slicing):
            if lbl.shape[0] > self.dset_cfg.output_size_limit:
                lbl = lbl[:self.dset_cfg.output_size_limit]

        # Load image and labels
        return img, lbl

    def _process_labels(self, raw_labels: dict[str | PTAF_Datakey, Any]) -> Any:
        """
        Placeholder for label processing. Override in subclass.
        """
        return raw_labels

    # DEVNOTE: this method is not up to date
    # TODO reevaluate need and redesign
    @classmethod
    def from_directory(cls,
                       root_dir: str,
                       image_meta_ext: str = '.yml',
                       camera_meta_filename: str = 'camera.yml',
                       transform: Callable[[Any], Any] | None = None,
                       image_backend: Literal['pil', 'cv2'] = 'cv2'
                       ) -> "ImagesLabelsDatasetBase":
        """
        Scan root_dir for image metadata files and load global camera params.
        """
        import glob

        pattern = os.path.join(root_dir,  f"*{image_meta_ext}")
        image_paths = sorted(glob.glob(pattern))
        camera_path = os.path.join(root_dir, camera_meta_filename)

        return cls(image_paths, camera_path, transform, image_backend)

    def get_all_labels_container(self) -> ImagesLabelsContainer:
        """
        Get the labels container for this dataset.

        Returns:
            LabelsContainer: The labels container with the specified data keys.
        """

        # Loop over paths and get labels vectors
        lbl_vector_size, lbl_size_dict = LabelsContainer.get_lbl_1d_vector_size(
            data_keys=self.dset_cfg.lbl_vector_data_keys)

        lbl_array = np.zeros(
            (len(self.dataset_paths_container.lbl_filepaths), lbl_vector_size))

        for id_lbl, lbl_path in enumerate(self.dataset_paths_container.lbl_filepaths):
            print(
                f"Fetching labels from disk: {id_lbl + 1}/{len(self.dataset_paths_container.lbl_filepaths)}", end='\r')
            # Load labels from YAML file
            lbl = LabelsContainer.load_from_yaml(lbl_path)

            # Extract lbl data based on datakeys
            lbl = lbl.get_labels(data_keys=self.dset_cfg.lbl_vector_data_keys)
            lbl_array[id_lbl] = np.array(lbl)

        container = ImagesLabelsContainer(images=np.empty_like((0, 0)),
                                          labels=lbl_array,
                                          labels_datakeys=self.dset_cfg.lbl_vector_data_keys,
                                          labels_sizes=lbl_size_dict)
        return container


class ImagesLabelsCachedDataset(TensorDataset, ImagesLabelsDatasetBase):
    """
    A cached dataset for images and labels, inheriting from both TensorDataset and ImagesLabelsDatasetBase.

    This class allows efficient loading of pre-cached images and labels, supporting optional transformations.
    It expects either an ImagesLabelsContainer or paths to images and labels (not implemented yet).

    Attributes:
        input_scale_factor (float): Factor to normalize image data based on dtype.
        transforms (torch.nn.Module | Compose | None): Optional transformations to apply to images and labels.

    Args:
        images_labels (ImagesLabelsContainer | None): Container holding images and labels as tensors or arrays.
        transforms (torch.nn.Module | Compose | None): Optional transformations to apply to images and labels.
        images_path (str | None): Path to images file (not implemented).
        labels_path (str | None): Path to labels file (not implemented).

    Raises:
        TypeError: If images_labels is not an ImagesLabelsContainer.
        ValueError: If neither images_labels nor both images_path and labels_path are provided.
        NotImplementedError: If loading from paths is attempted.
    """

    def __init__(self, images_labels: ImagesLabelsContainer | None = None,  # type: ignore
                 transforms: Callable[..., Any] | None = None,
                 images_path: str | None = None,
                 labels_path: str | None = None) -> None:

        if not isinstance(images_labels, ImagesLabelsContainer) and images_labels is not None:
            raise TypeError(
                "images_labels must be of type ImagesLabelsContainer or None.")

        # Store input and labels sources
        if images_labels is None and (images_path is None or labels_path is None):
            raise ValueError(
                "Either images_labels container or both images_path and labels_path must be provided.")

        elif not (images_path is None or labels_path is None):
            # Load dataset from paths
            raise NotImplementedError(
                "Loading from paths is not implemented yet.")
            images_labels: ImagesLabelsContainer = self.load_from_paths(
                images_path, labels_path)

        if images_labels is None:
            raise ValueError(
                "images_labels container is None after loading from paths. Something may have gone wrong. Report this issue please.")

        # Initialize X and Y
        images_labels.images = numpy_to_torch(images_labels.images)
        images_labels.labels = numpy_to_torch(images_labels.labels)

        # Determine automatic input_scale_factor based on type.
        # Default is one if cannot be inferred based on type
        self.input_scale_factor = 1.0
        if images_labels.images.max() > 1.0 and images_labels.images.dtype == torch.uint8:
            self.input_scale_factor = 255.0
        elif images_labels.images.max() > 1.0 and images_labels.images.dtype == torch.uint16:
            self.input_scale_factor = 65535.0

        # Unsqueeze images to 4D [B, C, H, W] if 3D [B, H, W]
        if images_labels.images.dim() == 3:
            images_labels.images = images_labels.images.unsqueeze(1)

        # Check batch size (must be identical)
        if images_labels.images.shape[0] != images_labels.labels.shape[0]:
            print('\033[93mWarning: found mismatch of batch size, automatic resolution attempt using the largest dimension between images and labels...\033[0m')

            try:
                images_labels.labels = Align_batch_dim(
                    images_labels.images, images_labels.labels)

            except Exception as err:
                print(
                    f'\033[93mAutomatic alignment failed due to error: {err}. Please check the input dataset.\033[0m')
                raise ValueError(
                    f"Automatic alignment failed due to error {err}. Please check the input dataset.")

        # Initialize base class TensorDataset(X, Y)
        super().__init__(images_labels.images, images_labels.labels)

        # Initialize transform objects
        self.transforms = transforms

    def __getitem__(self, idx):
        # Apply transform to the image and label
        img, lbl = super().__getitem__(idx)

        # Normalize to [0,1] if max > 1 and based on dtype
        img = img.float() / self.input_scale_factor

        if self.transforms is not None:
            return self.transforms(img), self.transforms(lbl)

        return img, lbl

    # Batch fetching
    # def __getitem__(self, index):
    #    # Get data
    #    image = self.images[index, :, :, :] if self.images.dim() == 4 else self.images[index, :, :]
    #    label = self.labels[index, :]
    #    if self.transforms is not None:
    #        image, label = self.transforms(image, label)
    #    return image, label

    def _process_labels(self, raw_labels: dict[str, Any]) -> Any:
        raise NotImplementedError("Method to implement")


class TupledImagesLabelsCachedDataset(ImagesLabelsDatasetBase):
    def __init__(self, tupled_images_labels: TupledImagesLabelsContainer):
        """
        TupledImagesLabelsCachedDataset is a dataset class for cases where each input is a tuple,
        such as (image, vector), paired with corresponding labels.

        Args:
            tupled_images_labels (TupledImagesLabelsContainer): Container holding a tuple of input arrays/tensors and labels.
        """
        if not isinstance(tupled_images_labels, TupledImagesLabelsContainer):
            raise TypeError(
                "tupled_images_labels must be of type TupledImagesLabelsContainer.")

        # Initialize X and Y
        self.input_tuple = tupled_images_labels.input_tuple
        self.labels = tupled_images_labels.labels

        # Verify that the input tuple and labels have the same batch size
        if len(self.input_tuple) < 1:
            raise ValueError("Input tuple must contain at least one element.")

        if self.input_tuple[0].shape[0] != self.labels.shape[0]:
            raise ValueError(
                "Batch size mismatch between input tuple and labels.")

        if len(self.input_tuple) > 1:
            # Verify all elements in the input tuple have the same batch size
            for i in range(1, len(self.input_tuple)):
                if self.input_tuple[i].shape[0] != self.labels.shape[0]:
                    raise ValueError(
                        f"Batch size mismatch between input tuple element {i} and labels.")

    def __getitem__(self, index):
        return self.input_tuple[index], self.labels[index]

    def __len__(self):
        """
        Return the number of samples in the dataset.

        Returns:
            int: Number of samples in the dataset.
        """
        return len(self.labels)

# %% Dataset classes for specialized formats


class ImagesDataset_StandardESA(ImagesLabelsDatasetBase):
    """
    A PyTorch Dataset for loading images with associated scene and camera metadata and labels.
    Scene metadata (Table 1) and labels are loaded per image; camera parameters (Table 2)
    are loaded once at initialization.
    """

    def __init__(
        self,
        image_meta_paths: list[str],
        camera_meta_path: str,
        transform: Callable[[Any], Any] | None = None
    ):
        """
        Args:
            image_meta_paths: list of file paths to image metadata YAML files.
            camera_meta_path: file path to camera parameters YAML file.
            transform: optional callable to apply to PIL Image samples.
        """
        super().__init__()
        self.image_meta_paths = image_meta_paths
        self.camera_params = self._load_yaml(camera_meta_path)
        self.transform = transform

        # Cache for processed labels
        self._label_cache: dict[str, Any] = {}

    def _load_yaml(self, path: str) -> dict[str, Any]:
        """
        Load and return YAML content as dict.
        """
        with open(path, 'r') as f:
            return yaml.safe_load(f) or {}

    def __len__(self) -> int:
        return len(self.image_meta_paths)

    def __getitem__(self, idx: int) -> tuple[dict[str, Any], Any]:
        """
        Return (sample, labels) for training.
        """
        meta_path = self.image_meta_paths[idx]
        sample = self.load_single(meta_path)
        labels = self.load_labels(meta_path)
        return sample, labels

    def load_single(self, image_meta_path: str) -> dict[str, Any]:
        """
        Load image, scene metadata, and camera parameters for one sample.
        """
        from PIL import Image

        scene_meta = self._load_yaml(image_meta_path)
        img_filename = scene_meta.get('image')

        if img_filename is None:
            raise KeyError(f"'image' key not found in {image_meta_path}")
        img_path = os.path.join(os.path.dirname(image_meta_path), img_filename)

        image = Image.open(img_path)

        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'scene_metadata': scene_meta,
            'camera_parameters': self.camera_params
        }

    def _process_labels(self, raw_labels: dict[str, Any]) -> Any:
        """
        Placeholder for label processing. Override in subclass.
        """
        return raw_labels


def Fit_scaler(
    data_matrix: np.ndarray | torch.Tensor, normalization_type: NormalizationType,
) -> "StandardScaler | MinMaxScaler":
    """Fit a scikit-learn scaler on training rows for reuse on other splits.

    Args:
        data_matrix: Training data with shape (samples, features).
        normalization_type: Choose ZSCORE for standardization or MINMAX for a unit range.

    Returns:
        A fitted StandardScaler or MinMaxScaler.

    Raises:
        ValueError: The matrix is not two-dimensional or the mode does not fit statistics.
    """
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    # Keep samples on axis zero even for a short training set with many features.
    data_ = torch_to_numpy(data_matrix)
    if data_.ndim != 2:
        raise ValueError("data_matrix must have shape (samples, features).")
    if normalization_type is NormalizationType.ZSCORE:
        return StandardScaler().fit(data_)
    if normalization_type is NormalizationType.MINMAX:
        return MinMaxScaler(feature_range=(0, 1)).fit(data_)
    raise ValueError("Fit feature statistics with NormalizationType.ZSCORE or MINMAX.")


def NormalizeDataMatrix(
    data_matrix: np.ndarray | torch.Tensor,
    normalization_type: NormalizationType,
    params: dict[str, Any] | None = None,
) -> "tuple[np.ndarray | torch.Tensor, StandardScaler | MinMaxScaler | None]":
    """Normalize training columns or convert selected pixel coordinates to fractions.

    Args:
        data_matrix: Training observations in rows, with one column per feature.
        normalization_type: Z-score, min-max, coordinate scaling or no normalization.
        params: For RESOLUTION, supply resx, resy and normalization_indices in x, y order.

    Returns:
        The normalized matrix in the input container type, and the fitted scikit-learn
        scaler for ZSCORE or MINMAX. Resolution scaling returns just the two columns.

    Raises:
        TypeError: The matrix is neither an array nor a tensor.
        ValueError: The method, input shape or resolution settings are invalid.
    """
    if not isinstance(data_matrix, (torch.Tensor, np.ndarray)):
        raise TypeError("data_matrix must be a NumPy array or a torch tensor.")
    if normalization_type is NormalizationType.NONE:
        return (data_matrix.clone() if isinstance(data_matrix, torch.Tensor) else data_matrix.copy()), None

    # Use one fitted scaler for all data-dependent transformations.
    data_ = torch_to_numpy(data_matrix)
    scaler_ = None
    if normalization_type is NormalizationType.RESOLUTION:
        if params is None or not {"resx", "resy", "normalization_indices"} <= params.keys():
            raise ValueError("RESOLUTION requires resx, resy and normalization_indices.")
        indices_ = params["normalization_indices"]
        size_ = np.asarray([params["resx"], params["resy"]])
        if len(indices_) != 2 or not np.isfinite(size_).all() or (size_ <= 0).any():
            raise ValueError("Supply two column indices and positive, finite image sizes.")
        result_ = data_[:, indices_] / size_
    else:
        scaler_ = Fit_scaler(data_, normalization_type)
        result_ = scaler_.transform(data_)

    # Keep the caller's device and floating-point precision after the CPU transform.
    if isinstance(data_matrix, torch.Tensor):
        dtype_ = data_matrix.dtype if data_matrix.is_floating_point() else None
        return torch.as_tensor(result_, device=data_matrix.device, dtype=dtype_), scaler_
    return result_, scaler_
