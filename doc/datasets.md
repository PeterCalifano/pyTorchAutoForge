# Datasets

{py:mod}`pyTorchAutoForge.datasets` reads images and their labels from disk, splits them into training and
validation loaders, and augments batches. Labels are YAML files. The keys in
{py:class}`~pyTorchAutoForge.datasets.LabelsClasses.PTAF_Datakey` select which label values form the label vector
of each sample.

## Example

This example writes a dataset of 8 images and labels, reads it back, and splits it into a training and a validation
loader.

```python
import tempfile
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import DataLoader

from pyTorchAutoForge.datasets import (
    DataloaderIndex,
    ImagesDatasetConfig,
    ImagesLabelsDatasetBase,
    LabelsContainer,
)

# Write 8 samples: <root>/demo/images/000000.png and
# <root>/demo/labels/000000.yml, and so on
root_ = Path(tempfile.mkdtemp())
(root_ / "demo" / "images").mkdir(parents=True)
(root_ / "demo" / "labels").mkdir(parents=True)

for id_ in range(8):
    cv2.imwrite(
        str(root_ / "demo" / "images" / f"{id_:06d}.png"),
        np.full((16, 16), 20 * id_, dtype=np.uint8),
    )

    labels_ = LabelsContainer()
    labels_.geometric.centre_of_figure = (8.0, 8.0)
    labels_.geometric.distance_to_obj_centre = 100.0 * id_
    labels_.save_to_yaml(str(root_ / "demo" / "labels" / f"{id_:06d}.yml"))

# Each sample is an image tensor and a label vector [x, y, range]
dataset_ = ImagesLabelsDatasetBase(
    ImagesDatasetConfig(
        dataset_names_list="demo",
        datasets_root_folder=root_,
        lbl_vector_data_keys=("centre_of_figure", "range_to_com"),
    )
)
image_, label_ = dataset_[3]
print(
    len(dataset_),
    tuple(image_.shape),
    round(image_.max().item(), 3),
    label_.tolist(),
)

# Without a validation loader, DataloaderIndex splits the dataset:
# 75 % for training, 25 % for validation
loaders_ = DataloaderIndex(DataLoader(dataset_, batch_size=4), split_ratio=0.75)
print(
    len(loaders_.getTrainLoader().dataset),
    len(loaders_.getValidationLoader().dataset),
)
```

The example prints these values after indexing the images.

```text
8 (1, 16, 16) 0.235 [8.0, 8.0, 300.0]
6 2
```

## Image datasets on disk

{py:class}`~pyTorchAutoForge.datasets.DatasetClasses.ImagesLabelsDatasetBase` reads datasets with this layout:

```text
<datasets_root_folder>/
    <dataset_name>/
        images/    000000.png, 000001.png, ...
                   (png, jpg, jpeg, bmp, tif or tiff)
        labels/    000000.yml, 000001.yml, ...
                   (yml or yaml, same file name as the image)
```

{py:class}`~pyTorchAutoForge.datasets.DatasetClasses.ImagesDatasetConfig` describes what to read:

- `dataset_names_list` and `datasets_root_folder` take one value or a list. The dataset looks for each dataset
  name in the root folders, in order.
- `lbl_vector_data_keys` lists the label keys, as `PTAF_Datakey` values or names. The label vector of a sample
  contains their values in this order.
- `samples_limit_per_dataset` keeps at most this many samples of each dataset. The default `-1` keeps all.
- `image_backend` is `"cv2"` (default) or `"pil"`. Pillow expands palettes to RGB or RGBA
  and decodes bilevel images to 0 and 255. Set `convert_rgb_to_grayscale=True` for one
  luminance channel. Single-channel 16-bit images retain their precision.
- `intensity_scaling_mode="dtype"` (default) divides 8-bit images by 255 and 16-bit images by 65535. `"none"` keeps
  the values, and `"custom"` multiplies them by `intensity_scale_value`.

`dataset[i]` returns a float image tensor with shape `[C, H, W]` and a label tensor of type `lbl_dtype` (default
`torch.float32`). The `transform` and `lbl_transform` arguments of the dataset apply a module to the image and to
the label.

To drop samples while reading the paths, pass a
{py:class}`~pyTorchAutoForge.datasets.DatasetClasses.SamplesSelectionCriteria` as `selection_criteria`. It filters
by `max_apparent_size`, `min_bbox_width_height` and `min_Q75_intensity`. The intensity filter needs OpenCV.

{py:class}`~pyTorchAutoForge.datasets.DatasetClasses.ImagesLabelsCachedDataset` holds images and labels that are
already in memory, in an `ImagesLabelsContainer(images, labels)`. It divides 8-bit images by 255 and 16-bit images
by 65535 when it returns a sample.

## Training and validation loaders

{py:class}`~pyTorchAutoForge.datasets.DataloaderIndex.DataloaderIndex` holds the loaders that the training manager
uses.

- `DataloaderIndex(train_loader, val_loader)` stores both loaders. `test_loader` adds an optional test loader.
- `DataloaderIndex(train_loader, split_ratio=0.8, split_seed=33)` partitions a map-style dataset
  reproducibly. Ten samples give eight for training and two for validation.
- `split_ratio=(0.6, 0.3, 0.1)` gives six training, three validation and one test sample out of ten.
  Training and test counts are rounded down from the decimal fractions. For example,
  `(0.57, 0.14, 0.29)` gives exactly 57, 14 and 29 samples out of 100.


Splitting keeps the training loader's batch size, collate function, worker setup and pinning.
It preserves ordinary random or sequential training order and `drop_last` for training.
Validation and test use the split order and keep partial batches. For custom samplers,
batch samplers or iterable datasets, supply the validation loader explicitly.

`getTrainLoader()` and `getValidationLoader()` return the loaders. The test loader is the attribute
`test_loader`, which is `None` without a test split.

## Labels

{py:class}`~pyTorchAutoForge.datasets.LabelsClasses.LabelsContainer` holds the labels of one sample in three
groups: `geometric`, `auxiliary` and `kpts_heatmaps`. Each field has a YAML key, for example `centre_of_figure` is
stored as `dCentreOfFigure`.

```python
import tempfile
from pathlib import Path

from pyTorchAutoForge.datasets import LabelsContainer, Parse_ptaf_datakeys

label_file_ = Path(tempfile.mkdtemp()) / "000001.yml"
label_file_.write_text("""
geometric:
  dCentreOfFigure: [510.25, 380.5]
  dDistanceToObjCentre: 1250000
  dBoundBoxCoordinates: [433.0, 501.0, 145.0, 170.0]
  charBBoxCoordsOrder: xywh
auxiliary:
  dPhaseAngleInDeg: 73.5
""")

labels_ = LabelsContainer.load_from_yaml(label_file_)
keys_ = Parse_ptaf_datakeys(
    ["centre_of_figure", "range_to_com", "bbox_xywh", "phase_angle"]
)
print(labels_.get_labels(keys_).tolist())
```

Output:

```text
[510.25, 380.5, 1250000.0, 433.0, 501.0, 145.0, 170.0, 73.5]
```

Fields that the file does not contain keep their default values. A file with none of the fields raises
`ValueError`. `save_to_yaml(path)` writes the container back to a file.

`get_labels(keys)` concatenates the values of the keys into one NumPy vector. `Parse_ptaf_datakeys` converts names
to keys; the names are not case sensitive. These keys have a label field:

| `PTAF_Datakey` | Size | YAML key |
| --- | --- | --- |
| `CENTRE_OF_FIGURE` | 2 | `geometric.dCentreOfFigure` |
| `RANGE_TO_COM` | 1 | `geometric.dDistanceToObjCentre` |
| `BBOX_XYWH`, `BBOX_XYXY`, `BBOX` | 4 | `geometric.dBoundBoxCoordinates` |
| `REFERENCE_SIZE` | 1 | `geometric.dObjectReferenceSize` |
| `APPARENT_SIZE` | 1 | `geometric.dObjApparentSizeInPix` |
| `PHASE_ANGLE` | 1 | `auxiliary.dPhaseAngleInDeg` |
| `SUN_DIRECTION_ANGLE_FROM_X` | 1 | `auxiliary.dLightDirectionRadAngleFromX` |

`BBOX_XYWH` and `BBOX_XYXY` check that `geometric.charBBoxCoordsOrder` is `xywh` or `xyxy`. `BBOX` does not check
it.

### Read labels without PyTorch

`LabelsContainer` needs only NumPy and PyYAML. A target such as a Jetson can read label files without PyTorch,
kornia or scikit-learn. A normal installation still installs them. To leave them out, install the package without
its dependencies from the root of the repository:

```bash
pip install numpy pyyaml
pip install --no-deps .
```

The other names of the package then raise `ImportError` for the first missing package.

## Vector error models

The error models add random errors to label vectors, for example to simulate measurement noise on a network input.
Each vector follows a layout given by a list of keys.

- {py:class}`~pyTorchAutoForge.datasets.vector_error_models.VectorErrorsBaseClasses.Vector1dErrorModel` draws an
  error from one distribution. `target_keys` selects the keys it changes. `target_indices` selects elements inside
  those keys, or inside the whole vector if `target_keys` is not set.
- {py:class}`~pyTorchAutoForge.datasets.vector_error_models.VectorErrorsBaseClasses.Vector1dErrorStackModel`
  applies several models to vectors with a given layout. Errors on the same element add up.
- {py:class}`~pyTorchAutoForge.datasets.vector_error_models.VectorErrorsBaseClasses.Vector1dAugmentationHelper` is
  the `torch.nn.Module` version of the stack. It also accepts NumPy arrays and returns NumPy arrays for them.

| `DistributionType` | Parameters |
| --- | --- |
| `GAUSSIAN` | `GaussianParams(mean, std)` |
| `UNIFORM` | `UniformParams(low, high)` |
| `POISSON` | `PoissonParams(rate)` |
| `NEG_EXPONENTIAL` | `NegExponentialParams(rate)`: values are zero or negative, with mean `-1/rate` |

Each parameter is a number, or an array with one value per targeted element.

```python
import torch

from pyTorchAutoForge.datasets import (
    DistributionType,
    PTAF_Datakey,
    UniformParams,
    Vector1dErrorModel,
    Vector1dErrorStackModel,
)

# Layout of each vector: [x, y, range]
keys_ = (PTAF_Datakey.CENTRE_OF_FIGURE, PTAF_Datakey.RANGE_TO_COM)

# Low and high are equal, so each error is a fixed bias and the output is
# predictable
y_bias_ = Vector1dErrorModel(
    variable_name="y_bias",
    shape=(1,),
    error_type=DistributionType.UNIFORM,
    parameters=UniformParams(low=0.5, high=0.5),
    target_keys=(PTAF_Datakey.CENTRE_OF_FIGURE,),
    target_indices=(1,),  # index 1 of the center of figure: y
)
range_bias_ = Vector1dErrorModel(
    variable_name="range_bias",
    shape=(1,),
    error_type=DistributionType.UNIFORM,
    parameters=UniformParams(low=-10.0, high=-10.0),
    target_keys=(PTAF_Datakey.RANGE_TO_COM,),
)
error_stack_ = Vector1dErrorStackModel(
    keys=keys_,
    error_models=(y_bias_, range_bias_),
)

values_ = torch.tensor([[100.0, 50.0, 1000.0], [80.0, 40.0, 2000.0]])
perturbed_, error_ = error_stack_.apply(values_, return_error=True)
print(perturbed_.tolist())
print(error_.tolist())
```

Output:

```text
[[100.0, 50.5, 990.0], [80.0, 40.5, 1990.0]]
[[0.0, 0.5, -10.0], [0.0, 0.5, -10.0]]
```

The stack draws one value for each targeted element. It uses `shape` only when you call `Vector1dErrorModel.sample()`
without a shape.

## Image augmentations

{py:class}`~pyTorchAutoForge.datasets.ImagesAugmentation.ImageAugmentationsHelper`
applies a Kornia pipeline to one image batch. Set `data_keys` on
{py:class}`~pyTorchAutoForge.datasets.ImagesAugmentation.AugmentationConfig` and
pass the matching inputs in that order. Put the reference image first. Use
`[DataKey.IMAGE]` for classification, `[DataKey.IMAGE, DataKey.MASK]` for
segmentation and `[DataKey.IMAGE, DataKey.KEYPOINTS]` for localization.
Paired images and masks must have the same height and width. A mask keeps
its `[B, H, W]`, `[B, C, H, W]` or `[B, H, W, C]` layout. The mask uses nearest
neighbor interpolation on the image grid. Intensity effects apply only to images.
Keypoints have shape
`[B, 2]` or `[B, N, 2]`. The transform moves the first two coordinates and
preserves additional columns such as range.

Set `is_torch_layout=True` for channels first and `False` for channels last.
When `is_torch_layout` is `None`, a last dimension of 1 or 3 means channels last. For a batch
of grayscale images use `[B, 1, H, W]` or `[B, H, W, 1]`. Every target requires
one row per image, even with no transforms enabled. Image outputs are BCHW for
tensors and BHWC for NumPy arrays. For raw unsigned integer images
set `is_normalized=False` and `enable_auto_input_normalization=True`. For
floats in [0, 1], set `is_normalized=True`. An `input_normalization_factor`
of 255 then applies the effects in 8-bit intensity units. The helper clips
returned images to [0, 1] and respects the caller's gradient context.
For separate normalization, `ImageNormalization(torch.uint8)` divides by 255 even
if the sensor returns floating-point counts. Pass `ImageNormalizationCoeff.SOURCE`
from `pyTorchAutoForge.datasets.ImagesAugmentation` to read each image's own dtype.

1. Flip, then rotate and translate in one affine warp. `rotation_aug_prob`
   and `translate_prob` apply independently. A bright run along an edge
   restricts movement to that edge.
2. Apply brightness, contrast and soft binarization. The latter compares
   luminance to a per-image threshold. It repeats the monochrome result on
   all input channels. Black images stay black.
3. Apply optical blur.
4. Sample Poisson counts at the nonnegative intensity and add Gaussian noise.

Set `random_apply_photometric=True` to sample groups from steps 2 to 4.
`random_apply_minmax=(1, 2)` selects one or two active groups and preserves their
order. Use `-1` for the maximum to include all available groups in the range.
Each operation still has its own probability. Geometry always follows its own
probabilities. `same_on_batch=True` shares the Kornia transform draw across images.

With `check_bright_pixels=True`, `min_num_bright_pixels` sets how many
bright pixels an image needs, both before Gaussian noise is added and in the
result. The count is over spatial locations, so a white RGB pixel counts once.
Each check uses its own brightness threshold:

| Check | Threshold in 8-bit counts |
| --- | --- |
| Result after all effects | 1 |
| Bright pixels along a border, which limit the shift | 2 |
| Image before Gaussian read noise | 5 |

For normalized input one count is 1/255 of full scale, also when the effects run
in [0, 1]. If no pixel of an image exceeds the read noise threshold, the check
before read noise uses five percent of that image's peak instead. Other images
never change this decision. For Gaussian noise, `same_on_batch` shares the
sampled standard deviation. Each image still gets its own pixel noise.

Use `return_transform_metadata=True` to get the 3 by 3 matrix for every
returned image. When batch validation restores an original image it also restores
the original keypoints and an identity matrix. With `on_invalid_image="discard"`,
`kept_indices` gives the retained input rows when any images were removed.
Separate labels and vectors must have one row per input image under `"discard"`.
The manager selects the same rows for them. The metadata reports `input_batch_size`
before selection and `batch_size` afterwards. Use `"resample"` to retry only invalid
rows up to `max_invalid_resample_attempts`. Failure to obtain a valid image raises
`RuntimeError`. The `"original"` option restores an image without spending a retry.

## Image and vector augmentations together

{py:class}`~pyTorchAutoForge.datasets.AugmentationsManager.AugmentationsManager` applies the image augmentations
first, then the vector errors. The image helper receives the first inputs, one per entry of `data_keys`. The
vector helper adds its errors to the input at `target_input_index` (default 1). The manager returns the inputs in
the same order.

To scale a paired target, set `target_scale` and `datakey_to_scale=DataKey.KEYPOINTS`.
The helper divides the keypoints after geometry changes and before any vector errors.
Divisors must broadcast without changing the target shape. A float64 divisor from
NumPy leaves float32 targets in float32 for the loss.
When you pass the helper or manager to `TrainingStep.paired`, validation without augmentation
still uses the same units. If you also supply a target scale to the trainer, it must agree.
Use `return_metadata=False` for the two-tensor interface. The vector helper adds its errors
out of place, so the input stays unchanged. Set `return_error=True`
on the vector configuration to return both the result and the error when calling that helper
directly. A `return_error` argument of the call takes precedence over the configuration.

This example flips the images horizontally, which moves the x coordinate of the center of figure, and adds 10 to the
range:

```python
import torch
from kornia.constants import DataKey

from pyTorchAutoForge.datasets import (
    AugmentationConfig,
    AugmentationsManager,
    AugsManagerConfig,
    DistributionType,
    PTAF_Datakey,
    UniformParams,
    Vector1dAugmentationConfig,
    Vector1dErrorModel,
)

range_bias_ = Vector1dErrorModel(
    variable_name="range_bias",
    shape=(1,),
    error_type=DistributionType.UNIFORM,
    parameters=UniformParams(low=10.0, high=10.0),
    target_keys=(PTAF_Datakey.RANGE_TO_COM,),
)

manager_ = AugmentationsManager(
    AugsManagerConfig(
        images_helper_config=AugmentationConfig(
            data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
            hflip_prob=1.0,
        ),
        vector_helper_config=Vector1dAugmentationConfig(
            keys=(PTAF_Datakey.CENTRE_OF_FIGURE, PTAF_Datakey.RANGE_TO_COM),
            error_models=(range_bias_,),
            target_input_index=1,
        ),
    )
)

# Two 8x8 images, and one label row [x, y, range] per image
images_ = torch.zeros(2, 1, 8, 8)
labels_ = torch.tensor([[1.0, 2.0, 1000.0], [3.0, 4.0, 2000.0]])

augmented_images_, augmented_labels_ = manager_(images_, labels_)
print(tuple(augmented_images_.shape))
print(augmented_labels_.tolist())
```

Output:

```text
(2, 1, 8, 8)
[[6.0, 2.0, 1010.0], [4.0, 4.0, 2010.0]]
```

The flip maps x to `7 - x` on an image 8 pixels wide. `return_metadata=True` also returns an
`AugmentationManagerMetadata` with the image transforms and the vector error of the batch.

The manager augments in evaluation mode too. Do not call it on validation or test batches that must stay unchanged.

## API reference

- {py:mod}`pyTorchAutoForge.datasets.DatasetClasses`: dataset configurations, datasets read from disk or memory,
  sample selection and `NormalizeDataMatrix`.
- {py:mod}`pyTorchAutoForge.datasets.DataloaderIndex`: training, validation and test loaders.
- {py:mod}`pyTorchAutoForge.datasets.LabelsClasses`: label containers and `PTAF_Datakey`.
- {py:mod}`pyTorchAutoForge.datasets.vector_error_models.VectorErrorsBaseClasses`: vector error models.
- {py:mod}`pyTorchAutoForge.datasets.ImagesAugmentation`: image augmentations.
- {py:mod}`pyTorchAutoForge.datasets.AugmentationsManager`: image and vector augmentations together.
