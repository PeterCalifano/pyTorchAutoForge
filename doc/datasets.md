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

Output, without the progress messages that the dataset and `DataloaderIndex` also print:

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
- `image_backend` is `"cv2"` (default) or `"pil"`. The PIL backend works only with `convert_rgb_to_grayscale=True`.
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

- `DataloaderIndex(train_loader, valid_loader)` stores both loaders. `testLoader` adds an optional test loader.
- `DataloaderIndex(train_loader)` splits the dataset of `train_loader` with `split_ratio` (default 0.8) and
  `split_seed` (default 42). It builds new loaders with the batch size and number of workers of `train_loader`.
- `split_ratio=(train, valid, test)` also builds a test loader.

`getTrainLoader()` and `getValidationLoader()` return the loaders. The test loader is the attribute
`testingDataLoader`, which is `None` without a test split.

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
    target_indices=(1,),  # index 1 of the centre of figure: y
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

{py:class}`~pyTorchAutoForge.datasets.ImagesAugmentation.ImageAugmentationsHelper` applies kornia augmentations to
a batch of images and moves the keypoints with the image. It takes an
{py:class}`~pyTorchAutoForge.datasets.ImagesAugmentation.AugmentationConfig`:

- `input_data_keys` lists the kornia `DataKey` of each input, for example `[DataKey.IMAGE, DataKey.KEYPOINTS]`. Call
  the helper with the inputs in this order.
- The second input holds keypoints with shape `[B, 2]` or `[B, N, 2]`. Columns after the first two are returned
  unchanged, so a label row `[x, y, range]` works.
- Images are tensors with shape `[B, C, H, W]` and values in `[0, 1]`. A tensor whose last dimension is 1 or 3 is
  read as `[B, H, W, C]`. The output images are clipped to `[0, 1]`.
- Every augmentation has a probability, and all probabilities default to 0: `rotation_aug_prob`,
  `shift_aug_prob`, `hflip_prob`, `vflip_prob`, `gaussian_noise_aug_prob`, `poisson_shot_noise_aug_prob`,
  `gaussian_blur_aug_prob`, `brightness_aug_prob`, `contrast_aug_prob` and `softbinarize_aug_prob`. Other fields set
  their ranges, for example `rotation_angle` and `max_shift_img_fraction`.
- `return_transform_metadata=True` also returns a `GeometricTransformMetadata` with the 3x3 transform matrix of each
  sample. Use it to update labels that are not keypoints, such as a direction angle.

The helper does not support NumPy images or batches without keypoints.

## Image and vector augmentations together

{py:class}`~pyTorchAutoForge.datasets.AugmentationsManager.AugmentationsManager` applies the image augmentations
first, then the vector errors. The image helper receives the first inputs, one per entry of `input_data_keys`. The
vector helper adds its errors to the input at `target_input_index` (default 1). The manager returns the inputs in
the same order.

This example flips the images horizontally, which moves the x coordinate of the centre of figure, and adds 10 to the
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
            input_data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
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
