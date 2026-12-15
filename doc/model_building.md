# Model building

{py:mod}`pyTorchAutoForge.model_building` builds PyTorch models from configuration dataclasses. It contains
convolutional and fully connected blocks, template networks made of those blocks, regression heads, backbones with
input adapters, and pooling layers that export to ONNX. Every model is a `torch.nn.Module`, so you can combine it with
plain PyTorch layers.

## Example

This model has two convolutional blocks and a linear layer with 8 outputs. Two heads read those 8 features and
predict 2 and 1 values.

```python
import torch

from pyTorchAutoForge.model_building import (
    MultiHeadRegressor,
    TemplateConvNet2d,
    TemplateConvNet2dConfig,
)

torch.manual_seed(0)

# Each block: 3x3 convolution, ReLU, 2x2 max pooling.
# Then global average pooling and a linear layer.
feature_model_ = TemplateConvNet2d(
    TemplateConvNet2dConfig(
        in_channels=1,
        kernel_sizes=[3, 3],
        out_channels_sizes=[8, 16],
        pool_kernel_sizes=2,
        activ_type="relu",
        head_out_features=8,
    )
)
heads_ = MultiHeadRegressor(
    torch.nn.ModuleList([torch.nn.Linear(8, 2), torch.nn.Linear(8, 1)])
)

images_ = torch.rand(4, 1, 32, 32)
features_, _ = feature_model_(images_)
predictions_ = heads_(features_)

print(tuple(features_.shape))
print(tuple(predictions_.shape))
```

Output:

```text
(4, 8)
(4, 3)
```

`TemplateConvNet2d` returns a pair: the output and a list of the feature maps of each block. The list is empty
unless `save_intermediate_features=True`. PyTorch 2.7's legacy ONNX exporter cannot serialize
the empty list. Use the Dynamo exporter with opset 18, or return only `model(x)[0]` from
a module for legacy export. Export with intermediate features enabled if you need those maps.

## Blocks

A block is one layer with its activation, regularization and pooling. The template networks below are stacks of
blocks.

- `ConvolutionalBlock1d`, `ConvolutionalBlock2d` and `ConvolutionalBlock3d` apply a convolution, the activation, the
  regularization layer and the pooling layer, in this order.
- `FullyConnectedBlock`, in `pyTorchAutoForge.model_building.fullyConnectedBlocks`, applies a linear layer, the
  activation and the regularization layer.

Blocks and template configurations select layers by name:

| Argument | Values |
| --- | --- |
| `activ_type` | `"prelu"`, `"leakyrelu"`, `"relu"`, `"relu6"`, `"hardswish"`, `"elu"`, `"selu"`, `"gelu"`, `"swish"`, `"softplus"`, `"sigmoid"`, `"tanh"`, `"none"` |
| `regularizer_type` | `"dropout"`, `"batchnorm"`, `"groupnorm"`, `"layernorm"`, `"instancenorm"`, `"none"` |
| `regularizer_param` | dropout probability, or number of groups for `"groupnorm"` |
| `pool_type` | `"MaxPool2d"`, `"AvgPool2d"`, `"AdaptiveMaxPool2d"`, `"AdaptiveAvgPool2d"`, `"none"`, and the 1d and 3d versions |
| `init_method` | `"xavier_uniform"`, `"kaiming_uniform"`, `"xavier_normal"`, `"kaiming_normal"`, `"orthogonal"`, `"identity"`, `"zero"`, `"default"` |

With `activ_type="prelu"`, `prelu_params="unique"` learns one slope and `"all"` learns one slope per channel.

LayerNorm normalizes the channels at each spatial location of a convolution and
the feature vector of each linear output. InstanceNorm requires spatial axes.
For a `FullyConnectedResidualStack` pair each input skip with a distinct
output index. The skip bypasses all hidden layers, even a narrower bottleneck.

## Template networks

Each template network takes one configuration dataclass.

- {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateConvNet2d` with
  {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateConvNet2dConfig` builds one
  `ConvolutionalBlock2d` per entry of `kernel_sizes` and `out_channels_sizes`. `pool_kernel_sizes` is a list with
  one entry per block, or one integer for all blocks. Omit it for `pool_type="none"`.
  For adaptive pooling each size is the desired output resolution. Both convolutional templates
  pass `conv_stride`, `conv_padding`, `conv_dilation` and `regularizer_type` to every block.
  If `head_out_features` is set, global average pooling and a linear layer follow
  the blocks. Set `head_channels` to project the final channel count with a
  1 by 1 convolution before pooling. For example, an 8 to 16 projection feeds 16 values
  per image to the linear layer.
- {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateFullyConnectedNet` with
  {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateFullyConnectedNetConfig` builds one
  `FullyConnectedBlock` per entry of `out_channels_sizes`, then a linear output layer of size `out_features`
  without activation. If `out_features` is not set, it takes the last entry of `out_channels_sizes` and prints a
  warning. For a single linear layer supply `out_channels_sizes=[]` and an explicit
  `out_features`. A pair `(x, skip)` joins the features of corresponding samples.
  Set `in_features` to the sum of both widths and keep the batch sizes equal.
- {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateConvNetFeatureFuser2d` is a convolutional
  network that takes `(x, skips)`. Supply one skip per block. Only the distinct zero-based
  indices in `fusion_block_indices` merge a map. The fusion is `"feature_add"`,
  `"channel_concat"`, `"multihead_attention"` or `"identity"`.
  Set `skip_channels` to the input width of each skip. Attention uses that
  width for keys and values and the main width for queries. The number of heads
  must divide the main width. To use the block directly, call `FeatureMapFuser`
  from `pyTorchAutoForge.model_building.convolutionalBlocks` or call `build()` on a
  `FeatureMapFuserConfig`. Its `mode` field sets the resize mode, for example `mode="nearest"`.
  Resizing preserves vector, image and volume ranks.

The configurations default to `activ_type="prelu"` and `init_method="default"`. For `"relu"`, `"relu6"`,
`"leakyrelu"`, `"prelu"`, `"elu"` and `"selu"`, `"default"` becomes `"kaiming_normal"`. Other activations, such
as `"gelu"`, keep `"default"`.

`TemplateFullyConnectedNet.build_mc_dropout(cfg)` wraps the network in
{py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.MonteCarloDropout` for Monte Carlo
dropout. Choose `regularizer_type="dropout"`, `regularizer_param > 0` and
`mc_dropout_samples > 1` to sample several predictions. Training runs the model once
and respects frozen layers. During evaluation the module temporarily activates only
registered dropout modules, leaving BatchNorm in evaluation mode. The result is the mean
over the predictions for each input. `get_last_stats()` returns the detached mean, median
and sample variance. One prediction gives zero variance. Set `enabled = False` on the module
to run normal evaluation or export a deterministic model.

Template networks inherit the display name from `AutoForgeModule`. Use `SaveModel` and
`LoadModel` in `pyTorchAutoForge.api.torch` to save or restore weights.

## Heads

{py:class}`~pyTorchAutoForge.model_building.ModelAutoBuilder.MultiHeadRegressor` runs every head on the same input.
With the default `output_mode=EnumMultiHeadOutMode.Concatenate` it concatenates the outputs along dimension 1. With
`EnumMultiHeadOutMode.Append` it returns the list of outputs. `Sum` and `Average` raise `NotImplementedError`.

{py:class}`~pyTorchAutoForge.model_building.ModelAutoBuilder.CascadedHeadRegressor` runs the heads in order. Each
head receives the input concatenated with the outputs of all previous heads.

Import `EnumMultiHeadOutMode` and `CascadedHeadRegressor` from `pyTorchAutoForge.model_building.ModelAutoBuilder`.

`ModelAssembler(device, *modules)` uses `nn.Sequential` to run the supplied modules in order.
It names them by class and position so a training stage can select, for example, `Linear_2.*`.
Slices retain the original names. Insertion, deletion and replacement assign names from
the edited order. Finish those edits before saving checkpoints or selecting layers.
Choose the device before building the optimizer. For a list of parallel predictions, use
`MultiHeadRegressor` with `EnumMultiHeadOutMode.Append` as one stage of the sequence.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from torch import nn
from pyTorchAutoForge.api.torch import LoadModel, SaveModel
from pyTorchAutoForge.model_building import ModelAssembler

model_ = ModelAssembler("cpu", nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 1))
encoder_ = model_[:2]
with TemporaryDirectory() as run_:
    head_ = model_.get_submodule("Linear_2")
    path_ = SaveModel(head_, Path(run_) / "head.pth")
    restored_ = LoadModel(nn.Linear(4, 1), path_)
    print(list(encoder_.state_dict()), tuple(restored_.weight.shape))
    # ['Linear_0.weight', 'Linear_0.bias'] (1, 4)
```

## Backbones and input adapters

{py:func}`~pyTorchAutoForge.model_building.backbones.base_backbones.BackboneFactory` builds an `nn.Sequential` of an
optional input adapter followed by a feature extractor. The adapter converts the input to the resolution and number
of channels that the feature extractor expects. An explicit `EfficientNetConfig.device` applies
to the adapter, the selected features and the classifier. With `device=None`, the layers stay on
their construction device until you move the model, for example when starting a training plan.

```python
import torch

from pyTorchAutoForge.model_building import (
    BackboneConfig,
    BackboneFactory,
    EfficientNetConfig,
    ResizeAdapterConfig,
)

model_ = BackboneFactory(
    BackboneConfig(
        # EfficientNet-B0 without pretrained weights, with a linear layer to
        # 6 outputs
        feature_extractor_cfg=EfficientNetConfig(
            model_name="b0",
            input_resolution=(64, 64),
            pretrained=False,
            output_size=6,
            device="cpu",
        ),
        # Resize grayscale images to 64x64 and copy the channel 3 times
        adapter_cfg=ResizeAdapterConfig(
            output_size=(64, 64),
            channel_sizes=(1, 3),
            mode="bilinear",
        ),
    )
).eval()

with torch.no_grad():
    output_ = model_(torch.rand(2, 1, 100, 120))

print([type(module_).__name__ for module_ in model_])
print(tuple(output_.shape))
```

Output:

```text
['ResizeCopyChannelsAdapter', 'EfficientNetBackbone']
(2, 6)
```

`BackboneConfig` checks that the adapter output matches the feature extractor: the last entry of
`channel_sizes` must equal `input_channels` (3 for EfficientNet), and `output_size` must equal `input_resolution`.

{py:class}`~pyTorchAutoForge.model_building.backbones.base_backbones.EfficientNetConfig` options:

- Choose `"b0"`, `"b1"`, `"b2"`, `"b3"`, `"b4"` or `"b6"` for `model_name`.
  With `pretrained=True`, torchvision loads ImageNet V1 weights on first use.
- To extract a spatial feature map set `output_type="last"`, `remove_classifier=True`,
  `remove_gap_layer=True` and `output_size=None`. A B0 input of shape `(1, 3, 64, 96)`
  then gives `(1, 1280, 2, 3)`. Keeping global average pooling gives `(1, 1280, 1, 1)`.
- With pooling enabled, set `remove_classifier=False` to retain the original classifier,
  or set `remove_classifier=True` and `output_size` to project the pooled features.
- `output_type="spill_features"` and `"spatial_features"` return the stages in order,
  including any pooling and classifier outputs. In `feature_tapping_output_resolution_channels`
  set a stage entry such as `{"2": {"resolution": (2, 3), "channels": 1}}` for coordinates.
  Include `linear_output_size` in each entry for a vector output. Pass an empty mapping
  to return all the stages unchanged. Channel counts come from the selected model.
- Spatial outputs contain one `(x, y)` pair per projected channel. A map index `(x, y)`
  scales by image width over map width and image height over map height. The origin
  stays at the first pixel. A uniform 2 by 3 map in a 64 by 144 image gives `(48, 16)`
  before division by `expectation_normalization_factor`.

Use `InputAdapterFactory` with the corresponding configuration. Image adapters
take tensors in batch, channel, height, width order. For tabular features, build
a scaler directly from `pyTorchAutoForge.model_building.backbones.input_adapters`.

- `ScalerAdapter` (`ScalerAdapterConfig`) applies fixed scale and bias vectors, learns
  a `BatchNorm1d` layer or fits column statistics. For automatic scaling, supply
  `scaling_mode="auto_compute_stats"`, the training rows as `data_matrix` and
  `NormalizationType.ZSCORE` or `NormalizationType.MINMAX`. The adapter saves
  coefficients as buffers. Use the same adapter for validation and inference.
  To fit the scaler alone, call `pyTorchAutoForge.datasets.Fit_scaler(rows, mode)`.
  `NormalizeDataMatrix` in `pyTorchAutoForge.datasets` fits the same scaler and
  returns the normalized data and the fitted scikit-learn object.
- `Conv2dResolutionChannelsAdapter` (`Conv2dAdapterConfig`) uses a `ConvolutionalBlock2d`
  with a stride-two pointwise projection and adaptive average pooling to `output_size`.
- `ResizeCopyChannelsAdapter` (`ResizeAdapterConfig`) repeats the whole group of input
  channels after resizing. For example, two channels can be repeated to make four.
  Use the convolution adapter to reduce the channel count.
- `ImageMaskFilterAdapter` (`ImageMaskFilterAdapterConfig`) returns luminance, an
  optional mask, then the requested `filters` in order. Set `threshold_method` to
  `"absolute"` for a fixed cutoff, `"quantile"` for a quantile of each image's
  nonzero pixels or `None` for no mask. The `threshold` field supplies the
  cutoff or quantile. The channel count must match the requested outputs.
  A quantile mask of an all-black frame is empty.

For a BCHW luminance tensor use `pyTorchAutoForge.utils.Rgb_to_grayscale`.
For individual maps use `pyTorchAutoForge.model_building.backbones.image_processing_operators`.
The functions accept HW or HWC NumPy images and HW, CHW or BCHW tensors.
They return one luminance-based map in the input layout. `Apply_sobel_gradient`
uses normalized Sobel filters. `Apply_laplacian_of_gaussian` first smooths with
the specified Gaussian, then applies a four-neighbor Laplacian. Both extend the
edge pixels at the image boundary. `Compute_local_variance_map` uses a 7 by 7 window by
default and zero padding.
`Compute_distance_transform_map` requires OpenCV and returns distances in pixels.
Absolute and quantile masks export to ONNX. The quantile mask ranks finite nonzero
pixels in each image and keeps ties at the cutoff. The distance transform runs on the CPU.

`FeatureExtractorFactory` and `InputAdapterFactory` choose the class from the type of the configuration. To add a
backbone, define a configuration dataclass that inherits from `FeatureExtractorConfig` and register a builder with
`@FeatureExtractorFactory.register`.

## Pooling layers for ONNX export

{py:class}`~pyTorchAutoForge.model_building.poolingBlocks.OnnxAdaptiveAvgPool2d` and
{py:class}`~pyTorchAutoForge.model_building.poolingBlocks.OnnxAdaptiveMaxPool2d` replace `nn.AdaptiveAvgPool2d`
and `nn.AdaptiveMaxPool2d` in models that you export to ONNX. They compute the result with mean, max, reshape and
interpolation operations. The tests check both layers in ONNX Runtime with the legacy exporter at opset 12 and Dynamo at opset 18.

```python
import torch

from pyTorchAutoForge.model_building.poolingBlocks import (
    OnnxAdaptiveAvgPool2d,
    OnnxAdaptiveMaxPool2d,
)

x_ = torch.rand(1, 2, 4, 4)
print(
    torch.allclose(
        OnnxAdaptiveAvgPool2d((2, 2))(x_),
        torch.nn.AdaptiveAvgPool2d((2, 2))(x_),
    )
)
print(
    torch.allclose(
        OnnxAdaptiveMaxPool2d((2, 2))(x_),
        torch.nn.AdaptiveMaxPool2d((2, 2))(x_),
    )
)
```

Output:

```text
True
True
```

If either spatial dimension is indivisible by its output size, `OnnxAdaptiveMaxPool2d` returns
a bilinear resize on the input device. The result then differs from `nn.AdaptiveMaxPool2d`.
The blocks' `"Adaptive*"` pooling types always use PyTorch's adaptive pooling layers.

## Replace batch normalization

{py:func}`~pyTorchAutoForge.model_building.factories.block_factories.Convert_batchnorm_to_groupnorm` replaces every `BatchNorm2d` layer of a model
with a `GroupNorm` layer. Group normalization does not use batch statistics, so it gives the same result for any
batch size.

```python
import torch

from pyTorchAutoForge.model_building import Convert_batchnorm_to_groupnorm

model_ = torch.nn.Sequential(
    torch.nn.Conv2d(3, 24, 3),
    torch.nn.BatchNorm2d(24),
    torch.nn.ReLU(),
)
model_ = Convert_batchnorm_to_groupnorm(model_, num_groups=16)
print(model_[1])
```

Output:

```text
GroupNorm(8, 24, eps=1e-05, affine=True)
```

`Convert_batchnorm_to_groupnorm` replaces layers in the supplied network and returns the result. Use that result
even for a single `BatchNorm2d`. Each layer uses the greatest common divisor of `num_groups`
and its channel count. For 16 requested groups and 24 channels this gives 8 groups of 3.
The new layer retains the learned scale and bias, including their device, dtype and
trainability. It also retains the epsilon and the training mode. Load a BatchNorm
checkpoint before conversion. GroupNorm has no running mean or variance.

## Convolutions and bilinear sampling

`ConvolutionalBlock2d` registers `conv`, `activ`, `regularizer` and `pool`.
This preserves the layer names and ordering in existing checkpoints. For
MobileNetV2-style blocks, set `norm_before_activation=True`. When BatchNorm
immediately follows the convolution the block omits its bias, unless you
request one. Set `pool_type="none"` to skip pooling.

- Use an integer for all axes or a sequence of integers in spatial order.
  YAML lists such as `kernel_size: [3, 5]` set height and width separately.
- Choose `conv_padding="same"` to center odd kernels, including dilated kernels.
  Each output dimension before pooling is the input size divided by the stride
  and rounded up. Numeric padding also works for even kernels. Use `"valid"` for no
  padding. An adaptive 2D or 3D pool keeps axes marked `None` in `output_size`.
- Use `groups=in_channels` for depthwise convolution and `regularizer_param`
  for the number of GroupNorm groups. The group count must divide the output width.
- Select an `ActivationType` or use the same string as a fully connected block.
  Use `inplace=False` to leave the activation input unchanged. Set
  `init_method=None` to keep PyTorch's initial weights and bias. The `"default"`
  option on an individual block keeps the weights and zeros the bias.
- `InvertedResidual2d` expands channels, applies a depthwise filter and projects
  linearly. The hidden width is `in_channels * expand_ratio` rounded half up.
  The ratio must be at least 1. The block skips expansion if the hidden width
  equals the input width. Stride is 1 or 2. `use_residual=None`
  adds the input when stride is one and both channel counts match. An explicit
  `True` requires those shapes to match. Pass enums to this block. Convert configuration
  text with `ActivationType("relu6")` and `NormalizationLayerType("groupnorm")`.
  Batch, group, instance and channel-wise layer normalization share the factory used
  by ordinary convolutions.
- `BilinearPointSampler2d` samples a `[B, C, H, W]` image or feature map at `[B, Q, 2]` pixel coordinates
  `(x, y)`, where integer values are pixel centers. It returns `[B, Q, C]` values and
  a `[B, Q]` Boolean mask. A query is valid when it lies inside
  `[0, W - 1] x [0, H - 1]` and every neighbor with nonzero weight is finite and
  valid. Invalid queries return zero.
- `BilinearResize2d((H_out, W_out))` matches
  `F.interpolate(mode="bilinear", align_corners=False)` and repeats border pixels.
  Its `[B, 1, H_out, W_out]` mask uses the same neighbor rule. The output can be
  larger than the input.
- `PixelTransform2d` maps pixel coordinates through a crop or a resize.
  `Sample_in_chunks` and `BilinearPointSampler2d.forward_chunked` split a large query batch
  into ordered chunks. Use them in Python, not inside an exported graph.
  `forward_chunked` computes the mask once per call. Each new call reads the current
  image and mask.

Interpolate the quantity the model predicts, not a value derived from it.

`ActivationType` and `NormalizationLayerType` have no API page of their own. Import
both from `pyTorchAutoForge.model_building`. Each member's value is the configuration
string that the blocks also accept. Most values are the lower-case member name, for
example `ActivationType.RELU6` is `"relu6"`. The exceptions are listed here.

| Enum | Members |
| --- | --- |
| `ActivationType` | `IDENTITY` (`"none"`), `RELU`, `RELU6`, `LEAKY_RELU` (`"leakyrelu"`), `SILU` (`"swish"`), `HARDSWISH`, `GELU`, `PRELU`, `ELU`, `SELU`, `SOFTPLUS`, `SIGMOID`, `TANH` |
| `NormalizationLayerType` | `NONE` (`"none"`), `BATCH` (`"batchnorm"`), `GROUP` (`"groupnorm"`), `LAYER` (`"layernorm"`), `INSTANCE` (`"instancenorm"`) |

```python
import torch

from pyTorchAutoForge.model_building import (
    ActivationType,
    BilinearPointSampler2d,
    BilinearResize2d,
    ConvolutionalBlock2d,
    InvertedResidual2d,
    NormalizationLayerType,
    PixelTransform2d,
)

torch.manual_seed(0)
encoder_ = torch.nn.Sequential(
    ConvolutionalBlock2d(
        3, 24, 3, conv_stride=2, conv_padding="same", pool_type="none",
        regularizer_type=NormalizationLayerType.BATCH, norm_before_activation=True,
        activ_type=ActivationType.RELU6, inplace=False,
    ),
    InvertedResidual2d(24, 24, expand_ratio=4.0),
    InvertedResidual2d(24, 32, stride=2, expand_ratio=4.0),
    ConvolutionalBlock2d(
        32,
        1,
        kernel_size=1,
        pool_type="none",
        regularizer_type=NormalizationLayerType.NONE,
        activ_type=ActivationType.IDENTITY,
    ),
).eval()

with torch.no_grad():
    features_ = encoder_(torch.rand(1, 3, 48, 64))
    dense_, dense_mask_ = BilinearResize2d((96, 128))(features_)
    image_to_features_ = PixelTransform2d.for_resize((48, 64), (12, 16))
    image_points_ = torch.tensor([[[10.0, 20.0], [62.0, 46.0], [63.0, 47.0]]])
    values_, valid_mask_ = BilinearPointSampler2d()(features_, image_to_features_.apply(image_points_))

print(tuple(features_.shape), tuple(dense_.shape), bool(dense_mask_.all()))
print(image_to_features_.apply(image_points_).tolist())
print(tuple(values_.shape), valid_mask_.tolist())
```

Expected output:

```text
(1, 1, 12, 16) (1, 1, 96, 128) True
[[[2.125, 4.625], [15.125, 11.125], [15.375, 11.375]]]
(1, 3, 1) [[True, False, False]]
```

The last two points map past the last pixel center of the feature map (`x > 15`).
`BilinearPointSampler2d` marks them invalid, while `BilinearResize2d` repeats the border.

A non-finite input value never reaches the output: a query that needs it is invalid
and returns zero. The API page of
{py:class}`~pyTorchAutoForge.model_building.sampling2d.BilinearPointSampler2d` gives the
gradient at an exact pixel center. [Runtime and export](runtime_export.md) lists the
tested ONNX input shapes.

## Limitations

- `ModelAutoBuilder.build()` does nothing.
- `ResNetConfig` exists, but no ResNet builder is registered.

## API reference

- {py:mod}`pyTorchAutoForge.model_building.convolutionalBlocks` and
  {py:mod}`pyTorchAutoForge.model_building.fullyConnectedBlocks`: blocks.
- {py:mod}`pyTorchAutoForge.model_building.modelBuildingBlocks`: template networks and their configurations.
- {py:mod}`pyTorchAutoForge.model_building.ModelAutoBuilder`: heads and functions that compute convolution output
  sizes.
- {py:mod}`pyTorchAutoForge.model_building.backbones.base_backbones`,
  {py:mod}`pyTorchAutoForge.model_building.backbones.efficient_net` and
  {py:mod}`pyTorchAutoForge.model_building.backbones.input_adapters`: backbones and adapters.
- {py:mod}`pyTorchAutoForge.model_building.poolingBlocks`: pooling layers.
- {py:mod}`pyTorchAutoForge.model_building.factories.block_factories` builds and converts layers.
