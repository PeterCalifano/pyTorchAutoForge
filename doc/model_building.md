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
        num_input_channels=1,
        kernel_sizes=[3, 3],
        out_channels_sizes=[8, 16],
        pool_kernel_sizes=2,
        activ_type="relu",
        linear_output_layer_size=8,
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
unless `save_intermediate_features=True`.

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
| `activ_type` | `"prelu"`, `"leakyrelu"`, `"relu"`, `"elu"`, `"selu"`, `"gelu"`, `"swish"`, `"softplus"`, `"sigmoid"`, `"tanh"`, `"none"` |
| `regularizer_type` (blocks), `regularization_layer_type` (templates) | `"dropout"`, `"batchnorm"`, `"groupnorm"`, `"layernorm"`, `"instancenorm"`, `"none"` |
| `regularizer_param` | dropout probability, or number of groups for `"groupnorm"` |
| `pool_type` | `"MaxPool2d"`, `"AvgPool2d"`, `"Adapt_MaxPool2d"`, `"Adapt_AvgPool2d"`, `"none"`, and the 1d and 3d versions |
| `init_method_type` | `"xavier_uniform"`, `"kaiming_uniform"`, `"xavier_normal"`, `"kaiming_normal"`, `"orthogonal"`, `"identity"`, `"zero"`, `"default"` |

With `activ_type="prelu"`, `prelu_params="unique"` learns one slope and `"all"` learns one slope per channel.

## Template networks

Each template network takes one configuration dataclass.

- {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateConvNet2d` with
  {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateConvNet2dConfig` builds one
  `ConvolutionalBlock2d` per entry of `kernel_sizes` and `out_channels_sizes`. `pool_kernel_sizes` is a list with
  one entry per block, or one integer for all blocks. If `linear_output_layer_size` is set, global average pooling
  and a linear layer follow the blocks.
- {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateFullyConnectedNet` with
  {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateFullyConnectedNetConfig` builds one
  `FullyConnectedBlock` per entry of `out_channels_sizes`, then a linear output layer of size `output_layer_size`
  without activation. If `output_layer_size` is not set, it takes the last entry of `out_channels_sizes` and prints a
  warning.
- {py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.TemplateConvNetFeatureFuser2d` is a convolutional
  network that takes `(x, skips)` and merges one extra feature map into each block. The fusion is `"feature_add"`,
  `"channel_concat"`, `"multihead_attention"` or `"identity"`.

The configurations default to `activ_type="prelu"` and `init_method_type="default"`. If the activation name contains
`"elu"` (for example `"relu"`, `"prelu"` or `"gelu"`), `"default"` becomes `"kaiming_normal"`.

`TemplateFullyConnectedNet.build_dropout_ensemble(cfg)` wraps the network in a
{py:class}`~pyTorchAutoForge.model_building.modelBuildingBlocks.DropoutEnsemblingNetworkWrapper` for Monte Carlo
dropout. The configuration needs `regularization_layer_type="dropout"`, `regularizer_param > 0` and
`dropout_ensemble_size > 1`. In evaluation mode the wrapper runs the network `dropout_ensemble_size` times with
dropout active and returns the mean. `get_last_stats()` returns the mean, median and variance of the last call.

`TemplateFullyConnectedDeepNet` is an older version of `TemplateFullyConnectedNet`. Use the latter in new code.

## Heads

{py:class}`~pyTorchAutoForge.model_building.ModelAutoBuilder.MultiHeadRegressor` runs every head on the same input.
With the default `output_mode=EnumMultiHeadOutMode.Concatenate` it concatenates the outputs along dimension 1. With
`EnumMultiHeadOutMode.Append` it returns the list of outputs. `Sum` and `Average` raise `NotImplementedError`.

{py:class}`~pyTorchAutoForge.model_building.ModelAutoBuilder.CascadedHeadRegressor` runs the heads in order. Each
head receives the input concatenated with the outputs of all previous heads.

Import `EnumMultiHeadOutMode` and `CascadedHeadRegressor` from `pyTorchAutoForge.model_building.ModelAutoBuilder`.

## Backbones and input adapters

{py:func}`~pyTorchAutoForge.model_building.backbones.base_backbones.BackboneFactory` builds an `nn.Sequential` of an
optional input adapter followed by a feature extractor. The adapter converts the input to the resolution and number
of channels that the feature extractor expects.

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
            interp_method="bilinear",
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

torchvision also prints a warning, because `EfficientNetBackbone` passes `pretrained` as the `weights` argument.
The warning does not change the result.

`BackboneConfig` checks that the adapter output matches the feature extractor: the last entry of
`channel_sizes` must equal `input_channels` (3 for EfficientNet), and `output_size` must equal `input_resolution`.

{py:class}`~pyTorchAutoForge.model_building.backbones.base_backbones.EfficientNetConfig` options:

- `model_name`: only `"b0"` is supported.
- `pretrained=True` loads the ImageNet weights of torchvision. torchvision downloads them on first use.
- `output_type="last"` returns the final feature map, or the output of a linear layer of size `output_size`.
- `output_type="spill_features"` and `"spatial_features"` return a list with the output of every stage. The stages
  listed in `feature_tapping_output_resolution_channels` are reduced to a vector or to keypoint coordinates.

Input adapters, configured by the dataclass of the same name with `Config` in place of `Adapter`:

- `Conv2dResolutionChannelsAdapter` (`Conv2dAdapterConfig`): a 1x1 convolution with stride 2, then adaptive average
  pooling to `output_size`.
- `ResizeCopyChannelsAdapter` (`ResizeAdapterConfig`): resizes the image and repeats its channels.
- `ImageMaskFilterAdapter` (`ImageMaskFilterAdapterConfig`): resizes the image and adds a binary mask channel and
  filtered channels (Sobel gradient, local variance or Laplacian of Gaussian).

`FeatureExtractorFactory` and `InputAdapterFactory` choose the class from the type of the configuration. To add a
backbone, define a configuration dataclass that inherits from `FeatureExtractorConfig` and register a builder with
`@FeatureExtractorFactory.register`.

## Pooling layers for ONNX export

{py:class}`~pyTorchAutoForge.model_building.poolingBlocks.CustomAdaptiveAvgPool2d` and
{py:class}`~pyTorchAutoForge.model_building.poolingBlocks.CustomAdaptiveMaxPool2d` replace `nn.AdaptiveAvgPool2d`
and `nn.AdaptiveMaxPool2d` in models that you export to ONNX. They compute the result with mean, max, reshape and
interpolation operations. The tests export both layers to ONNX with opset 12.

```python
import torch

from pyTorchAutoForge.model_building.poolingBlocks import (
    CustomAdaptiveAvgPool2d,
    CustomAdaptiveMaxPool2d,
)

x_ = torch.rand(1, 2, 4, 4)
print(
    torch.allclose(
        CustomAdaptiveAvgPool2d((2, 2))(x_),
        torch.nn.AdaptiveAvgPool2d((2, 2))(x_),
    )
)
print(
    torch.allclose(
        CustomAdaptiveMaxPool2d((2, 2))(x_),
        torch.nn.AdaptiveMaxPool2d((2, 2))(x_),
    )
)
```

Output:

```text
True
True
```

If the input size is not a multiple of the output size, `CustomAdaptiveMaxPool2d` first resizes the input
bilinearly. Its result then differs from `nn.AdaptiveMaxPool2d`. The `"Adapt_*"` pooling types of the blocks use the
PyTorch layers, not these.

## Replace batch normalization

{py:class}`~pyTorchAutoForge.model_building.ModelMutator.ModelMutator` replaces every `BatchNorm2d` layer of a model
with a `GroupNorm` layer. Group normalization does not use batch statistics, so it gives the same result for any
batch size.

```python
import torch

from pyTorchAutoForge.model_building import ModelMutator

model_ = torch.nn.Sequential(
    torch.nn.Conv2d(3, 24, 3),
    torch.nn.BatchNorm2d(24),
    torch.nn.ReLU(),
)
ModelMutator(model_, numOfGroups=16).mutate()
print(model_[1])
```

Output:

```text
GroupNorm(8, 24, eps=1e-05, affine=True)
```

`mutate()` changes the model you pass. If the number of channels is not a multiple of `numOfGroups` (default 32),
the mutator tries 16, 8, 4 and 2 groups, and raises `ValueError` if none divides it.

## Limitations

- `TemplateConvNet2d` ignores `conv_padding`, `conv_dilation` and `regularizer_type`. Set the regularization with
  `regularization_layer_type`.
- `TemplateConvNet2d` fails in the forward pass if `linear_input_layer_size` differs from the last entry of
  `out_channels_sizes`.
- `ModelAutoBuilder.build()` does nothing, and `ModelAssembler` raises `TypeError` when you create it.
- `ResNetConfig` exists, but no ResNet builder is registered.
- `AutoForgeModule` is the base class of the template networks. Its `save()` and `load()` methods are not
  implemented.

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
- {py:mod}`pyTorchAutoForge.model_building.ModelMutator`: layer replacement.
