"""Blocks, templates, backbones and tools to build and change models."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

# Show the real types to editors and type checkers, without importing the modules at run time.
if TYPE_CHECKING:
    from .backbones.base_backbones import (
        BackboneConfig,
        BackboneFactory,
        EfficientNetConfig,
        FeatureExtractorConfig,
        FeatureExtractorFactory,
    )
    from .backbones.efficient_net import EfficientNetBackbone
    from .backbones.input_adapters import (
        BaseAdapter,
        BaseAdapterConfig,
        Conv2dAdapterConfig,
        Conv2dResolutionChannelsAdapter,
        ImageMaskFilterAdapter,
        ImageMaskFilterAdapterConfig,
        InputAdapterFactory,
        ResizeAdapterConfig,
        ResizeCopyChannelsAdapter,
        ScalerAdapter,
        ScalerAdapterConfig,
    )
    from .conditioning import AffineModulation, FiLMGenerator
    from .convolutionalBlocks import (
        ConvolutionalBlock1d,
        ConvolutionalBlock2d,
        ConvolutionalBlock3d,
        InvertedResidual2d,
    )
    from .factories.block_factories import (
        ActivationType,
        Convert_batchnorm_to_groupnorm,
        NormalizationLayerType,
    )
    from .ModelAssembler import ModelAssembler
    from .ModelAutoBuilder import ModelAutoBuilder, MultiHeadRegressor
    from .modelBuildingBlocks import (
        AutoForgeModule,
        FeatureMapFuserConv2dBlock,
        MonteCarloDropout,
        TemplateConvNet2d,
        TemplateConvNet2dConfig,
        TemplateConvNetFeatureFuser2d,
        TemplateConvNetFeatureFuser2dConfig,
        TemplateFullyConnectedNet,
        TemplateFullyConnectedNetConfig,
    )
    from .sampling2d import (
        Bilinear_resize2d,
        BilinearPointSampler2d,
        BilinearResize2d,
        PixelTransform2d,
        Sample_in_chunks,
    )

# Keep this a literal list: the top-level package parses it to build its lazy exports.
__all__ = [
    "ActivationType",
    "AffineModulation",
    "AutoForgeModule",
    "BackboneConfig",
    "BackboneFactory",
    "BaseAdapter",
    "BaseAdapterConfig",
    "Bilinear_resize2d",
    "BilinearPointSampler2d",
    "BilinearResize2d",
    "Conv2dAdapterConfig",
    "Conv2dResolutionChannelsAdapter",
    "Convert_batchnorm_to_groupnorm",
    "ConvolutionalBlock1d",
    "ConvolutionalBlock2d",
    "ConvolutionalBlock3d",
    "EfficientNetBackbone",
    "EfficientNetConfig",
    "FeatureExtractorConfig",
    "FeatureExtractorFactory",
    "FeatureMapFuserConv2dBlock",
    "FiLMGenerator",
    "ImageMaskFilterAdapter",
    "ImageMaskFilterAdapterConfig",
    "InputAdapterFactory",
    "InvertedResidual2d",
    "ModelAssembler",
    "ModelAutoBuilder",
    "MonteCarloDropout",
    "MultiHeadRegressor",
    "NormalizationLayerType",
    "PixelTransform2d",
    "ResizeAdapterConfig",
    "ResizeCopyChannelsAdapter",
    "Sample_in_chunks",
    "ScalerAdapter",
    "ScalerAdapterConfig",
    "TemplateConvNet2d",
    "TemplateConvNet2dConfig",
    "TemplateConvNetFeatureFuser2d",
    "TemplateConvNetFeatureFuser2dConfig",
    "TemplateFullyConnectedNet",
    "TemplateFullyConnectedNetConfig",
]

# Say which module defines each public name, so that using one name loads only that module.
Install_lazy_exports(
    __name__,
    {
        "ModelAutoBuilder": ".ModelAutoBuilder",
        "MultiHeadRegressor": ".ModelAutoBuilder",
        "AutoForgeModule": ".modelBuildingBlocks",
        "TemplateConvNet2d": ".modelBuildingBlocks",
        "TemplateFullyConnectedNetConfig": ".modelBuildingBlocks",
        "TemplateConvNet2dConfig": ".modelBuildingBlocks",
        "MonteCarloDropout": ".modelBuildingBlocks",
        "TemplateFullyConnectedNet": ".modelBuildingBlocks",
        "TemplateConvNetFeatureFuser2d": ".modelBuildingBlocks",
        "TemplateConvNetFeatureFuser2dConfig": ".modelBuildingBlocks",
        "FeatureMapFuserConv2dBlock": ".modelBuildingBlocks",
        "ModelAssembler": ".ModelAssembler",
        "ConvolutionalBlock1d": ".convolutionalBlocks",
        "ConvolutionalBlock2d": ".convolutionalBlocks",
        "ConvolutionalBlock3d": ".convolutionalBlocks",
        "FeatureExtractorConfig": ".backbones.base_backbones",
        "FeatureExtractorFactory": ".backbones.base_backbones",
        "BackboneConfig": ".backbones.base_backbones",
        "BackboneFactory": ".backbones.base_backbones",
        "EfficientNetConfig": ".backbones.base_backbones",
        "EfficientNetBackbone": ".backbones.efficient_net",
        "BaseAdapter": ".backbones.input_adapters",
        "BaseAdapterConfig": ".backbones.input_adapters",
        "Conv2dAdapterConfig": ".backbones.input_adapters",
        "ResizeAdapterConfig": ".backbones.input_adapters",
        "Conv2dResolutionChannelsAdapter": ".backbones.input_adapters",
        "ResizeCopyChannelsAdapter": ".backbones.input_adapters",
        "ImageMaskFilterAdapter": ".backbones.input_adapters",
        "ImageMaskFilterAdapterConfig": ".backbones.input_adapters",
        "InputAdapterFactory": ".backbones.input_adapters",
        "ScalerAdapter": ".backbones.input_adapters",
        "ScalerAdapterConfig": ".backbones.input_adapters",
        "AffineModulation": ".conditioning",
        "FiLMGenerator": ".conditioning",
        "ActivationType": ".factories.block_factories",
        "Convert_batchnorm_to_groupnorm": ".factories.block_factories",
        "InvertedResidual2d": ".convolutionalBlocks",
        "NormalizationLayerType": ".factories.block_factories",
        "Bilinear_resize2d": ".sampling2d",
        "BilinearPointSampler2d": ".sampling2d",
        "BilinearResize2d": ".sampling2d",
        "PixelTransform2d": ".sampling2d",
        "Sample_in_chunks": ".sampling2d",
    },
)
