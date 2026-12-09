"""Blocks, templates, backbones and tools to build and change models."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

# Show the real types to editors and type checkers, without importing the modules at run time.
if TYPE_CHECKING:
    from .ModelAutoBuilder import ModelAutoBuilder, MultiHeadRegressor
    from .modelBuildingBlocks import (
        AutoForgeModule,
        TemplateConvNet2d,
        TemplateFullyConnectedDeepNet,
        TemplateFullyConnectedNetConfig,
        TemplateConvNet2dConfig,
        DropoutEnsemblingNetworkWrapper,
        TemplateFullyConnectedNet,
        TemplateConvNetFeatureFuser2d,
        TemplateConvNetFeatureFuser2dConfig,
        FeatureMapFuserConv2dBlock,
    )
    from .ModelAssembler import ModelAssembler
    from .ModelMutator import ModelMutator, EnumMutations
    from .convolutionalBlocks import ConvolutionalBlock1d, ConvolutionalBlock2d, ConvolutionalBlock3d
    from .backbones.base_backbones import (
        FeatureExtractorConfig,
        FeatureExtractorFactory,
        BackboneConfig,
        BackboneFactory,
        EfficientNetConfig,
    )
    from .backbones.efficient_net import EfficientNetBackbone
    from .backbones.input_adapters import (
        BaseAdapterConfig,
        Conv2dAdapterConfig,
        ResizeAdapterConfig,
        Conv2dResolutionChannelsAdapter,
        ResizeCopyChannelsAdapter,
        ImageMaskFilterAdapter,
        ImageMaskFilterAdapterConfig,
    )

# Keep this a literal list: the top-level package parses it to build its lazy exports.
__all__ = [
    'ModelAutoBuilder', 
    'AutoForgeModule', 
    'ConvolutionalBlock1d', 
    'ConvolutionalBlock2d', 
    'ConvolutionalBlock3d',
    'DropoutEnsemblingNetworkWrapper', 
    'TemplateConvNet2d', 
    'TemplateConvNet2dConfig', 
    'TemplateFullyConnectedNetConfig',
    'TemplateFullyConnectedNet', 
    'TemplateFullyConnectedDeepNet', 
    'TemplateConvNetFeatureFuser2d',
    'TemplateConvNetFeatureFuser2dConfig',
    'FeatureMapFuserConv2dBlock',
    'ModelAssembler', 
    'ModelMutator', 
    'EnumMutations',
    'MultiHeadRegressor',
    'FeatureExtractorConfig',
    'FeatureExtractorFactory',
    'EfficientNetConfig',
    'EfficientNetBackbone',
    'BaseAdapterConfig',
    'Conv2dAdapterConfig',
    'ResizeAdapterConfig',
    'Conv2dResolutionChannelsAdapter',
    'ResizeCopyChannelsAdapter',
    'BackboneConfig',
    'BackboneFactory',
    'ImageMaskFilterAdapter',
    'ImageMaskFilterAdapterConfig',
]

# Say which module defines each public name, so that using one name loads only that module.
Install_lazy_exports(__name__, {
    "ModelAutoBuilder": ".ModelAutoBuilder",
    "MultiHeadRegressor": ".ModelAutoBuilder",
    "AutoForgeModule": ".modelBuildingBlocks",
    "TemplateConvNet2d": ".modelBuildingBlocks",
    "TemplateFullyConnectedDeepNet": ".modelBuildingBlocks",
    "TemplateFullyConnectedNetConfig": ".modelBuildingBlocks",
    "TemplateConvNet2dConfig": ".modelBuildingBlocks",
    "DropoutEnsemblingNetworkWrapper": ".modelBuildingBlocks",
    "TemplateFullyConnectedNet": ".modelBuildingBlocks",
    "TemplateConvNetFeatureFuser2d": ".modelBuildingBlocks",
    "TemplateConvNetFeatureFuser2dConfig": ".modelBuildingBlocks",
    "FeatureMapFuserConv2dBlock": ".modelBuildingBlocks",
    "ModelAssembler": ".ModelAssembler",
    "ModelMutator": ".ModelMutator",
    "EnumMutations": ".ModelMutator",
    "ConvolutionalBlock1d": ".convolutionalBlocks",
    "ConvolutionalBlock2d": ".convolutionalBlocks",
    "ConvolutionalBlock3d": ".convolutionalBlocks",
    "FeatureExtractorConfig": ".backbones.base_backbones",
    "FeatureExtractorFactory": ".backbones.base_backbones",
    "BackboneConfig": ".backbones.base_backbones",
    "BackboneFactory": ".backbones.base_backbones",
    "EfficientNetConfig": ".backbones.base_backbones",
    "EfficientNetBackbone": ".backbones.efficient_net",
    "BaseAdapterConfig": ".backbones.input_adapters",
    "Conv2dAdapterConfig": ".backbones.input_adapters",
    "ResizeAdapterConfig": ".backbones.input_adapters",
    "Conv2dResolutionChannelsAdapter": ".backbones.input_adapters",
    "ResizeCopyChannelsAdapter": ".backbones.input_adapters",
    "ImageMaskFilterAdapter": ".backbones.input_adapters",
    "ImageMaskFilterAdapterConfig": ".backbones.input_adapters",
})
