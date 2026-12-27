"""Datasets, label containers, augmentations and vector error models."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

# Show the real types to editors and type checkers, without importing the modules at run time.
if TYPE_CHECKING:
    from .AugmentationsBaseClasses import BaseAddErrorModel, BaseErrorModel, BaseGainErrorModel, EnumComputeBackend
    from .AugmentationsManager import AugmentationManagerMetadata, AugmentationsManager, AugsManagerConfig
    from .DataloaderIndex import DataloaderIndex
    from .DatasetClasses import (
        DatasetPathsContainer,
        FetchDatasetPaths,
        ImagesDatasetConfig,
        ImagesLabelsCachedDataset,
        ImagesLabelsContainer,
        ImagesLabelsDatasetBase,
        Fit_scaler,
        NormalizationType,
        NormalizeDataMatrix,
        SamplesSelectionCriteria,
    )
    from .ImagesAugmentation import AugmentationConfig, GeometricTransformMetadata, ImageAugmentationsHelper, ImageNormalization
    from .LabelsClasses import LabelsContainer, Parse_ptaf_datakeys, PTAF_Datakey
    from .noise_models.NoiseErrorsAugs import RandomGaussianNoiseVariableSigma
    from .vector_error_models import (
        DistributionType,
        GaussianParams,
        NegExponentialParams,
        PoissonParams,
        UniformParams,
        Vector1dAugmentationConfig,
        Vector1dAugmentationHelper,
        Vector1dErrorModel,
        Vector1dErrorStackModel,
    )

# Keep this a literal list: the top-level package parses it to build its lazy exports.
__all__ = [
    # Dataloaders and datasets
    "DataloaderIndex",
    "DatasetPathsContainer",
    "FetchDatasetPaths",
    "ImagesDatasetConfig",
    "ImagesLabelsCachedDataset",
    "ImagesLabelsContainer",
    "ImagesLabelsDatasetBase",
    "Fit_scaler",
    "NormalizationType",
    "NormalizeDataMatrix",
    "SamplesSelectionCriteria",
    # Labels
    "LabelsContainer",
    "PTAF_Datakey",
    "Parse_ptaf_datakeys",
    # Image augmentations
    "AugmentationConfig",
    "GeometricTransformMetadata",
    "ImageAugmentationsHelper",
    "ImageNormalization",
    "RandomGaussianNoiseVariableSigma",
    # Combined image and vector augmentations
    "AugmentationManagerMetadata",
    "AugmentationsManager",
    "AugsManagerConfig",
    # Error models
    "BaseAddErrorModel",
    "BaseErrorModel",
    "BaseGainErrorModel",
    "EnumComputeBackend",
    # Vector error models
    "DistributionType",
    "GaussianParams",
    "NegExponentialParams",
    "PoissonParams",
    "UniformParams",
    "Vector1dAugmentationConfig",
    "Vector1dAugmentationHelper",
    "Vector1dErrorModel",
    "Vector1dErrorStackModel",
]

# Say which module defines each public name, so that using one name loads only that module.
Install_lazy_exports(__name__, {
    "BaseAddErrorModel": ".AugmentationsBaseClasses",
    "BaseErrorModel": ".AugmentationsBaseClasses",
    "BaseGainErrorModel": ".AugmentationsBaseClasses",
    "EnumComputeBackend": ".AugmentationsBaseClasses",
    "AugmentationManagerMetadata": ".AugmentationsManager",
    "AugmentationsManager": ".AugmentationsManager",
    "AugsManagerConfig": ".AugmentationsManager",
    "DataloaderIndex": ".DataloaderIndex",
    "DatasetPathsContainer": ".DatasetClasses",
    "FetchDatasetPaths": ".DatasetClasses",
    "ImagesDatasetConfig": ".DatasetClasses",
    "ImagesLabelsCachedDataset": ".DatasetClasses",
    "ImagesLabelsContainer": ".DatasetClasses",
    "ImagesLabelsDatasetBase": ".DatasetClasses",
    "Fit_scaler": ".DatasetClasses",
    "NormalizationType": ".DatasetClasses",
    "NormalizeDataMatrix": ".DatasetClasses",
    "SamplesSelectionCriteria": ".DatasetClasses",
    "AugmentationConfig": ".ImagesAugmentation",
    "GeometricTransformMetadata": ".ImagesAugmentation",
    "ImageAugmentationsHelper": ".ImagesAugmentation",
    "ImageNormalization": ".ImagesAugmentation",
    "LabelsContainer": ".LabelsClasses",
    "Parse_ptaf_datakeys": ".LabelsClasses",
    "PTAF_Datakey": ".LabelsClasses",
    "RandomGaussianNoiseVariableSigma": ".noise_models.NoiseErrorsAugs",
    "DistributionType": ".vector_error_models",
    "GaussianParams": ".vector_error_models",
    "NegExponentialParams": ".vector_error_models",
    "PoissonParams": ".vector_error_models",
    "UniformParams": ".vector_error_models",
    "Vector1dAugmentationConfig": ".vector_error_models",
    "Vector1dAugmentationHelper": ".vector_error_models",
    "Vector1dErrorModel": ".vector_error_models",
    "Vector1dErrorStackModel": ".vector_error_models",
})
