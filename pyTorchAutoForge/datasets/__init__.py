"""Datasets, label containers, augmentations and vector error models."""

from .AugmentationsBaseClasses import (
    BaseAddErrorModel,
    BaseErrorModel,
    BaseGainErrorModel,
    EnumComputeBackend,
)
from .AugmentationsManager import (
    AugmentationManagerMetadata,
    AugmentationsManager,
    AugsManagerConfig,
)
from .DataloaderIndex import DataloaderIndex
from .DatasetClasses import (
    DatasetPathsContainer,
    FetchDatasetPaths,
    ImagesDatasetConfig,
    ImagesLabelsCachedDataset,
    ImagesLabelsContainer,
    ImagesLabelsDatasetBase,
    NormalizationType,
    NormalizeDataMatrix,
    SamplesSelectionCriteria,
)
from .ImagesAugmentation import (
    AugmentationConfig,
    GeometricTransformMetadata,
    ImageAugmentationsHelper,
    ImageNormalization,
    RandomGaussianNoiseVariableSigma,
)
from .LabelsClasses import LabelsContainer, Parse_ptaf_datakeys, PTAF_Datakey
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
