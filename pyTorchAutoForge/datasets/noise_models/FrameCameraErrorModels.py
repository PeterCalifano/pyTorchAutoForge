# TODO understand how to use for labels processing
from kornia.constants import DataKey
import torch
from torch import nn
from abc import ABC, abstractmethod
from dataclasses import dataclass
#import cupy # cupy for general GPU acceleration use (without torch) to test
import numpy as np
from enum import Enum

from pyTorchAutoForge.datasets.ImagesAugmentation import AugmentationConfig, ImageAugmentationsHelper
from pyTorchAutoForge.datasets.AugmentationsBaseClasses import (
    EnumComputeBackend,
    BaseAddErrorModel,
    BaseGainErrorModel,
    BaseErrorModel,
    AugsBaseClass,
)


# %% Error models classes implementations
class ResponseNonUniformityModel(BaseGainErrorModel):
    """_summary_

    Args:
        BaseGainErrorModel (_type_): _description_
    """

    def __init__(self, inputShape) -> None:
        super(ResponseNonUniformityModel, self).__init__(inputShape)

    def realizeError(self, X: torch.Tensor) -> None:
        """_summary_

        Returns:
            _type_: _description_
        """
        raise NotImplementedError("Compute operation not implemented")


class PixelCrossTalkModel(BaseErrorModel):
    """_summary_

    Args:
        BaseErrorModel (_type_): _description_
    """

    def __init__(self, inputShape) -> None:
        super(PixelCrossTalkModel, self).__init__(inputShape)

    def realizeError(self, X: torch.Tensor) -> None:
        """_summary_

        Returns:
            _type_: _description_
        """
        raise NotImplementedError("Compute operation not implemented")


class DarkCurrentModel(BaseAddErrorModel):
    """_summary_

    Args:
        BaseAddErrorModel (_type_): _description_
    """

    def __init__(self, inputShape) -> None:
        super(DarkCurrentModel, self).__init__(inputShape)
        # No DCNU model by default
        self.DarkCurrentResponseNonUniformity: ResponseNonUniformityModel = None
        # TODO: need to implement a way to compute the realization at forward time

    def realizeError(self, X: torch.Tensor) -> None:
        """_summary_

        Returns:
            _type_: _description_
        """
        # Compute realization of DCNU if any
        if self.DarkCurrentResponseNonUniformity is not None:
            self.DarkCurrentResponseNonUniformity.realizeError()

        # Compute realization of dark current
        self.errorRealization  # TODO: implement realization computation

        # Combine DCNU and dark current realization and store in errorRealization
        self.errorRealization = self.DarkCurrentResponseNonUniformity.forward(
            self.errorRealization)  # DCNU is a gain error model


class RowReadoutNoiseModel(BaseAddErrorModel):
    """_summary_

    Args:
        BaseAddErrorModel (_type_): _description_
    """

    def __init__(self, inputShape) -> None:
        super(RowReadoutNoiseModel, self).__init__(inputShape)

    def realizeError(self, X: torch.Tensor) -> None:
        """_summary_

        Returns:
            _type_: _description_
        """
        raise NotImplementedError("Compute operation not implemented")


# %% Combined error models
class ReadoutNoiseModel(BaseAddErrorModel):
    """Readout noise error model. The models employed by this class depends on the requested level of fidelity.
    - Low fidelity level only adds Gaussian noise to the input. 
    - Medium fidelity models Thermal, Row, and Column noise.
    - High fidelity includes all the above, Flicker (1/f) and RTS, Temporal Column noise, Vertical fixed pattern component.

    Args:
        BaseAddErrorModel (_type_): _description_
    """

    def __init__(self, inputShape: list,
                 noiseMean: float | torch.Tensor | tuple | np.ndarray | None = None,
                 noiseStd: float | tuple | np.ndarray | None = None) -> None:

        super(ReadoutNoiseModel, self).__init__(inputShape)
        self.noiseMean = noiseMean
        self.noiseStd = noiseStd
        # TODO list or dict of models to apply for medium and high fidelity levels
        self.errorModels = None

    def realizeError(self, X: torch.Tensor) -> None:
        """_summary_

        Returns:
            _type_: _description_
        """

    def realizedError_low(self):
        """
        Implementation of LOW fidelity error realization
        """
        assert self.noiseMean is not None, "Mean value for Gaussian noise must be provided"
        assert self.noiseStd is not None, "Standard deviation value for Gaussian noise must be provided"

        self.errorRealization = torch.normal(
            mean=self.noiseMean, std=self.noiseStd, size=self.inputShape, device=self.device)


# %% TODO classes
@dataclass
class ErrorModelConfig():
    # Default values
    enumComputeBackend: EnumComputeBackend = EnumComputeBackend.TORCH


@dataclass
class CameraDetectorErrorModelConfig(ErrorModelConfig):
    pass


class CameraDetectorErrorsModel(AugsBaseClass):

    def __init__(self) -> None:
        super(CameraDetectorErrorsModel, self).__init__()
        self.errorModelsList = nn.ModuleDict()

        # TODO build error models from config, from input dict or list of error models

    def forward(self, imageAsDN: torch.Tensor | np.ndarray) -> torch.Tensor | np.ndarray:

        # Loop through error models
        for errorModel in self.errorModelsList:
            # Call forward method of each error model
            imageAsDN = errorModel(imageAsDN)

        return imageAsDN
    
class ImagesAugsModule(AugsBaseClass):
    """Apply the camera's brightness, contrast, blur and noise settings to images alone."""

    def __init__(
        self,
        sigma_noise: float,
        sigma_blur: tuple[float, float] | float = (0.0001, 1.0),
        brightness_factor: tuple[float, float] | float = (0.0001, 0.01),
        contrast_factor: tuple[float, float] | float = (0.0001, 0.01),
        unnormalize_before: bool = False,
    ) -> None:
        """Configure the common Kornia pipeline for the camera's intensity units."""
        super().__init__()
        self.sigma_noise = sigma_noise
        self.sigma_blur = sigma_blur
        self.brightness_factor = brightness_factor
        self.contrast_factor = contrast_factor
        self.unnormalize_before = unnormalize_before

        # Keep fixed values and sampled intervals in Kornia's two-endpoint form.
        def _As_interval(value: float | tuple[float, float]) -> tuple[float, float]:
            """Represent a fixed factor as an interval of width zero."""
            return value if isinstance(value, tuple) else (value, value)

        # Use the same image operators without the paired helper's keypoint handling or clamp.
        config_ = AugmentationConfig(
            data_keys=[DataKey.IMAGE],
            min_max_brightness_factor=_As_interval(brightness_factor),
            brightness_aug_prob=1.0,
            min_max_contrast_factor=_As_interval(contrast_factor),
            contrast_aug_prob=1.0,
            kernel_size=(5, 5),
            sigma_gaussian_blur=_As_interval(sigma_blur),
            gaussian_blur_aug_prob=0.75,
            # Draw the read noise deviation from [0, sigma_noise] for each image.
            sigma_gaussian_noise_dn=(0.0, sigma_noise),
            gaussian_noise_aug_prob=0.75,
        )
        self.augmentations = ImageAugmentationsHelper(config_).kornia_augs_module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Optionally convert to pixel units for noise and restore the original scale."""
        if self.unnormalize_before:
            x = 255.0 * x

        x = self.augmentations(x)

        if self.unnormalize_before:
            x = x / 255.0

        return x



# %% Module unit tests
def test_CameraDetectorErrorModel():

    # Test CameraDetectorErrorModel class
    errorModel = CameraDetectorErrorsModel()
    print(errorModel)


if __name__ == "__main__":
    test_CameraDetectorErrorModel()


