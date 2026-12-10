"""Apply image and vector augmentations to a batch in one call."""

# TODO implement sequenced/video augmentations on the same manager contract.

from typing import Any, TypeAlias
import torch
from dataclasses import dataclass
import numpy as np
import colorama

from pyTorchAutoForge.datasets.ImagesAugmentation import (
    AugmentationConfig,
    GeometricTransformMetadata,
    ImageAugmentationsHelper,
)
from pyTorchAutoForge.datasets.vector_error_models.VectorErrorsBaseClasses import (
    Vector1dAugmentationConfig,
    Vector1dAugmentationHelper,
)

# %% Type aliases
ndArrayOrTensor: TypeAlias = np.ndarray | torch.Tensor


@dataclass
class AugsManagerConfig:
    """Configuration of AugmentationsManager.

    Attributes:
        images_helper_config: Image augmentations. None disables them.
        vector_helper_config: Vector error models. None disables them.
        return_metadata_by_default: Value used when the call does not set return_metadata.
    """

    images_helper_config: AugmentationConfig | None = None
    vector_helper_config: Vector1dAugmentationConfig | None = None
    return_metadata_by_default: bool = False


@dataclass
class AugmentationManagerMetadata:
    """What the manager applied to one batch.

    Attributes:
        image_transform_metadata: Geometric transforms applied to the images.
        vector_error: Error added to the vector input, with the same shape as that input.
        sequence_metadata: Reserved for sequence augmentations. Always None for now.
    """

    image_transform_metadata: GeometricTransformMetadata | None = None
    vector_error: ndArrayOrTensor | None = None
    sequence_metadata: Any | None = None


class AugmentationsManager(torch.nn.Module):
    """Apply image augmentations, then vector errors, to the inputs of a batch.

    The augmentations run in both training and evaluation mode. Do not call the manager on
    batches that must stay unchanged.
    """

    def __init__(self, augs_manager_config: AugsManagerConfig):
        """Build the helpers that have a configuration.

        Args:
            augs_manager_config: Image and vector augmentation settings.
        """
        super().__init__()

        # Store configuration
        self.config = augs_manager_config

        # Build augmentations helpers if configs are provided
        self.images_augs_helper: ImageAugmentationsHelper | None = None
        self.vector_augs_helper: Vector1dAugmentationHelper | None = None

        if self.config.images_helper_config is not None:
            self.images_augs_helper = ImageAugmentationsHelper(self.config.images_helper_config)

        if self.config.vector_helper_config is not None:
            self.vector_augs_helper = Vector1dAugmentationHelper(
                self.config.vector_helper_config)

    def forward(self, *inputs: Any,
                return_metadata: bool | None = None,
                ) -> tuple[Any, ...] | tuple[tuple[Any, ...], AugmentationManagerMetadata]:
        """Augment a batch and return its inputs in the same order.

        The image helper receives the first inputs, one per entry of its ``input_data_keys``.
        The vector helper then adds its error to the input at ``target_input_index``. All
        other inputs are returned unchanged.

        Args:
            *inputs: Batch entries, for example images, keypoints and a range vector.
            return_metadata: Also return the applied transforms and errors. None uses
                ``return_metadata_by_default`` from the configuration.

        Returns:
            The augmented inputs, or a pair of augmented inputs and metadata.

        Raises:
            IndexError: If ``target_input_index`` is not a valid input position.
        """
        return_metadata_ = (
            self.config.return_metadata_by_default
            if return_metadata is None
            else return_metadata
        )
        outputs_: list[Any] = list(inputs)
        metadata_ = AugmentationManagerMetadata()

        # Kornia accepts exactly one input per data key, so keep the others out of the call.
        if self.images_augs_helper is not None:
            num_image_inputs_ = len(self.images_augs_helper.augs_cfg.input_data_keys)
            image_outputs_ = self.images_augs_helper(
                *outputs_[:num_image_inputs_], return_transform_metadata=return_metadata_)

            if return_metadata_:
                image_outputs_, metadata_.image_transform_metadata = image_outputs_

            outputs_[:num_image_inputs_] = image_outputs_

        # Add the vector error after the image transforms have updated the labels.
        if self.vector_augs_helper is not None:
            vector_index_ = self.vector_augs_helper.config.target_input_index
            if vector_index_ >= len(outputs_):
                raise IndexError(
                    f"Vector augmentation target_input_index={vector_index_} "
                    f"is out of range for {len(outputs_)} inputs."
                )

            outputs_[vector_index_], vector_error_ = self.vector_augs_helper(
                outputs_[vector_index_], return_error=True)

            if return_metadata_:
                metadata_.vector_error = vector_error_

        if return_metadata_:
            return tuple(outputs_), metadata_

        return tuple(outputs_)

    def plug_augs_helper(self, image_augs_helper: ImageAugmentationsHelper) -> None:
        """Backward-compatible alias for plug_image_augs_helper."""
        self.plug_image_augs_helper(image_augs_helper)

    def plug_image_augs_helper(self, image_augs_helper: ImageAugmentationsHelper) -> None:
        """Set or replace the image helper and its entry in the manager configuration.

        Args:
            image_augs_helper: Helper to use from the next call.

        Raises:
            TypeError: If the input is not an ImageAugmentationsHelper.
        """
        # Assert input is valid
        if not isinstance(image_augs_helper, ImageAugmentationsHelper):
            raise TypeError(f"Input image_augs_helper must be of type ImageAugmentationsHelper, got {type(image_augs_helper)}")

        if self.images_augs_helper is not None:
            print(colorama.Fore.YELLOW +
                  "[Warning] Replacing existing ImageAugmentationsHelper in AugmentationsManager." + colorama.Style.RESET_ALL)

        # Replace module
        self.images_augs_helper = image_augs_helper

        # Replace configuration in manager config
        self.config.images_helper_config = image_augs_helper.augs_cfg

    def plug_vector_augs_helper(self, vector_augs_helper: Vector1dAugmentationHelper) -> None:
        """Set or replace the vector helper and its entry in the manager configuration.

        Args:
            vector_augs_helper: Helper to use from the next call.

        Raises:
            TypeError: If the input is not a Vector1dAugmentationHelper.
        """
        if not isinstance(vector_augs_helper, Vector1dAugmentationHelper):
            raise TypeError(
                "Input vector_augs_helper must be of type "
                f"Vector1dAugmentationHelper, got {type(vector_augs_helper)}"
            )

        if self.vector_augs_helper is not None:
            print(colorama.Fore.YELLOW +
                  "[Warning] Replacing existing Vector1dAugmentationHelper in AugmentationsManager." + colorama.Style.RESET_ALL)

        self.vector_augs_helper = vector_augs_helper
        self.config.vector_helper_config = vector_augs_helper.config
