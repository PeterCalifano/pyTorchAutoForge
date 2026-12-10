"""Tests of the combined image and vector augmentations."""

import pytest
import torch
from kornia.constants import DataKey

from pyTorchAutoForge.datasets.AugmentationsManager import (
    AugmentationManagerMetadata,
    AugmentationsManager,
    AugsManagerConfig,
)
from pyTorchAutoForge.datasets.ImagesAugmentation import AugmentationConfig
from pyTorchAutoForge.datasets.LabelsClasses import PTAF_Datakey
from pyTorchAutoForge.datasets.vector_error_models.VectorErrorsBaseClasses import (
    DistributionType,
    UniformParams,
    Vector1dAugmentationConfig,
    Vector1dAugmentationHelper,
    Vector1dErrorModel,
)


def _constant_bbox_error_model() -> Vector1dErrorModel:
    return Vector1dErrorModel(
        variable_name="bbox_constant_bias",
        shape=(1,),
        error_type=DistributionType.UNIFORM,
        parameters=UniformParams(low=1.0, high=1.0),
        target_keys=(PTAF_Datakey.BBOX_XYWH,),
    )


def _constant_error_config(key: PTAF_Datakey,
                           error: float,
                           target_input_index: int,
                           ) -> Vector1dAugmentationConfig:
    return Vector1dAugmentationConfig(
        keys=(key,),
        error_models=(
            Vector1dErrorModel(
                variable_name="constant_bias",
                shape=(1,),
                error_type=DistributionType.UNIFORM,
                parameters=UniformParams(low=error, high=error),
            ),
        ),
        target_input_index=target_input_index,
    )


def _horizontal_flip_config() -> AugmentationConfig:
    return AugmentationConfig(
        input_data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        is_torch_layout=True,
        is_normalized=True,
        input_normalization_factor=1.0,
        hflip_prob=1.0,
        rotation_aug_prob=0.0,
        shift_aug_prob=0.0,
    )


def test_manager_vector_only_updates_configured_input_index() -> None:
    manager = AugmentationsManager(
        AugsManagerConfig(
            vector_helper_config=Vector1dAugmentationConfig(
                keys=(PTAF_Datakey.BBOX_XYWH,),
                error_models=(_constant_bbox_error_model(),),
                target_input_index=1,
            )
        )
    )
    image_batch = torch.zeros((2, 1, 8, 8), dtype=torch.float32)
    label_batch = torch.zeros((2, 4), dtype=torch.float32)

    out_image_batch, out_label_batch = manager(image_batch, label_batch)

    assert torch.allclose(out_image_batch, image_batch)
    assert torch.allclose(out_label_batch, torch.ones_like(label_batch))


def test_manager_image_and_vector_metadata() -> None:
    manager = AugmentationsManager(
        AugsManagerConfig(
            images_helper_config=AugmentationConfig(
                input_data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
                is_torch_layout=True,
                is_normalized=True,
                input_normalization_factor=1.0,
            ),
            vector_helper_config=Vector1dAugmentationConfig(
                keys=(PTAF_Datakey.KEYPOINTS,),
                error_models=(
                    Vector1dErrorModel(
                        variable_name="keypoint_x_bias",
                        shape=(1,),
                        error_type=DistributionType.UNIFORM,
                        parameters=UniformParams(low=3.0, high=3.0),
                        target_keys=(PTAF_Datakey.KEYPOINTS,),
                        target_indices=(0,),
                    ),
                ),
                target_input_index=1,
            ),
        )
    )
    image_batch = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    label_batch = torch.tensor(
        [[4.0, 5.0], [6.0, 7.0]], dtype=torch.float32)

    (out_image_batch, out_label_batch), metadata = manager(
        image_batch, label_batch, return_metadata=True)

    assert isinstance(metadata, AugmentationManagerMetadata)
    assert metadata.image_transform_metadata is not None
    assert metadata.vector_error is not None
    assert torch.allclose(out_image_batch, image_batch)
    assert torch.allclose(out_label_batch[:, 0], label_batch[:, 0] + 3.0)
    assert torch.allclose(out_label_batch[:, 1], label_batch[:, 1])
    assert torch.allclose(metadata.vector_error[:, 0], torch.full((2,), 3.0))
    assert torch.allclose(metadata.vector_error[:, 1], torch.zeros(2))
    assert metadata.image_transform_metadata.combined_matrix_3x3.shape == (2, 3, 3)


def test_manager_adds_vector_error_after_image_transform() -> None:
    """A horizontal flip maps x to W - 1 - x, then the bias is added to the flipped label."""
    manager = AugmentationsManager(
        AugsManagerConfig(
            images_helper_config=_horizontal_flip_config(),
            vector_helper_config=_constant_error_config(
                key=PTAF_Datakey.KEYPOINTS, error=3.0, target_input_index=1),
        )
    )
    image_batch = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    label_batch = torch.tensor([[4.0, 5.0], [6.0, 7.0]], dtype=torch.float32)

    _, out_label_batch = manager(image_batch, label_batch, return_metadata=False)

    expected = torch.tensor([[14.0, 8.0], [12.0, 10.0]])
    assert torch.allclose(out_label_batch, expected)


def test_manager_accepts_inputs_the_image_helper_does_not_use() -> None:
    """The image helper has two data keys, and the batch also holds a range and an index."""
    manager = AugmentationsManager(
        AugsManagerConfig(
            images_helper_config=_horizontal_flip_config(),
            vector_helper_config=_constant_error_config(
                key=PTAF_Datakey.RANGE_TO_COM, error=3.0, target_input_index=2),
        )
    )
    image_batch = torch.zeros((2, 1, 16, 16), dtype=torch.float32)
    label_batch = torch.tensor([[4.0, 5.0], [6.0, 7.0]], dtype=torch.float32)
    range_batch = torch.tensor([[100.0], [200.0]], dtype=torch.float32)
    sample_index = torch.tensor([7, 8])

    outputs, metadata = manager(
        image_batch, label_batch, range_batch, sample_index, return_metadata=True)

    assert len(outputs) == 4
    assert torch.allclose(outputs[1], torch.tensor([[11.0, 5.0], [9.0, 7.0]]))
    assert torch.allclose(outputs[2], torch.tensor([[103.0], [203.0]]))
    assert outputs[3] is sample_index
    assert torch.allclose(metadata.vector_error, torch.full((2, 1), 3.0))
    assert torch.allclose(range_batch, torch.tensor([[100.0], [200.0]]))


def test_manager_rejects_vector_index_outside_the_batch() -> None:
    manager = AugmentationsManager(
        AugsManagerConfig(
            vector_helper_config=_constant_error_config(
                key=PTAF_Datakey.RANGE_TO_COM, error=3.0, target_input_index=2),
        )
    )

    with pytest.raises(IndexError, match="target_input_index=2"):
        manager(torch.zeros((2, 1, 8, 8)), torch.zeros((2, 1)))


def test_manager_plug_vector_helper_replaces_config() -> None:
    manager = AugmentationsManager(AugsManagerConfig())
    vector_helper = Vector1dAugmentationHelper(
        Vector1dAugmentationConfig(
            keys=(PTAF_Datakey.BBOX_XYWH,),
            error_models=(_constant_bbox_error_model(),),
            target_input_index=1,
        )
    )

    manager.plug_vector_augs_helper(vector_helper)

    assert manager.vector_augs_helper is vector_helper
    assert manager.config.vector_helper_config is vector_helper.config
