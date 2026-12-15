"""Train with paired camera transforms that share draws across frames.

A dataset renders a synthetic stereo pair of short image sequences with known camera
geometry. Each epoch policy picks a different crop, and the dataset resizes the images and
updates the labels and intrinsics to match. The training step checks every batch against an oracle
built from the 3D points, then trains a small sequence model on it.
"""

import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset

from pyTorchAutoForge.optimization.training import (
    EpochInfoDelivery,
    LossTerm,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
)

pytestmark = pytest.mark.integration

# Image sizes are (height, width). Each crop is (left, top, width, height) in source pixels.
# Epoch policies alternate between the two crops.
SOURCE_HW = (32, 40)
OUTPUT_HW = (32, 40)
CROPS = ((2, 3, 34, 26), (4, 1, 30, 28))


def _Scene(index):
    """Render 2 views x 3 times of 3 moving landmarks, one Gaussian blob per channel.

    Args:
        index: Sample index. It shifts all points along x so that samples differ.

    Returns:
        Images of shape (2, 3, 3, 32, 40), pixel labels of shape (2, 3, 3, 2), world points
        of shape (3, 3, 3), the intrinsics, and the rotations and translations of the views.
    """
    # View 0 is the reference camera. View 1 is rotated 7 degrees about y and shifted.
    angle = math.radians(7)
    rotations = torch.stack(
        (
            torch.eye(3),
            torch.tensor(
                [
                    [math.cos(angle), 0, math.sin(angle)],
                    [0, 1, 0],
                    [-math.sin(angle), 0, math.cos(angle)],
                ]
            ),
        )
    ).double()
    translations = torch.tensor([[0, 0, 0], [-0.45, 0.02, 0.05]]).double()
    intrinsics = torch.tensor([[26, 0, 19.5], [0, 27, 15.5], [0, 0, 1]]).double()

    # Three points move at constant velocity over three times: world is (time, point, xyz).
    points = torch.tensor([[-0.8, -0.6, 4.2], [0.1, 0.2, 4.8], [0.7, 0.45, 5.3]]).double()
    velocity = torch.tensor([[0.08, 0.02, 0.01], [-0.02, 0.06, 0], [0.03, -0.02, 0.02]]).double()
    world = points[None] + torch.arange(3).double()[:, None, None] * velocity[None]
    world[:, :, 0] += index * 0.015

    # Pinhole projection of every point into every view: camera is (view, time, point, xyz).
    camera = torch.einsum("vij,tnj->vtni", rotations, world) + translations[:, None, None]
    projected = camera @ intrinsics.T
    labels = projected[..., :2] / projected[..., 2:]

    # Draw a Gaussian blob with sigma 1.15 pixels at each label. distance has shape
    # (view, time, point, row, column), so each point gets its own channel.
    rows, columns = torch.meshgrid(
        torch.arange(32).double(), torch.arange(40).double(), indexing="ij"
    )
    distance = (columns - labels[..., 0, None, None]).square() + (
        rows - labels[..., 1, None, None]
    ).square()
    # Three distinguishable landmark channels share exactly the same geometry.
    images = torch.exp(-distance / (2 * 1.15**2)).float()
    return images, labels, world, intrinsics, rotations, translations


class PairedTemporalScene(Dataset):
    """Four scenes cropped and resized with the crop chosen by the current epoch policy."""

    def __init__(self):
        self.policy = None

    def __len__(self):
        return 4

    def set_epoch_info(self, epoch_info):
        self.policy = epoch_info

    def __getitem__(self, index):
        assert self.policy is not None
        images, labels, world, intrinsic, rotations, translations = _Scene(index)
        left, top, width, height = CROPS[self.policy.stage_epoch % 2]

        # Map source pixels to output pixels for a crop followed by a resize. Pixel
        # centers sit at +0.5, as in interpolate with align_corners=False.
        scale_x, scale_y = OUTPUT_HW[1] / width, OUTPUT_HW[0] / height
        affine = torch.tensor(
            [
                [scale_x, 0, scale_x * (0.5 - left) - 0.5],
                [0, scale_y, scale_y * (0.5 - top) - 0.5],
                [0, 0, 1],
            ]
        ).double()

        # Resize every (view, time) image, then restore the (view, time, channel) layout.
        cropped = images[..., top : top + height, left : left + width]
        images = functional.interpolate(
            cropped.flatten(0, 1), size=OUTPUT_HW, mode="bilinear", align_corners=False
        ).reshape(2, 3, 3, *OUTPUT_HW)

        # Move the labels with the same affine map and compose it into the intrinsics.
        # Rotations and translations stay unchanged; the source copies let the step check that.
        homogeneous = torch.cat((labels, torch.ones_like(labels[..., :1])), dim=-1)
        transformed = homogeneous @ affine.T
        return {
            "images": images,
            "labels": transformed[..., :2],
            "world": world,
            "intrinsics": affine @ intrinsic,
            "source_intrinsics": intrinsic,
            "rotations": rotations,
            "translations": translations,
            "source_rotations": rotations.clone(),
            "source_translations": translations.clone(),
            "crop": torch.tensor((left, top, width, height)),
            "epoch": self.policy.stage_epoch,
            "version": self.policy.epoch_id,
            "id": index,
        }


class TemporalLandmarkModel(nn.Module):
    """3D convolution over time per view, then a head that predicts 3 points per frame."""

    def __init__(self):
        super().__init__()
        self.features = nn.Conv3d(3, 4, 3, padding=1)
        self.head = nn.Linear(4 * 4 * 5, 6)

    # Fold the views into the batch and move time next to the spatial axes, as Conv3d
    # expects (N, C, T, H, W). The pooled features keep one 4 x 5 map per time step.
    def forward(self, images):
        batch, views, times, channels, height, width = images.shape
        video = images.reshape(batch * views, times, channels, height, width).transpose(1, 2)
        hidden = functional.adaptive_avg_pool3d(self.features(video).relu(), (times, 4, 5))
        points = self.head(hidden.transpose(1, 2).flatten(2))
        return points.reshape(batch, views, times, 3, 2)


class CalibratedSceneStep:
    """Check every sample against an independent geometry oracle, then return a landmark loss."""

    def __init__(self):
        self.context = None
        self.seen = []

    def set_context(self, context):
        self.context = context

    def step(self, model, batch, state=None):
        # All samples of a batch must come from the epoch policy of the current step.
        assert state is None
        assert self.context is not None
        assert all(version == self.context.epoch_id for version in batch["version"])
        assert len(set(batch["epoch"].tolist())) == 1
        for sample in range(len(batch["id"])):
            # Build the oracle from 3D points and scalar resize equations, without
            # using the producer's label transform or affine matrix.
            left, top, width, height = batch["crop"][sample].numpy()
            intrinsic = batch["source_intrinsics"][sample].numpy().copy()
            intrinsic[0, 0] *= OUTPUT_HW[1] / width
            intrinsic[1, 1] *= OUTPUT_HW[0] / height
            intrinsic[0, 2] = (intrinsic[0, 2] - left + 0.5) * OUTPUT_HW[1] / width - 0.5
            intrinsic[1, 2] = (intrinsic[1, 2] - top + 0.5) * OUTPUT_HW[0] / height - 0.5
            np.testing.assert_allclose(batch["intrinsics"][sample].numpy(), intrinsic, atol=1e-12)

            # The crop must not change the camera poses.
            torch.testing.assert_close(
                batch["rotations"][sample], batch["source_rotations"][sample], rtol=0, atol=0
            )
            torch.testing.assert_close(
                batch["translations"][sample], batch["source_translations"][sample], rtol=0, atol=0
            )

            # Reproject the 3D points with the oracle intrinsics for every view and time.
            for view in range(2):
                rotation = batch["source_rotations"][sample, view].numpy()
                translation = batch["source_translations"][sample, view].numpy()
                for time in range(3):
                    camera = batch["world"][sample, time].numpy() @ rotation.T + translation
                    pixels = camera @ intrinsic.T
                    expected = pixels[:, :2] / pixels[:, 2:]
                    np.testing.assert_allclose(
                        batch["labels"][sample, view, time].numpy(), expected, atol=1e-10
                    )
                    # The actual transformed image independently locates every
                    # colored landmark, covering all views and all timestamps.
                    image = batch["images"][sample, view, time].double()
                    rows, columns = torch.meshgrid(
                        torch.arange(32).double(), torch.arange(40).double(), indexing="ij"
                    )
                    support = image.sum((-1, -2))
                    centroid = torch.stack(
                        (
                            (image * columns).sum((-1, -2)) / support,
                            (image * rows).sum((-1, -2)) / support,
                        ),
                        dim=-1,
                    )
                    np.testing.assert_allclose(centroid.numpy(), expected, atol=0.06)
            self.seen.append((int(batch["epoch"][sample]), int(batch["id"][sample])))

        # Train on labels scaled to [0, 1] by the output width and height.
        predictions = model(batch["images"])
        scale = predictions.new_tensor((OUTPUT_HW[1], OUTPUT_HW[0]))
        error = predictions - batch["labels"].float() / scale
        return StepResult(losses=(LossTerm("landmarks", error.square().sum(), error.numel()),))


@pytest.mark.parametrize("workers", [0, pytest.param(2, marks=pytest.mark.slow)])
def test_nonidentity_paired_temporal_geometry_calibration_and_prefetch(tmp_path, workers):
    # Four samples in batches of 2 give 2 steps per epoch. With workers, each worker
    # prefetches 3 batches, so the policy must reach the dataset before the first sample.
    torch.manual_seed(238)
    dataset = PairedTemporalScene()
    loader = DataLoader(
        dataset,
        batch_size=2,
        num_workers=workers,
        prefetch_factor=3 if workers else None,
        timeout=30 if workers else 0,
        generator=torch.Generator().manual_seed(281),
        multiprocessing_context="spawn" if workers else None,
    )
    model = TemporalLandmarkModel()
    before = model.features.weight.detach().clone()
    step = CalibratedSceneStep()
    runner = TrainingPlanRunner(
        TrainingEngine(model, torch.optim.AdamW(model.parameters(), lr=0.01), step),
        TrainingPlan(
            "paired-camera-sequence-v1",
            (TrainingStage("camera-augment", 2, epoch_info_delivery=EpochInfoDelivery.DATASET),),
        ),
        run_dir=tmp_path / "run",
    )

    results = runner.run(lambda progress: loader)

    # Each epoch sees every sample once and the model changes. The landmark mass per epoch
    # is 4 samples x 2 views x 3 times x 3 points x 2 coordinates.
    assert [record.train.optimizer_steps for record in results.history] == [2, 2]
    assert sorted(step.seen) == [(epoch, index) for epoch in range(2) for index in range(4)]
    assert not torch.equal(before, model.features.weight)
    coordinates = 4 * 2 * 3 * 3 * 2
    assert all(
        record.train.term_totals["landmarks"][1] == coordinates for record in results.history
    )


def test_camera_fixture_is_nontrivial_and_ignoring_intrinsics_fails():
    _, labels, _, intrinsic, rotations, translations = _Scene(0)

    # The two views have different poses.
    assert not torch.equal(rotations[0], rotations[1])
    assert not torch.equal(translations[0], translations[1])

    # Each crop moves the principal point by more than half a pixel, so a step that kept
    # the source intrinsics would fail the oracle.
    for left, top, width, height in CROPS:
        updated_principal = torch.tensor(
            [
                (intrinsic[0, 2] - left + 0.5) * OUTPUT_HW[1] / width - 0.5,
                (intrinsic[1, 2] - top + 0.5) * OUTPUT_HW[0] / height - 0.5,
            ]
        )
        assert (updated_principal - intrinsic[:2, 2]).abs().max() > 0.5

    # The landmarks move between times 0 and 1, so the sequence is not static.
    assert (labels[:, 1] - labels[:, 0]).abs().max() > 0.1
