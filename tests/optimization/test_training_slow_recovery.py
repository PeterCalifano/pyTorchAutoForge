"""Test resume of a two-stage track-fitting plan with two spawned loader workers.

The objective adds a masked tracking error and a contrastive term over two noisy views
of each track. A run interrupted in the second stage is resumed, by a full resume or by a
selected load of every component into a one-stage plan, and must end in the state of an
uninterrupted run. The tests are marked slow and run only with ``--run-slow``.
"""

import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pyTorchAutoForge.optimization.training import (
    LoaderState,
    LossTerm,
    RecoveryComponent,
    RecoverySelection,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
)
from tests.training_helpers import Assert_state_equal

pytestmark = [pytest.mark.slow, pytest.mark.integration]


class PointTracks(Dataset):
    """Sample masked tracks and generate two noisy views in each worker."""

    def __len__(self):
        return 12

    def __getitem__(self, index):
        # Each sample has its own seeded generator for the track, so it does not depend on
        # the worker that builds it. The view noise uses the worker's global generator.
        generator = torch.Generator().manual_seed(814 + index)
        time = torch.linspace(0, 1, 8)[:, None]
        position = torch.randn(1, 6, generator=generator)
        velocity = torch.randn(1, 6, generator=generator) * 0.2
        points = position + time * velocity + 0.03 * torch.sin(time * 4)
        noisy = points + torch.randn_like(points) * 0.02
        paired = points + torch.randn_like(points) * 0.02

        # The first 5 to 8 of the 8 time steps are valid, depending on index % 4.
        valid = torch.arange(8) < 5 + index % 4
        return {
            "input": noisy,
            "paired": paired,
            "target": points[..., :2],
            "valid": valid,
            "id": index,
        }


class TrackModel(nn.Module):
    """GRU encoder with a 2D track head and the last hidden state as the embedding."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.GRU(6, 12, batch_first=True)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(12, 2)

    def forward(self, points):
        features, _ = self.encoder(points)
        return {"tracks": self.head(self.dropout(features)), "embedding": features[:, -1]}


class TrackObjective:
    """Masked tracking loss plus a contrastive term over a window of batches.

    The training step records sample IDs for recovery.
    """

    def __init__(self):
        self.consumed = []

    def step(self, model, batch, state=None):
        self.consumed.extend(batch["id"].tolist())
        prediction = model(batch["input"])
        paired = model(batch["paired"])
        error = prediction["tracks"][batch["valid"]] - batch["target"][batch["valid"]]
        return StepResult(
            losses=(LossTerm("tracking", error.square().sum(), error.numel()),),
            outputs=(prediction["embedding"], paired["embedding"]),
        )

    def reduce_window(self, results):
        # Contrastive term: the two views of the same track are the positive pair, so the
        # target class of row i is i. The temperature is 0.2.
        first = nn.functional.normalize(torch.cat([result.outputs[0] for result in results]), dim=1)
        second = nn.functional.normalize(
            torch.cat([result.outputs[1] for result in results]), dim=1
        )
        similarities = first @ second.T / 0.2
        contrastive = nn.functional.cross_entropy(similarities, torch.arange(len(first)))

        # Pool the tracking error of the window over its total count of valid values.
        terms = [term for result in results for term in result.losses]
        tracking = torch.stack([term.total for term in terms]).sum() / sum(
            term.count for term in terms
        )
        return StepResult(objective=tracking + 0.05 * contrastive)

    def state_dict(self):
        return {"consumed": self.consumed.copy()}

    def load_state_dict(self, state):
        self.consumed = list(state["consumed"])


def _Optimizer(model):
    """Return the AdamW optimizer used by every stage."""
    return torch.optim.AdamW(model.parameters(), lr=0.003)


def _Scheduler(optimizer):
    """Multiply the learning rate by 0.7 after each epoch."""
    return torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.7)


def _Build(tmp_path, name, plan, recovery=None):
    """Return a seeded runner and its two-worker loader.

    12 samples in batches of 2 give 6 batches; windows of 2 batches give 3 updates per
    epoch.
    """
    from pyTorchAutoForge.optimization.training import EngineConfig

    torch.manual_seed(113)
    model = TrackModel()
    loader = DataLoader(
        PointTracks(),
        batch_size=2,
        shuffle=True,
        num_workers=2,
        prefetch_factor=3,
        multiprocessing_context="spawn",
        generator=torch.Generator().manual_seed(915),
    )
    engine = TrainingEngine(
        model, _Optimizer(model), TrackObjective(), EngineConfig(window_batches=2)
    )
    runner = TrainingPlanRunner(
        engine,
        plan,
        run_dir=tmp_path / name,
        components={"tracks": LoaderState(loader, data_version="point-tracks-v1")},
        recovery=recovery,
    )
    return runner, loader


def _Snapshot(runner, loader):
    """Return a deep copy of the state the test compares."""
    return copy.deepcopy(
        {
            "model": runner.engine.model.state_dict(),
            "optimizer": runner.engine.optimizer.state_dict(),
            "scheduler": runner.scheduler.state_dict(),
            "training_step": runner.engine.training_step.state_dict(),
            "rng": loader.generator.get_state(),
            "epoch": runner.engine.epoch,
            "updates": runner.engine.optimizer_steps,
        }
    )


@pytest.mark.parametrize("selected", [False, True])
def test_synthetic_masked_full_track_objective_multiworker_multistage_recovery(tmp_path, selected):
    plan = TrainingPlan(
        "point-track-training-v1",
        (
            TrainingStage("warmup", 1, scheduler_factory=_Scheduler),
            TrainingStage(
                "refine",
                2,
                optimizer_factory=_Optimizer,
                reset_optimizer=True,
                scheduler_factory=_Scheduler,
            ),
        ),
    )
    # Uninterrupted run: 3 epochs of 3 updates, and 3 * 12 = 36 consumed samples.
    baseline, loader = _Build(tmp_path, "baseline", plan)
    before = copy.deepcopy(baseline.engine.model.state_dict())
    baseline.run(lambda progress: loader)
    expected = _Snapshot(baseline, loader)

    assert expected["epoch"] == 3
    assert expected["updates"] == 9
    assert len(expected["training_step"]["consumed"]) == 36
    assert any(not torch.equal(value, expected["model"][name]) for name, value in before.items())

    # Fail at the start of the second epoch of "refine", after its first epoch was saved.
    interrupted, loader = _Build(tmp_path, "interrupted", plan, RecoverySelection.full())

    def interrupt(progress):
        if progress.stage_index == 1 and progress.stage_epoch == 1:
            raise RuntimeError("interrupt after refined epoch publication")
        return loader

    with pytest.raises(RuntimeError, match="after refined epoch"):
        interrupted.run(interrupt)
    checkpoint = tmp_path / "interrupted/recovery/last.pt"

    # The selected path loads every component into a new one-stage plan that runs the
    # missing epoch. The other path resumes the same plan.
    if selected:
        fresh_plan = TrainingPlan(
            "fresh-point-track-stage-v1",
            (
                TrainingStage(
                    "selected-refine",
                    1,
                    optimizer_factory=_Optimizer,
                    reset_optimizer=True,
                    scheduler_factory=_Scheduler,
                ),
            ),
        )
        resumed, resumed_loader = _Build(tmp_path, "resumed", fresh_plan)
        selection = RecoverySelection.selected(
            list(RecoveryComponent),
            registered_components=["tracks", "_training_step", "_scheduler"],
        )
        resumed.run(
            lambda progress: resumed_loader,
            init_checkpoint=checkpoint,
            init_selection=selection,
        )
    else:
        resumed, resumed_loader = _Build(tmp_path, "resumed", plan)
        resumed.run(lambda progress: resumed_loader, resume=checkpoint)

    Assert_state_equal(_Snapshot(resumed, resumed_loader), expected)
    assert (tmp_path / "resumed/model.pth").is_file()
    assert not (tmp_path / "resumed/recovery").exists()
