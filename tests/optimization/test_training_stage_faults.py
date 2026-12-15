"""Test resume after a fault at each step of a stage transition.

The test injects one fault before or after each save, load, prepare and journal step
around the transition to the second stage. A resume from the failed run folder must then
give the six hand-calculated updates, including the reset of optimizer momentum.
"""

from pathlib import Path

import pytest
import torch
from torch import nn

from pyTorchAutoForge.optimization.training import (
    MeanLoss,
    RecoverySelection,
    RunJournal,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
    find_resume_checkpoint,
)

pytestmark = pytest.mark.integration


class _InjectedFaultError(OSError):
    """Fault raised by the test, so it cannot be confused with an engine error."""


@pytest.mark.parametrize(
    "boundary", ["before", "source_load", "prepare", "initialized", "journal", "last", "best"]
)
@pytest.mark.parametrize("edge", ["before", "after"])
def test_transition_fault_boundaries_replay_independent_trajectory(
    tmp_path, monkeypatch, boundary, edge
):
    # Stop on either side of one public callback or file operation.
    injected: list[str] = []

    def invoke(name, operation):
        """Raise the fault just before or after a selected operation."""
        matches = name == boundary and not injected
        if matches and edge == "before":
            injected.append(name)
            raise _InjectedFaultError(f"{name}:{edge}")
        result = operation()
        if matches and edge == "after":
            injected.append(name)
            raise _InjectedFaultError(f"{name}:{edge}")
        return result

    # Change the graph and replace the optimizer for the second stage.
    def transform(model):
        return invoke("prepare", lambda: nn.Sequential(model, nn.ReLU()))

    def optimizer_factory(model):
        return torch.optim.SGD(model.parameters(), lr=1 / 16, momentum=0.5)

    def scheduler_factory(optimizer):
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

    def batches(progress):
        value = 1.0 if progress.stage_index == 0 else 2.0
        return [torch.tensor([[value]], dtype=torch.float64) for _ in range(2)]

    plan = TrainingPlan(
        "fault-matrix-v1",
        (
            TrainingStage("ordinary", 1),
            TrainingStage(
                "finetune",
                2,
                model_transform=transform,
                reset_optimizer=True,
                optimizer_factory=optimizer_factory,
                scheduler_factory=scheduler_factory,
            ),
        ),
    )

    def construct(name):
        """Return a runner with full recovery that starts from the initial weights."""
        model = nn.Linear(1, 1, bias=False).double()
        with torch.no_grad():
            model.weight.zero_()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.25, momentum=0.5)

        # Compare each scalar output to one, including after a stage restart.
        loss = MeanLoss("mse", nn.MSELoss(), target=torch.ones_like)
        return TrainingPlanRunner(
            TrainingEngine(model, optimizer, TrainingStep(losses=[loss])),
            plan,
            run_dir=tmp_path / name,
            recovery=RecoverySelection.full(),
        )

    # Intercept the atomic file publication and read through their public APIs.
    replace = Path.replace
    load = torch.load
    emit = RunJournal.emit
    transitioned = False

    def publish(source, target):
        name = Path(target).name
        if name == "stage-1-before.pt":
            return invoke("before", lambda: replace(source, target))
        if name == "stage-1-initialized.pt":
            return invoke("initialized", lambda: replace(source, target))
        if name.startswith("stage-1-best-"):
            return invoke("best", lambda: replace(source, target))
        if transitioned and name == "last.pt":
            return invoke("last", lambda: replace(source, target))
        return replace(source, target)

    def read(path, *args, **kwargs):
        if getattr(path, "name", None) == "stage-1-before.pt":
            return invoke("source_load", lambda: load(path, *args, **kwargs))
        return load(path, *args, **kwargs)

    def record(journal, kind, payload):
        nonlocal transitioned
        if kind == "stage_transition_committed" and payload.get("stage_index") == 1:
            transitioned = True
            return invoke("journal", lambda: emit(journal, kind, payload))
        return emit(journal, kind, payload)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", publish)
        patch.setattr(torch, "load", read)
        patch.setattr(RunJournal, "emit", record)
        with pytest.raises(_InjectedFaultError, match=f"{boundary}:{edge}"):
            construct("failed").run(batches)

    # The fault fired once, and the run folder still holds a checkpoint to resume from.
    assert injected == [boundary]
    checkpoint = find_resume_checkpoint(tmp_path / "failed")
    assert checkpoint.name in {"last.pt", "stage-1-initialized.pt"}

    resumed = construct("resumed")
    resumed.run(batches, resume=tmp_path / "failed")

    # SGD first takes the weight from 0 to 1/2 and 1. The new optimizer
    # then visits 3/4, 1/2, 7/16 and 27/64 as its rate halves each epoch.
    assert resumed.engine.epoch == 3
    assert resumed.engine.optimizer_steps == 6
    weight = resumed.engine.model.get_parameter("0.weight")
    assert weight.item() == 27 / 64
    assert resumed.engine.optimizer.state[weight]["momentum_buffer"].item() == 0.5
    assert resumed.engine.optimizer.param_groups[0]["lr"] == 1 / 64
    assert resumed.scheduler.last_epoch == 2
