"""Check which state follows the best model and which continues from the latest epoch."""

import copy
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from pyTorchAutoForge.optimization.training import (
    BestCheckpointAction,
    LoaderConfig,
    LoaderState,
    LossTerm,
    RecoverySelection,
    RequestSource,
    StartCheckpoint,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    build_loader,
)
from tests.training_helpers import Assert_state_equal

pytestmark = pytest.mark.integration


def _Sample(index):
    """Return a 1x2 float64 sample that draws from the Python, NumPy and torch generators."""
    return torch.tensor(
        [[index / 10 + random.random(), np.random.rand() + float(torch.rand(()))]],
        dtype=torch.float64,
    )


class _RandomDataset(Dataset):
    """Two random samples built by _Sample."""

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return _Sample(index)[0]


class _DataCounter:
    """Count training batches as a data-progress component.

    load_state_dict draws from all three generators, so a restore that does not keep the
    generator state changes the later data. With fail_forward, a load of the value 6 fails.
    """

    def __init__(self, fail_forward=False):
        self.value = torch.tensor(0)
        self.fail_forward = fail_forward

    def state_dict(self):
        # Intentionally alias live storage: transition capture must deep-copy it.
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value.copy_(state["value"])
        random.random()
        np.random.rand()
        torch.rand(())
        if self.fail_forward and int(self.value) == 6:
            raise RuntimeError("data forward restore interrupted")


class _TeacherStep:
    """MSE step with a teacher average and a queue of committed predictions.

    Each committed update moves the teacher by teacher = 0.9 * teacher + 0.1 * model and
    appends the predictions of the update to the queue. An aborted update drops them.
    """

    def __init__(self, model, teacher, data_counter):
        self.model = model
        self.teacher = teacher
        self.data_counter = data_counter
        self.queue = torch.empty(0, dtype=torch.float64)
        self.pending = torch.empty(0, dtype=torch.float64)
        self.context = None

    def set_context(self, context):
        self.context = context

    def step(self, model, batch, state=None):
        self.data_counter.value.add_(1)
        prediction = model(batch)
        self.pending = prediction.detach().flatten().clone()
        residual = prediction - 1
        return StepResult(
            losses=(LossTerm("mse", residual.square().sum(), residual.numel()),),
            metrics={"epoch": float(self.context.epoch)},
        )

    def on_optimizer_step(self, context):
        self.queue = torch.cat((self.queue, self.pending))
        self.pending = torch.empty(0, dtype=torch.float64)
        with torch.no_grad():
            for target, parameter in zip(
                self.teacher.parameters(), self.model.parameters(), strict=True
            ):
                target.mul_(0.9).add_(parameter, alpha=0.1)

    def on_step_skipped(self, context):
        self.pending = torch.empty(0, dtype=torch.float64)

    def state_dict(self):
        return {"queue": self.queue, "pending": self.pending}

    def load_state_dict(self, state):
        self.queue = state["queue"].clone()
        self.pending = state["pending"].clone()


def _Scheduler(optimizer):
    """Multiply the learning rate by 0.7 after each epoch."""
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)


def _Reset_optimizer(model):
    """Return the new Adam optimizer used when the BEST stage resets the optimizer."""
    return torch.optim.Adam(model.parameters(), lr=0.003)


def _Score(train, validation):
    """Score each epoch by its epoch number; lower is better, so epoch 0 is the best."""
    return train.step_metrics["epoch"]


def _Construct(data_kind, fail_forward=False):
    """Seed all generators and return the model, its state holders and the data.

    data_kind "source" gives a RequestSource of 2 batches per epoch. "loader" gives a
    shuffled DataLoader over 2 samples in batches of 1. Both give 2 updates per epoch.
    """
    random.seed(91)
    np.random.seed(91)
    torch.manual_seed(91)
    model = nn.Sequential(nn.Linear(2, 3), nn.Dropout(0.2), nn.Linear(3, 1)).double()
    teacher = copy.deepcopy(model)
    data_counter = _DataCounter(fail_forward)
    step = _TeacherStep(model, teacher, data_counter)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    if data_kind == "source":
        data = RequestSource(
            lambda request: _Sample(request.index), source_id="best-forward", num_samples=2
        )
        registered = data
    else:
        data = build_loader(
            _RandomDataset(),
            LoaderConfig(batch_size=1, shuffle=True),
            generator=torch.Generator().manual_seed(92),
        )
        registered = LoaderState(data, data_version="best-loader-v1")
    return model, teacher, data_counter, step, optimizer, data, registered


def _Next_epoch_data(data):
    """Return the data for one epoch; a used-up request source gets 2 more requests."""
    if isinstance(data, RequestSource) and data.committed == data.num_samples:
        data.next_epoch(2)
    return data


def _Snapshot(runner, _data, registered, counter, step, teacher):
    """Record all state at an epoch boundary without advancing a generator."""
    return copy.deepcopy(
        {
            "model": runner.engine.model.state_dict(),
            "teacher": teacher.state_dict(),
            "counter": counter.state_dict(),
            "training_step": step.state_dict(),
            "optimizer": runner.engine.optimizer.state_dict(),
            "scheduler": runner.scheduler.state_dict(),
            "data": registered.state_dict(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
        }
    )


def _Next_batch(data):
    """Return the next batch, to check that the data stream continues at the same place."""
    iterator = iter(_Next_epoch_data(data))
    try:
        return next(iterator).clone()
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


def _Runner(tmp_path, data_kind, reset, fail_forward=False, actions=None, on_epoch_end=None):
    """Run three scored epochs, then start the fourth from the lowest score."""
    model, teacher, counter, step, optimizer, data, registered = _Construct(
        data_kind, fail_forward
    )
    engine = TrainingEngine(model, optimizer, step, auxiliary_modules={"teacher": teacher})
    plan = TrainingPlan(
        "best-forward-v1",
        (
            TrainingStage("ordinary", 3, scheduler_factory=_Scheduler, monitor=_Score),
            TrainingStage(
                "finetune",
                1,
                start_from=StartCheckpoint.BEST,
                reset_optimizer=reset,
                optimizer_factory=_Reset_optimizer if reset else None,
                scheduler_factory=_Scheduler if reset else None,
                carry_scheduler=not reset,
            ),
        ),
    )
    supplied_actions = (
        actions
        if actions is not None
        else {
            "data": BestCheckpointAction.KEEP_CURRENT,
            "counter": BestCheckpointAction.KEEP_CURRENT,
            "_training_step": BestCheckpointAction.RESTORE,
        }
    )
    runner = TrainingPlanRunner(
        engine,
        plan,
        run_dir=tmp_path,
        components={"data": registered, "counter": counter},
        best_checkpoint_actions=supplied_actions,
        on_epoch_end=on_epoch_end,
        recovery=RecoverySelection.full(),
    )
    return runner, data, registered, counter, step, teacher


@pytest.mark.parametrize("data_kind", ["source", "loader"])
@pytest.mark.parametrize("reset", [False, True])
def test_best_keeps_stochastic_data_rng_counters_and_selected_correlated_state(
    tmp_path, data_kind, reset
):
    # Epoch one has the lowest score. Epoch three is the last before fine-tuning.
    snapshots: dict[int, dict[str, object]] = {}

    def record(model, epoch):
        if epoch.progress.global_epoch in (1, 3):
            snapshots[epoch.progress.global_epoch] = _Snapshot(*run_state)

    run_state = _Runner(tmp_path / "run", data_kind, reset, on_epoch_end=record)
    runner, data, _, counter, step, _ = run_state
    starts = []

    def loader(progress):
        if progress.stage_index == 1:
            starts.append(_Snapshot(*run_state))
        return _Next_epoch_data(data)

    runner.run(loader)

    # Check the transition directly, before the next batch can change any state.
    (start,) = starts
    for name in ("model", "teacher", "training_step"):
        Assert_state_equal(start[name], snapshots[1][name])
    for name in ("counter", "data", "python_rng", "numpy_rng", "torch_rng"):
        Assert_state_equal(start[name], snapshots[3][name])
    if reset:
        assert not start["optimizer"]["state"]
        assert start["optimizer"]["param_groups"][0]["lr"] == 0.003
    else:
        for name in ("optimizer", "scheduler"):
            Assert_state_equal(start[name], snapshots[1][name])

    # The eight examples span four epochs. The queue retains only the best
    # epoch and the last epoch, with two entries from each.
    assert runner.engine.epoch == 4
    assert runner.engine.optimizer_steps == 8
    assert int(counter.value) == 8
    assert step.queue.numel() == 4
    if data_kind == "source":
        assert data.committed == data.attempts == 8
    final = _Snapshot(*run_state)
    next_batch = _Next_batch(data)

    # Resume at the transition and check the next sample as well as the final state.
    restored = _Runner(tmp_path / "resume", data_kind, reset)
    resumed, resumed_data, *_ = restored
    resumed.run(
        lambda progress: _Next_epoch_data(resumed_data),
        resume=tmp_path / "run" / "recovery" / "stage-1-initialized.pt",
    )
    Assert_state_equal(_Snapshot(*restored), final)
    Assert_state_equal(_Next_batch(resumed_data), next_batch)
    assert resumed.engine.epoch == 4
    assert resumed.engine.optimizer_steps == 8


def test_best_requires_complete_actions_and_rejects_changed_actions(tmp_path):
    # Leave the counter and step without an action so the runner refuses to start.
    with pytest.raises(ValueError, match="explicit actions"):
        _Runner(
            tmp_path / "missing",
            "source",
            False,
            actions={"data": BestCheckpointAction.KEEP_CURRENT},
        )
    assert not (tmp_path / "missing").exists()

    # Resume a complete run after changing the data source from keep to restore.
    runner, data, *_ = _Runner(tmp_path / "run", "source", False)
    runner.run(lambda progress: _Next_epoch_data(data))
    changed = {
        "data": BestCheckpointAction.RESTORE,
        "counter": BestCheckpointAction.KEEP_CURRENT,
        "_training_step": BestCheckpointAction.RESTORE,
    }
    rejected, rejected_data, *_ = _Runner(tmp_path / "rejected", "source", False, actions=changed)
    with pytest.raises(ValueError, match="actions changed"):
        rejected.run(
            lambda progress: _Next_epoch_data(rejected_data),
            resume=tmp_path / "run" / "recovery" / "stage-1-initialized.pt",
            allow_changed_future_stages=True,
        )

    assert not (tmp_path / "rejected").exists()


def test_failed_data_restore_can_resume_from_the_previous_checkpoint(tmp_path):
    # After 3 epochs the counter holds 6, so the counter load at the BEST transition fails.
    failed, data, *_ = _Runner(tmp_path / "failed", "source", False, fail_forward=True)
    with pytest.raises(RuntimeError, match="data forward restore interrupted"):
        failed.run(lambda progress: _Next_epoch_data(data))
    assert not failed.engine.state_valid
    assert not failed.engine.checkpoint_ready
    assert not (tmp_path / "failed" / "recovery" / "stage-1-initialized.pt").exists()

    # Repeat the transition from the last successful checkpoint and compare
    # with a run whose data counter never failed.
    resumed = _Runner(tmp_path / "resumed", "source", False)
    resumed[0].run(lambda progress: _Next_epoch_data(resumed[1]), resume=tmp_path / "failed")
    actual = _Snapshot(*resumed)
    next_batch = _Next_batch(resumed[1])
    baseline = _Runner(tmp_path / "baseline", "source", False)
    baseline[0].run(lambda progress: _Next_epoch_data(baseline[1]))
    Assert_state_equal(actual, _Snapshot(*baseline))
    Assert_state_equal(next_batch, _Next_batch(baseline[1]))
    assert resumed[0].engine.epoch == 4
    assert resumed[0].engine.optimizer_steps == 8
