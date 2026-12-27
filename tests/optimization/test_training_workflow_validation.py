"""Check frozen parameters, normalization buffers and recovery with a two-stage fit."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.optimization.training import (
    EngineConfig,
    FrozenBatchNormModeSetter,
    FrozenNormRule,
    FrozenParameterCheck,
    LoaderState,
    ModeSetter,
    ObserverBinding,
    RecoverySelection,
    RunJournal,
    RunResult,
    RunStatus,
    StageProgress,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
    find_resume_checkpoint,
    read_run_status,
)


def _Sgd(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.05)


def _Run(
    run_dir: Path,
    *,
    mode_setter: ModeSetter | None,
    recovery: RecoverySelection | None = None,
    resume: Path | None = None,
    interrupt: bool = False,
) -> tuple[RunResult, FrozenParameterCheck]:
    """Fit the head, then unfreeze the whole model for one epoch."""
    # Keep both the initial weights and the shuffle reproducible on a fresh process.
    torch.manual_seed(3)
    # Omit the bias that BatchNorm subtracts. Its gradient is zero up to rounding.
    model = nn.Sequential(nn.Linear(2, 4, bias=False), nn.BatchNorm1d(4), nn.Linear(4, 1)).double()
    engine: TrainingEngine[Sequence[torch.Tensor], None] = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), lr=0.05),
        TrainingStep.paired(nn.MSELoss()),
        EngineConfig(),
        mode_setter=mode_setter,
    )
    inputs = torch.arange(-12, 12, dtype=torch.float64).reshape(12, 2) / 12
    data = TensorDataset(inputs, inputs.sum(1, keepdim=True))
    loader = DataLoader(
        data, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(7)
    )
    components = {"train": LoaderState(cast(DataLoader[object], loader), data_version="sums")}

    # Stage "head" trains only the last Linear ("2.*") for 2 epochs, so the BatchNorm
    # (layer 1) is frozen there. Stage "all" then trains every parameter for 1 epoch.
    plan = TrainingPlan(
        "verification-test-v1",
        (
            TrainingStage(
                "head", 2, trainable_patterns=("2.*",), reset_optimizer=True, optimizer_factory=_Sgd
            ),
            TrainingStage(
                "all", 1, trainable_patterns=("*",), reset_optimizer=True, optimizer_factory=_Sgd
            ),
        ),
    )

    # The audit is an observer of the runner, so it is built first. Its lambdas read
    # `runner` only when called, after the runner exists.
    runner: TrainingPlanRunner[Sequence[torch.Tensor], None]
    audit = FrozenParameterCheck(
        lambda: runner.engine.model,
        run_dir.parent / f"{run_dir.name}_audit.json",
        optimizer_steps=lambda: runner.engine.optimizer_steps,
    )
    runner = TrainingPlanRunner(
        engine,
        plan,
        run_dir=run_dir,
        components=components,
        observers=(ObserverBinding(audit, critical=True),),
        recovery=recovery,
        scratch_dir=run_dir.parent / f".{run_dir.name}-scratch",
    )

    def train_loader(progress: StageProgress) -> DataLoader[tuple[torch.Tensor, ...]]:
        # Stop before the second epoch so the first shuffle can be recovered.
        if interrupt and progress.global_epoch == 1:
            raise KeyboardInterrupt
        return loader

    return runner.run(train_loader, resume=resume), audit


def _Event(kind: str, **payload: object) -> dict[str, object]:
    return {"kind": kind, "payload": payload}


def test_frozen_parameter_check_on_a_staged_runner_with_bn_and_baseline_controls(
    tmp_path: Path,
) -> None:
    """Freeze the feature extractor and detect unintentional BatchNorm updates."""
    _, audit = _Run(tmp_path / "run", mode_setter=FrozenBatchNormModeSetter())

    # Three records: two epochs of "head", then one of "all".
    head, *_, full = audit.records
    assert head["changed_trainable_tensors"] == 2  # only 2.weight / 2.bias
    # running_mean, running_var and num_batches_tracked of the frozen BatchNorm.
    assert head["frozen_batchnorm_buffers_checked"] == 3
    # Count the projection weight, BatchNorm scale and offset, and the head weight and bias.
    assert full["changed_trainable_tensors"] == 5
    assert full["frozen_batchnorm_buffers_checked"] == 0  # the BatchNorm is trainable
    saved = json.loads((tmp_path / "run_audit.json").read_text())
    assert saved["status"] == "completed"
    assert len(saved["epochs"]) == 3

    # Failure control: the ordinary train mode updates the frozen BatchNorm statistics.
    # The audit is a critical observer, so its error fails the run.
    with (
        pytest.warns(
            UserWarning, match=r"Stage 'head'.*BatchNorm.*in 1\..*FrozenBatchNormModeSetter"
        ),
        pytest.raises(RuntimeError, match=r"Frozen state changed: parameters=\[\] buffers"),
    ):
        _Run(tmp_path / "drift", mode_setter=None)
    assert read_run_status(tmp_path / "drift") is RunStatus.FAILED

    # Stage baseline without a provider: carried across stages, never guessed. Stage "b"
    # starts from the count 5 seen in stage "a"; at 6 one update changed nothing.
    model = nn.Linear(1, 1)
    carried = FrozenParameterCheck(lambda: model)
    carried.emit(_Event("stage_started", stage_name="a"))
    with torch.no_grad():
        model.bias.add_(1.0)
    carried.emit(_Event("epoch_finished", optimizer_steps=5))
    carried.emit(_Event("stage_started", stage_name="b"))
    carried.emit(_Event("epoch_finished", optimizer_steps=5))  # zero updates, unchanged: valid
    with pytest.raises(RuntimeError, match="changed no trainable tensor"):
        carried.emit(_Event("epoch_finished", optimizer_steps=6))

    # A new audit that starts at a resumed stage has seen no count yet.
    resumed = FrozenParameterCheck(lambda: model)
    resumed.emit(_Event("stage_started", stage_name="b", resumed=True))
    with pytest.raises(RuntimeError, match="unknown stage-start update count"):
        resumed.emit(_Event("epoch_finished", optimizer_steps=5))

    # A provider gives the stage-start count 5, so an unchanged epoch at 5 is valid.
    known = FrozenParameterCheck(
        lambda: model, optimizer_steps=lambda: 5, norm_rule=FrozenNormRule.NONE
    )
    known.emit(_Event("stage_started", stage_name="b", resumed=True))
    known.emit(_Event("epoch_finished", optimizer_steps=5))
    assert known.records[0]["changed_this_epoch"] == 0


def test_resumed_audit_counts_only_new_epochs_and_continues_updating(tmp_path: Path) -> None:
    """Finish the interrupted head and train the whole model without saving again."""
    interrupted = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        _Run(
            interrupted,
            mode_setter=FrozenBatchNormModeSetter(),
            recovery=RecoverySelection.full(),
            interrupt=True,
        )
    assert read_run_status(interrupted) is RunStatus.INTERRUPTED
    kinds = [event["kind"] for event in RunJournal.read_events(interrupted)]
    assert kinds.count("epoch_finished") == 1
    assert kinds[-1] == "run_finished"

    # A fresh audit should see only the remaining head epoch and one unfrozen epoch.
    resumed = tmp_path / "resumed"
    result, audit = _Run(
        resumed,
        mode_setter=FrozenBatchNormModeSetter(),
        resume=find_resume_checkpoint(interrupted),
        recovery=None,
    )
    head, full = result.history
    assert (head.progress.global_epoch, head.progress.optimizer_steps) == (2, 6)
    assert (full.progress.global_epoch, full.progress.optimizer_steps) == (3, 9)
    assert [row["frozen_batchnorm_buffers_checked"] for row in audit.records] == [3, 0]
    assert read_run_status(resumed) is RunStatus.COMPLETED
    assert not (resumed / "recovery").exists()

    # Replay the same shuffles to check the selected state across the stage boundary.
    reference, _ = _Run(tmp_path / "continuous", mode_setter=FrozenBatchNormModeSetter())
    for name, value in result.model.state_dict().items():
        assert torch.equal(value, reference.model.state_dict()[name]), name
