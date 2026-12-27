"""Verify plateau scheduling, warm starts and explicit future-stage changes on one weight."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.optim import SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau

from pyTorchAutoForge.api.torch import SaveModel
from pyTorchAutoForge.optimization.training import (
    RecoverySelection,
    StageProgress,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
)

pytestmark = pytest.mark.integration


def _Build_runner(
    directory: Path, plan: TrainingPlan, *, momentum: float = 0.0
) -> TrainingPlanRunner[tuple[Tensor, Tensor], None]:
    """Start each attempt at weight zero with a step of one quarter."""
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.zero_()
    engine_: TrainingEngine[tuple[Tensor, Tensor], None] = TrainingEngine(
        model_,
        SGD(model_.parameters(), lr=0.25, momentum=momentum),
        TrainingStep.paired(nn.MSELoss()),
    )
    return TrainingPlanRunner(engine_, plan, run_dir=directory, recovery=RecoverySelection.full())


def _Batch(progress: StageProgress) -> list[tuple[Tensor, Tensor]]:
    """Use one sample with loss (w - 1) squared in every epoch."""
    return [(torch.ones(1, 1), torch.ones(1, 1))]


def test_plateau_reduces_the_rate_after_a_tie_and_patience_stops_on_a_worse_score(
    tmp_path: Path,
) -> None:
    scores_ = iter((2.0, 2.0, 3.0))

    def Plateau(optimizer: torch.optim.Optimizer) -> ReduceLROnPlateau:
        """Halve the rate on any non-improving epoch."""
        return ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=0)

    stage_ = TrainingStage(
        "train",
        5,
        scheduler_factory=Plateau,
        monitor=lambda train, valid: next(scores_),
        early_stopping_patience=2,
        version="fixed-selection-sequence",
    )
    runner_ = _Build_runner(tmp_path / "run", TrainingPlan("plateau", (stage_,)))
    result_ = runner_.run(_Batch)

    # SGD first halves the distance to 1 twice, reaching 1/2 and 3/4. The tie
    # halves the rate before the third update, so the last weight is 13/16.
    assert len(result_.history) == runner_.engine.epoch == runner_.engine.optimizer_steps == 3
    assert [record_.learning_rates for record_ in result_.history] == [(0.25,), (0.125,), (0.0625,)]
    assert runner_.engine.model(torch.ones(1, 1)).item() == 13 / 16
    assert result_.best_epoch == 1
    assert result_.best_score == 2.0
    assert result_.model(torch.ones(1, 1)).item() == 0.5

    # The journal distinguishes patience from a user predicate or the epoch budget.
    events_ = (result_.run_dir / "events.jsonl").read_text().splitlines()
    finished_ = [
        event_ for line_ in events_ if (event_ := json.loads(line_))["kind"] == "stage_finished"
    ]
    assert finished_[0]["payload"]["reason"] == "early_stopping"

    # A resumed run needs the same stopping decision and the same earlier selection.
    state_ = torch.load(tmp_path / "run/recovery/last.pt", weights_only=True)
    assert state_["metadata"]["stage_complete"] is True
    assert state_["metadata"]["bad_epochs"] == 2
    assert state_["metadata"]["best_path"].endswith("stage-0-best-epoch-1.pt")


def test_future_warm_start_replaces_weights_before_optimizer_reset(tmp_path: Path) -> None:
    warm_path_ = tmp_path / "produced-later.pth"

    def Load_batches(progress: StageProgress) -> list[tuple[Tensor, Tensor]]:
        """Supply the warm-start file only after the first stage has begun."""
        if progress.stage_index == 0:
            model_ = nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model_.weight.fill_(0.75)
            SaveModel(model_, warm_path_)
        return _Batch(progress)

    def Optimizer(model: nn.Module) -> SGD:
        """Change both the rate and momentum at the stage boundary."""
        return SGD(model.parameters(), lr=0.125, momentum=0.5)

    plan_ = TrainingPlan(
        "warm",
        (
            TrainingStage("ordinary", 1),
            TrainingStage(
                "finetune",
                2,
                warm_start=warm_path_,
                reset_optimizer=True,
                optimizer_factory=Optimizer,
            ),
        ),
    )
    runner_ = _Build_runner(tmp_path / "run", plan_)
    runner_.run(Load_batches)

    # The source contains 1/2. Fine-tuning starts at 3/4 with fresh momentum.
    # Gradients -1/2 and -3/8 give momenta -1/2 and -5/8 and weights 13/16 and 57/64.
    assert runner_.engine.model(torch.ones(1, 1)).item() == 57 / 64
    directory_ = tmp_path / "run/recovery"
    before_ = torch.load(directory_ / "stage-1-before.pt", weights_only=True)
    assert before_["model"]["weight"].item() == 0.5
    checkpoint_ = directory_ / "stage-1-initialized.pt"
    state_ = torch.load(checkpoint_, weights_only=True)
    assert state_["metadata"]["transition_extra_sources"] == {
        str(warm_path_.resolve()): hashlib.sha256(warm_path_.read_bytes()).hexdigest()
    }

    # Reload the initialized boundary after the original warm-start weights are gone.
    warm_path_.unlink()
    resumed_ = _Build_runner(tmp_path / "resume", plan_)
    resumed_.run(_Batch, resume=checkpoint_)
    assert resumed_.engine.model(torch.ones(1, 1)).item() == 57 / 64
    assert resumed_.engine.optimizer.param_groups[0]["lr"] == 0.125


def test_changing_future_epochs_requires_opt_in_and_preserves_momentum(tmp_path: Path) -> None:
    first_ = TrainingStage("ordinary", 1)
    original_ = TrainingPlan("fork", (first_, TrainingStage("future", 1)))
    changed_ = TrainingPlan("fork", (first_, TrainingStage("future", 2)))

    def Interrupt(progress: StageProgress) -> list[tuple[Tensor, Tensor]]:
        """Stop when the second stage first asks for data."""
        if progress.stage_index == 1:
            raise RuntimeError("stop before future data")
        return _Batch(progress)

    with pytest.raises(RuntimeError, match="before future data"):
        _Build_runner(tmp_path / "old", original_, momentum=0.5).run(Interrupt)

    # The changed epoch budget applies only to the stage after this checkpoint.
    checkpoint_ = tmp_path / "old/recovery/last.pt"
    state_ = torch.load(checkpoint_, weights_only=True)
    assert state_["metadata"]["stage_index"] == 0
    assert state_["metadata"]["stage_complete"] is True
    rejected_ = _Build_runner(tmp_path / "rejected", changed_, momentum=0.5)
    with pytest.raises(ValueError, match="allow_changed_future_stages=True"):
        rejected_.run(_Batch, resume=checkpoint_)
    assert not rejected_.run_dir.exists()

    # With no optimizer reset, the momenta are -2, -2, -1. A quarter step gives
    # weights 1/2, 1 and 5/4, including the extra epoch of the revised stage.
    forked_ = _Build_runner(tmp_path / "forked", changed_, momentum=0.5)
    forked_.run(_Batch, resume=checkpoint_, allow_changed_future_stages=True)
    assert forked_.engine.model(torch.ones(1, 1)).item() == 1.25
    assert forked_.engine.epoch == forked_.engine.optimizer_steps == 3
    manifest_ = json.loads((tmp_path / "forked/manifest.json").read_text())
    assert manifest_["future_plan_fork"] is True
    assert manifest_["resume"] == str(checkpoint_)
