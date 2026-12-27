"""Check AMP accumulation, an overflow, BEST and resume against four scalar updates.

Run with ``PTAF_RUN_CUDA_INTEGRATION=1``, ``--run-gpu`` and ``--run-slow``.
"""

import os
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from pyTorchAutoForge.optimization.training import (
    EngineConfig,
    EpochResult,
    LossTerm,
    RecoverySelection,
    StageProgress,
    StartCheckpoint,
    StepContext,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
)
from tests.helpers import RequireCudaUsable

pytestmark = [pytest.mark.slow, pytest.mark.integration, pytest.mark.gpu]


class AmpStep:
    """Inject one infinite gradient and record which updates reached the model."""

    context: StepContext

    def __init__(self) -> None:
        """Keep separate counts and scale observations for each run."""
        self.commits = 0
        self.aborts = 0
        self.scales: list[float] = []

    def set_context(self, context: StepContext) -> None:
        """Read the progress and AMP scale before each forward pass."""
        self.context = context

    def step(self, model: nn.Module, batch: Tensor, state: None = None) -> StepResult[None]:
        """Regress against 1/4 and force an overflow on the second epoch's first batch."""
        prediction_ = model(batch)
        if len(batch) != 6:
            self.scales.append(self.context.grad_scale)
        if self.context.stage_name == "ordinary" and self.context.epoch == 1 and len(batch) == 2:
            prediction_.register_hook(lambda gradient: gradient * float("inf"))
        residual_ = prediction_ - 0.25
        return StepResult(
            losses=(LossTerm("squared_error", residual_.square().sum(), residual_.numel()),),
            metrics={"epoch": float(self.context.epoch)},
        )

    def on_optimizer_step(self, context: StepContext) -> None:
        """Count each finite update."""
        self.commits += 1

    def on_step_skipped(self, context: StepContext) -> None:
        """Count overflows separately from updates."""
        self.aborts += 1


def _Score(training: EpochResult, validation: EpochResult | None) -> float:
    """Select the first epoch so the final stage must restore it."""
    return training.step_metrics["epoch"]


def test_cuda_amp_unequal_accumulation_inf_skip_best_and_full_recovery(tmp_path: Path) -> None:
    if os.environ.get("PTAF_RUN_CUDA_INTEGRATION") != "1":
        pytest.skip("Set PTAF_RUN_CUDA_INTEGRATION=1 to run the CUDA AMP test.")
    RequireCudaUsable()

    # Two unit rows and six zeros give a mean gradient (w - 1/4)/2. The short
    # last group has one unit row, with gradient 2(w - 1/4) before clipping.
    batches_ = [
        torch.ones(2, 1, device="cuda:0"),
        torch.zeros(6, 1, device="cuda:0"),
        torch.ones(1, 1, device="cuda:0"),
    ]
    plan_ = TrainingPlan(
        "amp",
        (
            TrainingStage("ordinary", 3, monitor=_Score),
            TrainingStage("best", 1, start_from=StartCheckpoint.BEST),
        ),
    )

    def Build(
        name: str, recovery: RecoverySelection | None = None
    ) -> tuple[TrainingPlanRunner[Tensor, None], AmpStep]:
        """Start all attempts from the same weight, momentum settings and scale."""
        model_ = nn.Linear(1, 1, bias=False, device="cuda:0")
        with torch.no_grad():
            model_.weight.zero_()
        step_ = AmpStep()
        engine_: TrainingEngine[Tensor, None] = TrainingEngine(
            model_,
            torch.optim.SGD(model_.parameters(), lr=0.25, momentum=0.5),
            step_,
            EngineConfig(
                device="cuda:0",
                amp=True,
                amp_dtype=torch.float16,
                gradient_accumulation_steps=2,
                max_grad_norm=0.25,
            ),
        )
        engine_.scaler = torch.amp.GradScaler("cuda", init_scale=8, growth_interval=1)
        return TrainingPlanRunner(engine_, plan_, run_dir=tmp_path / name, recovery=recovery), step_

    # A finite update doubles the scale. The overflow halves it without stepping.
    # The BEST transition restores the first epoch's scale of 32.
    baseline_, step_ = Build("baseline")
    result_ = baseline_.run(lambda progress: batches_)
    assert [record_.train.optimizer_steps for record_ in result_.history] == [2, 1, 2, 2]
    assert [record_.train.skipped_steps for record_ in result_.history] == [0, 1, 0, 0]
    assert (step_.commits, step_.aborts) == (7, 1)
    assert step_.scales == [8, 16, 32, 16, 32, 64, 32, 64]

    # Interrupt just after the first epoch and recover it in a new runner.
    interrupted_, _ = Build("interrupted", RecoverySelection.full())

    def Interrupt(progress: StageProgress) -> list[Tensor]:
        """Stop before consuming the first batch of the second epoch."""
        if progress.stage_epoch == 1:
            raise RuntimeError("interrupted before epoch two")
        return batches_

    with pytest.raises(RuntimeError, match="interrupted before epoch two"):
        interrupted_.run(Interrupt)
    resumed_, resumed_step_ = Build("resumed")
    reports_ = resumed_.run(
        lambda progress: batches_, resume=tmp_path / "interrupted/recovery/last.pt"
    )
    assert [record_.train.optimizer_steps for record_ in reports_.history] == [1, 2, 2]
    assert (resumed_step_.commits, resumed_step_.aborts) == (5, 1)
    assert resumed_step_.scales == [32, 16, 32, 64, 32, 64]

    # For epoch one the momentum is -1/8 then -5/16 (second gradient clipped
    # to -1/4). Restore weight 7/64 and this momentum for the final stage.
    # The last two momenta are -29/128 and -9/32, giving weights 85/512 and
    # 121/512. Allow for the epsilon in PyTorch's clipping coefficient.
    for runner_ in (baseline_, resumed_):
        engine_ = runner_.engine
        assert (engine_.epoch, engine_.optimizer_steps) == (4, 7)
        weight_ = next(engine_.model.parameters())
        assert weight_.item() == pytest.approx(121 / 512, abs=2e-6)
        momentum_ = engine_.optimizer.state[weight_]["momentum_buffer"]
        assert momentum_.item() == pytest.approx(-9 / 32, abs=2e-6)
        assert engine_.scaler.get_scale() == 128
    assert (tmp_path / "resumed/model.pth").is_file()
    assert not (tmp_path / "resumed/recovery").exists()
