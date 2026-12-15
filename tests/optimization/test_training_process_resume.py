"""Resume stochastic training across processes with and without a stage plan."""

from __future__ import annotations

import copy
import os
import random
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from pyTorchAutoForge.optimization.training import (
    LoaderConfig,
    LoaderState,
    LossTerm,
    RecoverySelection,
    ResumeMode,
    StageProgress,
    Stateful,
    StepContext,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    WorkerStartMethod,
    build_loader,
    find_resume_checkpoint,
    load_recovery_checkpoint,
    save_recovery_checkpoint,
)
from tests.training_helpers import Assert_state_equal

pytestmark = [pytest.mark.integration, pytest.mark.slow]


class RandomDataset(Dataset[Tensor]):
    """Draw from Python, NumPy and PyTorch in the process that reads each sample."""

    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> Tensor:
        return torch.tensor([index / 8 + random.random(), np.random.rand() + float(torch.rand(()))])


class TeacherStep:
    """Track committed examples and update a teacher after each optimizer step."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.teacher = copy.deepcopy(model)
        self.queue: list[list[float]] = []
        self.pending: list[list[float]] = []

    def step(self, model: nn.Module, batch: Tensor, state: None = None) -> StepResult[None]:
        self.pending.extend(batch.tolist())
        error = model(batch) - 1
        return StepResult(losses=(LossTerm("mse", error.square().sum(), error.numel()),))

    def on_optimizer_step(self, context: StepContext) -> None:
        self.queue.extend(self.pending)
        self.pending.clear()
        with torch.no_grad():
            for teacher, student in zip(
                self.teacher.parameters(), self.model.parameters(), strict=True
            ):
                teacher.mul_(0.9).add_(student, alpha=0.1)

    def on_step_skipped(self, context: StepContext) -> None:
        self.pending.clear()

    def state_dict(self) -> dict[str, list[list[float]]]:
        return {"queue": self.queue, "pending": self.pending}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.queue = cast(list[list[float]], state["queue"])
        self.pending = cast(list[list[float]], state["pending"])


def _Step_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.StepLR:
    """Use a changing rate so restarting the scheduler changes the update."""
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.7)


def _Run_process(root: Path, workers: int, use_plan: bool, mode: str) -> None:
    """Run a baseline, interruption or resume in a fresh interpreter."""
    # Start the resume from a different random state to expose incomplete restoration.
    torch.set_num_threads(1)
    seed = 1234 if mode == "resume" else 71
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1)
    loader = build_loader(
        RandomDataset(),
        LoaderConfig(batch_size=2, shuffle=True, num_workers=workers),
        generator=generator,
        multiprocessing_context=WorkerStartMethod.SPAWN if workers else None,
    )

    # Exercise dropout, Adam moments, an auxiliary model and the step queue together.
    model = nn.Sequential(nn.Linear(2, 3), nn.Dropout(0.2), nn.Linear(3, 1))
    step = TeacherStep(model)
    optimizer: torch.optim.Optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    engine: TrainingEngine[Tensor, None] = TrainingEngine(
        model, optimizer, step, auxiliary_modules={"teacher": step.teacher}
    )
    components: dict[str, Stateful] = {
        "loader": LoaderState(cast(DataLoader[object], loader), data_version="random-v1")
    }
    if use_plan:
        # Interrupt after the first checkpoint and resume without resetting stage progress.
        plan = TrainingPlan(
            "stochastic", (TrainingStage("fit", 3, scheduler_factory=_Step_scheduler),)
        )
        runner = TrainingPlanRunner(
            engine,
            plan,
            run_dir=root / mode,
            components=components,
            recovery=RecoverySelection.full(),
            resume_mode=ResumeMode.EXACT_EPOCH,
            data_sources=frozenset({"loader"}),
            training_state=frozenset({"_training_step"}),
        )

        def batches(progress: StageProgress) -> DataLoader[Tensor]:
            if mode == "interrupted" and progress.stage_epoch == 1:
                raise RuntimeError("interrupt after one epoch")
            return loader

        if mode == "interrupted":
            with pytest.raises(RuntimeError, match="interrupt after one epoch"):
                runner.run(batches)
            assert runner.engine.epoch == 1
            assert runner.engine.optimizer_steps == 4
            assert find_resume_checkpoint(root / mode).is_file()
            return
        runner.run(batches, resume=root / "interrupted" if mode == "resume" else None)
        assert isinstance(runner.scheduler, torch.optim.lr_scheduler.StepLR)
        # Read the active engine, which the runner binds to each new stage.
        engine = runner.engine
        optimizer = engine.optimizer
        scheduler = runner.scheduler
        epochs = 3
    else:
        # Check the same epoch boundary in an ordinary Python training loop.
        scheduler = _Step_scheduler(optimizer)
        components.update(training_step=step, scheduler=cast(Stateful, scheduler))
        # In a manual loop the caller registers the training step and scheduler by name.
        sources = frozenset({"loader"})
        state_names = frozenset({"training_step", "scheduler"})
        checkpoint = root / "epoch.pt"
        if mode == "baseline":
            engine.train_epoch(loader)
            scheduler.step()
            save_recovery_checkpoint(
                checkpoint,
                engine,
                components=components,
                data_sources=sources,
                training_state=state_names,
                resume_mode=ResumeMode.EXACT_EPOCH,
            )
        else:
            loaded = load_recovery_checkpoint(
                checkpoint, engine, components=components,
                data_sources=sources, training_state=state_names,
            )
            assert loaded.resume_mode is ResumeMode.EXACT_EPOCH
        engine.train_epoch(loader)
        scheduler.step()
        epochs = 2

    # Eight examples in batches of two give four updates per epoch.
    assert engine.epoch == epochs
    assert engine.optimizer_steps == 4 * epochs
    assert len(step.queue) == 8 * epochs
    assert not step.pending
    assert scheduler.last_epoch == epochs
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.00343 if use_plan else 0.0049)
    state = {
        "model": engine.model.state_dict(),
        "teacher": step.teacher.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "training_step": step.state_dict(),
        "generator": generator.get_state(),
        "torch_rng": torch.get_rng_state(),
        "next_numpy_draw": np.random.random(),
        "python_rng": random.getstate(),
    }

    # Require the same samples, state and next random draws in both processes.
    baseline = root / "baseline.pt"
    if mode == "baseline":
        torch.save(state, baseline)
    else:
        Assert_state_equal(state, torch.load(baseline, weights_only=True))


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("entry", ["checkpoint", "runner"])
def test_resume_in_a_fresh_process_replays_stochastic_training(
    tmp_path: Path, workers: int, entry: str
) -> None:
    """Recreate all components in new processes for both checkpoint entry points."""
    # Import the tested source tree even when the working directory is temporary.
    root = Path(__file__).resolve().parents[2]
    paths = [str(root), *filter(None, os.environ.get("PYTHONPATH", "").split(os.pathsep))]
    modes = ("baseline", "interrupted", "resume") if entry == "runner" else ("baseline", "resume")
    for mode in modes:
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                str(tmp_path),
                str(workers),
                entry,
                mode,
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _Run_process(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3] == "runner", sys.argv[4])
