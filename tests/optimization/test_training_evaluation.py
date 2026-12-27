"""Exercise validation preflight and restoration of training state.

Evaluation must leave the training state as it found it: random generators, the last
update outcome and the checkpoint boundary. When a restore fails, the engine must be
marked invalid so that no checkpoint can be saved from it.
"""

from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    LossTerm,
    StepOutcome,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
    save_recovery_checkpoint,
)
from tests.training_helpers import Assert_cleanup_message, Build_epoch_engine, EpochStep

pytestmark = pytest.mark.integration


def test_evaluation_restores_the_batch_sampler_generator():
    from torch.utils.data import BatchSampler, RandomSampler

    # The generator is reachable only through loader.batch_sampler.sampler, not through
    # loader.sampler or loader.generator.
    generator = torch.Generator().manual_seed(615)
    data = TensorDataset(torch.arange(8, dtype=torch.float32).reshape(8, 1), torch.ones(8, 1))
    loader = DataLoader(
        data,
        batch_sampler=BatchSampler(
            RandomSampler(data, generator=generator),
            batch_size=2,
            drop_last=False,
        ),
    )
    model = nn.Linear(1, 1)
    step = TrainingStep.paired(nn.MSELoss(), name="mse")
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), step)
    before = generator.get_state().clone()

    engine.evaluate(loader)

    # The shuffle drew from the generator, so only a restore brings back the old state.
    assert torch.equal(generator.get_state(), before)


@pytest.mark.parametrize("failure", ["empty", "zero_budget"])
def test_evaluation_preflight_failure_preserves_valid_checkpoint_boundary(tmp_path, failure):
    # One training epoch with one batch leaves the engine at epoch 1 after one update.
    model = nn.Linear(1, 1)
    step = TrainingStep.paired(nn.MSELoss(), name="mse")
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), step)
    batch = (torch.ones(1, 1), torch.ones(1, 1))
    engine.train_epoch([batch])

    # An empty loader and a zero batch budget both fail before the first batch.
    with pytest.raises(ValueError, match="Empty phases" if failure == "empty" else "max_batches"):
        engine.evaluate(
            [] if failure == "empty" else [batch],
            max_batches=0 if failure == "zero_budget" else None,
        )

    # The engine is still at the boundary of epoch 1, so a checkpoint can be saved.
    assert engine.state_valid
    assert engine.checkpoint_ready
    assert not engine.phase_active
    assert engine.epoch == engine.optimizer_steps == 1
    save_recovery_checkpoint(tmp_path / "still-valid.pt", engine)


@pytest.mark.parametrize("strategy", list(AccumulationStrategy))
def test_validation_no_loss_does_not_replace_last_step_outcome(strategy):
    # Exclude the all-zero batch because its loss count is zero.
    class Optional(EpochStep):
        def loss_counts(self, batch):
            return {"mse": float(batch.numel()) if bool(batch.any()) else 0.0}

        def step(self, model, batch, state=None):
            prediction = model(batch)
            return StepResult(
                losses=(LossTerm("mse", prediction.square().sum(), self.loss_counts(batch)["mse"]),)
            )

    engine = Build_epoch_engine(strategy=strategy)
    engine.training_step = Optional()
    engine.train_epoch([torch.ones(2, 1, dtype=torch.float64)])
    assert engine.last_step_outcome is StepOutcome.STEPPED

    # Validation on a zero batch has no loss and must keep the outcome of the training update.
    assert engine.evaluate([torch.zeros(2, 1, dtype=torch.float64)]).loss is None
    assert engine.last_step_outcome is StepOutcome.STEPPED


def test_evaluation_restores_a_named_step_once(tmp_path: Path) -> None:
    """Check that the training step keeps its training data after a validation pass."""
    class SampleHistoryStep:
        def __init__(self) -> None:
            self.samples: list[float] = []
            self.restores: list[list[float]] = []

        def state_dict(self) -> dict[str, list[float]]:
            return {"samples": self.samples}

        def load_state_dict(self, state: Mapping[str, object]) -> None:
            samples = state["samples"]
            assert isinstance(samples, list)
            self.samples = samples
            self.restores.append(list(samples))

        def step(
            self, model: nn.Module, batch: torch.Tensor, state: None = None
        ) -> StepResult[None]:
            self.samples.append(batch.item())
            return StepResult(losses=(LossTerm("mse", model(batch).square().sum(), 1),))

    # Register the same object as both the training step and a named component.
    model = nn.Linear(1, 1)
    step = SampleHistoryStep()
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), lr=0.1), step)
    runner = TrainingPlanRunner(
        engine,
        TrainingPlan("named-step", (TrainingStage("fit", 1),)),
        run_dir=tmp_path / "run",
        components={"training_step": step},
        eval_on_start=False,
        load_best_model_at_end=False,
    )
    runner.run(
        lambda _: [torch.tensor([[2.0]])],
        validation_loader=lambda _: [torch.tensor([[3.0]])],
    )

    # Count the single restore of the trained queue. Stage setup can load an empty queue.
    assert step.samples == [2.0]
    assert step.restores.count([2.0]) == 1


@pytest.mark.parametrize("primary", [False, True])
def test_validation_restore_failure_invalidates_and_preserves_primary(tmp_path, primary):
    # Force restoring the pre-validation state to fail, regardless of how many
    # snapshots the runner needs to manage stage changes.
    class Component:
        validating = False

        def state_dict(self):
            return {"value": 1}

        def load_state_dict(self, state):
            if self.validating:
                raise OSError("validation restoration failed")

    component = Component()

    def validation_policy(progress):
        component.validating = True
        if primary:
            raise RuntimeError("primary validation failure")

    runner = TrainingPlanRunner(
        Build_epoch_engine(),
        TrainingPlan(
            "outer-validation-v1",
            (
                TrainingStage(
                    "s",
                    1,
                    on_validation_epoch_start=validation_policy,
                    version="outer-validation-v1",
                ),
            ),
        ),
        run_dir=tmp_path / "run",
        components={"component": component},
    )

    with pytest.raises(RuntimeError if primary else OSError) as captured:
        runner.run(
            lambda progress: [torch.ones(2, 1, dtype=torch.float64)],
            validation_loader=lambda progress: [torch.ones(2, 1, dtype=torch.float64)],
        )

    # The policy error stays the raised error, and the restore failure is added as a note.
    if primary:
        assert str(captured.value) == "primary validation failure"
        Assert_cleanup_message(captured.value, "validation restoration")

    # The component failure must not prevent the model mode from being restored.
    assert runner.engine.model.training

    # A failed restore leaves the state unknown, so the engine refuses to checkpoint.
    assert not runner.engine.state_valid
    assert not runner.engine.checkpoint_ready
    with pytest.raises(RuntimeError, match="valid phase or stage boundary"):
        save_recovery_checkpoint(tmp_path / "invalid.pt", runner.engine)
