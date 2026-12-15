"""Adversarial correctness integrations for updates, modes and restoration."""

import copy
import random

import numpy as np
import pytest
import torch
from torch import nn

from pyTorchAutoForge.optimization.training import (
    BpttMode,
    EngineConfig,
    LossTerm,
    RequestSource,
    StepResult,
    TrainingEngine,
    TrainingStep,
    load_recovery_checkpoint,
    save_recovery_checkpoint,
)
from tests.training_helpers import Mean_squared_output

pytestmark = pytest.mark.integration


def test_scheduled_coefficients_contribute_to_the_weighted_epoch_loss() -> None:
    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(0.5)

    class ScheduledStep:
        def set_context(self, context):
            self.context = context

        # The coefficient is 1 for the first update and 2 for the second, so it changes
        # inside the epoch.
        def step(self, model, batch, state=None):
            return StepResult(
                losses=(
                    LossTerm(
                        "mse",
                        model(batch).square().sum(),
                        batch.numel(),
                        coefficient=float(self.context.optimizer_steps + 1),
                    ),
                )
            )

    batches = [torch.ones(2, 1, dtype=torch.float64), torch.full((3, 1), 2.0, dtype=torch.float64)]
    actual = TrainingEngine(
        model, torch.optim.SGD(model.parameters(), 0.05), ScheduledStep()
    ).train_epoch(batches)
    # The first gradient is 1, so w becomes 0.45. Doubling the second coefficient
    # gives a gradient of 7.2. The two unweighted totals are 0.5 and 2.43.
    assert model.weight.item() == pytest.approx(0.09)
    total, count, coefficient = actual.term_totals["mse"]
    assert total == pytest.approx(2.93)
    assert count == 5
    assert coefficient is None
    assert actual.weighted_term_totals["mse"] == pytest.approx(5.36)
    assert actual.loss == pytest.approx(1.072)


@pytest.mark.parametrize("strategy", ["retain_graphs", "backward_per_microbatch"])
def test_two_additive_terms_have_independent_loss_counts(strategy: str) -> None:
    from pyTorchAutoForge.optimization.training import AccumulationStrategy

    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(0.5)

    # Count the first 1 and 2 rows in the squared loss and every row in the absolute loss.
    batches = [
        (torch.tensor([[1.0], [2.0]], dtype=torch.float64), 1),
        (torch.tensor([[3.0], [4.0], [5.0]], dtype=torch.float64), 2),
    ]

    class MaskedStep:
        # Supply the counts before forward for per-microbatch backward.
        def loss_counts(self, batch):
            return {"short": float(batch[1]), "all": float(len(batch[0]))}

        def step(self, model, batch, state=None):
            prediction = model(batch[0])
            return StepResult(
                losses=(
                    LossTerm("short", prediction[: batch[1]].square().sum(), batch[1]),
                    LossTerm("all", prediction.abs().sum(), len(prediction), 0.3),
                )
            )

    result = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.01),
        MaskedStep(),
        EngineConfig(gradient_accumulation_steps=2, accumulation_strategy=AccumulationStrategy(strategy)),
    ).train_epoch(batches)
    # The squared loss on inputs 1, 3 and 4 has gradient 26/3. The absolute
    # loss on all five inputs adds 0.9. One step subtracts 287/3000 from 0.5.
    assert model.weight.item() == pytest.approx(1213 / 3000)
    assert result.loss == pytest.approx(157 / 60)


# Identity in the forward pass, infinite gradient in the backward pass.
class InfiniteGradient(torch.autograd.Function):
    @staticmethod
    def forward(context, values):
        return values.clone()

    @staticmethod
    def backward(context, gradient):
        return torch.full_like(gradient, float("inf"))


@pytest.mark.parametrize("amp", [False, True])
def test_nonfinite_gradient_skips_the_step_and_calls_on_step_skipped(amp):
    model = nn.Linear(1, 1)
    before = copy.deepcopy(model.state_dict())

    class InfiniteGradientStep:
        commits = 0
        aborts = 0

        def step(self, model, batch, state=None):
            return StepResult(objective=InfiniteGradient.apply(model(batch)).sum())

        def on_optimizer_step(self, context):
            self.commits += 1

        def on_step_skipped(self, context):
            self.aborts += 1

    # Weight decay would change the weights in any optimizer step, so the parameter check
    # at the end detects a step that should not happen.
    step = InfiniteGradientStep()
    updates = []
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.1, weight_decay=1),
        step,
        EngineConfig(amp=amp, amp_dtype=torch.bfloat16),
        on_step_end=lambda step: updates.append(step),
    )
    # With AMP the update is skipped and counted. Without AMP the engine raises.
    if amp:
        result = engine.train_epoch([torch.ones(1, 1)])
        assert result.skipped_steps == 1
        assert result.optimizer_steps == 0
    else:
        with pytest.raises(FloatingPointError, match="Nonfinite gradient"):
            engine.train_epoch([torch.ones(1, 1)])

    # In both cases no update is applied or committed, and the update is aborted once.
    assert updates == []
    assert step.commits == 0
    assert step.aborts == 1
    for key in before:
        torch.testing.assert_close(before[key], model.state_dict()[key], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_validation_preserves_registered_buffers_queue_teacher_and_training_rng():
    # BatchNorm buffers and Dropout draws would change if evaluation ran in training mode.
    model = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3), nn.Dropout(0.2), nn.Linear(3, 1))
    teacher = copy.deepcopy(model)

    class QueueStep:
        def __init__(self):
            self.queue = []

        # Change the queue and draw from all three global generators.
        def step(self, model, batch, state=None):
            self.queue.append(random.random() + np.random.rand() + float(torch.rand(())))
            return StepResult(objective=model(batch).square().mean())

        def state_dict(self):
            return {"queue": self.queue}

        def load_state_dict(self, state):
            self.queue = list(state["queue"])

    step = QueueStep()
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.1),
        step,
        auxiliary_modules={"teacher": teacher},
    )
    engine.train_epoch([torch.ones(2, 2)])
    before = copy.deepcopy(model.state_dict())
    teacher_before = copy.deepcopy(teacher.state_dict())
    queue_before = list(step.queue)
    python_state, numpy_state, torch_state = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
    )
    engine.evaluate([torch.ones(2, 2)])
    assert step.queue == queue_before
    assert random.getstate() == python_state

    # Element 1 of the NumPy state is the key array, which == cannot compare.
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert torch.equal(torch.get_rng_state(), torch_state)

    # The teacher is a copy of the model, so both state dicts have the same keys.
    for key in before:
        torch.testing.assert_close(before[key], model.state_dict()[key], rtol=0, atol=0)
        torch.testing.assert_close(teacher_before[key], teacher.state_dict()[key], rtol=0, atol=0)


def test_evaluation_restores_torch_after_python_rng_restore_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evaluation restores the Torch generator even when the Python setter fails."""
    model = nn.Linear(1, 1)

    # The step draws from the Torch generator, so evaluation changes its state.
    step = TrainingStep(
        forward=lambda model, batch: model(batch + torch.rand_like(batch)),
        objective=Mean_squared_output,
    )

    def fail_restore(state: object) -> None:
        raise RuntimeError("Python RNG restore failed")

    # Force the first setter to fail after evaluation has drawn from Torch.
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), step)
    before = torch.get_rng_state()
    monkeypatch.setattr(random, "setstate", fail_restore)
    with pytest.raises(RuntimeError, match="Python RNG restore failed"):
        engine.evaluate([torch.ones(1, 1)])

    # The setter error propagates, the Torch state is back to its value before the
    # evaluation, and the engine is invalid.
    assert torch.equal(torch.get_rng_state(), before)
    assert not engine.state_valid


def test_failed_restore_invalidates_engine_until_successful_reload(tmp_path):
    model = nn.Linear(1, 1)

    # Keep the training step stateless so the component alone can fail restoration.
    step = TrainingStep(objective=Mean_squared_output)

    # The validator accepts the saved state, so the dry run passes. The live load then
    # fails, after the restore has started to change the engine.
    class Broken:
        def state_dict(self):
            return {"value": 1}

        def validate_state_dict(self, state):
            assert state == {"value": 1}

        def load_state_dict(self, state):
            raise RuntimeError("component rejected")

    # Reject the live load after the component passes validation.
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), step)
    save_recovery_checkpoint(tmp_path / "state.pt", engine, components={"component": Broken()})
    with pytest.raises(RuntimeError, match="component rejected"):
        load_recovery_checkpoint(tmp_path / "state.pt", engine, components={"component": Broken()})

    # The engine is now invalid: it refuses to train and to save a checkpoint.
    with pytest.raises(RuntimeError, match="invalid after a failed"):
        engine.train_epoch([torch.ones(1, 1)])
    with pytest.raises(RuntimeError, match="valid phase or stage boundary"):
        save_recovery_checkpoint(tmp_path / "bad.pt", engine)


def test_failed_generated_objective_does_not_commit_source_cursor():
    source = RequestSource(lambda request: torch.ones(1, 1), source_id="failure", num_samples=2)
    model = nn.Linear(1, 1)

    # The first objective is NaN, so the engine raises before the first update.
    step = TrainingStep(objective=lambda prediction, batch: prediction.sum() * float("nan"))
    with pytest.raises(FloatingPointError, match="Nonfinite objective"):
        TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), step).train_epoch(source)

    # One sample was generated and delivered, but none was committed.
    assert source.committed == 0
    assert source.delivered == 1
    assert source.attempts == 1


def test_tbptt_reduces_the_window_before_detaching_shared_state() -> None:
    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(0.5)
    # One sequence of 4 chunks. With tbptt_chunks=2 it gives two windows of 2 chunks.
    inputs = [torch.tensor([[float(index + 1)]], dtype=torch.float64) for index in range(4)]

    class RecurrentStep:
        def iter_chunks(self, batch):
            return batch

        def initial_state(self, batch):
            return {"hidden": torch.zeros(1, 1, dtype=torch.float64)}

        # Detach in place. The last step result shares this dict, so the engine must
        # reduce the window before it detaches the state.
        def detach_state(self, state):
            state["hidden"] = state["hidden"].detach()
            return state

        def step(self, model, batch, state=None):
            state["hidden"] = state["hidden"] + model(batch)
            return StepResult(state=state, outputs=state["hidden"])

        # The window objective depends on the first and the last chunk of the window.
        def reduce_window(self, results):
            return StepResult(
                objective=(
                    results[-1].state["hidden"].square().sum() + results[0].outputs.square().sum()
                )
            )

    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.01),
        RecurrentStep(),
        EngineConfig(bptt=BpttMode.TRUNCATED, tbptt_chunks=2),
    )
    result = engine.train_epoch([inputs])

    # The first states 0.5 and 1.5 give gradient 10. The next two states
    # are 2.7 and 4.3 with the detached offset 1.5, giving gradient 76.4.
    assert result.optimizer_steps == 2
    assert result.loss == pytest.approx(14.14)
    assert model.weight.item() == pytest.approx(-0.364)
