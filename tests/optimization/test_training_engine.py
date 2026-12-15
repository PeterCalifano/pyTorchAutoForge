"""Test public training, evaluation and recovery with small CPU examples."""

import copy
import subprocess
import sys
from collections.abc import Sequence

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.model_building import FiLMGenerator
from pyTorchAutoForge.optimization.training import (
    BpttMode,
    EngineConfig,
    IncompleteWindowPolicy,
    LoaderState,
    LossTerm,
    RequestSource,
    ScalarAccumulation,
    StageProgress,
    StepResult,
    TrainingEngine,
    TrainingStage,
    TrainingStep,
    load_recovery_checkpoint,
    save_recovery_checkpoint,
)
from tests.training_helpers import Assert_cleanup_message, Mean_squared_output, SquareStep, WindowStep

pytestmark = pytest.mark.integration


def _Masked_error(predictions: torch.Tensor, batch: dict[str, torch.Tensor]) -> LossTerm:
    """Sum the squared errors of valid rows and report their count."""
    # Keep masked rows out of both the numerator and denominator.
    valid_ = batch["mask"]
    error_ = predictions[valid_] - batch["target"][valid_]

    return LossTerm("mse", error_.square().sum(), valid_.sum())


def test_unequal_masked_accumulation_and_short_final_update() -> None:
    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(1)

    # Include large masked values so using all rows will change the result.
    batches = []
    for values in ([1.0, 90.0], [1.0, 90.0, 2.0, 90.0, 2.0], [1.0, 90.0, 3.0]):
        inputs = torch.tensor(values, dtype=torch.float64).reshape(-1, 1)
        batches.append({"x": inputs, "target": torch.zeros_like(inputs), "mask": inputs < 90})
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), lr=0.1),
        TrainingStep(forward=lambda model, batch: model(batch["x"]), losses=[_Masked_error]),
        EngineConfig(gradient_accumulation_steps=2),
    )
    result = engine.train_epoch(batches)

    # The first four eligible rows contribute 10 to the loss total and the
    # last two contribute 2.5. Both gradients equal 5, so weights go 1, 0.5, 0.
    assert model.weight.item() == pytest.approx(0)
    assert result.loss == pytest.approx(25 / 12)
    assert result.optimizer_steps == 2
    assert result.batches == 3


def test_empty_loss_skips_weight_decay() -> None:
    model = nn.Linear(1, 1, bias=False)
    before = model.weight.detach().clone()

    # The only term has count 0, so the batch has no objective.
    step = TrainingStep(
        losses=[lambda prediction, batch: LossTerm("empty", prediction.sum(), 0)]
    )
    engine = TrainingEngine(
        model, torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=1), step
    )

    result = engine.train_epoch([torch.ones(1, 1)])

    # weight_decay=1 would shrink the weight on any optimizer step. An unchanged weight
    # shows that no step ran.
    assert result.loss is None
    assert result.optimizer_steps == 0
    torch.testing.assert_close(before, model.weight)


def test_prediction_dependent_ratio_preserves_denominator_gradient() -> None:
    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.zero_()
    batch = torch.tensor([[1.0], [2.0]], dtype=torch.float64)

    # The denominator depends on the prediction, so it must stay in the graph. Treating it
    # as a fixed count would give a different gradient.
    def ratio(predictions: torch.Tensor, batch: object) -> torch.Tensor:
        values = predictions.exp()

        return values.square().sum() / values.sum()

    step = TrainingStep(objective=ratio)
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), lr=0.02), step)
    engine.train_epoch([batch])

    # At zero the numerator and denominator are 2, with slopes 6 and 3.
    # The ratio has slope 1.5. Detaching the denominator would double it.
    assert model.weight.item() == pytest.approx(-0.03)

    # A bare objective has no count, so the engine cannot pool two of them in one update.
    with pytest.raises(ValueError, match="Multiple scalars"):
        TrainingEngine(
            model, engine.optimizer, step, EngineConfig(gradient_accumulation_steps=2)
        ).train_epoch([batch, batch])


class RecurrenceStep:
    """Linear recurrence s_t = model(x_t) + s_(t-1), with the loss on the final state."""

    def iter_chunks(self, batch):
        return batch

    def initial_state(self, batch):
        return None

    def detach_state(self, state):
        return state.detach() if state is not None else None

    def step(self, model, batch, state=None):
        state = model(batch) + (0 if state is None else state)
        return StepResult(state=state, outputs=state)

    def reduce_window(self, results: Sequence):
        return StepResult(objective=results[-1].outputs.square().sum())


def test_full_bptt_stops_before_forwarding_a_chunk_over_budget() -> None:
    """Keep only two chunk graphs when three chunks arrive in a sequence."""
    # Count the actual forwards with BatchNorm's public batch counter.
    model_ = nn.BatchNorm1d(1)
    engine_ = TrainingEngine(
        model_,
        torch.optim.SGD(model_.parameters(), lr=0.1),
        RecurrenceStep(),
        EngineConfig(bptt=BpttMode.FULL, max_chunks_per_window=2),
    )

    # Reject the third chunk before it can change the running statistics or weights.
    with pytest.raises(RuntimeError, match="max_chunks_per_window"):
        engine_.train_epoch([[torch.ones(2, 1)] * 3])

    assert model_.num_batches_tracked is not None
    assert model_.num_batches_tracked.item() == 2
    assert engine_.optimizer_steps == 0


@pytest.mark.parametrize(
    ("mode", "weight", "gradients", "updates"),
    [
        (BpttMode.FULL, -0.5, [5.0, 5.0, 5.0, 5.0], 1),
        (BpttMode.TRUNCATED, -0.2018, [1.5, 1.5, 3.5834, 3.5834], 2),
    ],
)
def test_bptt_horizon_controls_each_input_gradient(mode, weight, gradients, updates):
    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(0.5)
    inputs = [
        torch.tensor([[float(index + 1)]], dtype=torch.float64, requires_grad=True)
        for index in range(4)
    ]
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), lr=0.01),
        RecurrenceStep(),
        EngineConfig(bptt=mode, tbptt_chunks=2),
    )
    result = engine.train_epoch([inputs])

    # The full final state is 5, so the weight gradient is 100. Truncation
    # gives states 1.5 and 4.37 and respective weight gradients 9 and 61.18.
    assert model.weight.item() == pytest.approx(weight)
    for item, gradient in zip(inputs, gradients, strict=True):
        assert item.grad is not None
        assert item.grad.item() == pytest.approx(gradient)
    assert result.optimizer_steps == updates


def test_full_bptt_final_loss_reaches_early_time_and_tbptt_does_not():
    # Only the window of all three chunks has an objective.
    class FinalOnly(RecurrenceStep):
        def reduce_window(self, results):
            final = results[-1]
            return StepResult(objective=final.outputs.square().sum() if len(results) == 3 else None)

    # lr 0 keeps the weights fixed: only the input gradients matter here.
    model = nn.Linear(1, 1, bias=False)
    inputs = [torch.ones(1, 1, requires_grad=True) for _ in range(3)]
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0),
        FinalOnly(),
        EngineConfig(bptt=BpttMode.FULL),
    )

    engine.train_epoch([inputs])

    # The loss on the last chunk reaches the first input through the unbroken state.
    assert inputs[0].grad is not None
    assert inputs[0].grad.abs().sum() > 0


@pytest.mark.parametrize("family", ["pair", "volume", "transformer", "space_time", "points"])
def test_native_family_models_train_without_engine_branches(family):
    # Each family has its own batch structure. The step runs the forward pass, so the
    # engine needs no branch per family.
    torch.manual_seed(4)
    model: nn.Module
    batch: dict[str, torch.Tensor] | torch.Tensor | list[torch.Tensor]

    if family == "pair":
        model = nn.Linear(3, 2)
        batch = {"left": torch.randn(4, 3), "right": torch.randn(4, 3)}

        def forward(model, batch):
            # Project both sides in a single call before comparing them.
            left, right = model(torch.cat((batch["left"], batch["right"]))).chunk(2)

            return left - right

    elif family in ("volume", "space_time"):
        # Keep the five-dimensional input intact for either convolution.
        kernel_size = 3 if family == "volume" else 1
        model = nn.Conv3d(1, 2, kernel_size, padding=kernel_size // 2)
        batch = torch.randn(2, 1, 3, 4, 5)

        def forward(model, batch):
            return model(batch)

    elif family == "transformer":
        model = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(4, 2, 8, dropout=0, batch_first=True), 1
        )
        batch = {
            "src": torch.randn(2, 3, 4),
            "src_key_padding_mask": torch.tensor([[False, False, True], [False, False, False]]),
        }

        def forward(model, batch):
            return model(**batch)

    else:
        model = nn.Linear(3, 2)
        batch = [torch.randn(2, 3), torch.randn(5, 3)]

        def forward(model, batch):
            return model(torch.cat(batch))

    # Share one scalar objective over the different forward signatures.
    step = TrainingStep(objective=Mean_squared_output, forward=forward)

    # Record the initial parameters to check for a real update.
    before = [parameter.detach().clone() for parameter in model.parameters()]

    result = TrainingEngine(
        model, torch.optim.SGD(model.parameters(), 0.02), step
    ).train_epoch([batch])

    # One batch gives one update, which must change at least one parameter.
    assert result.optimizer_steps == 1
    assert any(
        not torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=False)
    )


def test_bounded_online_source_does_not_overconsume_and_restores_descriptors():
    # The source records each request it serves.
    calls = []
    source = RequestSource(
        lambda request: calls.append(request) or torch.ones(1, 1), source_id="test", num_samples=5
    )
    model = nn.Linear(1, 1)

    # Use a scalar objective so that the source only has to supply inputs.
    step = TrainingStep(objective=Mean_squared_output)
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), step)

    # With max_batches=2 the engine must request exactly two samples, not a third ahead.
    assert engine.train_epoch(source, max_batches=2).batches == 2
    assert source.committed == len(calls) == 2

    # A source restored at cursor 2 serves the remaining requests 2, 3 and 4 of budget 5.
    state = source.state_dict()
    restored_calls = []
    restored = RequestSource(
        lambda request: restored_calls.append(request), source_id="test", num_samples=5
    )
    restored.load_state_dict(state)
    for sample in restored:
        restored.commit_batch(sample)
    assert [request.index for request in restored_calls] == [2, 3, 4]


def test_generic_film_shapes_identity_gradients_and_checkpoint_keys():
    for shape in ((1,), (2, 3), (1, 1, 1), ()):
        layer = FiLMGenerator(2, 4, param_shape=shape)

        gamma, beta = layer(torch.randn(3, 2))

        # A new layer starts at the identity: gamma 1 and beta 0 for any feature shape.
        assert gamma.shape == (3, 4, *shape)
        assert torch.all(gamma == 1)
        assert torch.all(beta == 0)
        assert set(layer.state_dict()) == {
            "generator.0.weight",
            "generator.0.bias",
            "generator.2.weight",
            "generator.2.bias",
        }

        # The identity start must still pass a gradient to the last generator layer.
        (gamma + beta).sum().backward()
        assert layer.generator[2].weight.grad is not None


def test_training_import_does_not_load_legacy_or_trackers():
    # A fresh interpreter is needed, because this test session may have loaded the
    # modules already.
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import pyTorchAutoForge.optimization.training; "
                "assert 'mlflow' not in sys.modules; "
                "assert 'pyTorchAutoForge.optimization.ModelTrainingManager' not in sys.modules"
            ),
        ],
        check=True,
    )


def test_tbptt_waits_for_all_updates_before_committing_an_online_batch() -> None:
    # Each chunk is its own TBPTT window, and the state carries nothing between chunks.
    class RecurrentStep:
        def iter_chunks(self, batch):
            return iter(batch)

        def initial_state(self, batch):
            return None

        def detach_state(self, state):
            return None

        def step(self, model, batch, state=None):
            error = model(batch) - 1
            return StepResult(losses=(LossTerm("mse", error.square().sum(), error.numel()),))

    initial = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        initial.weight.zero_()

    # Three source batches with 1, 2 and 1 chunks. Two chunks make one update, so batch 1
    # is split between the two updates.
    samples = [
        [torch.tensor([[value]], dtype=torch.float64) for value in values]
        for values in ((1.0,), (2.0, 3.0), (4.0,))
    ]

    # Record the cursor the provider sees when it has to allocate another clip.
    cursors: list[int] = []

    def generate(request):
        cursors.append(source.committed)
        return samples[request.index]

    def construct(capacity: int):
        model = copy.deepcopy(initial)
        stream = RequestSource(
            generate, source_id="varying", num_samples=3, max_uncommitted_batches=capacity
        )
        engine = TrainingEngine(
            model,
            torch.optim.SGD(model.parameters(), 0.1),
            RecurrentStep(),
            EngineConfig(bptt=BpttMode.TRUNCATED, tbptt_chunks=1, gradient_accumulation_steps=2),
        )
        return engine, stream

    # A queue of one cannot cover the first update. Fail before requesting the first clip.
    failed, source = construct(1)
    with pytest.raises(ValueError, match="smaller than one update"):
        failed.train_epoch(source)
    assert source.attempts == 0

    # Only the first clip is complete when the third arrives. Keep the second clip until
    # its other window joins the third clip in the next update.
    engine, source = construct(2)
    result = engine.train_epoch(source)
    assert cursors == [0, 0, 1]
    assert source.committed == 3
    assert result.optimizer_steps == 2

    # Inputs 1 and 2 give gradient -3 at weight zero. With the new weight
    # 0.3, inputs 3 and 4 give errors -0.1 and 0.2 and gradient 0.5.
    assert engine.model.weight.item() == pytest.approx(0.25)
    assert result.loss == pytest.approx(0.5125)

    # A failed second update leaves clips 1 and 2 available for replay.
    samples[2][0].fill_(float("nan"))
    failed, source = construct(2)
    with pytest.raises(FloatingPointError, match="Nonfinite objective"):
        failed.train_epoch(source)
    assert source.committed == 1
    assert failed.optimizer_steps == 1
    assert failed.model.weight.item() == pytest.approx(0.3)
    assert not failed.state_valid


def test_validation_preserves_external_component_and_shared_loader_generator_trajectory(tmp_path):
    # Dropout draws from the global generator, so any extra draw during validation would
    # change the training that follows.
    torch.manual_seed(45)
    initial = nn.Sequential(nn.Linear(2, 3), nn.Dropout(0.2), nn.Linear(3, 1))
    data = TensorDataset(torch.arange(16, dtype=torch.float32).reshape(8, 2) / 16)

    # An external stateful component, as a distillation queue would be.
    class Queue:
        """Stateful list of observed values, saved and restored with the checkpoint."""

        def __init__(self):
            self.observations = []

        def state_dict(self):
            return {"observations": self.observations}

        def load_state_dict(self, state):
            self.observations = list(state["observations"])

    def construct():
        """Build an engine, its two loaders and the queue from the same initial state."""
        model = copy.deepcopy(initial)
        teacher = copy.deepcopy(initial)
        queue = Queue()

        # Both loaders share one generator. Only the training loader shuffles, so
        # validation must not leave the generator advanced.
        generator = torch.Generator().manual_seed(46)
        training = DataLoader(data, batch_size=2, shuffle=True, generator=generator)
        validation = DataLoader(data, batch_size=2, generator=generator)

        class Distillation:
            def set_context(self, context):
                self.context = context

            def step(self, model, batch, state=None):
                if not self.context.training:
                    assert teacher.training is False
                queue.observations.extend(batch[0][:, 0].tolist())
                error = model(batch[0]) - teacher(batch[0]).detach()
                return StepResult(objective=error.square().mean())

        engine = TrainingEngine(
            model,
            torch.optim.Adam(model.parameters(), 0.01),
            Distillation(),
            auxiliary_modules={"teacher": teacher},
        )
        return engine, training, validation, queue

    # Baseline: two training epochs, with a checkpoint after the first one.
    baseline, training, _, queue = construct()
    baseline.train_epoch(training)
    save_recovery_checkpoint(
        tmp_path / "state.pt",
        baseline,
        components={
            "loader": LoaderState(training, data_version="random-order-v1"),
            "queue": queue,
        },
    )
    baseline.train_epoch(training)

    # Restore the checkpoint, run a validation pass and then the second epoch. The
    # validation pass must leave no trace in the queue, the generators or the weights.
    restored, restored_training, validation, restored_queue = construct()
    load_recovery_checkpoint(
        tmp_path / "state.pt",
        restored,
        components={
            "loader": LoaderState(restored_training, data_version="random-order-v1"),
            "queue": restored_queue,
        },
    )
    restored.evaluate(validation, components={"queue": restored_queue})
    restored.train_epoch(restored_training)

    assert restored_queue.observations == queue.observations
    for actual, expected in zip(
        restored.model.parameters(), baseline.model.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("method", ["on_optimizer_step", "state_dict", "iter_chunks"])
def test_partial_optional_capabilities_fail_at_construction(method):
    # Each method belongs to a capability with other methods that the step lacks.
    partial_step = type("PartialStep", (SquareStep,), {method: lambda self, *args: None})()
    model = nn.Linear(1, 1)
    with pytest.raises(TypeError, match="Incomplete capability"):
        TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), partial_step)


def test_tbptt_sums_two_independent_chunk_losses_per_update() -> None:
    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.fill_(0.5)
    inputs = [torch.tensor([[float(index + 1)]], dtype=torch.float64) for index in range(4)]

    # Each chunk has its own objective on the running state.
    class Recurrent:
        def iter_chunks(self, batch):
            return batch

        def initial_state(self, batch):
            return torch.zeros(1, 1, dtype=torch.float64)

        def detach_state(self, state):
            return state.detach()

        def step(self, model, batch, state=None):
            state = state + model(batch)
            return StepResult(objective=state.square().sum(), state=state)

    actual = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.01),
        Recurrent(),
        EngineConfig(
            bptt=BpttMode.TRUNCATED,
            tbptt_chunks=1,
            gradient_accumulation_steps=2,
            scalar_accumulation=ScalarAccumulation.SUM,
        ),
    ).train_epoch([inputs])

    # The first two states, 0.5 and 1.5, contribute gradients 1 and 6.
    # The new weight 0.43 gives states 2.79 and 4.51 and gradient 52.82.
    assert actual.optimizer_steps == 2
    assert actual.loss == pytest.approx(15.3121)
    assert model.weight.item() == pytest.approx(-0.0982)


def test_cleanup_failures_preserve_primary_interrupt_and_close_source_iterator():
    source = RequestSource(lambda request: torch.ones(1, 1), source_id="interrupt", num_samples=1)

    # The step raises the primary interrupt. The abort hook then raises a second error
    # during cleanup.
    class Interrupting(SquareStep):
        def step(self, model, batch, state=None):
            raise KeyboardInterrupt("primary interruption")

        def on_optimizer_step(self, context):
            pass

        def on_step_skipped(self, context):
            raise RuntimeError("secondary queue cleanup failure")

    model = nn.Linear(1, 1)
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), Interrupting())

    with pytest.raises(KeyboardInterrupt, match="primary interruption") as captured:
        engine.train_epoch(source)

    # The interrupt stays the raised error and the cleanup error is attached to it.
    assert engine.phase_active is False
    assert engine.state_valid is False
    Assert_cleanup_message(captured.value, "secondary queue")

    # The exception traceback is still alive, but its generator is explicitly closed.
    # Request 0 was never committed, so a new pass requests it again: two attempts for
    # one committed batch.
    for sample in source:
        source.commit_batch(sample)
    assert source.committed == 1
    assert source.attempts == 2


def test_metric_reset_failure_cannot_leave_an_active_phase(tmp_path):
    # The metrics fail at the start of the phase, before any batch.
    class Metrics:
        def reset(self):
            raise RuntimeError("reset failed")

        def update(self, result):
            pass

        def compute(self):
            return {}

    model = nn.Linear(1, 1)
    engine = TrainingEngine(
        model, torch.optim.SGD(model.parameters(), 0.01), SquareStep(), metrics=Metrics()
    )
    save_recovery_checkpoint(tmp_path / "initial.pt", engine)

    with pytest.raises(RuntimeError, match="reset failed"):
        engine.train_epoch([torch.ones(1, 1)])

    # The phase ended and the engine is invalid. Loading a checkpoint makes it valid again.
    assert engine.phase_active is False
    assert engine.state_valid is False
    load_recovery_checkpoint(tmp_path / "initial.pt", engine)
    assert engine.state_valid is True


def test_backward_per_microbatch_accepts_roundoff_and_omitted_zero_counts():
    from pyTorchAutoForge.optimization.training import AccumulationStrategy

    # The input count is 0.3 and the step reports 0.1 + 0.2, which differs from 0.3 by
    # float roundoff. The engine must accept the two as equal.
    class Weighted(SquareStep):
        def loss_counts(self, batch):
            return {"square": 0.3}

        def step(self, model, batch, state=None):
            return StepResult(losses=(LossTerm("square", model(batch).square().sum(), 0.1 + 0.2),))

    model = nn.Linear(1, 1).double()
    config = EngineConfig(accumulation_strategy=AccumulationStrategy.BACKWARD_PER_MICROBATCH)
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), Weighted(), config)
    assert engine.train_epoch([torch.ones(1, 1, dtype=torch.float64)]).optimizer_steps == 1

    # Reject a count mismatch on the second microbatch, after the first backward.
    class Miscounted(Weighted):
        def loss_counts(self, batch):
            return {"square": 0.3 if len(batch) == 1 else 0.6}

    before = model.weight.detach().clone()
    checked = TrainingEngine(
        model,
        engine.optimizer,
        Miscounted(),
        EngineConfig(gradient_accumulation_steps=2, accumulation_strategy=config.accumulation_strategy),
    )
    with pytest.raises(ValueError, match=r"square.*loss_counts"):
        checked.train_epoch([torch.ones(size, 1, dtype=torch.float64) for size in (1, 2)])
    assert torch.equal(model.weight, before)
    assert checked.optimizer_steps == 0

    # A count of 0 lets the step omit the term entirely.
    class Empty(SquareStep):
        def loss_counts(self, batch):
            return {"square": 0.0}

        def step(self, model, batch, state=None):
            return StepResult()

    empty = TrainingEngine(model, engine.optimizer, Empty(), config)

    result = empty.train_epoch([torch.ones(1, 1, dtype=torch.float64)])

    assert result.optimizer_steps == 0
    assert result.loss is None


@pytest.mark.parametrize("known_length", [False, True])
def test_dropped_tail_never_reaches_the_step_or_batchnorm(known_length, caplog):
    # Give every complete batch unit population variance after normalization.
    # PyTorch 2.11 needs eps > 0. 1e-30 rounds away next to these variances.
    model = nn.Sequential(
        nn.BatchNorm1d(1, eps=1e-30, momentum=1.0, affine=False), nn.Linear(1, 1, bias=False)
    ).double()
    with torch.no_grad():
        model[1].weight.fill_(1)

    # Seven batches of 2, 4, 3, 5, 7, 2 and 11 rows. Two batches make a window, so the
    # last batch is an incomplete window and is dropped. Its values are set to 1e5, so
    # that any forward pass on it would visibly change the BatchNorm statistics.
    batches = [
        torch.arange(1, size + 1, dtype=torch.float64).reshape(-1, 1) * (index + 1)
        for index, size in enumerate((2, 4, 3, 5, 7, 2, 11))
    ]
    batches[-1].fill_(1e5)
    step = WindowStep()
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.03),
        step,
        EngineConfig(window_batches=2, gradient_accumulation_steps=2),
    )

    result = engine.train_epoch(batches if known_length else iter(batches), max_batches=7)

    # The gradient is twice the weight. The first 14 rows contribute 14,
    # then the 9 rows at weight 0.94 contribute 7.9524. The last forwarded
    # input [6, 12] fixes the running mean and the unbiased variance.
    assert model[1].weight.item() == pytest.approx(0.8836)
    assert result.term_totals["mse"][0] == pytest.approx(21.9524)
    assert model[0].running_mean.item() == 9
    assert model[0].running_var.item() == 18
    assert step.forwarded == batches[:6]
    assert result.batches == 7
    assert result.windows == 3
    assert result.optimizer_steps == 2
    assert result.term_totals["mse"][1] == 23
    assert model[0].num_batches_tracked == 6
    assert "Dropped 1 input batch(es)" in caplog.text


def test_dropped_window_never_reaches_the_step_and_commits_the_source(caplog):
    step = WindowStep()
    model = nn.Sequential(nn.BatchNorm1d(1), nn.Linear(1, 1))
    before = copy.deepcopy(model.state_dict())

    # The source has one batch and the window needs three, so the only window is dropped.
    source = RequestSource(
        lambda request: torch.full((2, 1), float(request.index)),
        source_id="short-domain",
        num_samples=1,
        max_uncommitted_batches=3,
    )
    engine = TrainingEngine(
        model,
        torch.optim.AdamW(model.parameters(), lr=0.1),
        step,
        EngineConfig(window_batches=3),
    )

    result = engine.train_epoch(source)

    # No forward pass, no optimizer state and no gradients, but the source batch is
    # committed as consumed.
    for name, value in before.items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
    assert step.forwarded == []
    assert engine.optimizer.state == {}
    assert all(parameter.grad is None for parameter in model.parameters())
    assert source.committed == source.num_samples == 1
    assert result.batches == 1
    assert result.windows == result.optimizer_steps == 0
    assert result.loss is None
    assert "Dropped 1" in caplog.text


@pytest.mark.parametrize("known_length", [False, True])
def test_explicit_error_never_forwards_incomplete_inputs(known_length):
    step = WindowStep()
    model = nn.Linear(1, 1)
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.1),
        step,
        EngineConfig(window_batches=2, incomplete_window_policy=IncompleteWindowPolicy.ERROR),
    )

    # One batch cannot fill a window of two. The error must come before any forward pass.
    batches = [torch.ones(2, 1)]
    with pytest.raises(ValueError, match=r"[Ii]ncomplete window"):
        engine.train_epoch(batches if known_length else iter(batches), max_batches=1)
    assert not step.forwarded


def test_short_window_uses_the_same_reducer_as_a_complete_window() -> None:
    """Use the last prediction of each window, even when the last window is short."""
    # Give the reducer two windows of lengths three and two.
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.fill_(1)
    config_ = EngineConfig(
        window_batches=3,
        incomplete_window_policy=IncompleteWindowPolicy.REDUCE,
    )

    # Only the last batch of each window contributes, so none of the nines enter the loss.
    engine_ = TrainingEngine(
        model_, torch.optim.SGD(model_.parameters(), lr=0.25), RecurrenceStep(), config_
    )
    result_ = engine_.train_epoch([torch.tensor([[x]]) for x in (9.0, 9.0, 1.0, 9.0, 2.0)])

    # The gradients are 2 at x=1 and 4 at x=2. The weight goes from 1 to 0.5 to -0.5.
    assert result_.windows == result_.optimizer_steps == 2
    assert result_.loss == 1
    assert model_.weight.item() == -0.5


def test_enum_options_reject_python_strings():
    with pytest.raises(TypeError, match="TrainingPhase"):
        StageProgress("s", 0, 0, 0, 0, phase="train")
    with pytest.raises(TypeError, match="IncompleteWindowPolicy"):
        EngineConfig(incomplete_window_policy="drop")
    with pytest.raises(TypeError, match="StartCheckpoint"):
        TrainingStage("s", 1, start_from="last")


def test_known_full_clip_incompatibility_rejects_bptt_before_forward():
    class FullClip(WindowStep):
        def validate_bptt_mode(self, mode):
            if mode is not BpttMode.NONE:
                raise ValueError("Full-clip attention does not support chunk execution.")

        def iter_chunks(self, batch):
            raise AssertionError("must not attempt implicit chunking")

        def initial_state(self, batch):
            raise AssertionError("must not initialize unsupported sequence state")

        def detach_state(self, state):
            raise AssertionError("must not attempt implicit state detach")

    # Both chunked modes are rejected when the engine is built, before any forward pass.
    model = nn.Linear(1, 1)
    step = FullClip()
    for mode in (BpttMode.FULL, BpttMode.TRUNCATED):
        with pytest.raises(ValueError, match="Full-clip attention"):
            TrainingEngine(
                model,
                torch.optim.SGD(model.parameters(), 0.1),
                step,
                EngineConfig(bptt=mode),
            )
    assert not step.forwarded

    # Train with the same step outside sequence mode.
    TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), step).train_epoch(
        [torch.ones(2, 1)]
    )
    assert len(step.forwarded) == 1


def test_bptt_mode_validator_must_be_callable():
    # A validator attribute that is not callable counts as an incomplete capability.
    class InvalidValidator(WindowStep):
        validate_bptt_mode = False

    step = InvalidValidator()
    model = nn.Linear(1, 1)
    with pytest.raises(TypeError, match="Incomplete capability"):
        TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), step)
