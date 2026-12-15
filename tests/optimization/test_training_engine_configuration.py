"""Exercise engine configuration, supervised updates and device transfer.

The tests check one hand-computed SGD update of ``TrainingStep``, the frozen-norm mode
policy, ``move_data_to_device`` on nested containers, and the error messages raised for wrong
training steps, loaders, run folders and accumulation settings.
"""

from collections import UserDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.optimization import CustomLossFcn
from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    BpttMode,
    EngineConfig,
    FrozenBatchNormModeSetter,
    MeanLoss,
    SequenceConfig,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
    move_data_to_device,
)
from tests.training_helpers import Build_supervised_engine, Supervised_batches


def test_paired_update_leaves_metadata_on_its_device():
    engine = Build_supervised_engine()

    # Leave unrelated metadata on its original device. Moving a meta tensor to the
    # CPU would fail before the model could produce the known update.
    batch = (torch.ones(2, 1), torch.zeros(2, 1), torch.empty(1, device="meta"))

    result = engine.train_epoch([batch])
    assert batch[2].device.type == "meta"

    # By hand: prediction 1 * 1 = 1, target 0, so the MSE is 1. Its gradient in w is
    # 2 * (w * x - y) * x = 2, and SGD gives w = 1 - 0.25 * 2 = 0.5.
    assert result.loss == 1
    assert isinstance(engine.model, nn.Linear)
    assert engine.model.weight.item() == 0.5


def test_differentiable_augmentation_propagates_the_input_gradient() -> None:
    """Differentiate the training loss through the paired input transform."""
    # Double the input before applying a unit weight.
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.fill_(1)
    step_ = TrainingStep.paired(
        nn.MSELoss(),
        augmentation=lambda inputs, targets: (2 * inputs, targets),
        augmentation_grad_enabled=True,
    )

    # At w=x=1 the loss (2wx)² is 4 and its derivatives in both x and w are 8.
    engine_ = TrainingEngine(model_, torch.optim.SGD(model_.parameters(), lr=0.25), step_)
    inputs_ = torch.ones(1, 1, requires_grad=True)
    result_ = engine_.train_epoch([(inputs_, torch.zeros(1, 1))])

    assert result_.loss == 4
    assert inputs_.grad is not None
    assert inputs_.grad.item() == 8
    assert model_.weight.item() == -1


def test_evaluation_computes_a_derivative_loss_inside_no_grad() -> None:
    """Compute a derivative in evaluation without accumulating model gradients."""

    def derivative(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Measure the slope of the squared residual at the model prediction.
        residual_ = predictions - targets
        (gradient_,) = torch.autograd.grad(residual_.square().sum(), predictions)
        return gradient_.mean()

    # Require the evaluation to build a graph even when its caller disables gradients.
    model_ = nn.Linear(1, 1, bias=False)
    config_ = EngineConfig(evaluation_grad_enabled=True)
    engine_ = TrainingEngine(model_, None, TrainingStep.paired(derivative), config_)
    with torch.no_grad():
        model_.weight.fill_(3)
        result_ = engine_.evaluate([(torch.ones(1, 1), torch.zeros(1, 1))])

    # The slope of the square at 3 is 6. No backward pass should update the weight.
    assert result_.loss == 6
    assert model_.weight.grad is None


def test_frozen_batchnorm_keeps_only_frozen_affine_running_stats_fixed():
    # Only the first BatchNorm has frozen parameters. The policy puts it in eval mode, so its
    # running statistics must not count the batch.
    frozen, active = nn.BatchNorm1d(1), nn.BatchNorm1d(1)
    frozen.requires_grad_(False)
    model = nn.Sequential(frozen, active)
    engine = TrainingEngine(
        model,
        torch.optim.SGD(active.parameters(), lr=0.1),
        TrainingStep.paired(nn.MSELoss()),
        mode_setter=FrozenBatchNormModeSetter(),
    )

    engine.train_epoch([(torch.tensor([[2.0], [6.0]]), torch.zeros(2, 1))])

    # One training batch: the active layer tracks it once, the frozen layer never.
    assert frozen.num_batches_tracked is not None
    assert active.num_batches_tracked is not None
    assert frozen.num_batches_tracked.item() == 0
    assert active.num_batches_tracked.item() == 1


def test_move_data_to_device_transfers_dataclasses_named_tuples_and_mappings():
    class Pair(NamedTuple):
        tensor: torch.Tensor
        label: str

    # A frozen, slotted dataclass with an init=False field: the tree copy must rebuild it
    # without calling __init__ on that field.
    @dataclass(frozen=True, slots=True)
    class Batch:
        pair: Pair
        computed: torch.Tensor = field(init=False, default_factory=lambda: torch.zeros(1))

    batch = Batch(Pair(torch.ones(1, dtype=torch.int64), "label"))

    moved = move_data_to_device(UserDict({"batch": batch}), "meta")

    # Every container keeps its type, tensors move with their dtype, and strings stay as
    # they are.
    assert isinstance(moved, UserDict)
    assert isinstance(moved["batch"], Batch)
    assert isinstance(moved["batch"].pair, Pair)
    assert moved["batch"].pair.tensor.device.type == "meta"
    assert moved["batch"].pair.tensor.dtype == torch.int64
    assert moved["batch"].pair.label == "label"
    assert moved["batch"].computed.device.type == "meta"

    # The input batch is not modified in place.
    assert batch.computed.device.type == "cpu"


def test_configuration_errors_explain_how_to_continue(tmp_path):
    engine = Build_supervised_engine()

    # Reject a training step without a step method before the first batch.
    with pytest.raises(TypeError, match=r"provide step\(model, batch, state\)"):
        TrainingEngine(engine.model, engine.optimizer, object())

    # A step that returns a bare tensor instead of a StepResult fails on the first batch.
    class TensorStep:
        def step(self, model, batch, state=None):
            return model(batch).mean()

    broken = TrainingEngine(engine.model, engine.optimizer, TensorStep())
    with pytest.raises(TypeError, match=r"Return a StepResult.*scalar tensor"):
        broken.train_epoch([torch.ones(1, 1)])

    # The runner wants loader factories, not loaders.
    plan = TrainingPlan("errors", (TrainingStage("first", 1),))
    data = TensorDataset(torch.ones(1, 1), torch.zeros(1, 1))
    loader = DataLoader(data)
    runner = TrainingPlanRunner(engine, plan, run_dir=tmp_path / "failed")
    with pytest.raises(TypeError, match="train_loader must be a callable that returns a loader"):
        runner.run(loader)

    runner = TrainingPlanRunner(engine, plan, run_dir=tmp_path / "validation")
    with pytest.raises(
        TypeError, match="validation_loader must be a callable that returns a loader"
    ):
        runner.run(lambda progress: loader, validation_loader=loader)

    # tmp_path already exists, so a new run there must ask for a new folder or a resume.
    runner = TrainingPlanRunner(engine, plan, run_dir=tmp_path)
    with pytest.raises(FileExistsError, match=r"Choose a new directory.*resume="):
        runner.run(lambda progress: loader)

    # A nonadditive scalar needs an explicit rule for combining multiple objectives.
    step = TrainingStep(
        forward=lambda model, batch: model(batch[0]),
        objective=lambda prediction, batch: prediction.mean(),
    )
    accumulating = TrainingEngine(
        engine.model,
        engine.optimizer,
        step,
        EngineConfig(gradient_accumulation_steps=2),
    )
    with pytest.raises(ValueError, match=r"Return LossTerm values.*choose a ScalarAccumulation"):
        accumulating.train_epoch(Supervised_batches() * 2)


def test_graph_budget_covers_every_batch_in_an_update() -> None:
    """Reject two three-batch windows when only five forward graphs fit."""
    # Count every retained batch, including all batches of each objective window.
    with pytest.raises(ValueError, match="max_retained_batches"):
        EngineConfig(
            accumulation_strategy=AccumulationStrategy.RETAIN_GRAPHS,
            gradient_accumulation_steps=2,
            window_batches=3,
            max_retained_batches=5,
        )


def test_microbatch_backward_cannot_bypass_a_window_reducer() -> None:
    """Keep the requested objective even when the window has only one batch."""

    def reduce_window(steps: Sequence[StepResult[object]]) -> StepResult[object]:
        # Penalize the final prediction itself instead of its reconstruction error.
        prediction_ = steps[-1].outputs
        assert isinstance(prediction_, torch.Tensor)
        return StepResult(objective=prediction_.square().mean())

    # Give the step an early count and an objective different from its reconstruction loss.
    step_ = TrainingStep(
        losses=(MeanLoss("reconstruction", nn.MSELoss()),),
        reduce_window=reduce_window,
    )

    # Reject an early backward that would report zero reconstruction error.
    early_ = EngineConfig(accumulation_strategy=AccumulationStrategy.BACKWARD_PER_MICROBATCH)
    with pytest.raises(ValueError, match="reduce_window"):
        TrainingEngine(nn.Identity(), None, step_, early_)

    # Use the square of the prediction 3 when the window is reduced.
    retained_ = EngineConfig(accumulation_strategy=AccumulationStrategy.RETAIN_GRAPHS)
    engine_ = TrainingEngine(nn.Identity(), None, step_, retained_)
    assert engine_.evaluate([torch.tensor([[3.0]])]).loss == 9


def test_tbptt_checks_the_state_carried_between_chunks() -> None:
    """Detach a mapping of tensors and reject state hidden in an opaque iterator."""

    def recurrent(
        model: nn.Module, chunk: torch.Tensor, state: UserDict[str, torch.Tensor] | None
    ) -> tuple[torch.Tensor, UserDict[str, torch.Tensor]]:
        # Carry each prediction as the offset for the next chunk.
        prediction_ = model(chunk)
        if state is not None:
            prediction_ = prediction_ + state["hidden"]
        return prediction_, UserDict({"hidden": prediction_})

    # Reconstruct the two chunks with a truncation point after each one.
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.fill_(1)
    optimizer_ = torch.optim.SGD(model_.parameters(), lr=0.125)
    config_ = EngineConfig(bptt=BpttMode.TRUNCATED, tbptt_chunks=1)
    losses_ = (MeanLoss("reconstruction", nn.MSELoss()),)
    step_ = TrainingStep(losses_, forward=recurrent, sequence=SequenceConfig(iter_chunks=iter))
    engine_ = TrainingEngine(model_, optimizer_, step_, config_)
    chunks_ = [torch.tensor([[1.0]]), torch.tensor([[2.0]])]

    # Check predictions 1 and 3 with errors 0 and 1. The detached offset gives gradient 4.
    assert engine_.train_epoch([chunks_]).loss == 0.5
    assert model_.weight.item() == 0.5

    # Reject an opaque state before changing the weight again.
    opaque_ = SequenceConfig(iter_chunks=iter, detach_state=lambda state: iter([state]))
    invalid_ = TrainingStep(losses_, forward=recurrent, sequence=opaque_)
    with pytest.raises(TypeError, match="opaque sequence state"):
        TrainingEngine(model_, optimizer_, invalid_, config_).train_epoch([chunks_])

    assert model_.weight.item() == 0.5


def test_engine_config_rejects_windows_and_microbatch_backward_with_chunks() -> None:
    # Both settings work on whole batches, so each fails in the config before any engine
    # or training step exists.
    with pytest.raises(ValueError, match=r"window_batches > 1 needs BpttMode\.NONE"):
        EngineConfig(window_batches=2, bptt=BpttMode.TRUNCATED)
    with pytest.raises(ValueError, match="BACKWARD_PER_MICROBATCH needs BpttMode.NONE"):
        EngineConfig(
            accumulation_strategy=AccumulationStrategy.BACKWARD_PER_MICROBATCH,
            bptt=BpttMode.FULL,
        )
    with pytest.raises(ValueError, match="and window_batches=1"):
        EngineConfig(
            accumulation_strategy=AccumulationStrategy.BACKWARD_PER_MICROBATCH, window_batches=2
        )


def test_supervised_mean_pools_examples_and_evaluation_preserves_gradients() -> None:
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.fill_(1)
    batches_ = [(torch.ones(1, 1), torch.zeros(1, 1)), (torch.full((3, 1), 2.0), torch.zeros(3, 1))]
    step_ = TrainingStep.paired(nn.MSELoss())
    model_.weight.grad = torch.tensor([[5.0]])

    # Errors 1, 2, 2, 2 give a mean square of 13 / 4 even with unequal batch sizes.
    evaluator_ = TrainingEngine(model_, None, step_)
    assert evaluator_.evaluate(batches_).loss == 3.25
    assert model_.weight.grad.item() == 5
    with pytest.raises(RuntimeError, match="optimizer"):
        evaluator_.train_epoch(batches_)

    # The gradient is 6.5. A single SGD update at 0.25 must move 1 to -0.625.
    trainer_ = TrainingEngine(
        model_,
        torch.optim.SGD(model_.parameters(), lr=0.25),
        step_,
        EngineConfig(gradient_accumulation_steps=2),
    )
    assert trainer_.train_epoch(batches_).loss == 3.25
    assert model_.weight.item() == -0.625


@pytest.mark.parametrize("kind", ["module", "wrapped", "functional"])
def test_cross_entropy_counts_only_valid_class_weights(kind: str) -> None:
    """Keep ignored labels and class weights across the three criterion forms."""
    # Use the same options through each public PyTorch criterion interface.
    weights_ = torch.tensor([0.25, 0.75])
    loss_ = nn.CrossEntropyLoss(weight=weights_, ignore_index=-1)
    if kind == "functional":
        bound_ = partial(nn.functional.cross_entropy, weight=weights_, ignore_index=-1)
        step_ = TrainingStep.paired(bound_, name="labels")
    else:
        criterion_ = CustomLossFcn(loss_) if kind == "wrapped" else loss_
        step_ = TrainingStep.paired(criterion_, name="labels")

    # Accumulate all three batches against their pooled weight.
    config_ = EngineConfig(
        gradient_accumulation_steps=3, accumulation_strategy=AccumulationStrategy.BACKWARD_PER_MICROBATCH
    )
    engine_ = TrainingEngine(nn.Identity(), None, step_, config_)

    # The valid labels have probabilities 1/2 and 1/4 respectively. The ignored
    # batch must contribute neither a denominator nor a NaN.
    result_ = engine_.evaluate(
        [
            (torch.zeros(1, 2), torch.tensor([-1])),
            (torch.zeros(1, 2), torch.tensor([0])),
            (torch.tensor([[3.0, 1.0], [1.0, 1.0]]).log(), torch.tensor([1, -1])),
        ]
    )
    assert result_.term_totals["labels"][1] == 1.0
    assert result_.loss == pytest.approx(1.213007566)


def test_supervised_loss_retains_eval_mode_and_its_training_counter() -> None:
    """One validation pass must leave the following SGD update unchanged."""
    class FixedFeatureLoss(nn.Module):
        """Count calls and normalize features with fixed reference statistics."""

        calls: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("calls", torch.zeros(()), persistent=False)
            # PyTorch 2.11 needs eps > 0. 1e-30 rounds away next to these variances.
            self.features = nn.BatchNorm1d(1, eps=1e-30, momentum=1, affine=False).eval()
            assert self.features.running_mean is not None
            assert self.features.running_var is not None
            self.features.running_mean.fill_(1)
            self.features.running_var.fill_(1)

        def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            self.calls.add_(1)
            normalized_: torch.Tensor = self.features(prediction + 1)
            return self.calls * (normalized_ - target).square().mean()

    # Fixed statistics subtract one. At weight zero the residual is -1.
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.zero_()
    step_ = TrainingStep.paired(CustomLossFcn(FixedFeatureLoss()))
    engine_ = TrainingEngine(model_, torch.optim.SGD(model_.parameters(), lr=0.25), step_)
    data_ = [(torch.ones(2, 1), torch.ones(2, 1))]

    # The first training loss is 1 and its gradient is -2, even after evaluation.
    assert engine_.evaluate(data_).loss == 1
    assert engine_.train_epoch(data_).loss == 1
    assert model_.weight.item() == 0.5


@pytest.mark.parametrize("strategy", list(AccumulationStrategy))
def test_poisson_loss_weights_unequal_sequence_lengths(strategy: AccumulationStrategy) -> None:
    """Average over rates at individual time steps."""
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.fill_(1)
    engine_ = TrainingEngine(
        model_, torch.optim.SGD(model_.parameters(), lr=0.25),
        TrainingStep.paired(nn.PoissonNLLLoss(log_input=False)),
        EngineConfig(gradient_accumulation_steps=2, accumulation_strategy=strategy),
    )

    # For zero observations the losses are the four rates 1, 3, 3, 3.
    # Their mean and its gradient are 2.5. Subtract 0.625 from the weight.
    result_ = engine_.train_epoch([
        (torch.ones(1, 1, 1), torch.zeros(1, 1, 1)),
        (torch.full((1, 3, 1), 3.0), torch.zeros(1, 3, 1)),
    ])
    assert result_.loss == 2.5
    assert model_.weight.item() == 0.375


def test_smoothed_target_with_zero_weight_cannot_be_silently_discarded() -> None:
    """Retain ignored labels while rejecting a batch with an undefined local mean."""
    criterion_ = nn.CrossEntropyLoss(
        weight=torch.tensor([0.0, 1.0]), label_smoothing=0.2, ignore_index=-1
    )
    engine_ = TrainingEngine(nn.Identity(), None, TrainingStep.paired(criterion_))

    # The two classes contribute 0.1 and 0.9 times log(2). The ignored row contributes zero.
    assert engine_.evaluate([
        (torch.zeros(3, 2), torch.tensor([0, 1, -1]))
    ]).loss == pytest.approx(0.69314718)
    with pytest.raises(ValueError, match="zero total target weight"):
        engine_.evaluate([(torch.zeros(1, 2), torch.tensor([0]))])


def test_invalid_class_cannot_select_a_zero_weight_by_negative_index() -> None:
    """Reject -1 rather than treating it as the zero-weight last class."""
    # A missing class must match the configured ignore index.
    criterion_ = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 0.0]), ignore_index=-100)
    engine_ = TrainingEngine(nn.Identity(), None, TrainingStep.paired(criterion_))

    with pytest.raises(IndexError):
        engine_.evaluate([(torch.zeros(1, 2), torch.tensor([-1]))])


def test_sparse_embedding_updates_only_the_selected_row() -> None:
    """SGD updates a sparse gradient without allocating the full embedding gradient."""
    model_ = nn.Embedding(2, 1, sparse=True)
    with torch.no_grad():
        model_.weight.zero_()
    engine_ = TrainingEngine(
        model_, torch.optim.SGD(model_.parameters(), lr=0.25), TrainingStep.paired(nn.MSELoss())
    )
    # Only the second row has gradient -2.
    engine_.train_epoch([(torch.tensor([1]), torch.tensor([[1.0]]))])
    assert model_.weight.tolist() == [[0.0], [0.5]]


def test_kl_divergence_averages_distributions_or_elements() -> None:
    """Pool a two-class and a four-class distribution by their respective divisors."""
    # A point mass in a uniform distribution gives log(2) and log(4).
    first_ = (torch.tensor([[0.5, 0.5]]).log(), torch.tensor([[1.0, 0.0]]))
    second_ = (torch.full((1, 4), 0.25).log(), torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    for reduction_, expected_ in (("batchmean", 1.03972077), ("mean", 0.34657359)):
        step_ = TrainingStep.paired(nn.KLDivLoss(reduction=reduction_))
        result_ = TrainingEngine(nn.Identity(), None, step_).evaluate([first_, second_])
        assert result_.loss == pytest.approx(expected_)

    # Broadcast the same point mass over three exact predictions. Only the
    # first of the four distributions contributes, giving log(2)/4.
    third_ = (torch.tensor([[0.0, -100.0]]).repeat(3, 1), torch.tensor([[1.0, 0.0]]))
    step_ = TrainingStep.paired(nn.KLDivLoss(reduction="batchmean"))
    result_ = TrainingEngine(nn.Identity(), None, step_).evaluate([first_, third_])
    assert result_.loss == pytest.approx(0.173286795)

    # Reject reductions whose counts would otherwise be inferred incorrectly.
    with pytest.raises(ValueError, match="mean"):
        TrainingStep.paired(CustomLossFcn(nn.MSELoss(reduction="sum")))

    with pytest.raises(ValueError, match="mean"):
        TrainingStep.paired(partial(nn.functional.cross_entropy, reduction="sum"))


def test_paired_step_checks_the_batch_and_releases_the_evaluation_context() -> None:
    """Require two fields and respect the restored model mode on a direct call."""
    # Use an input transform that changes an exact match to a residual of three.
    model_ = nn.Identity().train()
    step_ = TrainingStep.paired(
        nn.MSELoss(), augmentation=lambda inputs, targets: (inputs + 3, targets)
    )
    batch_ = (torch.ones(1, 1), torch.ones(1, 1))
    engine_ = TrainingEngine(model_, None, step_)
    assert engine_.evaluate([batch_]).loss == 0
    assert step_.step(model_, batch_).losses[0].total.item() == 9

    # A tensor with three rows must not be interpreted as input, label and metadata.
    invalid_ = torch.tensor([[1.0], [4.0], [100.0]])
    with pytest.raises(TypeError, match="inputs, targets"):
        engine_.evaluate([invalid_])
