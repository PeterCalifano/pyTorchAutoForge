"""Check combinations of training signals against hand-computed losses and updates."""

from dataclasses import dataclass

import pytest
import torch
from torch import Tensor, nn

from pyTorchAutoForge.optimization import CustomLossFcn
from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    BpttMode,
    DistillationLoss,
    EngineConfig,
    LossTerm,
    MeanLoss,
    NTXentLoss,
    SequenceConfig,
    TrainingEngine,
    TrainingStep,
)


@pytest.mark.parametrize(
    "paired", [True, False], ids=["labels-first", "reconstruction-first"]
)
def test_missing_labels_leave_reconstruction_active(paired: bool) -> None:
    """Pool one label and three reconstruction errors over a single optimizer update."""

    # Use a count from the labels so each batch can release its graph immediately.
    def Squared_error(predictions: Tensor, targets: Tensor) -> Tensor:
        """Compute the supervised mean only over observed labels."""
        valid_ = targets.isfinite()

        return (predictions[valid_] - targets[valid_]).square().mean()

    criterion_ = CustomLossFcn(
        Squared_error, count_fn=lambda targets: targets.isfinite().sum()
    )
    reconstruct_ = MeanLoss(
        "reconstruction", nn.MSELoss(), target=lambda b: b[0], coefficient=0.5
    )

    # Read the same pair either way. Only the order of the two signals changes.
    if paired:
        step_ = TrainingStep.paired(criterion_, name="labels", losses=[reconstruct_])
    else:
        step_ = TrainingStep(
            forward=lambda model, batch: model(batch[0]),
            losses=[
                reconstruct_,
                MeanLoss("labels", criterion_, target=lambda b: b[1]),
            ],
        )

    # Count the actual forwards, including the batch without a label.
    model_ = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model_.weight)
    forwards_: list[int] = []
    model_.register_forward_hook(
        lambda module, inputs, output: forwards_.append(len(output))
    )
    config_ = EngineConfig(
        gradient_accumulation_steps=2,
        accumulation_strategy=AccumulationStrategy.BACKWARD_PER_MICROBATCH,
    )
    engine_ = TrainingEngine(
        model_, torch.optim.SGD(model_.parameters(), lr=0.25), step_, config_
    )
    result_ = engine_.train_epoch(
        [
            (torch.tensor([[1.0]]), torch.tensor([[3.0]])),
            (torch.full((2, 1), 2.0), torch.full((2, 1), float("nan"))),
        ]
    )

    # At w = 0 the loss is 9 + (1 + 4 + 4) / 6. The gradient is -6 - 3.
    assert forwards_ == [1, 2]
    assert result_.term_totals == {"labels": (9, 1, 1), "reconstruction": (9, 3, 0.5)}
    assert result_.loss == 10.5
    assert result_.optimizer_steps == 1
    assert model_.weight.item() == 2.25


def test_distillation_and_labels_share_one_student_prediction() -> None:
    """Combine the soft teacher distribution and a disagreeing hard label."""
    # At temperature 2 these logits give teacher probabilities 3/4 and 1/4.
    teacher_ = nn.Sequential(nn.Linear(1, 2, bias=False), nn.Dropout(p=1.0))
    teacher_.eval().requires_grad_(False)
    with torch.no_grad():
        teacher_[0].weight.copy_(torch.tensor([[2.19722458], [0.0]]))

    # Train from uniform probabilities and give the teacher term half weight.
    student_ = nn.Linear(1, 2, bias=False)
    nn.init.zeros_(student_.weight)
    # Reproduce a teacher nested under the student. Calling train() on the parent
    # must leave the teacher's dropout disabled, even with no teacher parameters to update.
    student_.add_module("teacher", teacher_)
    distill_ = DistillationLoss(
        teacher_,
        forward=lambda model, batch: model(batch[0]),
        temperature=2,
        coefficient=0.5,
    )
    step_ = TrainingStep.paired(
        nn.CrossEntropyLoss(),
        losses=[distill_],
        metrics=lambda logits, batch: {"correct": (logits.argmax(1) == batch[1]).sum()},
    )
    engine_ = TrainingEngine(
        student_, torch.optim.SGD(student_.parameters(), lr=1), step_
    )
    result_ = engine_.train_epoch([(torch.ones(1, 1), torch.tensor([1]))])

    # The loss is log(2) + 2 * KL((3/4, 1/4) || (1/2, 1/2)).
    # The label gradient is (1/2, -1/2). The weighted teacher adds (-1/4, 1/4).
    assert result_.loss == pytest.approx(0.9547712524)
    assert result_.step_metrics == {"correct": 0.0}
    torch.testing.assert_close(student_.weight, torch.tensor([[-0.25], [0.25]]))
    assert teacher_[0].weight.grad is None
    assert not teacher_.training


def test_distillation_stops_gradients_at_teacher_logits() -> None:
    """Keep the reference fixed even when the teacher returns an input unchanged."""
    # A two-to-one teacher gives 2/3 and 1/3 against the uniform student.
    reference_ = torch.tensor([[0.69314718, 0.0]], requires_grad=True)
    student_ = torch.zeros(1, 2, requires_grad=True)
    loss_ = DistillationLoss(nn.Identity().eval(), temperature=1)

    # Only the student's distribution should receive the gradient p - q.
    loss_(student_, reference_).total.backward()

    assert reference_.grad is None
    torch.testing.assert_close(student_.grad, torch.tensor([[-1 / 6, 1 / 6]]))

    # A single binary logit cannot directly define a two-class softmax.
    with pytest.raises(ValueError, match="at least two classes"):
        loss_(student_[:, :1], reference_[:, :1])


@pytest.mark.parametrize(
    ("temperature", "expected"), [(1.44269504, 1.69314718), (1e-6, 1.0)]
)
def test_masked_pixels_and_two_views_have_separate_denominators(
    temperature: float, expected: float
) -> None:
    """Combine a masked prediction and a contrastive loss from a native batch."""

    @dataclass(frozen=True)
    class Views:
        first: Tensor
        second: Tensor
        target: Tensor

    def Project_views(model: nn.Module, batch: Views) -> dict[str, Tensor]:
        """Produce both signals from the same feature matrix."""
        # Project both views in one call. The first feature also predicts a scalar.
        features_ = model(torch.cat((batch.first, batch.second)))

        return {"features": features_, "pixels": features_[:2, 0]}

    def Pixel_error(predictions: dict[str, Tensor], batch: Views) -> LossTerm:
        """Return the squared error of the labelled pixels."""
        # Count only the labelled pixel in the first view.
        valid_ = batch.target >= 0
        residuals_ = predictions["pixels"][valid_] - batch.target[valid_]

        return LossTerm(
            "pixels", residuals_.square().sum(), valid_.sum(), coefficient=0.25
        )

    # Each anchor sees its identical partner and two orthogonal negatives.
    batch_ = Views(torch.eye(2), torch.eye(2), torch.tensor([3.0, -1.0]))
    model_ = nn.Linear(2, 2, bias=False)
    nn.init.eye_(model_.weight)
    contrast_ = NTXentLoss(
        temperature, name="views", prediction=lambda output: output["features"]
    )
    step_ = TrainingStep(losses=[Pixel_error, contrast_], forward=Project_views)
    engine_ = TrainingEngine(
        model_, None, step_, EngineConfig(amp=True, amp_dtype=torch.float16)
    )
    result_ = engine_.evaluate([batch_])

    # The pixel contributes 1. With temperature 1/log(2), the positive has
    # probability 2/(2+1+1). At 1e-6 it has probability 1 to floating precision.
    assert result_.term_totals["pixels"] == (4, 1, 0.25)
    assert result_.term_totals["views"][1] == 4
    assert result_.loss == pytest.approx(expected)


@pytest.mark.parametrize(
    ("mode", "weight"), [(BpttMode.FULL, -0.4375), (BpttMode.TRUNCATED, 0.0)]
)
def test_paired_sequence_carries_one_state_for_both_losses(
    mode: BpttMode, weight: float
) -> None:
    """Cut only the history gradient while keeping both losses and the same state."""

    class RunningSum(nn.Module):
        """Accumulate the weighted inputs without detaching the previous state."""

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))

        def forward(
            self, inputs: Tensor, state: Tensor | None = None
        ) -> tuple[Tensor, Tensor]:
            """Return the same running sum as the output and the next state."""
            # Preserve the graph so the engine decides where to truncate it.
            total_ = self.weight * inputs
            if state is not None:
                total_ = total_ + state

            return total_, total_

    # Apply one update after both chunks even when TBPTT detaches between them.
    model_ = RunningSum()
    step_ = TrainingStep.paired(
        nn.MSELoss(),
        losses=[
            MeanLoss("input", nn.MSELoss(), target=lambda b: b[0], coefficient=0.5)
        ],
        sequence=SequenceConfig(iter_chunks=iter),
    )
    config_ = EngineConfig(bptt=mode, tbptt_chunks=1, gradient_accumulation_steps=2)
    engine_ = TrainingEngine(
        model_, torch.optim.SGD(model_.parameters(), lr=0.125), step_, config_
    )
    chunks_ = [
        (torch.tensor([[1.0]]), torch.zeros(1, 1)),
        (torch.tensor([[2.0]]), torch.zeros(1, 1)),
    ]
    result_ = engine_.train_epoch([chunks_])

    # States 1 and 3 give (1+9)/2 + (0+1)/4. Their derivatives are 1 and 3
    # for full BPTT, 1 and 2 for TBPTT. The gradients are 11.5 and 8.
    assert result_.loss == 5.25
    assert result_.optimizer_steps == 1
    assert model_.weight.item() == weight


def test_step_rejects_duplicate_loss_and_metric_names() -> None:
    """Keep distinct loss and metric values from a shared prediction."""
    # A callback only reveals its name when the batch has been evaluated.
    data_ = torch.ones(2, 1)
    step_ = TrainingStep.paired(
        nn.L1Loss(),
        name="labels",
        losses=[lambda output, batch: LossTerm("labels", output.sum(), 2)],
    )
    with pytest.raises(ValueError, match="Duplicate loss name 'labels'"):
        TrainingEngine(nn.Identity(), None, step_).evaluate([(data_, data_)])

    # A metric returned by a criterion cannot overwrite a separate measurement.
    step_ = TrainingStep.paired(
        lambda output, target: {"lossValue": output.mean(), "score": 2.0},
        metrics=lambda output, batch: {"score": 3.0},
    )
    with pytest.raises(ValueError, match="Duplicate step metric name 'score'"):
        TrainingEngine(nn.Identity(), None, step_).evaluate([(data_, data_)])


def test_sequence_forward_requires_an_explicit_state() -> None:
    """Reject two rows of one tensor being mistaken for a prediction and state."""
    # Send a batch of size two through a stateless forward.
    data_ = torch.ones(2, 1)
    step_ = TrainingStep(
        forward=lambda model, batch, state: model(batch), sequence=SequenceConfig(iter)
    )
    config_ = EngineConfig(bptt=BpttMode.FULL)
    with pytest.raises(TypeError, match="predictions, next_state"):
        TrainingEngine(nn.Identity(), None, step_, config_).evaluate([[data_]])


def test_trainable_loss_projection_must_participate_in_the_update() -> None:
    """Check that the optimizer covers the model and a learned projection."""
    # Multiply two unit weights and learn to predict zero.
    model_ = nn.Linear(1, 1, bias=False)
    projection_ = nn.Linear(1, 1, bias=False)
    nn.init.ones_(model_.weight)
    nn.init.ones_(projection_.weight)
    loss_ = MeanLoss(
        "error", nn.MSELoss(), prediction=projection_, target=lambda batch: batch[1]
    )
    step_ = TrainingStep(losses=[loss_], forward=lambda model, batch: model(batch[0]))
    batch_ = (torch.ones(1, 1), torch.zeros(1, 1))

    # Reject an optimizer that would accumulate projection gradients forever.
    incomplete_ = torch.optim.SGD(model_.parameters(), lr=0.25)
    with pytest.raises(ValueError, match="error.prediction.weight"):
        TrainingEngine(model_, incomplete_, step_).train_epoch([batch_])

    # The derivative in each weight is 2. SGD moves both from 1 to 0.5.
    optimizer_ = torch.optim.SGD([model_.weight, projection_.weight], lr=0.25)
    TrainingEngine(model_, optimizer_, step_).train_epoch([batch_])
    assert model_.weight.item() == 0.5
    assert projection_.weight.item() == 0.5
