"""Small training problems shared by the engine, stage and recovery tests."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    EngineConfig,
    EpochInfo,
    EpochResult,
    LossTerm,
    StepContext,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingStage,
    TrainingStep,
)


def Assert_cleanup_message(error: BaseException, message: str) -> None:
    """Check that the primary failure carries the expected cleanup diagnostic.

    Args:
        error: Exception raised by training or evaluation.
        message: Text identifying the failed cleanup step.

    Raises:
        AssertionError: No attached message identifies the failure.
    """
    # Python 3.10 stores the same diagnostic on the exception without PEP 678 notes.
    notes_ = getattr(error, "__notes__", getattr(error, "training_cleanup_errors", ()))
    assert any(message in note_ for note_ in notes_), notes_


def Assert_state_equal(actual: object, expected: object) -> None:
    """Compare every tensor, array and scalar in two training snapshots exactly.

    Args:
        actual: State obtained after the operation under test.
        expected: Recorded state at the corresponding point in an uninterrupted run.

    Raises:
        AssertionError: The structures, types, dtypes or values differ.
    """
    # Compare values on their original devices, including the NumPy generator keys.
    assert type(actual) is type(expected)
    if isinstance(expected, Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, np.ndarray):
        assert isinstance(actual, np.ndarray) and actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, Mapping):
        assert isinstance(actual, Mapping) and actual.keys() == expected.keys()
        for name, value in expected.items():
            Assert_state_equal(actual[name], value)
    elif isinstance(expected, (tuple, list)):
        assert isinstance(actual, (tuple, list)) and len(actual) == len(expected)
        for item, reference in zip(actual, expected, strict=True):
            Assert_state_equal(item, reference)
    else:
        assert actual == expected


def Mean_squared_output(predictions: Tensor, batch: object) -> Tensor:
    """Reduce a prediction to a scalar objective without requiring labels.

    Args:
        predictions: Outputs of the model on one batch.
        batch: Original batch, unused.

    Returns:
        The mean of the squared predictions.
    """
    return predictions.square().mean()


def _Squared_output_term(predictions: Tensor, batch: object) -> LossTerm:
    """Count outputs so unequal batches contribute to one mean."""
    return LossTerm("mse", predictions.square().sum(), predictions.numel())


def Build_tensor_dataset_step() -> TrainingStep:
    """Regress the first field of a TensorDataset batch toward zero.

    Returns:
        A fresh step reporting the squared output per element as ``mse``.
    """
    # Keep the loader's tuple intact and forward only its first field.
    return TrainingStep(
        losses=[_Squared_output_term], forward=lambda model, batch: model(batch[0])
    )


class EpochStep:
    """Report the mean squared output and the current epoch.

    The ``"epoch"`` metric is the epoch of the step context that the engine sets, so
    tests can check which epoch each step saw.
    """

    context: StepContext

    def set_context(self, context: StepContext) -> None:
        """Keep the step context that the engine passes in."""
        self.context = context

    def loss_counts(self, batch: Tensor) -> dict[str, float]:
        """Count each batch element once for the ``"mse"`` term."""
        return {"mse": float(batch.numel())}

    def step(self, model: nn.Module, batch: Tensor, state: None = None) -> StepResult[None]:
        """Return the squared-output loss and the current epoch as a metric."""
        prediction_ = model(batch)
        return StepResult(
            losses=(_Squared_output_term(prediction_, batch),),
            metrics={"epoch": float(self.context.epoch)},
        )


def Build_epoch_engine(
    model: nn.Module | None = None,
    strategy: AccumulationStrategy = AccumulationStrategy.RETAIN_GRAPHS,
) -> TrainingEngine[Tensor, None]:
    """Build an engine around ``EpochStep``, trained by SGD with momentum.

    The momentum gives the optimizer state, so a resumed run must restore it to match.

    Args:
        model: Model to train. Defaults to a float64 linear map.
        strategy: How to accumulate the squared-output term.

    Returns:
        A fresh engine with an epoch metric.
    """
    model_ = nn.Linear(1, 1).double() if model is None else model
    return TrainingEngine(
        model_,
        torch.optim.SGD(model_.parameters(), lr=0.02, momentum=0.8),
        EpochStep(),
        EngineConfig(accumulation_strategy=strategy),
    )


def Single_stage_plan(
    score: Callable[[EpochResult, EpochResult | None], float | None] | None = None,
    epochs: int = 2,
) -> TrainingPlan:
    """Build a plan with one stage and a fixed plan identity.

    Args:
        score: Selection score of the stage, or ``None`` for no best selection.
        epochs: Number of epochs of the stage.

    Returns:
        The plan ``"review-v1"`` with the single stage ``"s"``.
    """
    return TrainingPlan("review-v1", (TrainingStage("s", epochs, monitor=score),))


def Epoch_score(train: EpochResult, validation: EpochResult | None) -> float:
    """Score an epoch by the ``"epoch"`` metric that ``EpochStep`` reports.

    Args:
        train: Training result of the epoch.
        validation: Validation result, unused.

    Returns:
        The epoch number supplied to the training step.
    """
    return train.step_metrics["epoch"]


class SquareStep:
    """Report the mean squared output.

    ``loss_counts`` counts one per input row, which matches the count of the step for
    single-column outputs.
    """

    def step(self, model: nn.Module, batch: Tensor, state: None = None) -> StepResult[None]:
        """Compute the mean squared output, counting each output once."""
        values_ = model(batch)
        return StepResult(losses=(LossTerm("square", values_.square().sum(), values_.numel()),))

    def loss_counts(self, batch: Tensor) -> dict[str, float]:
        """Count each input row once for the ``"square"`` term."""
        return {"square": float(len(batch))}


class WindowStep:
    """Record each batch and pool the loss terms of a window.

    Attributes:
        forwarded: Every batch passed to ``step``, in order.
    """

    def __init__(self) -> None:
        self.forwarded: list[Tensor] = []

    def step(self, model: nn.Module, batch: Tensor, state: None = None) -> StepResult[None]:
        """Record the batch and return its squared-output loss, one unit per row."""
        self.forwarded.append(batch)
        prediction_ = model(batch)
        return StepResult(losses=(LossTerm("mse", prediction_.square().sum(), len(batch)),))

    def reduce_window(self, results: Sequence[StepResult[None]]) -> StepResult[None]:
        """Join the loss terms of every step in the window into one result."""
        return StepResult(losses=tuple(term for result in results for term in result.losses))


def Build_supervised_engine() -> TrainingEngine[Sequence[Tensor], None]:
    """Build a one-weight linear engine with plain SGD at lr 0.25 and MSE loss.

    The weight starts at one, so tests can compute the SGD update by hand.

    Returns:
        A fresh engine on ``y = w * x``.
    """
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.fill_(1)
    return TrainingEngine(
        model_,
        torch.optim.SGD(model_.parameters(), lr=0.25),
        TrainingStep.paired(nn.MSELoss(), name="target"),
    )


def Supervised_batches() -> list[tuple[Tensor, Tensor]]:
    """Return one batch of two inputs equal to one with targets equal to zero."""
    return [(torch.ones(2, 1), torch.zeros(2, 1))]


class EpochInfoDataset(Dataset[Tensor]):
    """Dataset of the two float64 samples 1 and 2 that accepts an epoch policy.

    Attributes:
        policy: Last policy passed to ``set_epoch_info``, or ``None``.
    """

    def __init__(self) -> None:
        self.policy: EpochInfo | None = None

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> Tensor:
        return torch.tensor([float(index + 1)], dtype=torch.float64)

    def set_epoch_info(self, epoch_info: EpochInfo) -> None:
        """Keep the policy so tests can check that it was delivered."""
        self.policy = epoch_info
