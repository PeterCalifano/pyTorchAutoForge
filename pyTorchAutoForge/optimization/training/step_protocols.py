"""Loss terms, step results and the methods a training step can implement.

The engine passes native batches to the training step. It can also split a sequence,
reduce losses over a window, count targets before forward and collect phase metrics.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Generic, Protocol, TypeVar, runtime_checkable

from torch import Tensor, nn

from .loss_terms import LossTerm

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")

# Protocols that only receive a batch are contravariant in it: a training step for a general batch
# type also serves a more specific one.
BatchContraT = TypeVar("BatchContraT", contravariant=True)


class BpttMode(Enum):
    """Select one forward per batch, full BPTT over all chunks, or truncated BPTT.

    Attributes:
        NONE: One forward per batch, without chunks or carried state.
        FULL: Run all chunks of a batch and keep the graph across all of them.
        TRUNCATED: Close the objective and detach the state after a fixed number of chunks.
    """

    NONE = "none"
    FULL = "full"
    TRUNCATED = "truncated"


class ScalarAccumulation(Enum):
    """Allow one scalar objective per update, or sum several.

    Attributes:
        ERROR: Reject an update that holds more than one scalar objective.
        SUM: Sum the scalar objectives of an update.
    """

    ERROR = "error"
    SUM = "sum"


class AccumulationStrategy(Enum):
    """Choose when to call backward during gradient accumulation.

    Attributes:
        RETAIN_GRAPHS: Keep the graphs until all loss counts are known and call
            backward once. This supports masks computed from predictions.
        BACKWARD_PER_MICROBATCH: Count eligible elements from inputs before running
            the model and call backward after each forward. Requires ``SupportsLossCounts``.
    """

    RETAIN_GRAPHS = "retain_graphs"
    BACKWARD_PER_MICROBATCH = "backward_per_microbatch"


class TrainingPhase(Enum):
    """Select an epoch policy without accepting ambiguous Python string selectors.

    Attributes:
        TRAIN: Training epoch.
        VALIDATE: Validation epoch.

    Example:
        >>> TrainingPhase.TRAIN.value
        'train'
    """

    TRAIN = "train"
    VALIDATE = "validate"


class IncompleteWindowPolicy(Enum):
    """What the engine does with the last window when the loader ends before it is full.

    Attributes:
        DROP: Skip the incomplete window and log a warning.
        ERROR: Raise before any batch of the incomplete window is forwarded.
        REDUCE: Pass the available results to ``reduce_window``, even for a short window.

    Example:
        >>> IncompleteWindowPolicy.DROP.value
        'drop'
    """

    DROP = "drop"
    ERROR = "error"
    REDUCE = "reduce"


class StepOutcome(Enum):
    """Describe the most recent parameter-update attempt.

    Attributes:
        NOT_STARTED: No update was attempted yet.
        STEPPED: The optimizer step was applied.
        SKIPPED: The update policy did not apply the step, as when the AMP gradient
            scaler finds nonfinite gradients.
        NO_LOSS: The update had no eligible objective, so no step was attempted.

    Example:
        >>> StepOutcome.STEPPED.value
        'stepped'
    """

    NOT_STARTED = "not_started"
    STEPPED = "stepped"
    SKIPPED = "skipped"
    NO_LOSS = "no_loss"


@runtime_checkable
class SupportsLossCounts(Protocol[BatchContraT]):
    """Count the elements or weights of each loss before the forward pass."""

    def loss_counts(self, batch: BatchContraT) -> Mapping[str, float]:
        """Return the count for each loss in this batch.

        Args:
            batch: One batch.

        Returns:
            Counts by loss name. For each name the count must match the sum of
            ``LossTerm.count`` values from ``step``. Absent terms count as zero.
        """
        ...


def _record_metrics(
    metrics: dict[str, float], values: Mapping[str, float | Tensor]
) -> None:
    """Collect scalar progress values without overwriting an earlier measurement."""
    # Keep one value per name and release the graph before the engine logs the step.
    for name, value in values.items():
        if name in metrics:
            raise ValueError(f"Duplicate step metric name {name!r}.")

        if isinstance(value, Tensor):
            if value.ndim != 0:
                raise ValueError(f"Step metric {name!r} must be a scalar.")

            value = value.detach()

        metrics[name] = float(value)


@dataclass(frozen=True)
class StepResult(Generic[StateT]):
    """Result of one training step: loss terms or one scalar objective, and the next state.

    ``outputs`` may retain predictions for ``reduce_window``. Metrics are detached
    scalars. An empty result marks no eligible objective.

    Attributes:
        losses: Additive loss terms.
        objective: Rank-0 objective that the step has already reduced.
        state: State carried to the next chunk.
        outputs: Any model output, for a window reducer or a metric accumulator.
        metrics: Detached scalars, averaged over the phase as progress metrics.

    Raises:
        ValueError: If both ``losses`` and ``objective`` are given.

    Example:
        >>> import torch
        >>> StepResult(objective=torch.tensor(2.0)).losses
        ()
    """

    losses: tuple[LossTerm, ...] = ()
    objective: Tensor | None = None
    state: StateT | None = None
    outputs: object = None
    metrics: Mapping[str, float | Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the reduction and collect measurements from the same forward."""
        # One step result uses one representation, so its loss has one meaning.
        if self.losses and self.objective is not None:
            raise ValueError("Return additive losses or a scalar objective, not both.")

        # Avoid allocating metric dictionaries for steps that report only a loss.
        if not self.metrics and not any(term.metrics for term in self.losses):
            return

        # Detach each measurement once. Reusing these terms in a window must not
        # record the same metrics again or merge names from different forwards.
        metrics: dict[str, float] = {}
        _record_metrics(metrics, self.metrics)
        terms: list[LossTerm] = []
        for term in self.losses:
            if term.metrics:
                _record_metrics(metrics, term.metrics)
                term = replace(term, metrics={})

            terms.append(term)

        object.__setattr__(self, "metrics", metrics)
        object.__setattr__(self, "losses", tuple(terms))


class SupportsStep(Protocol[BatchContraT, StateT]):
    """Run the model on one batch and return its loss.

    The step never calls the optimizer.
    """

    def step(
        self, model: nn.Module, batch: BatchContraT, state: StateT | None = None
    ) -> StepResult[StateT]:
        """Run the model on one batch or chunk of any type.

        Args:
            model: Model to run.
            batch: One batch or chunk, in any format the step defines.
            state: State from the previous chunk, or ``None`` outside sequence execution.

        Returns:
            The losses or objective of the batch, with the next state.
        """
        ...


@runtime_checkable
class SupportsSequenceChunks(Protocol[BatchT, StateT]):
    """Split a sequence, initialize its state and detach it at a TBPTT boundary."""

    def iter_chunks(self, batch: BatchT) -> Iterable[BatchT]:
        """Split one batch into chunks in time order.

        Args:
            batch: One batch that holds a sequence.

        Returns:
            The chunks in time order.
        """
        ...

    def initial_state(self, batch: BatchT) -> StateT | None:
        """Return the state for the first chunk of a batch.

        Args:
            batch: The batch whose first chunk receives the state.

        Returns:
            The initial state, or ``None``. The engine moves its tensor fields to
            the model's device before the first forward.
        """
        ...

    def detach_state(self, state: StateT | None) -> StateT | None:
        """Detach the carried state without changing the graph of any earlier output.

        Args:
            state: State at a TBPTT boundary.

        Returns:
            The same state with every tensor detached from the graph.
        """
        ...


@runtime_checkable
class BpttModeValidator(Protocol):
    """Reject unsupported chunking before the first forward pass.

    Splitting a sequence into chunks can change the predictions of a noncausal model.
    """

    def validate_bptt_mode(self, mode: BpttMode) -> None:
        """Raise for unsupported full-BPTT/TBPTT modes under this step configuration.

        Args:
            mode: BPTT mode of the engine configuration.
        """
        ...


@runtime_checkable
class WindowReducer(Protocol[StateT]):
    """Optional whole-window objective including nonadditive cross-time losses."""

    def reduce_window(self, results: Sequence[StepResult[StateT]]) -> StepResult[StateT]:
        """Reduce the step results of one window into one loss.

        Args:
            results: Step results in order. With ``IncompleteWindowPolicy.REDUCE``,
                the final window can contain fewer than ``window_batches`` results.

        Returns:
            One result that holds the objective of the whole window.
        """
        ...


class MetricAccumulator(Protocol[StateT]):
    """Accumulate phase statistics and compute metrics over the requested samples."""

    def reset(self) -> None:
        """Reset the phase's detached sufficient statistics."""
        ...

    def update(self, result: StepResult[StateT]) -> None:
        """Consume predictions/metadata without retaining autograd graphs.

        Args:
            result: Result of one step.
        """
        ...

    def compute(self) -> Mapping[str, float | None]:
        """Return correctly reduced phase metrics, including coverage when relevant.

        Returns:
            Metric values by name. ``None`` marks a metric without data.
        """
        ...


@dataclass(frozen=True)
class EpochResult:
    """Loss statistics of one phase: pooled loss terms or the mean of scalar objectives.

    Attributes:
        loss: Sum of weighted means per loss name, or the mean of scalar objectives.
            ``None`` when the phase produced no objective.
        batches: Number of batches consumed.
        windows: Number of windows reduced.
        optimizer_steps: Number of optimizer steps applied.
        updates_without_loss: Number of updates without an eligible objective.
        metrics: Values from the phase's ``MetricAccumulator``.
        term_totals: Per term name, ``(total, count, coefficient)``. The
            coefficient is ``None`` if it changed between updates.
        step_metrics: Mean of each ``StepResult.metrics`` value over the steps.
        skipped_steps: Number of updates that the update policy did not apply.
        weighted_term_totals: Per term name, the sum of ``coefficient * total``.
    """

    loss: float | None
    batches: int
    windows: int
    optimizer_steps: int
    updates_without_loss: int
    metrics: Mapping[str, float | None] = field(default_factory=dict)
    term_totals: Mapping[str, tuple[float, float, float | None]] = field(default_factory=dict)
    step_metrics: Mapping[str, float] = field(default_factory=dict)
    skipped_steps: int = 0
    weighted_term_totals: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchProgress:
    """Position and running loss of a training or validation phase after one batch.

    ``TrainingEngine`` passes one record to ``on_batch_end`` after each batch. The loss
    sums hold the updates applied so far in the phase. The batches of an update that is
    still being accumulated join the sums when the update runs. The engine already reads
    each update's loss on the host, so the sums are floats and reading them needs no
    device synchronization.

    Attributes:
        phase: ``TrainingPhase.TRAIN`` or ``TrainingPhase.VALIDATE``.
        batches_done: Batches consumed in this phase, starting at 1.
        total_batches: Length of the loader, capped by the batch limit of the phase.
            ``None`` when the loader has no length.
        loss_totals: Per loss name, the sum of ``coefficient * total`` so far. A phase
            of scalar objectives has the single name ``"objective"``.
        loss_counts: Per loss name, the count that divides its sum. For scalar
            objectives, the number of updates.

    Example:
        >>> progress = BatchProgress(TrainingPhase.TRAIN, 2, 4, {"mse": 3.0}, {"mse": 6.0})
        >>> progress.running_loss()
        0.5
    """

    phase: TrainingPhase
    batches_done: int
    total_batches: int | None
    loss_totals: Mapping[str, float]
    loss_counts: Mapping[str, float]

    def running_loss(self) -> float | None:
        """Return the phase loss so far, computed in the same way as ``EpochResult.loss``.

        Returns:
            The sum over loss names of each total divided by its count, or ``None``
            before the first update with a loss.
        """
        if not self.loss_counts:
            return None
        return sum(self.loss_totals[name] / count for name, count in self.loss_counts.items())
