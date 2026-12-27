"""Describe the prediction to make and the losses to evaluate on one shared forward."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import itemgetter
from typing import Any, NamedTuple, TypeAlias, cast

import torch
from torch import Tensor, nn

from pyTorchAutoForge.optimization.lossFunctionsClasses import LossOutput

from ._detail.paired_batch import PairedBatch
from ._detail.tensor_tree import map_tensors
from .loaders import move_data_to_device
from .loss_terms import DistillationLoss, LossTerm, MeanLoss, NTXentLoss
from .step_protocols import BpttMode, StepResult
from .update_policies import StepContext

# Limit dynamic types to the model's own batch, output and recurrent state.
_Loss: TypeAlias = Callable[[Any, Any], LossTerm]
_Metrics: TypeAlias = Callable[[Any, Any], Mapping[str, float | Tensor]]


class PairedOutput(NamedTuple):
    """Expose the input, prediction and target used for paired accuracy or errors."""

    inputs: Tensor
    predictions: Tensor
    targets: Tensor


def _detach_state(state: object) -> object:
    """Cut the graph without modifying tensors that an earlier loss still needs."""
    return map_tensors(state, Tensor.detach)


@dataclass(frozen=True)
class SequenceConfig:
    """Split a sequence into ordered chunks independently of its loss functions.

    Args:
        iter_chunks: Yield the chunks of one sequence batch, before device transfer.
        initial_state: Create the first state from the original batch. The engine
            moves its tensors to the model's device. Omit for an initial state of ``None``.
        detach_state: Cut the graph between TBPTT windows. The standard operation
            detaches tensors in nested containers and dataclasses.
    """

    iter_chunks: Callable[[Any], Iterable[Any]]
    initial_state: Callable[[Any], Any] | None = None
    detach_state: Callable[[Any], Any] = _detach_state


class TrainingStep:
    """Run a prediction problem with any combination of named loss terms.

    The engine calls ``step`` once per batch or sequence chunk. Every loss and
    metric reads the same model output. Use ``TrainingStep.paired`` for an input and a
    target, including when a second term uses only the input.

    Args:
        losses: Functions of (predictions, batch) returning a ``LossTerm``.
            Give each term a different name.
        forward: Function of (model, batch) returning predictions. By default
            call ``model(batch)``. With a sequence, accept one more argument for
            the state and return (predictions, next_state).
        metrics: Function of (predictions, batch) for scalar progress metrics.
            Use the engine's metric accumulator for whole-phase statistics.
        sequence: Chunk and state operations for full BPTT or TBPTT.
        objective: Function of (predictions, batch) for a single scalar whose
            denominator needs gradients. Choose either this or additive losses.
        reduce_window: Combine step results for a joint objective over several
            batches or chunks. The engine provides them in forward order.

    Raises:
        ValueError: A scalar objective and additive losses were supplied
            together, or two terms have the same name.
        TypeError: A loss is not callable.

    Example:
        >>> from torch import nn
        >>> reconstruction = MeanLoss("reconstruction", nn.MSELoss())
        >>> training_step = TrainingStep(losses=[reconstruction])
        >>> result = training_step.step(nn.Identity(), torch.ones(3, 1))
        >>> result.losses[0].count
        3
    """

    def __init__(
        self,
        losses: Sequence[_Loss] = (),
        *,
        forward: Callable[..., Any] | None = None,
        metrics: _Metrics | None = None,
        sequence: SequenceConfig | None = None,
        objective: Callable[[Any, Any], Tensor] | None = None,
        reduce_window: Callable[[Sequence[StepResult[Any]]], StepResult[Any]] | None = None,
    ) -> None:
        """Bind one forward to all the signals used for this prediction."""
        # Keep a single meaning for the update denominator.
        if objective is not None and losses:
            raise ValueError("Choose additive losses or one scalar objective.")

        # Fix the evaluation order for every batch and sequence chunk.
        self.losses = tuple(losses)
        self.forward = forward
        self.metrics = metrics
        self.objective = objective
        self.sequence = sequence
        self.paired_batch: PairedBatch | None = None
        self.paired_loss: MeanLoss | None = None
        self._context: StepContext | None = None

        # Expose only the capabilities the engine can actually call.
        if sequence is not None:
            self.iter_chunks = sequence.iter_chunks
            self.initial_state = sequence.initial_state or (lambda batch: None)
            self.detach_state = sequence.detach_state

        if reduce_window is not None:
            self.reduce_window = reduce_window

        # Catch repeated criteria before any model buffers or optimizer state change.
        names: set[str] = set()
        for loss in self.losses:
            if not callable(loss):
                raise TypeError("Each loss must be a callable returning a LossTerm.")

            name = getattr(loss, "name", None)
            if name is not None:
                if name in names:
                    raise ValueError(f"Duplicate loss name {name!r} in one step.")

                names.add(name)

    @classmethod
    def paired(
        cls,
        loss_fn: Callable[[Tensor, Tensor], LossOutput] | None = None,
        *,
        name: str = "target",
        coefficient: float = 1.0,
        losses: Sequence[_Loss] = (),
        metrics: _Metrics | None = None,
        sequence: SequenceConfig | None = None,
        augmentation: Callable[[Tensor, Tensor], Sequence[Tensor]] | None = None,
        augment_validation: bool = False,
        augmentation_grad_enabled: bool = False,
        augmentation_stages: Sequence[str] | None = None,
        target_scale: Tensor | None = None,
    ) -> TrainingStep:
        """Configure the shared step for a batch starting with inputs and targets.

        Args:
            loss_fn: Mean criterion on predictions and targets, or ``None`` to
                omit this term.
            name: Name of the paired term, separate from the aggregate loss.
            coefficient: Weight applied to this term after pooling its examples.
            losses: Other terms. Each receives the predictions and transformed
                batch and can ignore the labels entirely.
            metrics: Optional scalar metrics of the predictions and batch.
            sequence: Split the batch into paired chunks for a recurrent model.
            augmentation: Transform both tensors before applying the model.
            augment_validation: Apply that transform in evaluation too.
            augmentation_grad_enabled: Differentiate through the transform.
            augmentation_stages: Restrict the transform to these stage names.
            target_scale: Target divisor. A transform's divisor must agree.

        Returns:
            A step that exposes ``PairedOutput`` to the engine's metric accumulator.
        """
        # Treat the paired criterion like every other mean, with its own denominator.
        terms = list(losses)
        target = None
        if loss_fn is not None:
            target = MeanLoss(name, loss_fn, target=itemgetter(1), coefficient=coefficient)
            terms.insert(0, target)

        # Keep manager-specific transforms out of the model and its loss functions.
        training_step = cls(terms, metrics=metrics, sequence=sequence)
        training_step.paired_loss = target
        training_step.paired_batch = PairedBatch(
            augmentation=augmentation,
            augment_validation=augment_validation,
            augmentation_grad_enabled=augmentation_grad_enabled,
            augmentation_stages=augmentation_stages,
            target_scale=target_scale,
        )

        return training_step

    @property
    def target_scale(self) -> Tensor | None:
        """Return the paired divisor needed to express errors in original units."""
        return self.paired_batch.target_scale if self.paired_batch is not None else None

    @property
    def can_count_before_forward(self) -> bool:
        """Tell the manager when all terms can be counted on untransformed targets."""
        # A transformed target or a prediction-dependent mask can change the count.
        if self.paired_batch is not None and self.paired_batch.augmentation is not None:
            return False

        # A joint objective must see all of its predictions before reduction.
        if self.sequence is not None or hasattr(self, "reduce_window"):
            return False

        # Avoid running a stateful target transform twice or before device transfer.
        # The engine checks pure selectors against the count after forward.
        return bool(self.losses) and all(
            isinstance(loss, MeanLoss) and not isinstance(loss.target, nn.Module)
            for loss in self.losses
        )

    def loss_counts(self, batch: object) -> Mapping[str, float]:
        """Count each mean before forward for backward per microbatch.

        The engine verifies these counts against the actual step. Use retained
        graphs if a transform or a prediction determines eligibility.

        Args:
            batch: Original batch before its forward pass.

        Returns:
            Each term's denominator computed from the targets.

        Raises:
            ValueError: A callback needs the model output to determine its count.
        """
        # Count targets in the same units without replaying a random augmentation.
        if self.paired_batch is not None:
            pair = self.paired_batch.read(batch)
            batch = (pair[0], self.paired_batch.scale_targets(pair[1]), *pair[2:])

        # An arbitrary function can depend on the model output, even for its count.
        counts: dict[str, float] = {}
        for loss in self.losses:
            if not isinstance(loss, MeanLoss):
                raise ValueError("Use RETAIN_GRAPHS when a loss needs model predictions to count.")

            counts[loss.name] = loss.count(loss.target(batch))

        return counts

    def named_modules(self, *, for_backward: bool = False) -> Iterable[tuple[str, nn.Module]]:
        """Yield modules for device transfer, recovery or the optimizer check.

        Args:
            for_backward: Omit callbacks that the step runs without gradients.

        Yields:
            A stable name and each directly supplied module. Register modules
            hidden inside ordinary functions separately on the engine.
        """
        # Give each criterion or teacher its term name in the checkpoint.
        for index, loss in enumerate(self.losses):
            if isinstance(loss, nn.Module):
                yield f"loss_{index}", loss

            elif isinstance(loss, MeanLoss) and isinstance(loss.loss_fn, nn.Module):
                yield loss.name, loss.loss_fn

            elif isinstance(loss, DistillationLoss) and not for_backward:
                yield loss.name, loss.teacher
                if isinstance(loss.forward, nn.Module):
                    yield f"{loss.name}.forward", loss.forward

            # Include projections and target transforms that have their own parameters.
            if isinstance(loss, (MeanLoss, DistillationLoss, NTXentLoss)) and isinstance(
                loss.prediction, nn.Module
            ):
                yield f"{loss.name}.prediction", loss.prediction

            if isinstance(loss, MeanLoss) and isinstance(loss.target, nn.Module):
                yield f"{loss.name}.target", loss.target

        # A scalar objective or a window reducer can learn parameters too.
        for name in ("forward", "objective", "reduce_window"):
            callback = getattr(self, name, None)
            if isinstance(callback, nn.Module):
                yield name, callback

        # Progress metrics never receive gradients. The paired transform can opt in.
        if not for_backward and isinstance(self.metrics, nn.Module):
            yield "metrics", self.metrics

        if (
            self.paired_batch is not None
            and isinstance(self.paired_batch.augmentation, nn.Module)
            and (not for_backward or self.paired_batch.augmentation_grad_enabled)
        ):
            yield "augmentation", self.paired_batch.augmentation

    def validate_bptt_mode(self, mode: BpttMode) -> None:
        """Prevent the engine from silently skipping a configured sequence split."""
        if self.sequence is not None and mode is BpttMode.NONE:
            raise ValueError("SequenceConfig requires BpttMode.FULL or BpttMode.TRUNCATED.")

    def set_context(self, context: StepContext) -> None:
        """Use the phase and device selected by the engine for this batch."""
        self._context = context

    def step(self, model: nn.Module, batch: object, state: object = None) -> StepResult[Any]:
        """Run one forward, then evaluate all terms without updating parameters.

        Args:
            model: Model whose predictions every term shares.
            batch: One native batch, or one chunk in sequence order.
            state: State returned by the preceding sequence forward.

        Returns:
            Named loss contributions, metrics, predictions and the next state.
        """
        # Consume the engine context once. A later direct call should follow the
        # model's mode even if the previous engine phase was validation.
        context = self._context
        self._context = None
        training = model.training if context is None else context.training

        # Permit a metrics-only evaluation, but reject training without an objective.
        if (
            training
            and not self.losses
            and self.objective is None
            and not hasattr(self, "reduce_window")
        ):
            raise ValueError("Training requires a loss, a scalar objective or a window reducer.")

        # Keep native structure and dtype. Transfer only the current chunk of a sequence.
        if self.paired_batch is not None:
            batch = self.paired_batch.transform(batch, training=training, context=context)
        elif context is not None:
            batch = move_data_to_device(batch, context.device)

        # Make one forward call. Only this call can advance the recurrent state.
        inputs = batch if self.paired_batch is None else cast(Sequence[Tensor], batch)[0]
        args = (inputs,) if self.sequence is None else (inputs, state)
        result = model(*args) if self.forward is None else self.forward(model, *args)

        # A tensor with two rows also unpacks into two Python values. Require an
        # explicit pair so rows cannot silently turn into predictions and state.
        if self.sequence is None:
            predictions, next_state = result, None
        else:
            if not isinstance(result, (tuple, list)) or len(result) != 2:
                raise TypeError("A sequence forward must return (predictions, next_state).")

            predictions, next_state = result

        # Compute named terms or a single differentiable scalar on the same output.
        terms = self._compute_losses(predictions, batch)
        objective = self.objective(predictions, batch) if self.objective is not None else None

        # Avoid building a second graph for progress measurements.
        metrics: Mapping[str, float | Tensor] = {}
        if self.metrics is not None:
            with torch.no_grad():
                metrics = self.metrics(predictions, batch)

        # Expose the transformed pair to accuracy and regression accumulators.
        outputs = predictions
        if self.paired_batch is not None:
            pair = cast(Sequence[Tensor], batch)
            outputs = PairedOutput(pair[0], predictions, pair[1])

        return StepResult(
            losses=terms, metrics=metrics, outputs=outputs, state=next_state, objective=objective
        )

    def _compute_losses(self, predictions: object, batch: object) -> tuple[LossTerm, ...]:
        """Run all loss functions on one output and check names supplied at runtime."""
        # Let any function contribute a term without requiring a subclass.
        terms: dict[str, LossTerm] = {}
        for loss in self.losses:
            term = loss(predictions, batch)
            if not isinstance(term, LossTerm):
                raise TypeError("A loss callback must return a LossTerm.")

            # Pool contributions across steps only, never two names in the same step.
            if term.name in terms:
                raise ValueError(f"Duplicate loss name {term.name!r} in one step.")

            terms[term.name] = term

        return tuple(terms.values())
