"""Automatic optimization with optional sequence graph windows.

``TrainingEngine`` runs the backward passes and optimizer steps of a training loop. A training
step runs the model and computes the loss. It returns a ``StepResult`` for each batch or chunk.
The engine groups these results into windows, groups the windows into updates, and commits
the consumed batches to the loader once their update is done.
"""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sized
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from typing import Generic, TypeVar, cast

import torch
from torch import nn
from torch.amp.grad_scaler import GradScaler

from ._detail.argument_checks import (
    require_bools,
    require_enums,
    require_methods_together,
    require_positive_ints,
)
from ._detail.loss_reduction import ReducedObjective, reduce_microbatches, reduce_objectives
from ._detail.phase_state import (
    DefaultModeSetter,
    PendingUpdate,
    PhaseTotals,
    phase_scope,
    step_modules,
    validate_loss_optimizer,
)
from ._detail.sequence_state import require_detached_state
from .checkpoint_records import PhaseRecord
from .loaders import move_data_to_device
from .loss_terms import HALF_PRECISION_DTYPES
from .mode_setters import ModeSetter, isolated_evaluation
from .sample_requests import CommittableSource, Stateful
from .step_protocols import (
    AccumulationStrategy,
    BatchProgress,
    BpttMode,
    BpttModeValidator,
    EpochResult,
    IncompleteWindowPolicy,
    MetricAccumulator,
    ScalarAccumulation,
    StepOutcome,
    StepResult,
    SupportsLossCounts,
    SupportsSequenceChunks,
    SupportsStep,
    TrainingPhase,
    WindowReducer,
)
from .update_policies import (
    AutomaticOptimization,
    StepContext,
    StepListener,
    SupportsStepContext,
    UpdatePolicy,
    optimizer_parameters,
)

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")


@dataclass(frozen=True)
class EngineConfig:
    """Settings of the engine: gradient accumulation, AMP, gradient clipping and sequence chunks.

    Attributes:
        device: Device of the model and the auxiliary modules. ``"cuda"`` without an index
            takes the device of the model parameters.
        gradient_accumulation_steps: Objective windows per optimizer update.
        bptt: One forward per batch, full BPTT, or truncated BPTT over chunks.
        tbptt_chunks: Chunks per window in ``BpttMode.TRUNCATED``.
        scalar_accumulation: What to do when one update holds several scalar objectives.
        amp: Run the forward under autocast and scale the gradients.
        amp_dtype: Autocast dtype, ``torch.float16`` or ``torch.bfloat16``.
        max_grad_norm: Clip the total gradient norm to this value. ``None`` skips clipping.
        evaluation_grad_enabled: Keep autograd enabled during evaluation.
        max_retained_batches: Most batches whose forward graphs one update keeps under
            ``RETAIN_GRAPHS``. Must be at least ``gradient_accumulation_steps * window_batches``.
        max_chunks_per_window: Most chunks whose graphs one sequence window may hold.
        window_batches: Batches reduced together into one window. More than one needs
            ``BpttMode.NONE``.
        incomplete_window_policy: What to do with the batches of a window that the loader
            leaves incomplete.
        allow_empty_phase: Accept a phase without batches.
        accumulation_strategy: Keep the forward graphs until the update, or backpropagate
            each batch using loss counts computed from the inputs. ``BACKWARD_PER_MICROBATCH``
            needs ``BpttMode.NONE``, ``window_batches=1`` and no window reducer.

    Example:
        >>> EngineConfig(gradient_accumulation_steps=2).bptt.value
        'none'
    """

    device: str = "cpu"
    gradient_accumulation_steps: int = 1
    bptt: BpttMode = BpttMode.NONE
    tbptt_chunks: int = 1
    scalar_accumulation: ScalarAccumulation = ScalarAccumulation.ERROR
    amp: bool = False
    amp_dtype: torch.dtype = torch.float16
    max_grad_norm: float | None = None
    evaluation_grad_enabled: bool = False
    max_retained_batches: int = 128
    max_chunks_per_window: int = 1024
    window_batches: int = 1
    incomplete_window_policy: IncompleteWindowPolicy = IncompleteWindowPolicy.DROP
    allow_empty_phase: bool = False
    accumulation_strategy: AccumulationStrategy = AccumulationStrategy.RETAIN_GRAPHS

    def __post_init__(self) -> None:
        """Check the settings that do not depend on the training step.

        Raises:
            TypeError: If a flag or enum field holds a value of another type.
            ValueError: If a count is not a positive int, a budget is too small for the
                requested windows, the clipping norm is not positive and finite, the AMP
                dtype is not supported, or a multi-batch window or per-microbatch backward
                comes with a BPTT mode.
        """
        # Reject strings before they accidentally enable autocast or evaluation gradients.
        require_bools(
            amp=self.amp,
            evaluation_grad_enabled=self.evaluation_grad_enabled,
            allow_empty_phase=self.allow_empty_phase,
        )
        require_enums(
            bptt=(self.bptt, BpttMode),
            scalar_accumulation=(self.scalar_accumulation, ScalarAccumulation),
            accumulation_strategy=(self.accumulation_strategy, AccumulationStrategy),
            incomplete_window_policy=(self.incomplete_window_policy, IncompleteWindowPolicy),
        )

        # Give all graph limits the same integer checks as the loader and source.
        require_positive_ints(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            tbptt_chunks=self.tbptt_chunks,
            max_retained_batches=self.max_retained_batches,
            max_chunks_per_window=self.max_chunks_per_window,
            window_batches=self.window_batches,
        )

        # A clipping norm of zero, a negative norm, inf or NaN is not a valid setting.
        if self.max_grad_norm is not None:
            norm_is_valid = (
                not isinstance(self.max_grad_norm, bool)
                and math.isfinite(self.max_grad_norm)
                and self.max_grad_norm > 0
            )
            if not norm_is_valid:
                raise ValueError("max_grad_norm must be positive.")

        # Restrict autocast to the half-precision formats handled by the loss reducer.
        if self.amp and self.amp_dtype not in HALF_PRECISION_DTYPES:
            raise ValueError("AMP dtype must be float16 or bfloat16.")

        # Only the retained strategy holds all forward graphs simultaneously.
        # Backward per microbatch buffers inputs but frees each graph in turn.
        retains_graphs = self.accumulation_strategy is AccumulationStrategy.RETAIN_GRAPHS
        batches_per_update = self.gradient_accumulation_steps * self.window_batches
        if retains_graphs and batches_per_update > self.max_retained_batches:
            raise ValueError(
                f"gradient_accumulation_steps ({self.gradient_accumulation_steps}) times "
                f"window_batches ({self.window_batches}) exceeds max_retained_batches "
                f"({self.max_retained_batches})."
            )

        # One TBPTT window holds tbptt_chunks graphs, so it must fit the chunk budget.
        if self.tbptt_chunks > self.max_chunks_per_window:
            raise ValueError("TBPTT horizon exceeds the configured chunk budget.")

        # A multi-batch window reduces whole batches, and per-microbatch backward counts the
        # loss of each batch from its inputs. Neither works on the chunks of a BPTT mode.
        uses_bptt = self.bptt is not BpttMode.NONE
        if self.window_batches > 1 and uses_bptt:
            raise ValueError("window_batches > 1 needs BpttMode.NONE.")

        backward_per_microbatch = (
            self.accumulation_strategy is AccumulationStrategy.BACKWARD_PER_MICROBATCH
        )
        if backward_per_microbatch and (uses_bptt or self.window_batches != 1):
            raise ValueError(
                "BACKWARD_PER_MICROBATCH needs BpttMode.NONE and window_batches=1."
            )


class TrainingEngine(Generic[BatchT, StateT]):
    """Run forward passes through a training step and update the model.

    The engine calls the step once per batch, or once per chunk in a BPTT mode. It
    reduces step results into windows, collects ``gradient_accumulation_steps`` windows into one
    update, and applies the update through the update policy. The caller supplies the model,
    optimizer and loaders.

    ``TrainingPlanRunner`` and the ``_detail`` helpers also use these private members:
    ``_epoch_id`` (epoch identifier passed to the step context), ``_initial_optimizer_groups``
    (starting optimizer settings, reset when a stage rebuilds the optimizer), ``_evaluate``
    (evaluation with a loader built inside the evaluation snapshot), ``_step`` (one forward
    call), ``_context`` (current ``StepContext``), ``_invalidate`` and ``_mark_valid``.

    Example:
        >>> model = nn.Linear(1, 1)
        >>> from pyTorchAutoForge.optimization.training import TrainingStep
        >>> training_step = TrainingStep(objective=lambda pred, batch: pred.square().mean())
        >>> optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        >>> engine = TrainingEngine(model, optimizer, training_step)
        >>> engine.train_epoch([torch.ones(2, 1)]).optimizer_steps
        1

    Full BPTT retains its complete objective graph. For additive accumulation
    choose ``BACKWARD_PER_MICROBATCH`` when the inputs determine every count.
    Otherwise the engine retains forward graphs until normalization is known.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None,
        training_step: SupportsStep[BatchT, StateT],
        config: EngineConfig | None = None,
        *,
        metrics: MetricAccumulator[StateT] | None = None,
        update_policy: UpdatePolicy | None = None,
        auxiliary_modules: dict[str, nn.Module] | None = None,
        mode_setter: ModeSetter | None = None,
        on_step_end: Callable[[int], None] | None = None,
        on_batch_end: Callable[[BatchProgress], None] | None = None,
    ) -> None:
        """Bind the supplied model, optimizer and training step.

        Args:
            model: Model to train, already on ``config.device``.
            optimizer: Optimizer over the registered parameters, or ``None`` for evaluation only.
            training_step: Training step. Its optional capabilities are detected from its methods.
            config: Engine settings. ``None`` uses the defaults of ``EngineConfig``.
            metrics: Accumulator that receives every step result of a phase.
            update_policy: Backward and optimizer step policy. ``None`` uses
                ``AutomaticOptimization``.
            auxiliary_modules: Additional modules, such as a teacher model. A
                ``TrainingStep`` also registers its losses, teacher and paired transform.
            mode_setter: Policy that sets the train or eval mode of the model. ``None``
                calls ``model.train(training)``.
            on_step_end: Called with the optimizer step count after each applied update.
            on_batch_end: Called with a ``BatchProgress`` after each batch of training and
                of evaluation, once the updates that the batch completed have run.

        Raises:
            TypeError: If the optimizer is invalid or ``training_step`` has no ``step``,
                implements only part of a capability or lacks a required method.
            ValueError: If the model, the auxiliary modules or the optimizer parameters do
                not match the configured device, or a window or per-microbatch backward
                lacks its step method, per-microbatch backward would skip a window
                reducer, or an auxiliary name is assigned to two different modules.
        """
        # Optimizers also expose step. Diagnose a swapped training step before reading state.
        if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError(
                "Use TrainingEngine(model, optimizer, training_step). "
                "Pass optimizer=None for evaluation only."
            )
        if not callable(getattr(training_step, "step", None)):
            raise TypeError("The training step must provide step(model, batch, state).")

        self.model = model
        self._optimizer = optimizer

        # Keep the starting hyperparameters. Recovery without optimizer state compares
        # against them to confirm that the optimizer is still fresh.
        self._initial_optimizer_groups = (
            copy.deepcopy(optimizer.state_dict()["param_groups"]) if optimizer is not None else []
        )

        # Each tuple is one optional capability. A training step implements all of its methods or
        # none of them, so that the engine never calls half of a capability.
        self.training_step = training_step
        for capability in (
            ("iter_chunks", "initial_state", "detach_state"),
            ("state_dict", "load_state_dict"),
            ("on_optimizer_step", "on_step_skipped"),
            ("reduce_window",),
            ("set_context",),
            ("loss_counts",),
            ("validate_bptt_mode",),
        ):
            require_methods_together(training_step, capability)

        # Let the step reject a BPTT mode it cannot run, before any forward.
        self.config = config or EngineConfig()
        if isinstance(training_step, BpttModeValidator):
            training_step.validate_bptt_mode(self.config.bptt)

        # Resolve the device. A plain "cuda" takes the index of the model parameters, which
        # must already be on a CUDA device.
        self.device = torch.device(self.config.device)
        first_parameter = next(model.parameters(), None)
        if self.config.device == "cuda" and first_parameter is not None:
            self.device = first_parameter.device
            if self.device.type != "cuda":
                raise ValueError(
                    "An unindexed CUDA device requires an already allocated CUDA model."
                )

        # Collect parameter identities as we check the model's device.
        registered: set[int] = set()
        for parameter in model.parameters():
            if parameter.device != self.device:
                raise ValueError("Move model to config.device before constructing its optimizer.")
            registered.add(id(parameter))

        # Check each auxiliary parameter once, including those outside the optimizer.
        self.auxiliary_modules = step_modules(training_step, auxiliary_modules)
        for name, module in self.auxiliary_modules.items():
            for parameter in module.parameters():
                if parameter.device != self.device:
                    raise ValueError(f"Move auxiliary module {name!r} to {self.device}.")
                registered.add(id(parameter))

            # Check buffers too because a weighted loss can have no parameters.
            for key, buffer in module.named_buffers():
                if buffer.device != self.device:
                    raise ValueError(
                        f"Auxiliary buffer {name}.{key} is on {buffer.device}. "
                        f"Move the module to {self.device} before constructing the engine."
                    )

        # Reject optimizer parameters that no registered module would save.
        if optimizer is not None:
            has_unknown_parameter = any(
                id(parameter) not in registered for parameter in optimizer_parameters(optimizer)
            )
            if has_unknown_parameter:
                raise ValueError(
                    "Optimizer parameters must belong to the model or registered "
                    "auxiliary_modules."
                )

        # Progress counters and flags. checkpoint_ready is False during a phase, and
        # state_valid turns False when a phase or a restore fails.
        self.scaler = GradScaler(self.device.type, enabled=self.config.amp)
        self.epoch = 0
        self.optimizer_steps = 0
        self.phase_active = False
        self.checkpoint_ready = True
        self.state_valid = True
        self.last_phase: PhaseRecord | None = None
        self.metrics = metrics

        # Per metric name, the running (sum, count) of StepResult.metrics in this phase.
        self._progress_values: dict[str, tuple[float, int]] = {}

        # Use the default update policy unless the caller supplies one with all three methods.
        self.update_policy = update_policy or AutomaticOptimization()
        require_methods_together(
            self.update_policy, ("backward", "optimizer_step", "discard"), optional=False
        )

        # Pass the stage name and the epoch policy version to each forward via StepContext.
        self.stage_name: str | None = None
        self._epoch_id: str | None = None
        self.last_step_outcome = StepOutcome.NOT_STARTED
        self.training = model.training

        # Check that the mode setter and the metric accumulator have all their methods.
        self.mode_setter = mode_setter or DefaultModeSetter()
        require_methods_together(self.mode_setter, ("set_mode",), optional=False)
        if metrics is not None:
            require_methods_together(metrics, ("reset", "update", "compute"), optional=False)
        self.on_step_end = on_step_end
        self.on_batch_end = on_batch_end

        # Check the step's chunk methods before accepting a BPTT mode.
        uses_bptt = self.config.bptt is not BpttMode.NONE
        if uses_bptt and not isinstance(training_step, SupportsSequenceChunks):
            raise TypeError(
                "BPTT requires iter_chunks, initial_state and detach_state."
            )

        # Require a joint objective for a window spanning several batches.
        if self.config.window_batches > 1 and not isinstance(training_step, WindowReducer):
            raise ValueError("window_batches > 1 needs a training step with reduce_window.")

        # Reject a strategy that would bypass the requested objective, even for one batch.
        backward_per_microbatch = (
            self.config.accumulation_strategy is AccumulationStrategy.BACKWARD_PER_MICROBATCH
        )
        if backward_per_microbatch and isinstance(training_step, WindowReducer):
            raise ValueError(
                "BACKWARD_PER_MICROBATCH would skip reduce_window. Use RETAIN_GRAPHS."
            )

        # Require counts from the inputs when backward must run after every forward.
        if backward_per_microbatch and not isinstance(training_step, SupportsLossCounts):
            raise ValueError("BACKWARD_PER_MICROBATCH needs loss_counts(batch).")

    def _invalidate(self) -> None:
        """Mark the state invalid after a failure that may have changed it part way."""
        self.state_valid = False
        self.checkpoint_ready = False

    def _mark_valid(self) -> None:
        """Mark the state valid and savable after a complete restore."""
        self.state_valid = True
        self.checkpoint_ready = True

    def _autocast(self) -> torch.autocast:
        """Return the autocast context of the configured device, dtype and AMP flag."""
        return torch.autocast(
            self.device.type, dtype=self.config.amp_dtype, enabled=self.config.amp
        )

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        """Return the optimizer for training and checkpoint operations.

        Raises:
            RuntimeError: If this engine was built for evaluation only.
        """
        if self._optimizer is None:
            raise RuntimeError("Training and recovery require an optimizer.")
        return self._optimizer

    def train_epoch(
        self, loader: Iterable[BatchT], *, max_batches: int | None = None
    ) -> EpochResult:
        """Train the model for one epoch.

        Args:
            loader: Batches of the epoch. A loader without a length needs ``max_batches``.
            max_batches: Most batches to consume. ``None`` consumes the whole loader.

        Returns:
            The statistics of the epoch.

        Raises:
            RuntimeError: If there is no optimizer, another phase is running or the
                engine state is invalid.
            ValueError: If the budget is invalid, does not fit the configuration,
                or the optimizer omits trainable loss parameters.
        """
        # Reject evaluation-only engines before consuming data or changing the model.
        if self._optimizer is None:
            raise RuntimeError(
                "Training requires an optimizer. Pass it as the second argument "
                "to TrainingEngine(model, optimizer, training_step)."
            )

        # Check the optimizer that will actually step, including any stage reset.
        validate_loss_optimizer(self.training_step, self._optimizer)
        total_batches = self._validate_phase_inputs(loader, max_batches=max_batches)

        # Run the training phase.
        result = self._run_phase(
            loader, training=True, max_batches=max_batches, total_batches=total_batches
        )

        # Count the epoch only after it succeeded, and record its budget for checkpoints.
        self.epoch += 1
        self.checkpoint_ready = True
        self.last_phase = PhaseRecord(max_batches, result.batches)
        return result

    def evaluate(
        self,
        loader: Iterable[BatchT],
        *,
        max_batches: int | None = None,
        components: Mapping[str, Stateful] | None = None,
    ) -> EpochResult:
        """Run one evaluation pass without optimizer steps.

        Evaluation restores the buffers, the auxiliary modules, the step state, the
        registered components and the random number generators afterwards, so that it does
        not change the following training.

        Args:
            loader: Batches to evaluate. A loader without a length needs ``max_batches``.
            max_batches: Most batches to consume. ``None`` consumes the whole loader.
            components: Other stateful objects to restore after evaluation.

        Returns:
            The statistics of the evaluation. No optimizer step is taken.

        Raises:
            RuntimeError: If a phase is already running or the engine state is invalid.
            ValueError: If the budget is invalid or does not fit the configuration.
        """
        return self._evaluate(lambda: loader, max_batches=max_batches, components=components)

    def _evaluate(
        self,
        make_loader: Callable[[], Iterable[BatchT]],
        *,
        max_batches: int | None,
        components: Mapping[str, Stateful] | None,
    ) -> EpochResult:
        """Build the loader inside the evaluation snapshot and run one evaluation pass.

        Args:
            make_loader: Function that returns the loader. The runner passes one that also
                runs the validation epoch hook, so both happen inside the snapshot.
            max_batches: Most batches to consume, or ``None`` for the whole loader.
            components: Other stateful objects to restore after evaluation.

        Returns:
            The statistics of the evaluation.
        """
        # Snapshot before a validation policy or loader factory can consume training RNG.
        training, version = self.training, self._epoch_id
        try:
            with isolated_evaluation(
                self.model,
                self.auxiliary_modules,
                self.training_step,
                components=components,
                on_restore_failure=self._invalidate,
            ) as save_generators:
                loader = make_loader()
                total_batches = self._validate_phase_inputs(loader, max_batches=max_batches)
                save_generators(loader)
                result = self._run_phase(
                    loader, training=False, max_batches=max_batches, total_batches=total_batches
                )
        finally:
            # Restore the training flag and epoch identifier, even after a failure.
            self.training, self._epoch_id = training, version

        # A finished evaluation leaves the training state complete, so it can be saved.
        self.checkpoint_ready = True
        return result

    def _step(self, batch: BatchT, state: StateT | None) -> StepResult[StateT]:
        """Run the step on one batch or chunk and record its metrics.

        Args:
            batch: Batch, or chunk in a BPTT mode.
            state: Sequence state carried from the previous chunk. ``None`` for ordinary
                batches.

        Returns:
            The losses, predictions, metrics and any state needed for the next chunk.

        Raises:
            TypeError: If the step does not return a ``StepResult``.
        """
        # Set the phase and progress before the model or any loss reads them.
        if isinstance(self.training_step, SupportsStepContext):
            self.training_step.set_context(self._context())

        # Apply the same autocast settings to the model and all losses.
        with self._autocast():
            result = self.training_step.step(self.model, batch, state)

        # A wrong return type would fail later in a less clear place.
        if not isinstance(result, StepResult):
            raise TypeError(
                f"Training step returned {type(result).__name__}. Return a StepResult with losses "
                "(LossTerm values) or objective (a scalar tensor)."
            )

        # Feed the metric accumulator, and keep a running sum and count per progress metric
        # for the phase mean.
        if self.metrics is not None:
            self.metrics.update(result)

        for name, metric in result.metrics.items():
            total, count = self._progress_values.get(name, (0.0, 0))
            self._progress_values[name] = total + float(metric), count + 1
        return result

    def _context(self) -> StepContext:
        """Share the same progress counters with the forward call and update listener."""
        return StepContext(
            training=self.training,
            epoch=self.epoch,
            optimizer_steps=self.optimizer_steps,
            grad_scale=self.scaler.get_scale(),
            device=self.device,
            stage_name=self.stage_name,
            epoch_id=self._epoch_id,
        )

    def _optimizer_step(self) -> bool:
        """Apply the accumulated gradients and notify update listeners.

        Returns:
            True if the optimizer step was applied. False if the update policy skipped it,
            as when the AMP scaler finds nonfinite gradients.
        """
        committed = self.update_policy.optimizer_step(
            self.model, self.optimizer, self.scaler, self.config.max_grad_norm
        )

        # Count only applied steps. on_step_end runs once per applied step, for example to
        # advance a learning-rate scheduler.
        if committed:
            self.optimizer_steps += 1
            if self.on_step_end is not None:
                self.on_step_end(self.optimizer_steps)

        # Record the outcome, and tell a step listener whether to apply or discard its
        # pending auxiliary updates.
        self.last_step_outcome = StepOutcome.STEPPED if committed else StepOutcome.SKIPPED
        if isinstance(self.training_step, StepListener):
            if committed:
                self.training_step.on_optimizer_step(self._context())
            else:
                self.training_step.on_step_skipped(self._context())
        return committed

    def _sequence_windows(self, batch: BatchT) -> Iterator[StepResult[StateT]]:
        """Yield the reduced objective windows of one batch.

        The step splits the batch into chunks. Full BPTT closes one window
        at the end of the batch. TBPTT ends a window
        every ``tbptt_chunks`` chunks and detaches the carried state there.

        Args:
            batch: One batch of the loader.

        Yields:
            One step result per complete or final partial window.

        Raises:
            RuntimeError: If a window holds more than ``max_chunks_per_window`` chunks.
        """
        # Initialize from the original batch, then transfer just the state. Moving
        # the full sequence would defeat the memory limit of chunked training.
        sequence = cast(SupportsSequenceChunks[BatchT, StateT], self.training_step)
        initial = sequence.initial_state(batch)
        state = cast(StateT | None, move_data_to_device(initial, self.device))

        # Carry subsequent states directly from the forward that produced them.
        results: list[StepResult[StateT]] = []
        for chunk in sequence.iter_chunks(batch):
            # Reject the extra chunk before it allocates a graph or changes step state.
            if len(results) >= self.config.max_chunks_per_window:
                raise RuntimeError(
                    f"A window holds more than max_chunks_per_window "
                    f"({self.config.max_chunks_per_window}) chunks."
                )
            result = self._step(chunk, state)
            state = result.state
            results.append(result)

            # TBPTT: close the window and cut the graph of the carried state. The caller
            # consumes the yielded window, and may run its backward, before the next chunk.
            is_tbptt = self.config.bptt is BpttMode.TRUNCATED
            window_full = len(results) == self.config.tbptt_chunks
            if is_tbptt and window_full:
                window = self._reduce_window(results)
                state = sequence.detach_state(state)
                require_detached_state(state)
                yield window
                results = []

        # Close the remaining chunks: the whole batch in full BPTT, the tail in TBPTT.
        if results:
            yield self._reduce_window(results)

    def _reduce_window(self, results: list[StepResult[StateT]]) -> StepResult[StateT]:
        """Reduce the step results of one window into one step result.

        Args:
            results: Step results of the batches or chunks of the window.

        Returns:
            The reduction of a ``WindowReducer`` training step. Otherwise the scalar objectives
            reduced under ``scalar_accumulation``, or all loss terms of the window.
        """
        # Run the window reducer under the same autocast settings as the model.
        if isinstance(self.training_step, WindowReducer):
            reducer = cast(WindowReducer[StateT], self.training_step)
            with self._autocast():
                return reducer.reduce_window(results)

        # Scalar objectives are reduced here, under the configured accumulation policy.
        if any(result.objective is not None for result in results):
            reduced = reduce_objectives(results, self.config.scalar_accumulation)
            return StepResult(objective=reduced.value)

        # Keep the terms unpooled. _apply_update pools each term once per update.
        return StepResult(losses=tuple(term for result in results for term in result.losses))

    def _validate_phase_inputs(
        self, loader: Iterable[BatchT], *, max_batches: int | None
    ) -> int | None:
        """Check the loader and the batch limit before the phase starts.

        Args:
            loader: Batches of the phase.
            max_batches: Most batches to consume, or ``None`` for the whole loader.

        Returns:
            The number of batches the phase expects: the loader length capped by
            ``max_batches``, or ``max_batches`` when the loader has no length.

        Raises:
            RuntimeError: If a phase is already running or the engine state is invalid.
            ValueError: If the budget is not positive, unknown for a loader without a
                length, empty without ``allow_empty_phase``, ends in an incomplete window
                under ``IncompleteWindowPolicy.ERROR``, or one update needs more batches than
                the loader can hold uncommitted.
            TypeError: If the loader has a ``commit_batch`` attribute that is not callable.
        """
        # Reject a second phase and a state left invalid by a failure.
        if self.phase_active:
            raise RuntimeError("An engine cannot run concurrent phases.")
        if not self.state_valid:
            raise RuntimeError(
                "Engine state is invalid after a failed phase or restore. Continue with a new "
                "TrainingEngine on the same model and optimizer, or load a recovery checkpoint."
            )

        # Check the batch budget and the optional commit method of the loader.
        if max_batches is not None:
            require_positive_ints(max_batches=max_batches)
        require_methods_together(loader, ("commit_batch",))

        # Find the phase length when the loader knows it. len() of a DataLoader over an
        # IterableDataset without __len__ raises TypeError, so that case counts as unknown.
        length: int | None = None
        if isinstance(loader, Sized):
            with suppress(TypeError):
                length = len(loader)
        if max_batches is None and length is None:
            raise ValueError("A loader without a length needs max_batches.")

        # The phase ends at the shorter of the loader length and the budget.
        phase_length = length
        if length is not None and max_batches is not None:
            phase_length = min(length, max_batches)

        # With a known length, reject an empty phase or a trailing incomplete window now,
        # before any batch is forwarded.
        if phase_length == 0 and not self.config.allow_empty_phase:
            raise ValueError("Empty phases require explicit allow_empty_phase=True.")

        rejects_incomplete = self.config.incomplete_window_policy is IncompleteWindowPolicy.ERROR
        if phase_length is not None and rejects_incomplete:
            ends_incomplete = phase_length % self.config.window_batches != 0
            if ends_incomplete:
                raise ValueError("The phase ends in an incomplete window.")

        # Batches are committed only after their update. The loader must therefore be able
        # to hold every batch of one update uncommitted.
        pending_limit = getattr(loader, "max_uncommitted_batches", None)
        if pending_limit is not None:
            require_positive_ints(max_uncommitted_batches=pending_limit)
            windows = self.config.gradient_accumulation_steps * self.config.window_batches
            if windows > pending_limit:
                raise ValueError(
                    f"The loader's max_uncommitted_batches ({pending_limit}) is smaller than "
                    f"one update ({windows} batches)."
                )

        # A loader without a length stops at the budget, unless it runs out first.
        return phase_length if phase_length is not None else max_batches

    def _apply_update(
        self,
        pending: PendingUpdate[BatchT, StateT],
        totals: PhaseTotals,
        *,
        training: bool,
    ) -> None:
        """Reduce one update, notify listeners and commit its completed batches.

        Retained graphs share a single backward pass. With pre-counted inputs,
        reduce_microbatches computes the denominator of the whole update before the
        first forward pass and yields one graph at a time.
        """
        # A retained update already has results. Only pre-counting defers the forward pass.
        reductions: Iterable[ReducedObjective]
        if pending.windows:
            reductions = (reduce_objectives(pending.windows, self.config.scalar_accumulation),)
            pending.windows.clear()
        else:
            reductions = reduce_microbatches(self, pending.inputs)

        # Record and backpropagate each objective. An empty objective has no eligible loss.
        eligible = False
        for reduced in reductions:
            if reduced.value is None:
                continue

            # A nonfinite objective would corrupt the gradients, so stop before backward.
            if not bool(torch.isfinite(reduced.value)):
                raise FloatingPointError("Nonfinite objective.")

            totals.add_loss(reduced.value, reduced.terms)
            eligible = True
            if training:
                self.update_policy.backward(reduced.value, self.scaler)

        # Notify listeners once per update. Validation leaves the training outcome intact.
        if not eligible:
            totals.updates_without_loss += 1
            if training:
                self.last_step_outcome = StepOutcome.NO_LOSS
                if isinstance(self.training_step, StepListener):
                    self.training_step.on_step_skipped(self._context())
        elif training:
            # Count the update as applied or skipped by the update policy.
            if self._optimizer_step():
                totals.optimizer_steps += 1
            else:
                totals.skipped_steps += 1

        # A failed backward or optimizer step must leave the source cursor untouched.
        pending.consume_inputs()
        pending.commit()

    def _batch_window(
        self, pending: PendingUpdate[BatchT, StateT]
    ) -> tuple[StepResult[StateT], ...]:
        """Return one reduced window, or no result when dropping a short last window."""
        # Reject incomplete inputs before a forward could change model or step state.
        incomplete = len(pending.inputs) < self.config.window_batches
        policy = self.config.incomplete_window_policy
        if incomplete and policy is IncompleteWindowPolicy.ERROR:
            raise ValueError("Incomplete window. No incomplete inputs were forwarded.")

        # Consume dropped inputs in source order without counting a loss or an update.
        if incomplete and policy is IncompleteWindowPolicy.DROP:
            logging.getLogger(__name__).warning(
                "Dropped %d input batch(es) from an incomplete window "
                "of %d; no incomplete inputs were forwarded.",
                len(pending.inputs),
                self.config.window_batches,
            )
            pending.consume_inputs()
            return ()

        # Give the same reducer the available results for complete and accepted short windows.
        results = [self._step(batch, None) for batch in pending.inputs]
        pending.consume_inputs()
        return (self._reduce_window(results),)

    def _consume_batch(
        self,
        batch: BatchT,
        pending: PendingUpdate[BatchT, StateT],
        totals: PhaseTotals,
        *,
        training: bool,
    ) -> None:
        """Forward one batch, or hold it, and apply each update that it completes.

        Args:
            batch: Next batch of the loader.
            pending: Inputs, windows and source references of the current update.
            totals: Loss sums and counters of the phase.
            training: True to update the parameters, False to evaluate.
        """
        # Delay the first forward until the denominator of the update is known.
        if self.config.accumulation_strategy is AccumulationStrategy.BACKWARD_PER_MICROBATCH:
            pending.inputs.append(batch)
            totals.windows += 1
            if len(pending.inputs) == self.config.gradient_accumulation_steps:
                self._apply_update(pending, totals, training=training)
            return

        # A sequence iterator must stay lazy. The next chunk can depend on
        # the parameter update made after yielding the previous window.
        uses_bptt = self.config.bptt is not BpttMode.NONE
        results: Iterable[StepResult[StateT]]
        if uses_bptt:
            results = self._sequence_windows(batch)
        else:
            # Collect batches until the window is full, then reduce it.
            pending.inputs.append(batch)
            if len(pending.inputs) < self.config.window_batches:
                return

            results = self._batch_window(pending)

        # Apply each full update at once. Never commit a partial clip.
        for result in results:
            totals.windows += 1
            pending.windows.append(result)
            if len(pending.windows) == self.config.gradient_accumulation_steps:
                self._apply_update(pending, totals, training=training)

        # Commit a whole clip once all of its windows are applied.
        if uses_bptt:
            pending.finish_sequence(batch)

    def _run_phase(
        self,
        loader: Iterable[BatchT],
        *,
        training: bool,
        max_batches: int | None,
        total_batches: int | None,
    ) -> EpochResult:
        """Run one training or evaluation phase.

        Args:
            loader: Batches of the phase.
            training: True to update the parameters, False to evaluate.
            max_batches: Most batches to consume, or ``None`` for the whole loader.
            total_batches: Number of batches the phase expects, passed to ``on_batch_end``.

        Returns:
            The phase statistics.

        Raises:
            FloatingPointError: If an update objective is not finite.
            ValueError: If additive and scalar objectives are mixed within the phase, the
                last window is incomplete under ``IncompleteWindowPolicy.ERROR``, or the
                phase is empty without ``allow_empty_phase``.
        """
        # Hold raw inputs only for pre-counting or a multi-batch objective. A sequence
        # yields windows from a single clip, possibly spanning several updates.
        backward_per_batch = (
            self.config.accumulation_strategy is AccumulationStrategy.BACKWARD_PER_MICROBATCH
        )
        phase = TrainingPhase.TRAIN if training else TrainingPhase.VALIDATE

        # Track the batches to commit only when the loader can commit them.
        source = loader if isinstance(loader, CommittableSource) else None
        pending: PendingUpdate[BatchT, StateT] = PendingUpdate(source)
        totals = PhaseTotals()
        self._progress_values = {}

        # Bound the stream before requesting the next item, including for online sources.
        with phase_scope(self, loader, training=training) as iterator:
            # Training keeps autograd on. Evaluation follows evaluation_grad_enabled.
            gradients = self.config.evaluation_grad_enabled
            grad_mode = nullcontext() if training else torch.set_grad_enabled(gradients)
            with grad_mode:
                while max_batches is None or totals.batches < max_batches:
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        break

                    totals.batches += 1
                    self._consume_batch(batch, pending, totals, training=training)

                    # Report the batch after any update it completed. Copy the loss sums
                    # only for a caller that asked for them.
                    if self.on_batch_end is not None:
                        self.on_batch_end(totals.to_progress(phase, total_batches))

                # Count the last window only when its policy allows a partial objective.
                if pending.inputs and not backward_per_batch:
                    tail = self._batch_window(pending)
                    pending.windows.extend(tail)
                    totals.windows += len(tail)

                # Apply a short final update, or commit a dropped tail with no loss.
                if pending.windows or pending.inputs:
                    self._apply_update(pending, totals, training=training)
                else:
                    pending.commit()

            # An iterable without a length can only be found empty after the loop.
            if not totals.batches and not self.config.allow_empty_phase:
                raise ValueError("Empty phases require explicit allow_empty_phase=True.")

            # Compute the phase metrics and build the phase result.
            metrics = self.metrics.compute() if self.metrics is not None else {}
            return totals.to_result(metrics, self._progress_values)
