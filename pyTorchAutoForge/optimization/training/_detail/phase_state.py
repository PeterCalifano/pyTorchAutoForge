"""Manage module modes, metrics and iterator lifetime for one phase.

``phase_scope`` sets the model mode, resets the metrics, marks the engine state invalid
when the phase fails, and closes the loader iterator.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Generic, TypeVar, cast

import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

from pyTorchAutoForge.optimization.training.step_protocols import (
    BatchProgress,
    EpochResult,
    StepResult,
    TrainingPhase,
)
from pyTorchAutoForge.optimization.training.training_step import TrainingStep
from pyTorchAutoForge.optimization.training.update_policies import (
    StepListener,
    optimizer_parameters,
)

from .exception_notes import attach_cleanup_note
from .rng_state import RngState, capture_rng, restore_rng
from .training_snapshot import components_with_training_step

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.engine import TrainingEngine
    from pyTorchAutoForge.optimization.training.sample_requests import CommittableSource, Stateful

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")


@dataclass
class PendingUpdate(Generic[BatchT, StateT]):
    """Hold only the inputs, loss graphs and source references for the current update."""

    source: CommittableSource | None
    inputs: list[BatchT] = field(default_factory=list)
    windows: list[StepResult[StateT]] = field(default_factory=list)
    _consumed: list[BatchT] = field(default_factory=list)

    def consume_inputs(self) -> None:
        """Release inputs after use unless the source needs them to advance its cursor."""
        # Keep the batches for a later commit only when a source tracks them.
        if self.source is not None:
            self._consumed.extend(self.inputs)

        self.inputs.clear()

    def finish_sequence(self, batch: BatchT) -> None:
        """Commit a clip only after its last window has contributed to an update."""
        if self.source is not None:
            self._consumed.append(batch)

            # Windows still pending belong to an update that has not run yet.
            if not self.windows:
                self.commit()

    def commit(self) -> None:
        """Advance the source past completed batches in their original order."""
        # Without a source there is nothing to commit.
        if self.source is not None:
            for batch in self._consumed:
                self.source.commit_batch(batch)
            self._consumed.clear()


@dataclass
class PhaseTotals:
    """Track loss counts and update outcomes without retaining autograd graphs."""

    batches: int = 0
    windows: int = 0
    optimizer_steps: int = 0
    updates_without_loss: int = 0
    skipped_steps: int = 0
    scalar_total: float = 0.0
    scalar_count: int = 0
    terms: dict[str, tuple[float, float, float | None]] = field(default_factory=dict)
    weighted_totals: dict[str, float] = field(default_factory=dict)

    def add_loss(
        self, value: torch.Tensor, terms: Mapping[str, tuple[float, float, float]]
    ) -> None:
        """Accumulate additive terms by observation or complete objectives by update."""
        # Reject changes of reporting units before any gradient is applied.
        terms_after_scalars = bool(terms) and bool(self.scalar_count)
        scalar_after_terms = not terms and bool(self.terms)
        if terms_after_scalars or scalar_after_terms:
            raise ValueError(
                "A phase returned both LossTerm losses and scalar objectives. "
                "Return one kind in every step."
            )

        # A scalar objective counts once per update.
        if not terms:
            self.scalar_total += float(value.detach())
            self.scalar_count += 1
            return

        # A schedule can change the weight between updates. Keep the actual weighted
        # sum even when a single coefficient no longer describes the phase.
        for name, (total, count, coefficient) in terms.items():
            previous_total, previous_count, previous_coefficient = self.terms.get(
                name, (0.0, 0.0, coefficient)
            )
            common = coefficient if previous_coefficient == coefficient else None
            self.terms[name] = (previous_total + total, previous_count + count, common)

            previous_weighted = self.weighted_totals.get(name, 0.0)
            self.weighted_totals[name] = previous_weighted + coefficient * total

    def to_result(
        self,
        metrics: Mapping[str, float | None],
        progress: Mapping[str, tuple[float, int]],
    ) -> EpochResult:
        """Compute the phase loss and keep phase metrics separate from step averages."""
        # Each additive term uses its own denominator. An empty phase has no loss.
        loss = None
        if self.terms:
            loss = sum(
                self.weighted_totals[name] / count for name, (_, count, _) in self.terms.items()
            )
        elif self.scalar_count:
            loss = self.scalar_total / self.scalar_count

        # Average each progress metric over the steps that reported it.
        step_metrics = {name: total / count for name, (total, count) in progress.items()}

        return EpochResult(
            loss=loss,
            batches=self.batches,
            windows=self.windows,
            optimizer_steps=self.optimizer_steps,
            updates_without_loss=self.updates_without_loss,
            metrics=dict(metrics),
            term_totals=self.terms,
            step_metrics=step_metrics,
            skipped_steps=self.skipped_steps,
            weighted_term_totals=self.weighted_totals,
        )

    def to_progress(self, phase: TrainingPhase, total_batches: int | None) -> BatchProgress:
        """Copy the batch count and the loss sums of the phase so far."""
        # A phase holds either scalar objectives or loss terms, never both.
        if self.scalar_count:
            totals = {"objective": self.scalar_total}
            counts = {"objective": float(self.scalar_count)}
        else:
            totals = dict(self.weighted_totals)
            counts = {name: count for name, (_, count, _) in self.terms.items()}

        return BatchProgress(phase, self.batches, total_batches, totals, counts)


def step_modules(
    training_step: object,
    registered: Mapping[str, nn.Module] | None = None,
    *,
    device: torch.device | str | None = None,
) -> dict[str, nn.Module]:
    """Collect modules that participate in phase changes and checkpoints.

    Args:
        training_step: A step with named losses and an optional transform, or a custom step.
        registered: Modules already registered by the caller.
        device: Move the modules here before constructing the optimizer. Leave
            unset in the engine, which receives an existing optimizer.

    Returns:
        A new mapping that preserves the caller's names for shared modules.

    Raises:
        ValueError: If a different module already uses a required name.
    """
    # Include each step module once even if the caller supplied a different name.
    modules = dict(registered or {})
    if isinstance(training_step, TrainingStep):
        for name, module in training_step.named_modules():
            already_registered = any(module is item for item in modules.values())
            if already_registered:
                continue

            # A different module under the same name would replace the caller's module.
            if name in modules:
                raise ValueError(f"Auxiliary module name {name!r} is already in use.")
            modules[name] = module

    # Move the class weights and transform buffers along with the model.
    if device is not None:
        for module in modules.values():
            module.to(device)
    return modules


def validate_loss_optimizer(training_step: object, optimizer: torch.optim.Optimizer) -> None:
    """Check that the optimizer can update and clear each learned loss parameter.

    Args:
        training_step: The step about to train.
        optimizer: Optimizer in use after the stage has selected its layers.

    Raises:
        ValueError: If the optimizer omits a trainable parameter of the loss.
    """
    # Check every learned term. Independently registered modules can use another update.
    if not isinstance(training_step, TrainingStep):
        return

    # Ignore fixed teachers and feature networks. Check parameter identity because
    # several terms can use the same learned criterion.
    learned = [
        (module_name, name, parameter)
        for module_name, module in training_step.named_modules(for_backward=True)
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    ]
    if not learned:
        return

    # The optimizer must clear and update each trainable parameter.
    optimized = {id(parameter) for parameter in optimizer_parameters(optimizer)}
    for module_name, name, parameter in learned:
        if id(parameter) not in optimized:
            raise ValueError(
                f"Include loss parameter {module_name}.{name} in the optimizer or freeze it."
            )


def frozen_batchnorm_layers(model: nn.Module) -> Iterator[tuple[str, _BatchNorm]]:
    """Yield named BatchNorm layers with affine parameters that are all frozen.

    Args:
        model: Model whose trainable parameters have been selected for the stage.

    Yields:
        The module path and layer. Non-affine layers have no freezing signal.
    """
    # Use the same selection for training mode, the warning and the buffer audit.
    for name, module in model.named_modules():
        if isinstance(module, _BatchNorm):
            parameters = tuple(module.parameters(recurse=False))
            all_frozen = not any(parameter.requires_grad for parameter in parameters)
            if parameters and all_frozen:
                yield name, module


class DefaultModeSetter:
    """Ordinary PyTorch mode transitions; a custom policy may support captured graphs."""

    def set_mode(self, model: nn.Module, training: bool) -> None:
        """Call ``model.train(training)``.

        Args:
            model: Model whose mode to set.
            training: True for training mode, False for evaluation mode.
        """
        model.train(training)


def _module_modes(roots: Iterable[nn.Module]) -> list[tuple[nn.Module, bool]]:
    """Remember individual mode flags, including frozen children of trainable modules."""
    return [(module, module.training) for root in roots for module in root.modules()]


@contextmanager
def phase_scope(
    engine: TrainingEngine[BatchT, StateT], loader: Iterable[BatchT], *, training: bool
) -> Iterator[Iterator[BatchT]]:
    """Run one phase and clean up after it. After a failure, the state must be reloaded.

    A failure marks the engine state invalid and raises the original error.
    During training the engine also discards pending gradients and notifies the
    ``StepListener``. Any cleanup errors are attached as notes.

    Args:
        engine: Engine that runs the phase.
        loader: Batches of the phase.
        training: True for a training phase, False for evaluation.

    Yields:
        The iterator over ``loader``.
    """
    # Mark the phase as running. A checkpoint taken during a phase would be incomplete.
    engine.phase_active = True
    engine.checkpoint_ready = False
    engine.training = training

    # Keep the iterator and the first error for the cleanup in the finally block.
    iterator: Iterator[BatchT] | None = None
    primary: BaseException | None = None
    try:
        # Save step modules before model.train() can recursively enable a shared
        # teacher's dropout or change a frozen feature extractor's BatchNorm.
        fixed = step_modules(engine.training_step) if training else {}
        modes = _module_modes(fixed.values())

        # Follow the model mode for separately registered auxiliary modules.
        engine.mode_setter.set_mode(engine.model, training)
        for module in engine.auxiliary_modules.values():
            if not any(module is item for item in fixed.values()):
                module.train(training)

        # Restore each child separately to preserve mixed training and evaluation modes.
        for module, mode in modes:
            module.training = mode

        # Start the phase from zero gradients and empty metrics.
        if training:
            engine.optimizer.zero_grad(set_to_none=True)
        if engine.metrics is not None:
            engine.metrics.reset()

        # Start the loader and hand the iterator to the caller.
        iterator = iter(loader)
        yield iterator
    except BaseException as error:
        # The model and optimizer may be half updated, so the state is no longer valid.
        primary = error
        engine.state_valid = False

        # Run every cleanup step even if one fails. A failed step adds a note to the
        # original error, which is raised afterwards. The cast fixes the listener type
        # for the lambda.
        cleanups: list[Callable[[], None]] = []
        if training:
            cleanups.append(lambda: engine.update_policy.discard(engine.optimizer))
        if training and isinstance(engine.training_step, StepListener):
            listener = cast(StepListener, engine.training_step)
            cleanups.append(lambda: listener.on_step_skipped(engine._context()))

        for cleanup in cleanups:
            try:
                cleanup()
            except BaseException as secondary:
                attach_cleanup_note(error, f"Phase cleanup also failed: {secondary!r}")
        raise
    finally:
        # Close the iterator so that loader workers stop, whether the phase failed or not.
        try:
            if iterator is not None:
                close = getattr(iterator, "close", None)

                # PyTorch has no public iterator close API for nonpersistent workers.
                # Persistent workers are kept for the next epoch, so they are not shut down.
                persistent_workers = getattr(loader, "persistent_workers", False)
                if not callable(close) and not persistent_workers:
                    close = getattr(iterator, "_shutdown_workers", None)

                if callable(close):
                    close()
        except BaseException as error:
            # A close failure also invalidates the state. It is raised only when the phase
            # itself succeeded; otherwise it becomes a note on the original error.
            engine.state_valid = False
            if primary is None:
                raise
            attach_cleanup_note(primary, f"Iterator cleanup also failed: {error!r}")
        finally:
            engine.phase_active = False


@dataclass(frozen=True)
class _ModuleSnapshot:
    """Save buffers for the model and full state for auxiliary modules."""

    module: nn.Module
    state: Mapping[str, object] | None
    buffers: dict[str, torch.Tensor]

    @classmethod
    def capture(cls, module: nn.Module, *, buffers_only: bool) -> _ModuleSnapshot:
        """Share persistent buffer copies with the auxiliary state dictionary."""
        state = None if buffers_only else copy.deepcopy(module.state_dict())

        # Reuse the copy in the state dictionary when there is one. Clone the other buffers.
        buffers: dict[str, torch.Tensor] = {}
        for name, buffer in module.named_buffers():
            saved = state.get(name) if state is not None else None
            if isinstance(saved, torch.Tensor):
                buffers[name] = saved
            else:
                buffers[name] = buffer.detach().clone()

        return cls(module, state, buffers)

    def restore_buffers(self) -> None:
        """Reject shape or type changes before copying each buffer back."""
        # Validation must not add or remove buffers.
        current = dict(self.module.named_buffers())
        if current.keys() != self.buffers.keys():
            raise RuntimeError("Validation changed model buffer structure.")

        # Keep the original buffers and their devices. copy_ alone would broadcast or cast.
        with torch.no_grad():
            for key, value in current.items():
                previous = self.buffers[key]
                same_layout = (
                    previous.shape == value.shape
                    and previous.dtype == value.dtype
                    and previous.device == value.device
                )
                if not same_layout:
                    raise RuntimeError(f"Validation changed buffer {key!r} shape, dtype or device.")

                # Buffers in the saved state dictionary are restored by load_state_dict.
                if self.state is None or key not in self.state:
                    value.copy_(previous)


@dataclass
class EvaluationSnapshot:
    """Hold the training state that a validation pass may change."""

    rng: RngState
    modules: list[_ModuleSnapshot]
    modes: list[tuple[nn.Module, bool]]
    components: list[tuple[Stateful, Mapping[str, object]]]
    generators: dict[torch.Generator, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        model: nn.Module,
        auxiliary: Mapping[str, nn.Module],
        training_step: object,
        components: Mapping[str, Stateful] | None,
    ) -> EvaluationSnapshot:
        """Remember the training state before validation policies or data loading."""
        # A state_dict hook can draw random numbers even when it fails.
        rng = capture_rng()
        try:
            # Do not copy model parameters. Auxiliary teachers may update theirs.
            modules = [_ModuleSnapshot.capture(model, buffers_only=True)]
            modules.extend(
                _ModuleSnapshot.capture(module, buffers_only=False)
                for module in auxiliary.values()
            )

            # Save the training flag of every submodule.
            modes = _module_modes((model, *auxiliary.values()))

            # A caller may have already registered the step under its own name.
            registered = components_with_training_step(training_step, components)
            states = [
                (component, copy.deepcopy(component.state_dict()))
                for component in registered.values()
            ]
            return cls(rng, modules, modes, states)
        except BaseException:
            restore_rng(rng)
            raise

    def save_generators(self, loader: object) -> None:
        """Save each generator once, including a generator shared by two samplers."""
        # Look for a generator on the loader, its sampler, its batch sampler and the sampler
        # inside the batch sampler.
        sampler = getattr(loader, "sampler", None)
        batch_sampler = getattr(loader, "batch_sampler", None)
        inner_sampler = getattr(batch_sampler, "sampler", None)
        sources = (loader, sampler, batch_sampler, inner_sampler)

        for source in sources:
            generator = getattr(source, "generator", None)
            if not isinstance(generator, torch.Generator):
                continue

            # A generator shared by two samplers is saved once.
            if generator not in self.generators:
                self.generators[generator] = generator.get_state()


def restore_after_evaluation(
    snapshot: EvaluationSnapshot,
    primary_error: BaseException | None,
    on_restore_failure: Callable[[], None] | None,
) -> None:
    """Restore independent state even if one of the user hooks fails.

    Args:
        snapshot: State from just before evaluation.
        primary_error: Error already propagating from validation, if any.
        on_restore_failure: Invalidate the training state if any restore step fails.

    Raises:
        BaseException: The first restore error when validation itself succeeded.
    """
    errors: list[BaseException] = []

    def restore(action: Callable[[], object]) -> None:
        """Keep going so a failing component cannot prevent a generator reset."""
        try:
            action()
        except BaseException as error:
            errors.append(error)

    # Restore auxiliary state first, then any buffers omitted from its state dict.
    for saved in snapshot.modules:
        if saved.state is not None:
            restore(partial(saved.module.load_state_dict, saved.state))
        restore(saved.restore_buffers)

    # Restore the registered stateful components, such as the step.
    for component, values in snapshot.components:
        restore(partial(component.load_state_dict, values))

    # Restore generators after all hooks, including those that consume random numbers.
    for generator, state in snapshot.generators.items():
        restore(partial(generator.set_state, state.cpu()))

    # Restore the module modes and the global random number generators last.
    for module, training in snapshot.modes:
        restore(partial(setattr, module, "training", training))
    restore_rng(snapshot.rng, errors=errors)

    # Keep the first cause visible. Attach any later cleanup failures to that error.
    if not errors:
        return

    # A failed restore leaves the training state unknown, so invalidate it.
    if on_restore_failure is not None:
        restore(on_restore_failure)

    cause = primary_error if primary_error is not None else errors.pop(0)
    for error in errors:
        attach_cleanup_note(cause, f"Evaluation state restoration also failed: {error!r}")
    if primary_error is None:
        raise cause
