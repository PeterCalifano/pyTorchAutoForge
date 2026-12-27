"""Checkpoint selection, progress and loader state.

``ResumeMode`` states what a recovery file restores, and ``RecoveryComponent`` names
the built-in parts of the training state that a recovery can select. ``LoaderState`` saves the
random generator of a ``DataLoader`` at an epoch boundary, so that a resumed run draws the same
sample order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sized
from dataclasses import dataclass
from enum import Enum
from multiprocessing import get_all_start_methods, get_start_method
from typing import Protocol, cast, runtime_checkable

import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

from ._detail.config_digests import describe_loader_callable
from .epoch_info import EpochInfoListener
from .model_metadata import ModelMetadata


class ResumeMode(Enum):
    """State what was restored without inferring replay from an epoch counter.

    Attributes:
        SELECTED_STATE: Only a selected subset of the state was saved or restored.
        TRAINING_STATE: The full registered training state was restored. Later epochs
            may still draw other batches than the original run.
        EXACT_EPOCH: The full state was restored, and every data source declared that
            it replays the next epoch exactly.

    Example:
        >>> ResumeMode.SELECTED_STATE.value
        'selected_state'
    """

    SELECTED_STATE = "selected_state"
    TRAINING_STATE = "training_state"
    EXACT_EPOCH = "exact_epoch"


class RecoveryComponent(Enum):
    """Choose built-in state to save or restore alongside named components.

    Components registered by the caller are selected by name, not by a member of this
    enum. ``REGISTERED_COMPONENTS`` selects their state as a group.

    Attributes:
        MODEL: Model parameters and buffers. Every recovery includes them.
        OPTIMIZER: Optimizer state.
        SCALER: State of the AMP gradient scaler.
        PROGRESS: Epoch count, optimizer step count and the budget of the last phase.
        RNG: Python, NumPy, Torch and CUDA random generator states.
        AUXILIARY_MODULES: State of the auxiliary modules of the engine.
        REGISTERED_COMPONENTS: State of the components registered by name.

    Example:
        >>> RecoveryComponent.OPTIMIZER.value
        'optimizer'
    """

    MODEL = "model"
    OPTIMIZER = "optimizer"
    SCALER = "scaler"
    PROGRESS = "progress"
    RNG = "rng"
    AUXILIARY_MODULES = "auxiliary_modules"
    REGISTERED_COMPONENTS = "registered_components"


class BestCheckpointAction(Enum):
    """Whether a BEST transition restores a component or keeps its data progress.

    Specify whether each component should load its state from the best epoch. A component
    whose state mixes model-related state and data progress must be split into two
    registered components, one for each action.

    Attributes:
        KEEP_CURRENT: Keep the current state, so that data loading continues forward
            from where the previous stage stopped.
        RESTORE: Restore the state saved in the best checkpoint, together with
            the model.

    Example:
        >>> BestCheckpointAction.KEEP_CURRENT.value
        'keep_current'
    """

    KEEP_CURRENT = "keep_current"
    RESTORE = "restore"


@dataclass(frozen=True)
class CheckpointLoadResult:
    """Report actual restored state and its bounded continuation guarantee.

    Attributes:
        metadata: Caller metadata saved with the checkpoint.
        model_metadata: Model metadata saved with the checkpoint.
        resume_mode: Guarantee of the restore. A selected restore always reports
            ``ResumeMode.SELECTED_STATE``.
        restored_components: Built-in components that were restored.
        registered_components: Names of the registered components that were restored.
    """

    metadata: Mapping[str, object]
    model_metadata: ModelMetadata | None
    resume_mode: ResumeMode
    restored_components: frozenset[RecoveryComponent]
    registered_components: frozenset[str] = frozenset()


@runtime_checkable
class SupportsRecoveryDependencies(Protocol):
    """Declare dependencies for an extensible registered recovery component.

    A registered component that implements this protocol can only be saved or restored
    together with the built-in components it names.
    """

    def recovery_dependencies(self) -> frozenset[RecoveryComponent]:
        """Return built-in components needed to interpret this component's state.

        Returns:
            The required built-in components.
        """
        ...


@dataclass(frozen=True)
class RecoverySelection:
    """Opt into saving/restoring built-in and explicitly named registered state.

    Model state is always included. The scaler and progress counters each need
    optimizer state. The runner and the checkpoint functions check the dependencies
    of registered components, including the scheduler, before using the selection.

    Build instances with ``full()`` or ``selected()``.

    Attributes:
        components: Selected built-in components. ``MODEL`` is always present.
        registered_components: Selected registered names. ``None`` means every
            registered component. This requires all built-in components.

    Example:
        >>> RecoverySelection.full().is_full
        True
        >>> selected = RecoverySelection.selected([RecoveryComponent.OPTIMIZER])
        >>> RecoveryComponent.OPTIMIZER in selected.components
        True
    """

    components: frozenset[RecoveryComponent]
    registered_components: frozenset[str] | None

    @property
    def is_full(self) -> bool:
        """Return whether all built-ins and every registered component are included."""
        # An explicit list stays a subset even if it happens to contain today's names.
        has_all_builtins = self.components == frozenset(RecoveryComponent)
        return self.registered_components is None and has_all_builtins

    def __post_init__(self) -> None:
        """Require immutable selectors and check dependencies between built-in components.

        Raises:
            TypeError: If components or registered names have the wrong type.
            ValueError: If the model or a required component is missing.
        """
        # Reject mutable selections before comparing them with a full selection.
        names_are_frozen = self.registered_components is None or isinstance(
            self.registered_components, frozenset
        )
        if not isinstance(self.components, frozenset) or not names_are_frozen:
            raise TypeError("Recovery selectors must use immutable frozensets.")
        if any(not isinstance(component, RecoveryComponent) for component in self.components):
            raise TypeError("Use RecoveryComponent members for built-in state.")

        # Require the model, and require explicit names for a subset of the built-ins.
        if RecoveryComponent.MODEL not in self.components:
            raise ValueError("Recovery always includes matching model state.")
        if self.registered_components is None and not self.is_full:
            raise ValueError("A subset of built-ins requires explicit registered component names.")

        # Treat None, which means every name, like no explicit names in the checks below.
        names = self.registered_components or frozenset()

        # Check the dependencies between parts of the state. Scaler state and progress
        # counters only make sense with the optimizer state they were saved with.
        if names and RecoveryComponent.REGISTERED_COMPONENTS not in self.components:
            raise ValueError("Named registered state requires REGISTERED_COMPONENTS selection.")
        needs_optimizer = (
            RecoveryComponent.SCALER in self.components
            or RecoveryComponent.PROGRESS in self.components
        )
        if needs_optimizer and RecoveryComponent.OPTIMIZER not in self.components:
            raise ValueError("Scaler/progress recovery requires matching optimizer state.")

        # Names are dictionary keys of the registered components, so they must be text.
        if any(not isinstance(name, str) or not name for name in names):
            raise TypeError("Registered component names must be nonempty strings.")

    @classmethod
    def full(cls) -> RecoverySelection:
        """Select all built-in and registered state.

        Returns:
            A full selection.
        """
        return cls(frozenset(RecoveryComponent), None)

    @classmethod
    def selected(
        cls,
        components: Iterable[RecoveryComponent],
        *,
        registered_components: Iterable[str] = (),
    ) -> RecoverySelection:
        """Request explicit components and their declared registered names.

        ``MODEL`` is added always, and ``REGISTERED_COMPONENTS`` is added when names are
        given.

        Args:
            components: Built-in components to select.
            registered_components: Names of registered components to select.

        Returns:
            A selected recovery.

        Raises:
            TypeError: If a selector or name has the wrong type.
            ValueError: If a dependency between built-in components is missing.
        """
        # A string is one name, never a sequence of one-character component names.
        if isinstance(registered_components, str):
            raise TypeError("Pass registered_components as a collection of names.")
        names = frozenset(registered_components)

        # Add the members that the selection rules require, so callers need not list them.
        selected = frozenset(components) | {RecoveryComponent.MODEL}
        if names:
            selected |= {RecoveryComponent.REGISTERED_COMPONENTS}

        return cls(selected, names)

    def to_dict(self) -> dict[str, object]:
        """Serialize selectors as canonical strings at the file/config boundary.

        Returns:
            Sorted component values and the selected names, or ``None`` for all names.
        """
        # Sort both lists, so that equal selections give equal JSON text.
        names = None
        if self.registered_components is not None:
            names = sorted(self.registered_components)

        return {
            "components": sorted(component.value for component in self.components),
            "registered_components": names,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> RecoverySelection:
        """Parse the versioned recovery-file selection before restoring any state.

        Args:
            value: Mapping returned by ``to_dict``.

        Returns:
            The selection.

        Raises:
            ValueError: If an entry has the wrong type, names an unknown value, or breaks a
                selection rule.
            TypeError: If a registered name is empty.
        """
        # Missing names must not turn a selected restore into a full one.
        if set(value) != {"components", "registered_components"}:
            raise ValueError("Invalid recovery selection metadata.")

        # Check the JSON types before building enum members and sets from them.
        components, registered = value["components"], value["registered_components"]
        if not isinstance(components, list) or (
            registered is not None and not isinstance(registered, list)
        ):
            raise ValueError("Invalid recovery selection metadata.")
        if registered is not None and any(not isinstance(name, str) for name in registered):
            raise ValueError("Invalid registered recovery names.")

        # RecoveryComponent raises ValueError for an unknown value.
        return cls(
            frozenset(RecoveryComponent(component) for component in components),
            frozenset(registered) if registered is not None else None,
        )


@dataclass(frozen=True)
class PhaseRecord:
    """Describe the most recent completed training phase.

    Attributes:
        max_batches: Requested limit, or ``None`` to consume the whole loader.
        consumed_batches: Number of input batches the engine consumed.
    """

    max_batches: int | None
    consumed_batches: int

    def __post_init__(self) -> None:
        """Reject invalid counts, including booleans in a checkpoint."""
        # A source may stop early, but it cannot have supplied more than the limit.
        if type(self.consumed_batches) is not int or self.consumed_batches < 0:
            raise ValueError("consumed_batches must be a nonnegative integer.")

        # None means no limit, so only check a given limit.
        if self.max_batches is not None:
            if type(self.max_batches) is not int or self.max_batches < 1:
                raise ValueError("max_batches must be a positive integer or None.")
            if self.consumed_batches > self.max_batches:
                raise ValueError("consumed_batches cannot exceed max_batches.")


class LoaderState:
    """Restorable epoch-boundary loader RNG with explicit supported worker limits.

    Exact mode supports nonpersistent workers whose transforms use the seeded
    Python/NumPy/Torch RNGs, not uncontrolled external state. Iterator prefetch
    must be finished before checkpointing. Iterable sources register their own
    component instead. ``data_version`` versions the dataset and the collate function.

    The saved state holds the generator of the loader and the loader settings that decide
    the sample order. A restore refuses a loader whose settings differ.

    Attributes:
        loader: Loader whose generator is saved and restored.
        data_version: Caller-chosen version of the dataset and collate behavior.
    """

    def __init__(self, loader: DataLoader[object], *, data_version: str) -> None:
        """Check that the loader is one that ``LoaderState`` can save and restore.

        Args:
            loader: Map-style loader with an explicit ``torch.Generator``, a default
                sampler and the default batch sampler.
            data_version: Caller-chosen version of the dataset and collate behavior.

        Raises:
            ValueError: If the loader uses persistent workers, a collate receiver without
                ``identity_payload()``, no explicit generator, a custom sampler or batch
                sampler, a sampler with its own generator, or a dataset without a length.
        """
        # Persistent workers keep their state across epochs, so a restore cannot reset it.
        if loader.persistent_workers:
            raise ValueError("Exact loader resume does not support persistent workers.")

        # A collate function that receives the epoch policy must describe its fixed
        # configuration apart from the policy it receives at run time.
        collate: object = loader.collate_fn
        describes_itself = callable(getattr(collate, "identity_payload", None))
        if isinstance(collate, EpochInfoListener) and not describes_itself:
            raise ValueError(
                "A collate epoch-policy receiver requires identity_payload() for stable "
                "configuration, excluding its delivered runtime policy."
            )

        # The loader generator is the only random state this class saves. It must exist,
        # and the samplers must draw from it and hold no state of their own.
        if loader.generator is None:
            raise ValueError("Exact loader resume requires an explicit torch.Generator.")
        # Keep the batch sampler type check in the condition, so that mypy narrows the type.
        has_default_sampler = type(loader.sampler) in {RandomSampler, SequentialSampler}
        if not has_default_sampler or type(loader.batch_sampler) is not BatchSampler:
            raise ValueError(
                "Exact LoaderState supports default map-style samplers/batching only; "
                "register custom sampler state separately."
            )

        # A random sampler must draw from the loader generator, which is the saved one.
        has_own_generator = (
            isinstance(loader.sampler, RandomSampler)
            and loader.sampler.generator is not loader.generator
        )
        if has_own_generator:
            raise ValueError("A separate sampler generator needs its own registered state.")
        if loader.batch_sampler.sampler is not loader.sampler:
            raise ValueError("Independent batch-sampler state needs its own registered component.")

        # The saved configuration records the dataset length, so the dataset must have one.
        if not isinstance(loader.dataset, Sized):
            raise ValueError(
                "LoaderState needs a dataset with a length. Register a source with its own "
                "state instead."
            )

        # Store the checked loader and the caller's data version.
        self.loader = loader
        self.data_version = data_version

    def _worker_context(self) -> str | None:
        """Return the start method of the worker processes.

        Returns:
            ``None`` without workers. Otherwise the start method of the loader context, or
            the process default when the loader sets no context.
        """
        # Without workers, the loader runs in this process and has no start method.
        if not self.loader.num_workers:
            return None
        context = self.loader.multiprocessing_context

        # Without a loader context, the workers use the global start method. If none is
        # set yet, the first entry of get_all_start_methods() is the platform default.
        if context is None:
            return get_start_method(allow_none=True) or get_all_start_methods()[0]

        # The loader accepts a start method name or a multiprocessing context object.
        if isinstance(context, str):
            return context
        return str(context.get_start_method())

    def state_dict(self) -> Mapping[str, object]:
        """Return the generator state and the loader settings.

        Returns:
            The generator state and the loader configuration that a restore must match. The
            configuration includes ``data_version``.
        """
        # The constructor rejects a loader without a generator; the assert narrows the type.
        assert self.loader.generator is not None
        return {"generator": self.loader.generator.get_state(), **self._configuration()}

    def _configuration(self) -> dict[str, object]:
        """Return the loader settings that decide the sample order and worker seeds.

        Returns:
            Plain values that a saved state must match exactly.
        """
        sampler = self.loader.sampler
        random_sampler = sampler if isinstance(sampler, RandomSampler) else None

        # A sequential sampler draws no samples at random, so it has no replacement and no
        # sample count of its own.
        replacement = False
        num_samples = None
        if random_sampler is not None:
            replacement = random_sampler.replacement
            num_samples = random_sampler.num_samples

        # Callables are recorded by name and plain configuration, never by source code.
        worker_init = None
        if self.loader.worker_init_fn is not None:
            worker_init = describe_loader_callable(self.loader.worker_init_fn)

        return {
            "data_version": self.data_version,
            "num_workers": self.loader.num_workers,
            "prefetch_factor": self.loader.prefetch_factor,
            "multiprocessing_context": self._worker_context(),
            "batch_size": self.loader.batch_size,
            "drop_last": self.loader.drop_last,
            "dataset_length": len(cast(Sized, self.loader.dataset)),
            "sampler": type(sampler).__qualname__,
            "replacement": replacement,
            "num_samples": num_samples,
            "collate": describe_loader_callable(self.loader.collate_fn),
            "worker_init": worker_init,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore the generator state after checking the loader settings.

        Args:
            state: State returned by ``state_dict``.

        Raises:
            ValueError: If the loader configuration differs from the saved one.
            TypeError: If the saved generator state is not a tensor.
        """
        # Check the whole state first, so that a rejected state leaves the generator unchanged.
        self.validate_state_dict(state)

        # The asserts narrow the types that validate_state_dict and __init__ checked.
        generator = state["generator"]
        assert isinstance(generator, torch.Tensor)
        assert self.loader.generator is not None
        self.loader.generator.set_state(generator.cpu())

    def validate_state_dict(self, state: Mapping[str, object]) -> None:
        """Check loader compatibility and generator encoding without changing live RNG.

        Args:
            state: State returned by ``state_dict``.

        Raises:
            ValueError: If the loader configuration differs from the saved one.
            TypeError: If the saved generator state is not a tensor.
        """
        # Compare every setting that decides the sample order or the worker seeds.
        for key, value in self._configuration().items():
            if state.get(key) != value:
                raise ValueError(f"The loader setting {key!r} differs from the checkpoint.")

        generator = state.get("generator")
        if not isinstance(generator, torch.Tensor):
            raise TypeError("Invalid loader generator state.")

        # Load the state into a throwaway generator. It raises on a bad encoding and
        # leaves the loader generator untouched.
        torch.Generator().set_state(generator.cpu())

    def replay_version(self) -> str:
        """Return the replay version: ``ptaf.loader-state.v1:`` and the data version.

        Returns:
            The versioned name of this replay mechanism followed by ``data_version``.
        """
        return "ptaf.loader-state.v1:" + self.data_version

    def validate_exact_replay_state(self, state: Mapping[str, object]) -> None:
        """Recheck worker/sampler limits and saved state without starting workers.

        Args:
            state: State returned by ``state_dict``.

        Raises:
            ValueError: If the loader no longer meets the limits of the constructor, or its
                configuration differs from the saved one.
            TypeError: If the saved generator state is not a tensor.
        """
        # The loader may have changed since construction, so run the constructor checks again.
        LoaderState(self.loader, data_version=self.data_version)

        # Then compare the saved settings and check the generator encoding.
        self.validate_state_dict(state)
