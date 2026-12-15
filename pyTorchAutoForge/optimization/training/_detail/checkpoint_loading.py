"""Validate and apply a single decoded checkpoint for a stage transition or recovery."""

from __future__ import annotations

import copy
import pickle
import random
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
import torch
from torch.amp.grad_scaler import GradScaler

from pyTorchAutoForge.api.torch import CheckStateDict
from pyTorchAutoForge.optimization.training.checkpoint_records import (
    CheckpointLoadResult,
    PhaseRecord,
    RecoveryComponent,
    RecoverySelection,
    ResumeMode,
    SupportsRecoveryDependencies,
)
from pyTorchAutoForge.optimization.training.model_metadata import ModelMetadata
from pyTorchAutoForge.optimization.training.sample_requests import ExactReplaySource, Stateful
from pyTorchAutoForge.optimization.training.update_policies import optimizer_parameters

from .argument_checks import require_registered
from .config_digests import callable_key, named_module_types, training_step_config
from .model_state_files import has_model_sidecar
from .rng_state import RngState, capture_rng, restore_rng
from .training_snapshot import (
    SCHEMA_VERSION,
    ArtifactKind,
    components_with_training_step,
    engine_config_values,
    requires_grad_flags,
    validate_optimizer,
)

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.engine import TrainingEngine

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")


# Payload keys that hold the state of each built-in component. A save removes the keys of
# unselected components. Identity entries, such as graphs and classes, are always kept.
STATE_KEYS: dict[RecoveryComponent, tuple[str, ...]] = {
    RecoveryComponent.MODEL: ("model",),
    RecoveryComponent.OPTIMIZER: ("optimizer",),
    RecoveryComponent.SCALER: ("scaler",),
    RecoveryComponent.PROGRESS: ("epoch", "optimizer_steps", "last_phase"),
    RecoveryComponent.RNG: ("python_rng", "numpy_rng", "torch_rng", "cuda_rng"),
    RecoveryComponent.AUXILIARY_MODULES: ("auxiliary_modules",),
    RecoveryComponent.REGISTERED_COMPONENTS: ("components",),
}


def component_dependencies(
    selection: RecoverySelection, registered: Mapping[str, Stateful | SupportsRecoveryDependencies]
) -> dict[str, list[str]]:
    """Check and record the built-in dependencies of each selected component.

    Args:
        selection: Requested recovery selection.
        registered: Components or their dependency declarations, by name.

    Returns:
        Each selected name mapped to its sorted dependencies, or an empty list if
        that component has none.

    Raises:
        ValueError: If a name is not registered, or a component needs a built-in component
            that is not selected.
        TypeError: If a component declares its dependencies with the wrong types.
    """
    # Include every registered component only for a full selection.
    names = (
        frozenset(registered)
        if selection.registered_components is None
        else selection.registered_components
    )
    require_registered(names, registered)

    # Read each declaration once so the checkpoint records exactly what was checked.
    required: dict[str, list[str]] = {}
    for name in sorted(names):
        component = registered[name]
        if not isinstance(component, SupportsRecoveryDependencies):
            required[name] = []
            continue

        # Reject malformed declarations before comparing them with the selection.
        dependencies = component.recovery_dependencies()
        if not isinstance(dependencies, frozenset) or any(
            not isinstance(value, RecoveryComponent) for value in dependencies
        ):
            raise TypeError("Component recovery dependencies require enum frozensets.")

        # Name the missing state so a caller can correct the selection before training.
        missing = dependencies - selection.components
        if missing:
            missing_names = sorted(value.value for value in missing)
            raise ValueError(
                f"Registered component {name!r} needs additional recovery components: "
                f"{missing_names}."
            )
        required[name] = sorted(value.value for value in dependencies)

    return required


def validate_optimizer_dependencies(
    engine: TrainingEngine[BatchT, StateT], selection: RecoverySelection
) -> None:
    """Require auxiliary modules in the selection when the optimizer steps their parameters.

    The optimizer state of an auxiliary parameter is restored only together with the
    auxiliary module that holds the parameter.

    Args:
        engine: Engine whose optimizer is checked.
        selection: Requested recovery selection.

    Raises:
        ValueError: If the optimizer is selected, the auxiliary modules are not, and the
            optimizer holds an auxiliary parameter.
    """
    # Inspect the optimizer only when its parameters could outlive their auxiliary modules.
    if RecoveryComponent.OPTIMIZER not in selection.components:
        return
    if RecoveryComponent.AUXILIARY_MODULES in selection.components:
        return

    # Compare by identity because an optimizer holds the parameter tensors themselves.
    auxiliary_ids = {
        id(parameter)
        for module in engine.auxiliary_modules.values()
        for parameter in module.parameters()
    }
    if any(id(parameter) in auxiliary_ids for parameter in optimizer_parameters(engine.optimizer)):
        raise ValueError(
            "Optimizer parameters in auxiliary modules require auxiliary model recovery."
        )


def validate_exact_epoch(
    engine: TrainingEngine[BatchT, StateT],
    registered: Mapping[str, Stateful],
    selection: RecoverySelection,
    *,
    data_sources: frozenset[str],
    training_state: frozenset[str],
    saved_states: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """Check each participant and return source names and replay versions.

    Args:
        engine: Engine to save or restore.
        registered: Components saved by name, including any stateful training step.
        selection: Requested recovery selection.
        data_sources: Training and validation sources, including wrappers.
        training_state: All other registered names, such as a teacher or scheduler.
        saved_states: Check these source states when loading, or the live states on save.

    Returns:
        Each data source's replay version. Other state is identified by the
        remaining names in the checkpoint.

    Raises:
        ValueError: If the checkpoint is partial, the engine uses an accelerator,
            a declaration is missing or a source cannot replay the next epoch.
        TypeError: If the declarations are not frozen sets of names.
    """
    if not selection.is_full or engine.device.type != "cpu":
        raise ValueError("Exact epoch recovery requires full CPU state.")

    # Never assume that an undeclared wrapper is ordinary training state just
    # because a different source (for example the validation loader) can replay.
    for names in (data_sources, training_state):
        if not isinstance(names, frozenset) or any(
            not isinstance(name, str) or not name for name in names
        ):
            raise TypeError("Use frozensets of nonempty names for data_sources and training_state.")
    if data_sources & training_state or data_sources | training_state != registered.keys():
        raise ValueError(
            "For exact replay, list every registered component once in data_sources "
            "or training_state."
        )
    if not data_sources:
        raise ValueError("Exact epoch recovery requires at least one entry in data_sources.")

    # Check sources in registration order. A replay version alone cannot demonstrate
    # that the saved position is a valid boundary for that particular source.
    versions: dict[str, str] = {}
    for name, component in registered.items():
        if name not in data_sources:
            continue
        if not isinstance(component, ExactReplaySource):
            raise ValueError(
                f"Data source {name!r} does not support exact replay. Implement "
                "replay_version and validate_exact_replay_state from ExactReplaySource."
            )
        version = component.replay_version()
        if not isinstance(version, str) or not version:
            raise ValueError(f"replay_version() of {name!r} must return a nonempty string.")
        state = saved_states.get(name) if saved_states is not None else component.state_dict()
        if not isinstance(state, Mapping):
            raise ValueError(f"Invalid replay state for data source {name!r}.")
        component.validate_exact_replay_state(state)
        versions[name] = version
    return versions


def _check_component_state(component: Stateful, state: Mapping[str, object]) -> None:
    """Check that a component accepts a saved state without changing the component.

    Args:
        component: Registered component.
        state: Saved state of the component.

    Raises:
        Exception: Whatever the component's validator or ``load_state_dict`` raises.
    """
    validator = getattr(component, "validate_state_dict", None)
    if callable(validator):
        validator(state)
    else:
        # A noncopyable external component must supply a side-effect-free validator.
        # Otherwise load a copy of the state into a copy of the component.
        copy.deepcopy(component).load_state_dict(copy.deepcopy(state))


def _validate_progress(payload: Mapping[str, object]) -> PhaseRecord | None:
    """Check the counters and reconstruct the last completed training phase.

    Args:
        payload: Recovery file contents after checking the required fields.

    Returns:
        The validated phase record, or ``None`` before training.

    Raises:
        ValueError: If a counter is invalid or the phase record is malformed.
    """
    # Reject booleans before a true flag can turn into an extra epoch or update.
    for name in ("epoch", "optimizer_steps"):
        value = payload[name]
        if type(value) is not int or value < 0:
            raise ValueError("Recovery progress counters must be nonnegative integers.")

    # Keep the values in the file primitive for weights-only loading. PhaseRecord
    # checks both counts in one place for fresh and restored engines.
    phase = payload["last_phase"]
    if phase is None:
        return None
    if not isinstance(phase, dict) or set(phase) != {"max_batches", "consumed_batches"}:
        raise ValueError("Invalid last_phase in recovery checkpoint.")
    return PhaseRecord(phase["max_batches"], phase["consumed_batches"])


def _validate_rng(payload: Mapping[str, object]) -> None:
    """Check the saved random generator states on throwaway generators.

    Args:
        payload: Recovery payload.

    Raises:
        ValueError: If a state has the wrong type, or CUDA states are saved but CUDA is not
            initialized with the same number of visible devices.
        Exception: Whatever a generator raises for a malformed state.
    """
    # Load each state into a new generator. A malformed state raises there, and the global
    # generators stay unchanged.
    python_state = payload["python_rng"]
    if not isinstance(python_state, tuple):
        raise ValueError("Invalid Python RNG recovery state.")
    random.Random(0).setstate(python_state)
    # NumPy validates its supported legacy tuple/dict state boundary on an isolated generator.
    cast(Callable[[object], None], np.random.RandomState(0).set_state)(payload["numpy_rng"])
    torch_state = payload["torch_rng"]
    if not isinstance(torch_state, torch.Tensor):
        raise ValueError("Invalid Torch RNG recovery state.")
    torch.Generator(device="cpu").set_state(torch_state.cpu())

    # CUDA states are saved one per visible device, and only when CUDA was initialized.
    cuda_states = payload["cuda_rng"]
    if cuda_states is None:
        return
    if (
        not isinstance(cuda_states, list)
        or not cast(Callable[[], bool], torch.cuda.is_initialized)()
        or len(cuda_states) != torch.cuda.device_count()
    ):
        raise ValueError("CUDA RNG recovery requires already initialized matching visible devices.")
    for index, state in enumerate(cuda_states):
        if not isinstance(state, torch.Tensor):
            raise ValueError("Invalid CUDA RNG recovery state.")
        torch.Generator(device=f"cuda:{index}").set_state(state.cpu())


def read_checkpoint(
    path: Path, *, allow_snapshot: bool = False, require_full: bool = False
) -> dict[str, Any]:
    """Decode one training file and reject incompatible state before rebuilding the run.

    Args:
        path: Recovery file or private stage snapshot.
        allow_snapshot: Permit the runner to read its own temporary snapshots.
        require_full: Require all components for plan continuation.

    Returns:
        The decoded state. Optimizer and registered state have component-specific types.

    Raises:
        ValueError: If the kind, version, selection or NumPy state is invalid.
    """
    # Refuse model files and older pickle formats without retrying an unrestricted load.
    expected = "explicit full recovery" if require_full else "explicit recovery"
    if has_model_sidecar(path):
        raise ValueError(f"Expected an {expected} checkpoint. Use LoadModel for weights.")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as error:
        raise ValueError(f"Cannot read {path} as a weights-only training checkpoint.") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Expected an {expected} checkpoint.")
    internal = payload.get("artifact_kind") == ArtifactKind.INTERNAL_SNAPSHOT.value
    if payload.get("artifact_kind") != ArtifactKind.RECOVERY.value and not (
        allow_snapshot and internal
    ):
        raise ValueError(f"Expected an {expected} checkpoint.")
    version = payload.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema {version!r}. Expected {SCHEMA_VERSION}.")

    # Check the selection once before indexing any component or accepting a resume mode.
    if internal:
        saved = RecoverySelection.full()
    else:
        if not isinstance(payload.get("selection"), dict):
            raise ValueError("Missing recovery selection.")
        saved = RecoverySelection.from_dict(payload["selection"])
    full = saved.is_full
    if require_full and not full:
        raise ValueError(
            "Plan continuation requires full recovery. Start a new stage for selected state."
        )
    mode = ResumeMode(payload.get("resume_mode"))
    if full == (mode is ResumeMode.SELECTED_STATE):
        raise ValueError("The saved resume mode and recovery selection disagree.")
    payload["selection"] = saved
    payload["resume_mode"] = mode
    for key in ("metadata", "model", "components", "component_classes"):
        if not isinstance(payload.get(key), dict):
            raise ValueError(f"Missing or invalid checkpoint field {key!r}.")
    for component in saved.components:
        for key in STATE_KEYS[component]:
            if key not in payload:
                raise ValueError(f"Missing checkpoint field {key!r}.")

    # Rebuild the generator tuple after checking the shape and unsigned range. NumPy
    # would silently wrap negative or oversized keys on conversion to uint32.
    if RecoveryComponent.RNG in saved.components:
        state = payload["numpy_rng"]
        if not isinstance(state, tuple) or len(state) != 5:
            raise ValueError("Invalid NumPy RNG state.")
        name, keys, position, has_gauss, cached = state
        if (
            name != "MT19937"
            or not isinstance(keys, torch.Tensor)
            or keys.dtype != torch.int64
            or keys.shape != (624,)
            or keys.min().item() < 0
            or keys.max().item() >= 2**32
            or type(position) is not int
            or not 0 <= position <= 624
            or type(has_gauss) is not int
            or has_gauss not in (0, 1)
            or type(cached) is not float
        ):
            raise ValueError("Invalid NumPy MT19937 RNG state.")
        payload["numpy_rng"] = (name, keys.numpy().astype(np.uint32), position, has_gauss, cached)
    return payload


def restore_training_state(
    payload: Mapping[str, Any],
    engine: TrainingEngine[BatchT, StateT],
    *,
    components: Mapping[str, Stateful] | None,
    selection: RecoverySelection | None,
    data_sources: frozenset[str] = frozenset(),
    training_state: frozenset[str] = frozenset(),
    expected_model_metadata: ModelMetadata | None = None,
) -> CheckpointLoadResult:
    """Apply validated state to a fresh engine or to the runner between stages.

    Args:
        payload: Result of ``read_checkpoint``, including component-specific state.
        engine: Engine receiving the state.
        components: Reconstructed components registered by name.
        selection: Requested subset, or all saved state.
        data_sources: Names of the data sources needed for exact replay.
        training_state: Names of all other registered components for exact replay.
        expected_model_metadata: Optional model identity to check before mutation.

    Returns:
        The restored component names, metadata and resume mode.

    Raises:
        ValueError: If any identity or dependency differs from the saved one.
        RuntimeError: If the engine is running or a live restore fails.
    """
    if engine.phase_active:
        raise RuntimeError("Cannot restore an active engine.")
    registered = components_with_training_step(engine.training_step, components)
    internal = payload["artifact_kind"] == ArtifactKind.INTERNAL_SNAPSHOT.value

    # Guard the identity and source checks too. A user hook may draw random numbers
    # before rejecting a checkpoint, even when it leaves the model untouched.
    rng = capture_rng()
    try:
        result, phase = _check_restore(
            payload,
            engine,
            registered,
            selection=selection,
            data_sources=data_sources,
            training_state=training_state,
            expected_model_metadata=expected_model_metadata,
            internal=internal,
        )
        # The runner made its own private snapshots from this model. Only external
        # checkpoints need an extra copy of the parameters to test their load hooks.
        if not internal:
            _dry_run_restore(payload, engine, registered, result)
    finally:
        restore_rng(rng)

    # Resume the saved generators only if the caller asked to restore them.
    if RecoveryComponent.RNG in result.restored_components:
        rng = cast(RngState, payload)
    _apply_restore(payload, engine, registered, result, phase, rng)
    return result


def _check_restore(
    payload: Mapping[str, Any],
    engine: TrainingEngine[BatchT, StateT],
    registered: Mapping[str, Stateful],
    *,
    selection: RecoverySelection | None,
    data_sources: frozenset[str],
    training_state: frozenset[str],
    expected_model_metadata: ModelMetadata | None,
    internal: bool,
) -> tuple[CheckpointLoadResult, PhaseRecord | None]:
    """Check that the requested components can resume this model and training plan.

    The payload maps field names to heterogeneous state dictionaries, including
    arbitrary optimizer and user component entries. Validate each selected field
    before passing it to the corresponding loader.
    """
    # A subset leaves other components untouched. They must come from a valid fresh stage.
    saved: RecoverySelection = payload["selection"]
    selected = saved if selection is None else selection
    if not isinstance(selected, RecoverySelection):
        raise TypeError("selection requires RecoverySelection.")
    if not selected.is_full and (not engine.state_valid or not engine.checkpoint_ready):
        raise ValueError(
            "Selected recovery needs a valid fresh stage; failed state requires full recovery."
        )
    if selected.is_full and not saved.is_full:
        raise ValueError("Full recovery requires all built-in and registered state.")
    if not selected.components.issubset(saved.components):
        raise ValueError("Recovery file does not contain every requested component.")

    # The registered names must be saved in the file. A full restore needs exactly the
    # saved names.
    required = component_dependencies(selected, registered)
    names = frozenset(required)
    validate_optimizer_dependencies(engine, selected)
    saved_names = frozenset(payload["components"])
    if not names.issubset(saved_names) or (selected.is_full and names != saved_names):
        raise ValueError(
            "The checkpoint holds other component names than the ones registered now."
        )
    if payload["model_graph"] != named_module_types(engine.model):
        raise ValueError("Reconstructed model graph differs.")

    # Restored progress continues the saved run, so the engine settings must match. Without
    # progress, the engine must be fresh: no epoch and no optimizer step yet.
    phase = None
    if RecoveryComponent.PROGRESS in selected.components:
        phase = _validate_progress(payload)
        same_config = payload["engine_config"] == engine_config_values(engine.config)
        if not same_config or payload["torch_version"] != str(torch.__version__):
            raise ValueError(
                "Restoring PROGRESS needs the same EngineConfig and PyTorch version as the "
                "checkpoint."
            )
    elif engine.epoch or engine.optimizer_steps:
        raise ValueError("Recovery without progress requires a fresh-stage engine.")

    # The same rule holds for the optimizer: either restore matching optimizer state, or
    # keep an optimizer with no state and the parameter groups it was built with.
    if RecoveryComponent.OPTIMIZER in selected.components:
        validate_optimizer(engine, payload)
    elif (
        engine.optimizer.state
        or engine.optimizer.state_dict()["param_groups"] != engine._initial_optimizer_groups
    ):
        raise ValueError("Recovery without optimizer state requires a fresh optimizer.")

    # Check the identities of the auxiliary modules and the registered components.
    if RecoveryComponent.AUXILIARY_MODULES in selected.components and (
        set(payload["auxiliary_modules"]) != set(engine.auxiliary_modules)
        or payload["auxiliary_graphs"]
        != {name: named_module_types(module) for name, module in engine.auxiliary_modules.items()}
        or payload["auxiliary_requires_grad"]
        != {name: requires_grad_flags(module) for name, module in engine.auxiliary_modules.items()}
    ):
        raise ValueError(
            "The auxiliary modules differ from the checkpoint (names, module types or "
            "requires_grad flags)."
        )
    if any(
        payload["component_classes"].get(name) != callable_key(type(registered[name]))
        for name in names
    ):
        raise ValueError("The registered component classes differ from the checkpoint.")
    if not internal and any(
        payload.get("component_dependencies", {}).get(name) != dependencies
        for name, dependencies in required.items()
    ):
        raise ValueError("Registered component recovery dependencies differ.")

    # Compare optional model identity before allowing any parameter load.
    model_metadata = None if internal else ModelMetadata.from_dict(payload["model_metadata"])
    if expected_model_metadata is not None:
        if not isinstance(expected_model_metadata, ModelMetadata):
            raise TypeError("expected_model_metadata requires ModelMetadata or None.")
        if model_metadata is None or model_metadata.to_dict() != expected_model_metadata.to_dict():
            raise ValueError("Declared model metadata differs.")

    # Verify the sources and replay versions saved for this exact run before
    # mutating a single model parameter or advancing a source.
    saved_resume_mode: ResumeMode = payload["resume_mode"]
    if saved_resume_mode is ResumeMode.EXACT_EPOCH and selected.is_full:
        # A changed loss weight can alter the very next gradient with identical inputs.
        if payload.get("training_step_config") != training_step_config(engine.training_step):
            raise ValueError("The training step settings differ from the exact replay checkpoint.")

        # Validate source versions and cursors before loading any live state.
        contracts = validate_exact_epoch(
            engine,
            registered,
            selected,
            data_sources=data_sources,
            training_state=training_state,
            saved_states=payload["components"],
        )
        if payload.get("exact_replay_contracts") != contracts:
            raise ValueError("The exact replay sources or versions differ from the checkpoint.")

    # A subset always starts a fresh stage, even when the file can replay an epoch.
    mode = saved_resume_mode if selected.is_full else ResumeMode.SELECTED_STATE
    result = CheckpointLoadResult(
        payload["metadata"], model_metadata, mode, selected.components, names
    )
    return result, phase


def _check_module_state(module: torch.nn.Module, state: Mapping[str, object]) -> None:
    """Check parameter names and dtypes, then try the module's actual load hooks."""
    CheckStateDict(module, state)
    copy.deepcopy(module).load_state_dict(state, strict=True)


def _dry_run_restore(
    payload: Mapping[str, Any],
    engine: TrainingEngine[BatchT, StateT],
    registered: Mapping[str, Stateful],
    result: CheckpointLoadResult,
) -> None:
    """Try the requested loads without writing to live training objects."""
    if RecoveryComponent.RNG in result.restored_components:
        _validate_rng(payload)

    # Exercise custom state hooks on copies. Check dtypes before PyTorch can cast them.
    _check_module_state(engine.model, payload["model"])
    if RecoveryComponent.AUXILIARY_MODULES in result.restored_components:
        for name, module in engine.auxiliary_modules.items():
            _check_module_state(module, payload["auxiliary_modules"][name])

    # The optimizer, scaler and registered components also accept custom load hooks.
    if RecoveryComponent.OPTIMIZER in result.restored_components:
        copy.deepcopy(engine.optimizer).load_state_dict(payload["optimizer"])
    if RecoveryComponent.SCALER in result.restored_components:
        GradScaler(engine.device.type, enabled=engine.config.amp).load_state_dict(
            payload["scaler"]
        )
    for name in result.registered_components:
        _check_component_state(registered[name], payload["components"][name])


def _apply_restore(
    payload: Mapping[str, Any],
    engine: TrainingEngine[BatchT, StateT],
    registered: Mapping[str, Stateful],
    result: CheckpointLoadResult,
    phase: PhaseRecord | None,
    rng: RngState,
) -> None:
    """Write all selected components and reactivate the engine only after success."""
    # Write the live state. Mark the engine invalid first: if a load below raises, the
    # engine refuses to train or checkpoint until a successful restore.
    engine._invalidate()
    engine.model.load_state_dict(payload["model"], strict=True)
    if RecoveryComponent.AUXILIARY_MODULES in result.restored_components:
        for name, module in engine.auxiliary_modules.items():
            module.load_state_dict(payload["auxiliary_modules"][name], strict=True)
    if RecoveryComponent.OPTIMIZER in result.restored_components:
        engine.optimizer.load_state_dict(payload["optimizer"])
    if RecoveryComponent.SCALER in result.restored_components:
        engine.scaler = GradScaler(engine.device.type, enabled=engine.config.amp)
        engine.scaler.load_state_dict(payload["scaler"])
    for name in result.registered_components:
        registered[name].load_state_dict(payload["components"][name])
    if RecoveryComponent.PROGRESS in result.restored_components:
        engine.epoch, engine.optimizer_steps, engine.last_phase = (
            payload["epoch"],
            payload["optimizer_steps"],
            phase,
        )

    # Discard draws made by the load hooks before resuming the chosen random streams.
    restore_rng(rng)

    # Clear any gradients left from before the restore.
    engine.optimizer.zero_grad(set_to_none=True)
    engine._mark_valid()
