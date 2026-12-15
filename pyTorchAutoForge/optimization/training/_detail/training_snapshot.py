"""Capture training state for recovery and stage transitions.

A snapshot holds the full training state of an engine at the end of a phase or stage:
model, optimizer, scaler, auxiliary modules, registered components, progress counters and
random generator states. It also records the identities that a restore must match: module
graphs, optimizer class, parameter order and trainable flags, and the engine configuration.
The stage runner writes these snapshots between stages. The public recovery API reuses the
capture and the checks, but writes its own artifact kind.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast

import torch
from torch import nn

from pyTorchAutoForge.optimization.training.checkpoint_records import ResumeMode
from pyTorchAutoForge.optimization.training.sample_requests import Stateful

from .config_digests import callable_key, named_module_types
from .model_state_files import atomic_save, to_json_value
from .rng_state import capture_rng

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.engine import EngineConfig, TrainingEngine

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")

# Version of the payload layout. A file with another version is rejected.
SCHEMA_VERSION = 6

# Identity of one optimizer parameter: qualified name, shape, dtype and requires_grad.
_ParameterId = tuple[str, tuple[int, ...], str, bool]


class ArtifactKind(Enum):
    """Distinguish opt-in recovery from private transition snapshots.

    Attributes:
        RECOVERY: File written by the public recovery API.
        INTERNAL_SNAPSHOT: Private snapshot written between stages.
    """

    RECOVERY = "recovery"
    INTERNAL_SNAPSHOT = "internal_snapshot"


def components_with_training_step(
    training_step: object, components: Mapping[str, Stateful] | None
) -> dict[str, Stateful]:
    """Return the caller's components plus the training step when it holds state.

    Args:
        training_step: Step whose state also belongs to this run.
        components: Components registered by the caller, by name.

    Returns:
        A new mapping. A stateful training step not already listed is added as ``"_training_step"``.

    Raises:
        ValueError: If the caller uses the name ``"_training_step"`` while the step is
            registered automatically.
    """
    registered = dict(components or {})

    # Register a stateful step once, even if the caller listed it under another name.
    already_listed = any(component is training_step for component in registered.values())
    if isinstance(training_step, Stateful) and not already_listed:
        if "_training_step" in registered:
            raise ValueError("_training_step is reserved for automatically registered step state.")
        registered["_training_step"] = training_step
    return registered


def requires_grad_flags(module: nn.Module) -> dict[str, bool]:
    """Return the ``requires_grad`` flag of each named parameter.

    Args:
        module: Module to inspect.

    Returns:
        Parameter name mapped to its flag.
    """
    return {name: parameter.requires_grad for name, parameter in module.named_parameters()}


def _optimizer_parameter_names(
    engine: TrainingEngine[BatchT, StateT],
) -> list[list[_ParameterId]]:
    """Describe the optimizer parameter groups by parameter name instead of position.

    ``optimizer.load_state_dict`` maps saved state to parameters by position. Comparing
    these lists before a restore makes sure each position holds the same parameter.

    Args:
        engine: Engine whose optimizer is described.

    Returns:
        One list per parameter group, in optimizer order.

    Raises:
        ValueError: If the optimizer holds a parameter that is neither in the model nor in
            an auxiliary module.
    """
    # Name each parameter by its owner: "model.<name>" or "auxiliary.<module>.<name>".
    # Keys are object ids, because the optimizer holds the parameter tensors themselves.
    names = {id(parameter): f"model.{name}" for name, parameter in engine.model.named_parameters()}
    for module_name, module in engine.auxiliary_modules.items():
        for name, parameter in module.named_parameters():
            names[id(parameter)] = f"auxiliary.{module_name}.{name}"

    # Describe each group in optimizer order. A parameter without a name cannot be matched.
    groups: list[list[_ParameterId]] = []
    for group in engine.optimizer.param_groups:
        parameters = []
        for parameter in group["params"]:
            if id(parameter) not in names:
                raise ValueError(
                    "Optimizer parameter is not registered in model or auxiliary_modules."
                )

            parameter_id = (
                names[id(parameter)],
                tuple(parameter.shape),
                str(parameter.dtype),
                parameter.requires_grad,
            )
            parameters.append(parameter_id)
        groups.append(parameters)

    return groups


def capture_training_snapshot(
    engine: TrainingEngine[BatchT, StateT],
    *,
    components: Mapping[str, Stateful] | None = None,
    metadata: Mapping[str, object] | None = None,
    component_names: frozenset[str] | None = None,
) -> dict[str, object]:
    """Capture full internal state; public artifacts do not imply recovery opt-in.

    The payload is marked as an internal snapshot. The recovery API changes the kind
    after it removes the parts that were not selected.

    Args:
        engine: Engine at the end of a phase or stage.
        components: Components registered by the caller, by name.
        metadata: JSON-compatible caller metadata stored with the snapshot.
        component_names: Registered names to keep. ``None`` keeps all of them.

    Returns:
        The snapshot payload for ``write_checkpoint``.

    Raises:
        RuntimeError: If a phase is running, or the last phase or restore failed.
        ValueError: If a component name is reserved, an optimizer parameter is not
            registered, or the metadata holds a NaN or infinite float.
        TypeError: If the metadata holds a value that is not JSON-compatible.
    """
    # Capture only between phases, after a phase or restore that succeeded.
    at_boundary = not engine.phase_active and engine.checkpoint_ready and engine.state_valid
    if not at_boundary:
        raise RuntimeError("Checkpoint requires an idle engine at a valid phase or stage boundary.")

    # Collect the stateful components, then keep only the requested names.
    registered = components_with_training_step(engine.training_step, components)
    if component_names is not None:
        registered = {
            name: component for name, component in registered.items() if name in component_names
        }
    component_states = {
        name: dict(component.state_dict()) for name, component in registered.items()
    }
    component_classes = {
        name: callable_key(type(component)) for name, component in registered.items()
    }

    # Collect the state, graph and trainable flags of each auxiliary module.
    auxiliary = engine.auxiliary_modules
    auxiliary_states = {name: module.state_dict() for name, module in auxiliary.items()}
    auxiliary_graphs = {name: named_module_types(module) for name, module in auxiliary.items()}
    auxiliary_flags = {name: requires_grad_flags(module) for name, module in auxiliary.items()}
    last_phase = asdict(engine.last_phase) if engine.last_phase is not None else None

    # Store each state next to the identity that a restore must match: graphs, optimizer
    # class and parameter order, trainable flags, configuration and component classes.
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "artifact_kind": ArtifactKind.INTERNAL_SNAPSHOT.value,
        "torch_version": str(torch.__version__),
        "model_graph": named_module_types(engine.model),
        "model": engine.model.state_dict(),
        "optimizer": engine.optimizer.state_dict(),
        "optimizer_class": callable_key(type(engine.optimizer)),
        "model_requires_grad": requires_grad_flags(engine.model),
        "parameter_ids": _optimizer_parameter_names(engine),
        "auxiliary_modules": auxiliary_states,
        "auxiliary_graphs": auxiliary_graphs,
        "auxiliary_requires_grad": auxiliary_flags,
        "scaler": engine.scaler.state_dict(),
        "epoch": engine.epoch,
        "optimizer_steps": engine.optimizer_steps,
        "engine_config": engine_config_values(engine.config),
        "last_phase": last_phase,
        # Store the generator states under the RngState keys that restore_rng reads.
        **capture_rng(),
        "components": component_states,
        "component_classes": component_classes,
        "metadata": to_json_value(metadata or {}),
        "resume_mode": ResumeMode.TRAINING_STATE.value,
    }
    return payload


def engine_config_values(config: EngineConfig) -> dict[str, object]:
    """Return an engine configuration as JSON values, for digests and comparisons.

    Args:
        config: Configuration to copy.

    Returns:
        The configuration fields, with enums as their values and the AMP dtype as text.
    """
    values = asdict(config)

    # A torch.dtype is not JSON-compatible, so store its name.
    values["amp_dtype"] = str(values["amp_dtype"])
    return cast(dict[str, object], to_json_value(values))


def validate_optimizer(
    engine: TrainingEngine[BatchT, StateT], payload: Mapping[str, object]
) -> None:
    """Check that saved optimizer state can be loaded into the live optimizer.

    Args:
        engine: Engine that would receive the state.
        payload: Snapshot or recovery payload.

    Raises:
        ValueError: If the optimizer class, the trainable flags of the model, or the
            parameter order of the optimizer groups differ.
    """
    # A state saved by another optimizer class has other keys and meanings.
    if payload["optimizer_class"] != callable_key(type(engine.optimizer)):
        raise ValueError("The optimizer class differs from the checkpoint.")

    # A changed trainable flag changes which parameters the optimizer updates.
    if payload["model_requires_grad"] != requires_grad_flags(engine.model):
        raise ValueError("The requires_grad flags of the model differ from the checkpoint.")

    # The optimizer restores its state by position, so equal positions must hold equal
    # parameters.
    if payload["parameter_ids"] != _optimizer_parameter_names(engine):
        raise ValueError(
            "The optimizer parameters or their order differ from the checkpoint. The optimizer "
            "state is matched by position, so it cannot be loaded."
        )


def save_training_snapshot(
    path: Path,
    engine: TrainingEngine[BatchT, StateT],
    *,
    components: Mapping[str, Stateful] | None = None,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Save a temporary snapshot for the current training run.

    Args:
        path: Destination file. It is replaced atomically.
        engine: Engine at the end of a phase or stage.
        components: Components registered by the caller, by name.
        metadata: JSON-compatible caller metadata.

    Raises:
        RuntimeError: If the engine is not at a valid phase or stage boundary.
    """
    # Capture the full state, then write it atomically.
    payload = capture_training_snapshot(engine, components=components, metadata=metadata)
    write_checkpoint(path, payload)


def write_checkpoint(path: Path, payload: dict[str, object]) -> None:
    """Store a recovery file or a stage snapshot without NumPy pickle objects.

    Args:
        path: Destination of the atomic write.
        payload: Newly captured state. Its NumPy key array is converted in place.

    Raises:
        TypeError: If a generator or component has unsupported state.
    """
    # Keep NumPy arrays in memory for set_state. Use an int64 tensor on disk because
    # older PyTorch versions cannot serialize uint32 storage.
    if "numpy_rng" in payload:
        # The legacy MT19937 state is a 5-tuple whose second entry is the key array.
        state = payload["numpy_rng"]
        if not isinstance(state, tuple) or len(state) != 5 or state[0] != "MT19937":
            raise TypeError("Saving NumPy RNG state requires the MT19937 generator.")

        name, keys, position, has_gauss, cached = state
        encoded_keys = torch.as_tensor(keys, dtype=torch.int64)
        payload["numpy_rng"] = (name, encoded_keys, position, has_gauss, cached)

    atomic_save(path, payload)
