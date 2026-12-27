"""Explicit full or selected recovery, separate from model-only public artifacts.

``save_recovery_checkpoint`` writes the training state of an engine between phases,
either complete or limited to a ``RecoverySelection``. ``load_recovery_checkpoint`` checks
the whole file against the rebuilt engine before it changes any live state, then restores
the selected parts. The result distinguishes selected state, full training state and
exact epoch replay.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TypeVar

from ._detail import checkpoint_loading as _checkpoint_loading
from ._detail.config_digests import training_step_config
from ._detail.training_snapshot import (
    ArtifactKind,
    capture_training_snapshot,
    components_with_training_step,
    write_checkpoint,
)
from .checkpoint_records import CheckpointLoadResult, RecoverySelection, ResumeMode
from .engine import TrainingEngine
from .model_metadata import ModelMetadata
from .sample_requests import Stateful

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")


def save_recovery_checkpoint(
    path: str | Path,
    engine: TrainingEngine[BatchT, StateT],
    *,
    components: Mapping[str, Stateful] | None = None,
    selection: RecoverySelection | None = None,
    resume_mode: ResumeMode = ResumeMode.TRAINING_STATE,
    data_sources: frozenset[str] = frozenset(),
    training_state: frozenset[str] = frozenset(),
    model_metadata: ModelMetadata | None = None,
    metadata: Mapping[str, object] | None = None,
) -> None:
    """Save the training state of an engine between phases.

    A full save records ``ResumeMode.TRAINING_STATE`` unless you pass ``EXACT_EPOCH``; then
    every data source must declare exact replay, and the engine must run on the CPU.

    Args:
        path: Destination file. It is replaced atomically.
        engine: Engine at the end of a phase or stage.
        components: Components registered by the caller, by name.
        selection: State to save. ``None`` saves everything.
        resume_mode: ``TRAINING_STATE``, or ``EXACT_EPOCH`` for a full CPU save whose data
            sources replay the next epoch exactly. A selected save always records
            ``SELECTED_STATE``.
        data_sources: Names of all training and validation sources for exact replay.
        training_state: All other registered names for exact replay, including
            ``_training_step`` when the engine saves the step. Ordinary recovery needs neither set.
        model_metadata: Metadata of the model. ``None`` saves an empty ``ModelMetadata``.
        metadata: JSON-compatible caller metadata.

    Raises:
        TypeError: If the selection, resume mode or model metadata has the wrong type,
            or a component saves objects other than tensors and plain values.
        ValueError: If the resume mode is not allowed, the selection names an unregistered
            component or misses a dependency, or a data source does not support exact replay.
        RuntimeError: If the engine is not between successful phases.

    Example:
        ``save_recovery_checkpoint(run_dir / 'recovery.pt', engine)``
    """
    selected = RecoverySelection.full() if selection is None else selection
    if not isinstance(selected, RecoverySelection) or not isinstance(resume_mode, ResumeMode):
        raise TypeError("Use a RecoverySelection and a ResumeMode enum.")
    if model_metadata is not None and not isinstance(model_metadata, ModelMetadata):
        raise TypeError("model_metadata requires ModelMetadata or None.")
    if resume_mode not in {ResumeMode.TRAINING_STATE, ResumeMode.EXACT_EPOCH}:
        raise ValueError("resume_mode must be TRAINING_STATE or EXACT_EPOCH.")

    # Check the selection and the exact-replay declarations before capturing any state.
    registered = components_with_training_step(engine.training_step, components)
    required = _checkpoint_loading.component_dependencies(selected, registered)
    _checkpoint_loading.validate_optimizer_dependencies(engine, selected)
    exact_contracts = (
        _checkpoint_loading.validate_exact_epoch(
            engine, registered, selected, data_sources=data_sources, training_state=training_state
        )
        if resume_mode is ResumeMode.EXACT_EPOCH
        else None
    )

    # Capture the full snapshot, then remove the state of every unselected component.
    payload = capture_training_snapshot(
        engine, components=components, metadata=metadata, component_names=frozenset(required)
    )
    for component, keys in _checkpoint_loading.STATE_KEYS.items():
        if component not in selected.components:
            for key in keys:
                payload.pop(key)

    # The loader reads "components" in every file, so keep it, empty, when registered
    # state was not selected.
    payload.setdefault("components", {})

    # Mark the file as a recovery artifact and record what it holds and needs.
    payload["artifact_kind"] = ArtifactKind.RECOVERY.value
    payload["selection"] = selected.to_dict()
    payload["component_dependencies"] = required

    # Save the declared learning signals alongside the replayable data sources.
    if exact_contracts is not None:
        payload["exact_replay_contracts"] = exact_contracts
        payload["training_step_config"] = training_step_config(engine.training_step)

    # Keep model metadata independent of the selected training state.
    payload["model_metadata"] = (
        ModelMetadata() if model_metadata is None else model_metadata
    ).to_dict()

    # Require a fresh stage when loading only part of the state.
    payload["resume_mode"] = (
        resume_mode if selected.is_full else ResumeMode.SELECTED_STATE
    ).value
    write_checkpoint(Path(path), payload)


def load_recovery_checkpoint(
    path: str | Path,
    engine: TrainingEngine[BatchT, StateT],
    *,
    components: Mapping[str, Stateful] | None = None,
    selection: RecoverySelection | None = None,
    data_sources: frozenset[str] = frozenset(),
    training_state: frozenset[str] = frozenset(),
    expected_model_metadata: ModelMetadata | None = None,
) -> CheckpointLoadResult:
    """Restore only explicitly selected compatible state after complete prevalidation.

    The default on this opt-in API restores all saved components. A selected
    restoration reports SELECTED_STATE even when its file contains full
    state. Missing dependencies reject before model/optimizer/component mutation.
    Runtime failures after prevalidation invalidate the engine until reconstruction
    or a full reload from a recovery file. Only load trusted checkpoint files.

    Args:
        path: Trusted file written by ``save_recovery_checkpoint``. The loader uses
            ``weights_only=True`` and rejects earlier schemas.
        engine: Rebuilt engine that receives the state. Finish the current phase first.
        components: Components registered by the caller, by name.
        selection: State to restore. ``None`` restores the selection saved in the file.
        data_sources: Names of all training and validation sources for exact replay.
        training_state: All other registered names for exact replay, including
            ``_training_step`` when the engine saves the step. Ordinary recovery needs neither set.
        expected_model_metadata: Model metadata the file must hold. ``None`` skips the
            check.

    Returns:
        The caller metadata, the model metadata, the resume mode of the restore and the
        restored components.

    Raises:
        RuntimeError: If a phase is running, or a load fails after the checks. The engine
            is then invalid.
        TypeError: If the selection or the expected model metadata has the wrong type.
        ValueError: If the file is not a recovery file, or the file and the engine differ
            in any identity, setting or state that the selection needs.

    Example:
        ``result = load_recovery_checkpoint(path, engine)``
    """
    if engine.phase_active:
        raise RuntimeError("Cannot restore an active engine.")

    # Apply exactly the bytes whose identities and dependency declarations we checked.
    return _checkpoint_loading.restore_training_state(
        _checkpoint_loading.read_checkpoint(Path(path)),
        engine,
        components=components,
        selection=selection,
        data_sources=data_sources,
        training_state=training_state,
        expected_model_metadata=expected_model_metadata,
    )
