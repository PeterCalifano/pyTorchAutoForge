"""Check a fresh fine-tuning run or compare a CPU resume with an uninterrupted run."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, TypeVar, cast

from pyTorchAutoForge._file_io import Sha256
from pyTorchAutoForge.optimization.training.checkpoint_records import RecoverySelection
from pyTorchAutoForge.optimization.training.run_observers import RunStatus, read_run_status

from .stage_state import resume_candidate
from .state_digests import state_digest
from .training_snapshot import capture_training_snapshot

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.training_plan import (
        RunResult,
        StageProgress,
        TrainingPlanRunner,
    )

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")


def training_state_digests(runner: TrainingPlanRunner[BatchT, StateT]) -> dict[str, str]:
    """Hash the live state that a recovery checkpoint would restore, without writing one.

    A selected model may be from an earlier epoch. Use the runner's final training
    state for this comparison and the selected model for the separate reload check.

    Args:
        runner: Runner at a completed epoch boundary.

    Returns:
        One fingerprint for each group of training state in the running process.
    """
    # Include the scheduler, training step and RNG from the same capture used for a checkpoint.
    snapshot = capture_training_snapshot(runner.engine, components=runner._components())
    components = dict(cast(Mapping[str, object], snapshot["components"]))
    scheduler = components.pop("_scheduler", None)

    # Keep the hashes separate so a failed replay identifies the state that changed.
    values: dict[str, object] = {
        "model": snapshot["model"],
        "optimizer": snapshot["optimizer"],
        "scaler": snapshot["scaler"],
        "progress": {"epoch": snapshot["epoch"], "updates": snapshot["optimizer_steps"]},
        "components": components,
        "rng": (snapshot["python_rng"], snapshot["numpy_rng"], snapshot["torch_rng"]),
    }
    if scheduler is not None:
        values["scheduler"] = scheduler
    if snapshot["auxiliary_modules"]:
        values["auxiliary_modules"] = snapshot["auxiliary_modules"]
    if snapshot["cuda_rng"] is not None:
        values["cuda_rng"] = snapshot["cuda_rng"]
    return {name: state_digest(value) for name, value in values.items()}


def check_fine_tuning(result: RunResult, initial_fingerprint: str, epochs: int) -> None:
    """Check that the requested fresh epochs ran and changed the selected weights.

    Args:
        result: Run started from model weights alone.
        initial_fingerprint: Fingerprint before the first update.
        epochs: Requested number of epochs.

    Raises:
        RuntimeError: If progress carried over, no update ran or the selection did not change.
    """
    if not result.history or len(result.history) != epochs:
        raise RuntimeError(f"Expected {epochs} fresh fine-tuning epochs.")
    progress = result.history[-1].progress
    if progress.global_epoch != epochs or progress.optimizer_steps == 0:
        raise RuntimeError("Fine-tuning needs fresh epoch counters and an optimizer update.")
    if state_digest(result.model.state_dict()) == initial_fingerprint:
        raise RuntimeError("Fine-tuning did not change the selected model.")


class TrainingInterruption(BaseException):
    """Stop after a completed epoch.

    Inherit from BaseException so the runner journals an interruption.
    """


def interrupt_at_epoch(progress: StageProgress, stop_at_global_epoch: int | None) -> None:
    """Interrupt from a loader factory before the specified epoch.

    Args:
        progress: Progress that the runner passes to the loader factory.
        stop_at_global_epoch: Global epoch at which to stop. None disables the interruption.

    Raises:
        TrainingInterruption: If ``progress.global_epoch`` has reached ``stop_at_global_epoch``.
    """
    if stop_at_global_epoch is not None and progress.global_epoch >= stop_at_global_epoch:
        raise TrainingInterruption("Stop after saving the requested epoch.")


class RecoveryOptions(TypedDict, total=False):
    """Arguments supplied by ``compare_recovery`` to a fresh training attempt.

    Attributes:
        recovery: Recovery selection to save during uninterrupted and interrupted training.
        interrupt_after_epoch: Stop after this global epoch in the interrupted attempt.
        resume: Restore this file at the start of the resumed attempt.
    """

    recovery: RecoverySelection
    interrupt_after_epoch: int
    resume: Path


def _final_state_hashes(summary: Mapping[str, object]) -> Mapping[str, object]:
    """Reject missing or empty fingerprints so two absent records cannot pass."""
    hashes = summary.get("final_training_state_hashes")
    if not isinstance(hashes, Mapping) or not hashes:
        raise ValueError("The training attempt returned no state fingerprints to compare.")
    return hashes


def compare_recovery(
    root: Path,
    run_attempt: Callable[[Path, RecoveryOptions], Mapping[str, object]],
    *,
    device: str,
    interrupt_after_epoch: int = 1,
) -> dict[str, object]:
    """Interrupt a CPU run at an epoch boundary and compare its resume with a full run.

    Args:
        root: New folder for the three run directories and the comparison.
        run_attempt: Bind the new directory and keyword arguments to a training call.
            Build fresh sources every time. Return ``global_epoch``, ``optimizer_steps``
            and a nonempty ``final_training_state_hashes`` mapping.
        device: CPU device used for all three attempts.
        interrupt_after_epoch: Number of epochs to finish before the interruption.

    Returns:
        The comparison written to ``recovery_comparison.json``.

    Raises:
        ValueError: If the device is not CPU or required state or counters are missing.
        FileExistsError: If the destination already exists.
        RuntimeError: If interruption, checkpoint policy or matching state cannot be verified.
    """
    if device != "cpu":
        raise ValueError("Run the same-data recovery comparison on CPU.")
    if type(interrupt_after_epoch) is not int or interrupt_after_epoch < 1:
        raise ValueError("Finish at least one full epoch before interrupting.")
    root.mkdir(parents=True, exist_ok=False)

    # Save the full state in both attempts so they perform the same work until the stop.
    full = RecoverySelection.full()
    reference = run_attempt(root / "uninterrupted", {"recovery": full})
    reference_hashes = _final_state_hashes(reference)
    interrupted_dir = root / "interrupted"
    try:
        run_attempt(
            interrupted_dir, {"recovery": full, "interrupt_after_epoch": interrupt_after_epoch}
        )
    except TrainingInterruption:
        pass
    else:
        raise RuntimeError("The requested interruption did not occur.")

    # Loading a checkpoint must not enable saving in the next run.
    terminal = read_run_status(interrupted_dir)
    checkpoint, mode, stopped_at = resume_candidate(interrupted_dir)
    if stopped_at != interrupt_after_epoch:
        raise RuntimeError(
            f"Expected interruption at epoch {interrupt_after_epoch}, got {stopped_at}."
        )
    resumed_dir = root / "resumed"
    resumed = run_attempt(resumed_dir, {"resume": checkpoint})
    resumed_hashes = _final_state_hashes(resumed)
    saved_again = (resumed_dir / "recovery").exists()
    epochs = resumed.get("epochs")

    # Record both sets of fingerprints even if equality or the run status check fails.
    document: dict[str, object] = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": Sha256(checkpoint),
        "comparison_device": device,
        "resume_mode": mode.value,
        "interrupted_after_global_epoch": interrupt_after_epoch,
        "interrupted_terminal_status": terminal.value if terminal is not None else None,
        "state_hashes_uninterrupted": dict(reference_hashes),
        "state_hashes_resumed": dict(resumed_hashes),
        "same_final_training_state": reference_hashes == resumed_hashes,
        "resumed_epochs_executed": len(epochs) if isinstance(epochs, list) else None,
        "final_global_epoch": resumed.get("global_epoch"),
        "optimizer_steps": resumed.get("optimizer_steps"),
        "resumed_recovery_saving_enabled": saved_again,
    }
    with (root / "recovery_comparison.json").open("x", encoding="utf-8") as output:
        output.write(json.dumps(document, indent=2, allow_nan=False) + "\n")

    # Record missing or corrupted counters before explaining the failed comparison.
    for field in ("global_epoch", "optimizer_steps"):
        value = resumed.get(field)
        if type(value) is not int or value < 0:
            raise ValueError(f"Missing or invalid resumed {field}.")
        if value != reference.get(field):
            raise RuntimeError(f"Resumed {field} differs from uninterrupted training.")
    if terminal is not RunStatus.INTERRUPTED:
        raise RuntimeError("The interrupted run lacks an interrupted terminal record.")
    if saved_again:
        raise RuntimeError("The resumed attempt unexpectedly saved recovery files.")
    if reference_hashes != resumed_hashes:
        raise RuntimeError("Resumed training differs from the uninterrupted run.")
    return document
