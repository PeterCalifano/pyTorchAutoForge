"""Track stage progress, BEST selection and carried-forward state.

These private records serve ``TrainingPlanRunner``: the cursor of the current stage, the
score that a stage selects its best epoch by, the scheduler as a checkpoint component, and
the data and random-number progress that a BEST transition keeps.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast

from torch.optim.lr_scheduler import ReduceLROnPlateau

from pyTorchAutoForge.optimization.training.checkpoint_records import (
    BestCheckpointAction,
    PhaseRecord,
    RecoveryComponent,
    RecoverySelection,
    ResumeMode,
)

from .checkpoint_loading import read_checkpoint
from .config_digests import callable_key
from .rng_state import RngState, capture_rng, restore_rng

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.engine import TrainingEngine
    from pyTorchAutoForge.optimization.training.sample_requests import Stateful
    from pyTorchAutoForge.optimization.training.training_plan import Scheduler

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")


def stage_position(
    metadata: Mapping[str, object], global_epoch: int
) -> tuple[int, int, bool]:
    """Read the fields used both for ordering and resuming checkpoints.

    Args:
        metadata: Stage runner metadata from a recovery file.
        global_epoch: Number of epochs completed across all stages.

    Returns:
        The stage index, its completed epoch count and the stage completion flag.

    Raises:
        ValueError: If a counter or flag has the wrong type or range.
    """
    # Avoid accepting booleans as epoch numbers or strings such as "false" as true.
    index, epoch = metadata.get("stage_index"), metadata.get("stage_epoch")
    complete = metadata.get("stage_complete")
    if type(index) is not int or index < 0 or type(epoch) is not int or epoch < 0:
        raise ValueError("Recovery stage_index and stage_epoch must be nonnegative integers.")
    if type(global_epoch) is not int or global_epoch < epoch:
        raise ValueError("Recovery global epoch cannot precede the stage epoch.")
    if type(complete) is not bool:
        raise ValueError("Recovery stage_complete must be a boolean.")

    # Validate selection and patience before restoring any live training state.
    best, best_epoch = metadata.get("best"), metadata.get("best_epoch")
    bad_epochs = metadata.get("bad_epochs")
    if type(bad_epochs) is not int or not 0 <= bad_epochs <= epoch:
        raise ValueError("Recovery bad_epochs must be an integer within the stage epoch count.")
    if "best" not in metadata or "best_epoch" not in metadata:
        raise ValueError("Missing recovery best or best_epoch.")
    if best is None:
        if best_epoch is not None or bad_epochs:
            raise ValueError("Recovery without a best score requires no best_epoch or bad epochs.")
    else:
        if type(best) is not int and (type(best) is not float or not math.isfinite(best)):
            raise ValueError("Recovery best must be a finite score.")
        if type(best_epoch) is not int or not global_epoch - epoch <= best_epoch <= global_epoch:
            raise ValueError("Recovery best_epoch must be within the completed stage epochs.")
    return index, epoch, complete


def resume_candidate(directory: Path) -> tuple[Path, ResumeMode, int]:
    """Return the latest boundary and its saved mode and epoch in a single pass."""
    # Accept the run directory as well as the recovery folder inside it.
    directory = directory / "recovery" if (directory / "recovery").is_dir() else directory
    candidates = list(directory.glob("stage-*-initialized.pt"))
    if (directory / "last.pt").exists():
        candidates.append(directory / "last.pt")

    # Each candidate must be an explicitly saved full recovery file. A selected restore
    # holds only part of the state, so it can start a new stage but cannot continue one.
    ordered: list[tuple[tuple[int, int, bool], Path, ResumeMode, int]] = []
    for path in candidates:
        # Prefer the completed stage at equal coordinates. Release tensors between files.
        payload = read_checkpoint(path, require_full=True)
        position = stage_position(payload["metadata"], payload["epoch"])
        ordered.append((position, path, payload["resume_mode"], payload["epoch"]))
        del payload
    if not ordered:
        raise FileNotFoundError(
            f"No stage-*-initialized.pt or last.pt recovery file in {directory}."
        )
    _, path, mode, epoch = max(ordered, key=lambda entry: entry[0])
    return path, mode, epoch


@dataclass(frozen=True)
class InitialCheckpoint:
    """Keep the caller's selection with the exact file contents checked before stage zero."""

    path: Path
    selection: RecoverySelection
    payload: Mapping[str, object]


@dataclass(frozen=True)
class DataProgress:
    """Progress that a BEST transition keeps while it loads an older checkpoint.

    The runner captures this record before it loads the best checkpoint of the previous
    stage, and restores it afterwards. The model goes back to the best epoch; the data
    stream, the random-number streams and the counters keep going forward.

    Attributes:
        components: Copied states of the components with ``BestCheckpointAction.KEEP_CURRENT``.
        epoch: Global epoch counter of the engine.
        optimizer_steps: Optimizer step counter of the engine.
        last_phase: Batch counts for the same completed epoch.
        rng: Python, NumPy and PyTorch generator states at the end of the last epoch.
    """

    components: Mapping[str, Mapping[str, object]]
    epoch: int
    optimizer_steps: int
    last_phase: PhaseRecord | None
    rng: RngState

    @classmethod
    def capture(
        cls,
        engine: TrainingEngine[BatchT, StateT],
        components: Mapping[str, Stateful],
        actions: Mapping[str, BestCheckpointAction],
    ) -> DataProgress:
        """Copy the counters, generator states and data source positions of the last epoch.

        Args:
            engine: Engine whose counters are kept.
            components: Registered components by name.
            actions: Declared action of each component.

        Returns:
            The copied progress.
        """
        # Copy the states deeply, so that a later load into the live components cannot
        # change the captured values.
        snapshots = {
            name: copy.deepcopy(dict(components[name].state_dict()))
            for name, action in actions.items()
            if action is BestCheckpointAction.KEEP_CURRENT
        }

        # Use the same generator set as validation and recovery.
        return cls(
            snapshots, engine.epoch, engine.optimizer_steps, engine.last_phase, capture_rng()
        )

    def restore(
        self, engine: TrainingEngine[BatchT, StateT], components: Mapping[str, Stateful]
    ) -> None:
        """Put the captured progress back into the engine and the components.

        Args:
            engine: Engine that receives the counters.
            components: Registered components by name.
        """
        # Mark the engine invalid until every part is restored. If a load fails, the engine
        # holds a partial mix of data and model state and needs a full reload from a recovery file.
        engine._invalidate()
        for name, state in self.components.items():
            components[name].load_state_dict(state)

        # Load the generators last because restoring a component may draw random numbers.
        restore_rng(self.rng)

        # Keep the latest epoch and optimizer counts after loading the best weights.
        engine.epoch = self.epoch
        engine.optimizer_steps = self.optimizer_steps
        engine.last_phase = self.last_phase
        engine._mark_valid()


class SchedulerState:
    """Expose the runner's learning-rate scheduler as a registered checkpoint component.

    The runner registers it under the reserved name ``_scheduler``.
    """

    def __init__(self, scheduler: Scheduler, plateau: ReduceLROnPlateau | None = None) -> None:
        """Wrap a scheduler.

        Args:
            scheduler: Scheduler of the current stage.
            plateau: Optional second schedule driven by the epoch score.
        """
        self.scheduler = scheduler
        self.plateau: Stateful | None = plateau

    def state_dict(self) -> Mapping[str, object]:
        """Return the scheduler state with the qualified name of its class.

        Returns:
            A mapping with the keys ``scheduler_class`` and ``state``.
        """
        # Save the class name, so that a load into another scheduler class fails.
        return {
            "scheduler_class": callable_key(type(self.scheduler)),
            "state": cast(Callable[[], Mapping[str, object]], self.scheduler.state_dict)(),
            "plateau": self.plateau.state_dict() if self.plateau is not None else None,
        }

    @staticmethod
    def recovery_dependencies() -> frozenset[RecoveryComponent]:
        """Declare the scheduler's dependencies before a stage builds the optimizer.

        Returns:
            The optimizer and the progress counters, which the schedule state refers to.
        """
        return frozenset({RecoveryComponent.OPTIMIZER, RecoveryComponent.PROGRESS})

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Load a state saved by ``state_dict``.

        Args:
            state: Saved mapping with ``scheduler_class`` and ``state``.

        Raises:
            ValueError: If the saved class differs from the class of the live scheduler,
                or if the saved state is not a dict.
        """
        if state.get("scheduler_class") != callable_key(type(self.scheduler)):
            raise ValueError("The scheduler class differs from the checkpoint.")
        values = state.get("state")
        if not isinstance(values, dict):
            raise ValueError("Invalid scheduler state.")
        # Save and restore both schedules as one component with the same dependencies.
        plateau = state.get("plateau")
        if (plateau is None) != (self.plateau is None):
            raise ValueError("The additional plateau schedule differs from the saved schedule.")
        if self.plateau is not None:
            if not isinstance(plateau, dict):
                raise ValueError("Invalid plateau scheduler state.")
            self.plateau.load_state_dict(plateau)
        self.scheduler.load_state_dict(values)


@dataclass
class StageState:
    """Position of the runner in the plan, saved in every boundary checkpoint.

    Attributes:
        index: Index of the current stage in the plan.
        epoch: Number of completed epochs in the current stage.
        best: Best selection score of the stage, or ``None`` before the first score.
        best_epoch: Global epoch of the best score, including an initial comparison at zero.
        bad_epochs: Epochs with a score but no improvement since the last improvement.
        complete: Whether the stage has ended, by budget, patience or ``stop_when``.
        best_path: File that holds the best epoch, or ``None`` when no file is kept.
        best_sha256: SHA-256 digest of ``best_path``.
        transition_key: Digest of the plan prefix and of the input files of the
            transition into the current stage.
    """

    index: int = 0
    epoch: int = 0
    best: float | None = None
    best_epoch: int | None = None
    bad_epochs: int = 0
    complete: bool = False
    best_path: Path | None = None
    best_sha256: str | None = None
    transition_key: str | None = None
