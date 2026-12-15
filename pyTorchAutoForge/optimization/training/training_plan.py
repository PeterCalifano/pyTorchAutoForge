"""Run training in ordered stages, such as warm-up then fine-tuning, on one engine.

A ``TrainingPlan`` holds ordered ``TrainingStage`` records under one version. Each stage
declares its epoch budget, its model transform and trainable parameters, its optimizer and
scheduler factories, its epoch policies, and how it selects its best epoch.
``StageProgress`` gives the schedule coordinates of one epoch, and ``LinearSchedule`` maps
one coordinate to a value.

``TrainingPlanRunner`` binds the engine to each stage in turn. It writes a local
journal, saves persistent checkpoints when requested and publishes the selected
model to ``model.pth`` at the end.
"""

from __future__ import annotations

import copy
import fnmatch
import math
import time
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Generic, TypeVar, cast

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from pyTorchAutoForge._file_io import Sha256
from pyTorchAutoForge.api.torch import LoadModel

from ._detail import stage_state
from ._detail.argument_checks import (
    require_bools,
    require_enums,
    require_nonnegative_floats,
    require_positive_ints,
)
from ._detail.checkpoint_loading import (
    component_dependencies,
    read_checkpoint,
    restore_training_state,
)
from ._detail.config_digests import json_digest, named_module_types, stage_digest, transition_digest
from ._detail.epoch_info_delivery import deliver_epoch_info
from ._detail.exception_notes import attach_cleanup_note
from ._detail.model_state_files import save_model_state
from ._detail.observers import ObserverGroup
from ._detail.phase_state import DefaultModeSetter, frozen_batchnorm_layers
from ._detail.training_snapshot import (
    components_with_training_step,
    engine_config_values,
    requires_grad_flags,
    save_training_snapshot,
)
from .checkpoint_records import BestCheckpointAction, RecoverySelection, ResumeMode
from .engine import EngineConfig, TrainingEngine
from .epoch_info import EpochInfo, EpochInfoDelivery
from .mode_setters import ModeSetter
from .model_metadata import ModelMetadata
from .recovery_checkpoints import save_recovery_checkpoint
from .run_observers import ObserverBinding, RunJournal, RunStatus
from .sample_requests import Stateful
from .step_protocols import EpochResult, TrainingPhase

BatchT = TypeVar("BatchT")
StateT = TypeVar("StateT")
_CallbackArg = TypeVar("_CallbackArg")

# Learning-rate schedulers that a stage can build. The runner steps a ReduceLROnPlateau
# scheduler with the epoch score and every other scheduler without arguments.
Scheduler = LRScheduler | ReduceLROnPlateau
SchedulerFactory = Callable[
    [torch.optim.Optimizer], Scheduler | tuple[LRScheduler, ReduceLROnPlateau]
]

# Score names of the selection rules. A named metric and the losses take the prefix of the
# run-logger metric they select by; a callback score has no logged metric.
_VALIDATION_PREFIX = "valid/"
_VALIDATION_LOSS = "valid/loss"
_TRAINING_LOSS = "train/loss"
_CUSTOM_WITH_VALIDATION = "custom_with_validation"
_CUSTOM_TRAINING = "custom_training"

# Keys that the runner writes into checkpoint metadata and into the training metadata of
# the published model. Caller metadata must not use them, or the runner would overwrite it.
_RUNNER_METADATA_KEYS = frozenset(
    {
        # Checkpoint metadata.
        "plan_contract",
        "best_checkpoint_actions",
        "stage_index",
        "stage_epoch",
        "best",
        "best_epoch",
        "bad_epochs",
        "stage_complete",
        "best_path",
        "best_sha256",
        "score_names",
        "completed_stage_digests",
        "stage_digests",
        "transition_key",
        "transition_source",
        "transition_source_sha256",
        "transition_extra_sources",
        # Training metadata of model.pth.
        "stage",
        "epoch",
        "global_epoch",
        "score",
        "score_name",
        "selection",
        "selection_configured",
    }
)


class StartCheckpoint(Enum):
    """Which state of the previous stage a stage starts from.

    A ``warm_start`` file is a separate input: it loads model weights only.

    Attributes:
        LAST: The state after the last epoch of the previous stage.
        BEST: The complete state saved at the best epoch of the previous stage.
    """

    LAST = "last"
    BEST = "best"


class SchedulerInterval(Enum):
    """When the runner steps the learning-rate scheduler of a stage.

    Attributes:
        EPOCH: After each epoch that made at least one optimizer step.
        STEP: After each successful optimizer update.
    """

    EPOCH = "epoch"
    STEP = "step"


@dataclass(frozen=True)
class StageProgress:
    """Schedule coordinates of one epoch, also used as the epoch policy version.

    The runner builds one record per training epoch and one per validation pass. The
    values do not change during the epoch.

    Attributes:
        stage_name: Name of the stage.
        stage_index: Index of the stage in the plan.
        stage_epoch: Epoch index inside the stage.
        global_epoch: Epoch counter of the engine, over all stages.
        optimizer_steps: Optimizer step counter of the engine.
        phase: Training or validation phase.
        epoch_id: Version string of the epoch policy.
        batch_size: Requested training batch size for the loader factory, when specified.
    """

    stage_name: str
    stage_index: int
    stage_epoch: int
    global_epoch: int
    optimizer_steps: int
    phase: TrainingPhase = TrainingPhase.TRAIN
    epoch_id: str = ""
    batch_size: int | None = None

    def __post_init__(self) -> None:
        """Reject a phase that is not a ``TrainingPhase``.

        Raises:
            TypeError: If ``phase`` is not a ``TrainingPhase``, for example a plain string.
        """
        require_enums(phase=(self.phase, TrainingPhase))

    @property
    def epoch_info(self) -> EpochInfo:
        """Return the fixed epoch policy that workers and providers receive for this epoch.

        Returns:
            An ``EpochInfo`` with the same version, phase and coordinates.

        Example:
            >>> StageProgress("s", 0, 0, 0, 0, epoch_id="v1").epoch_info.epoch_id
            'v1'
        """
        return EpochInfo(
            self.epoch_id,
            self.phase,
            self.stage_name,
            self.stage_index,
            self.stage_epoch,
            self.global_epoch,
        )


@dataclass(frozen=True)
class EpochRecord:
    """One completed epoch, shared by stopping, logging and the run history.

    Attributes:
        progress: Coordinates after the epoch. ``stage_epoch`` counts the completed epochs.
        train: Training result of the epoch.
        validation: Validation result, or ``None`` without a validation loader.
        learning_rates: Current learning rate of each optimizer parameter group, for
            stopping on a learning-rate threshold.
        best_score: Best selection score of the stage so far.
        best_epoch: Global epoch of the first best score, including initial evaluation.
        bad_epochs: Epochs without improvement since the last improvement.
        score: Selection score for this epoch, or ``None`` when unavailable.
        score_name: Quantity used to compare epochs.
        improved: Whether this epoch set a new best score.
        seconds: Elapsed training and validation time in seconds.
    """

    progress: StageProgress
    train: EpochResult
    validation: EpochResult | None
    learning_rates: tuple[float, ...]
    best_score: float | None
    best_epoch: int | None
    bad_epochs: int
    score: float | None
    score_name: str
    improved: bool
    seconds: float


@dataclass(frozen=True)
class RunResult:
    """Selected model and the epochs completed during this attempt.

    Attributes:
        history: Epochs run in this call, in order.
        status: Final outcome, including a failure or interruption during cleanup.
            A failed run raises its error even when it has already saved a model.
        best_score: Best eligible score in the final stage, even when keeping the last model.
        best_epoch: Global epoch of that score, including initial evaluation.
        best_stage: Stage of the best score, or ``None`` without one.
        model_path: File containing the selected weights.
        run_dir: Directory containing the model, journal and any recovery files.
        model: Selected model. The runner's optimizer stays with the last training state.
    """

    history: tuple[EpochRecord, ...]
    status: RunStatus
    best_score: float | None
    best_epoch: int | None
    best_stage: str | None
    model_path: Path
    run_dir: Path
    model: nn.Module


@dataclass(frozen=True)
class StageStartContext:
    """Objects that ``TrainingStage.on_stage_start`` can carry over or reset.

    Use it to reset or keep the state of the step, of a teacher model, of a queue or of
    a registered component when a new stage starts.

    Attributes:
        stage_name: Name of the stage that starts.
        model: Model of the new stage, after the warm start, the transform and the
            trainable patterns.
        training_step: Training step of the engine.
        components: Components registered with the runner.
        auxiliary_modules: Auxiliary modules of the engine.
    """

    stage_name: str
    model: nn.Module
    training_step: object
    components: Mapping[str, Stateful]
    auxiliary_modules: Mapping[str, nn.Module]


@dataclass(frozen=True)
class LinearSchedule:
    """Linear ramp from ``start`` to ``end`` over a chosen integer progress coordinate.

    The caller chooses the coordinate, for example ``StageProgress.stage_epoch``. The value
    stays at ``start`` before ``start_step`` and at ``end`` after ``end_step``.

    Attributes:
        start: Value at ``start_step`` and before.
        end: Value at ``end_step`` and after.
        start_step: First step of the ramp.
        end_step: Last step of the ramp. It must be greater than ``start_step``.

    Example:
        >>> LinearSchedule(0.0, 1.0, 0, 10).value_at(5)
        0.5
    """

    start: float
    end: float
    start_step: int
    end_step: int

    def __post_init__(self) -> None:
        """Require a nonempty interval.

        Raises:
            ValueError: If ``end_step`` is not greater than ``start_step``.
        """
        if self.end_step <= self.start_step:
            raise ValueError("Schedule end must follow its start.")

    def value_at(self, step: int) -> float:
        """Return the value at a step. It depends on ``step`` only, not on the clock.

        Args:
            step: Value of the chosen progress coordinate.

        Returns:
            The interpolated value, clamped to the range between ``start`` and ``end``.
        """
        # Clamp the fraction of the interval to [0, 1], so that the value stays at the
        # endpoints outside the interval.
        fraction = min(1.0, max(0.0, (step - self.start_step) / (self.end_step - self.start_step)))
        return self.start + fraction * (self.end - self.start)


@dataclass(frozen=True)
class TrainingStage:
    """One finite stage of a plan. Model transforms run before the optimizer is built.

    ``optimizer_factory`` receives the model after the transform and can build any named
    parameter groups. The plan version covers what the factories do. The epoch
    policies run once at each epoch boundary, before the loader factory is called. If
    worker processes or prefetched data must see a policy, the caller delivers it to them
    with ``epoch_info_delivery`` or through the loader factory.

    Attributes:
        name: Stage name, unique in the plan.
        epochs: Epoch budget of the stage.
        max_batches: Most training batches per epoch. ``None`` uses the whole loader.
        max_validation_batches: Most validation batches per epoch.
        trainable_patterns: ``fnmatch`` patterns of the parameter names to train. The
            other parameters are frozen. ``None`` keeps the current trainable set.
        optimizer_factory: Builds a new optimizer over the model of the stage.
        reset_optimizer: Build a new optimizer with ``optimizer_factory``.
        reset_scaler: Start with a new AMP gradient scaler instead of the current one.
        scheduler_factory: Build a scheduler or an ordinary scheduler followed by
            a plateau scheduler on the same optimizer.
        scheduler_interval: Step the scheduler per epoch or per successful update.
        carry_scheduler: Keep the scheduler of the previous stage when the stage builds
            none. Without a factory and without this flag the stage has no scheduler.
        model_transform: Returns the model of the stage. It receives a copy of the current model.
        engine_config: Engine settings of the stage. ``None`` keeps the current settings.
        on_train_epoch_start: Called with the coordinates of each training epoch.
        on_validation_epoch_start: Called with the coordinates of each validation pass.
        epoch_info_delivery: How the training epoch policy reaches the loader workers.
        validation_epoch_info_delivery: The same for the validation loader.
        monitor: Validation metric name or a callback taking the training and
            validation results. ``None`` uses validation loss, or training loss without
            a validation loader.
        start_from: Start from the last or from the best state of the previous stage.
        warm_start: Weights file to load into the model when the stage starts.
        warm_start_metadata: Expected metadata of ``warm_start``. ``None`` expects the
            model metadata of the runner.
        minimize: Whether lower scores are better.
        early_stopping_patience: End the stage after this many epochs without
            improvement. ``None`` disables early stopping.
        mode_setter: Train and eval mode policy. ``None`` keeps the current one.
        version: Caller version of the executable parts of the stage, such as the
            factories and the callbacks. It is part of the stage digest.
        stop_when: Called after each epoch. A true result ends the stage.
        on_stage_start: Called once when the stage starts, before the optimizer is built.
        batch_size: Training batch size to request from the loader factory.
        learning_rate: Set the rate of a single optimizer group at the stage boundary.
            Use a fresh schedule for a new rate and an optimizer factory for multiple groups.

    Example:
        >>> TrainingStage("warmup", epochs=2).epochs
        2
    """

    name: str
    epochs: int
    max_batches: int | None = None
    max_validation_batches: int | None = None
    trainable_patterns: tuple[str, ...] | None = None
    optimizer_factory: Callable[[nn.Module], torch.optim.Optimizer] | None = None
    reset_optimizer: bool = False
    reset_scaler: bool = False
    scheduler_factory: SchedulerFactory | None = None
    scheduler_interval: SchedulerInterval = SchedulerInterval.EPOCH
    carry_scheduler: bool = False
    model_transform: Callable[[nn.Module], nn.Module] | None = None
    engine_config: EngineConfig | None = None
    on_train_epoch_start: Callable[[StageProgress], None] | None = None
    on_validation_epoch_start: Callable[[StageProgress], None] | None = None
    epoch_info_delivery: EpochInfoDelivery = EpochInfoDelivery.NONE
    validation_epoch_info_delivery: EpochInfoDelivery = EpochInfoDelivery.NONE
    monitor: str | Callable[[EpochResult, EpochResult | None], float | None] | None = None
    start_from: StartCheckpoint = StartCheckpoint.LAST
    warm_start: Path | None = None
    warm_start_metadata: ModelMetadata | None = None
    minimize: bool = True
    early_stopping_patience: int | None = None
    mode_setter: ModeSetter | None = None
    version: str | None = None
    stop_when: Callable[[EpochRecord], bool] | None = None
    on_stage_start: Callable[[StageStartContext], None] | None = None
    batch_size: int | None = None
    learning_rate: float | None = None

    def __post_init__(self) -> None:
        """Validate the budgets and the explicit reset and transform settings.

        Raises:
            TypeError: If a flag, enum, config, selection score or metadata has the wrong type.
            ValueError: If the name, a budget or the version is invalid, or if a
                transform, a warm start or a trainable-set change comes without an
                optimizer reset.
        """
        # Reject strings and other look-alikes, so that the identity checks on these
        # values in the runner cannot fail silently.
        require_bools(
            reset_optimizer=self.reset_optimizer,
            reset_scaler=self.reset_scaler,
            carry_scheduler=self.carry_scheduler,
            minimize=self.minimize,
        )
        if self.engine_config is not None and not isinstance(self.engine_config, EngineConfig):
            raise TypeError("TrainingStage.engine_config requires an EngineConfig.")
        if isinstance(self.monitor, str):
            if not self.monitor.strip():
                raise ValueError("Provide a nonempty validation metric name.")
        elif self.monitor is not None and not callable(self.monitor):
            raise TypeError("monitor must be a validation metric name or a callback.")
        require_enums(
            start_from=(self.start_from, StartCheckpoint),
            scheduler_interval=(self.scheduler_interval, SchedulerInterval),
            epoch_info_delivery=(self.epoch_info_delivery, EpochInfoDelivery),
            validation_epoch_info_delivery=(
                self.validation_epoch_info_delivery,
                EpochInfoDelivery,
            ),
        )
        if self.warm_start_metadata is not None and not isinstance(
            self.warm_start_metadata, ModelMetadata
        ):
            raise TypeError("warm_start_metadata requires ModelMetadata or None.")

        # Give every stage the same integer limits as the loader and the engine.
        require_positive_ints(epochs=self.epochs)
        for name, value in (
            ("max_batches", self.max_batches),
            ("max_validation_batches", self.max_validation_batches),
            ("batch_size", self.batch_size),
            ("early_stopping_patience", self.early_stopping_patience),
        ):
            if value is not None:
                require_positive_ints(**{name: value})
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("A stage needs a nonempty name.")
        if self.version is not None and (
            not isinstance(self.version, str) or not self.version
        ):
            raise ValueError("Stage version must be a nonempty string when supplied.")

        # Require complete patterns so a single string never becomes a set of characters.
        if self.trainable_patterns is not None:
            if (
                not isinstance(self.trainable_patterns, tuple)
                or not self.trainable_patterns
                or not all(isinstance(item, str) and item for item in self.trainable_patterns)
            ):
                raise ValueError("trainable_patterns requires a nonempty tuple such as ('fc.*',).")
            if not self.reset_optimizer:
                raise ValueError(
                    "Set reset_optimizer=True and optimizer_factory with trainable_patterns."
                )
        if self.learning_rate is not None:
            require_nonnegative_floats(learning_rate=self.learning_rate)
            if self.carry_scheduler and self.scheduler_factory is None:
                raise ValueError(
                    "A new learning_rate conflicts with carry_scheduler. "
                    "Disable carry_scheduler and use a fresh scheduler_factory if needed."
                )
        if self.reset_optimizer != (self.optimizer_factory is not None):
            raise ValueError("Specify both reset_optimizer=True and optimizer_factory, or neither.")

        # Transforms and warm starts act on a copy of the model, so the old optimizer would
        # hold parameters that the new model does not use.
        if (
            self.model_transform is not None or self.warm_start is not None
        ) and not self.reset_optimizer:
            raise ValueError(
                "A stage with model_transform or warm_start needs reset_optimizer=True and an "
                "optimizer_factory."
            )

        # A scheduler is bound to its optimizer and cannot follow it to a new one.
        if self.carry_scheduler and self.reset_optimizer:
            raise ValueError("Cannot carry a scheduler across an optimizer reset.")

    def _score_name(self, validation: bool) -> str:
        """Name the quantity compared on resume and published with the selected model."""
        if isinstance(self.monitor, str):
            if not validation:
                raise ValueError(
                    f"Selecting by {self.monitor} requires a validation loader."
                )
            return f"{_VALIDATION_PREFIX}{self.monitor}"
        if self.monitor is not None:
            return _CUSTOM_WITH_VALIDATION if validation else _CUSTOM_TRAINING
        return _VALIDATION_LOSS if validation else _TRAINING_LOSS

    def _score(self, train: EpochResult | None, validation: EpochResult | None) -> float | None:
        """Apply the same selection rule to initial weights and completed epochs."""
        if callable(self.monitor):
            # A callback may need training results which do not exist at epoch zero.
            if train is None:
                raise ValueError("A selection callback requires a completed training epoch.")
            return self.monitor(train, validation)

        # A reported None is a missing observation. An unknown metric is a configuration error.
        if isinstance(self.monitor, str):
            assert validation is not None
            if self.monitor not in validation.metrics:
                raise ValueError(f"Validation did not report metric {self.monitor!r}.")
            return validation.metrics[self.monitor]

        result = validation if validation is not None else train
        assert result is not None
        return result.loss

    def _identity_fields(self) -> dict[str, object]:
        """Return the declared fields that the stage digest hashes.

        Returns:
            JSON-compatible values of the declared fields. The callables are left out:
            ``version`` versions them.
        """
        # Include declared configuration. Let the caller version executable policies.
        config = (
            engine_config_values(self.engine_config) if self.engine_config is not None else None
        )
        return {
            "name": self.name,
            "epochs": self.epochs,
            "max_batches": self.max_batches,
            "max_validation_batches": self.max_validation_batches,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "trainable_patterns": self.trainable_patterns,
            "reset_optimizer": self.reset_optimizer,
            "reset_scaler": self.reset_scaler,
            "scheduler_interval": self.scheduler_interval,
            "carry_scheduler": self.carry_scheduler,
            "engine_config": config,
            "epoch_info_delivery": self.epoch_info_delivery,
            "validation_epoch_info_delivery": self.validation_epoch_info_delivery,
            "start_from": self.start_from,
            "warm_start": str(self.warm_start) if self.warm_start is not None else None,
            "warm_start_metadata": (
                self.warm_start_metadata.to_dict() if self.warm_start_metadata else None
            ),
            "selection_metric": self.monitor
            if isinstance(self.monitor, str)
            else None,
            "minimize": self.minimize,
            "early_stopping_patience": self.early_stopping_patience,
            "version": self.version,
        }


@dataclass(frozen=True)
class TrainingPlan:
    """Versioned ordered stages.

    Attributes:
        version: Caller version of the plan. It covers what the factories, the
            objectives and the data policies do, which the stage fields cannot describe.
        stages: Stages in the order they run.

    Example:
        >>> TrainingPlan("v1", (TrainingStage("train", 1),)).stages[0].name
        'train'
    """

    version: str
    stages: tuple[TrainingStage, ...]

    def __post_init__(self) -> None:
        """Require a version and at least one stage, each with a unique name.

        Raises:
            ValueError: If the version is empty, the plan has no stage, two stages
                share a name, or the first stage starts from a BEST checkpoint.
        """
        names = [stage.name for stage in self.stages]
        if not self.version or not names or len(set(names)) != len(names):
            raise ValueError("A plan needs a nonempty version and uniquely named stages.")
        if self.stages[0].start_from is StartCheckpoint.BEST:
            raise ValueError("The first stage has no previous-stage best checkpoint.")


def find_resume_checkpoint(directory: Path) -> Path:
    """Return the newest full recovery file that a plan can resume from.

    The candidates are the files saved when a stage starts and ``last.pt``. A corrupt
    candidate raises an error; the function never falls back to older model state. The
    snapshots saved before a stage transition are not candidates.

    Args:
        directory: Run directory, or its ``recovery`` subdirectory.

    Returns:
        The candidate with the latest stage, stage epoch and completion flag.

    Raises:
        ValueError: If a candidate lacks the complete training state.
        FileNotFoundError: If the directory has no candidate.
    """
    return stage_state.resume_candidate(directory)[0]


class TrainingPlanRunner(Generic[BatchT, StateT]):
    """Run the stages of a plan with a local journal and boundary checkpoints.

    ``run`` rebuilds the transformed stages before it loads a resumed checkpoint, so the
    stage factories must be deterministic and must not have side effects that cannot be
    undone. Each run or resume needs a new runner and a fresh run directory; the journal
    records the checkpoint that a resume started from. The runner replaces its engine when
    it prepares a stage. After preparation, read the counters and the model from
    ``runner.engine`` and save checkpoints from it, not from the engine passed in.

    Attributes:
        engine: Engine of the current stage.
        plan: Plan to run.
        run_dir: Directory of the journal, the recovery files and ``model.pth``.
        components: Caller components saved and restored with the training state.
        best_checkpoint_actions: What to do with each component on a BEST transition.
        observers: Observers of the journal events.
        manifest: Caller values written to the run manifest.
        checkpoint_metadata: Caller values written to every checkpoint.
        model_metadata: Metadata of the saved model.
        recovery: Recovery files to write, or ``None`` to write none.
        resume_mode: Save training state or require exact CPU epoch replay.
        data_sources: Names of the data sources for exact replay.
        training_state: Other registered names for exact replay, apart from the scheduler.
        scratch_dir: Parent folder of the temporary snapshots. ``None`` uses the system
            temporary folder.
        scheduler: Learning-rate scheduler of the current stage, or ``None``.
    """

    def __init__(
        self,
        engine: TrainingEngine[BatchT, StateT],
        plan: TrainingPlan,
        *,
        run_dir: Path,
        components: Mapping[str, Stateful] | None = None,
        best_checkpoint_actions: Mapping[str, BestCheckpointAction] | None = None,
        observers: Sequence[ObserverBinding] = (),
        manifest: Mapping[str, object] | None = None,
        checkpoint_metadata: Mapping[str, object] | None = None,
        model_metadata: ModelMetadata | None = None,
        recovery: RecoverySelection | None = None,
        resume_mode: ResumeMode = ResumeMode.TRAINING_STATE,
        data_sources: frozenset[str] = frozenset(),
        training_state: frozenset[str] = frozenset(),
        scratch_dir: Path | None = None,
        load_best_model_at_end: bool = True,
        eval_on_start: bool = False,
        on_epoch_end: Callable[[nn.Module, EpochRecord], None] | None = None,
    ) -> None:
        """Bind an ordered plan and the components supplied to rebuild its state.

        Args:
            engine: Engine with the model, the optimizer and the training step.
            plan: Plan to run.
            run_dir: Directory of this attempt. It must be new.
            components: Caller components saved and restored with the training state.
                The name ``_scheduler`` is reserved.
            best_checkpoint_actions: Action for each component on a BEST transition.
                A plan with a BEST stage needs an action for every registered component.
            observers: Observers of the journal events.
            manifest: Caller values written to the run manifest.
            checkpoint_metadata: Caller values written to every checkpoint. They must not
                use the lifecycle keys of the runner.
            model_metadata: Metadata of the saved model. ``None`` uses an empty
                ``ModelMetadata``.
            recovery: Recovery files to write. ``None`` writes none.
            resume_mode: Save training state or require exact CPU epoch replay.
            data_sources: Every training and validation source for exact replay.
            training_state: All other registered names for exact replay. The runner
                adds its scheduler. Ordinary recovery needs neither set.
            scratch_dir: Parent folder of the temporary snapshots.
            load_best_model_at_end: Return the best eligible validation or custom score. When false,
                select the last completed epoch. Stage transitions keep their own policy.
            eval_on_start: Compare the starting model with the trained model on
                validation loss or a named metric before the first epoch. A selection
                callback requires a completed training epoch.
            on_epoch_end: Update registered state such as a weight average after
                scoring and before the runner saves the epoch boundary. Treat
                the scored model as read-only.

        Raises:
            TypeError: If ``on_epoch_end``, an action, ``recovery``, ``resume_mode`` or
                ``model_metadata`` has the wrong type.
            ValueError: If the actions name unregistered components or miss one that a BEST
                stage needs, or if the caller uses a reserved component or metadata key.
        """
        require_bools(load_best_model_at_end=load_best_model_at_end, eval_on_start=eval_on_start)
        if on_epoch_end is not None and not callable(on_epoch_end):
            raise TypeError("on_epoch_end must be a callback accepting the model and epoch record.")
        self.engine = engine
        self.plan = plan
        self.run_dir = Path(run_dir)
        self.load_best_model_at_end = load_best_model_at_end
        self.eval_on_start = eval_on_start
        self.on_epoch_end = on_epoch_end
        self.result: RunResult | None = None
        self.components = dict(components or {})

        # A BEST transition requires an action for every registered component.
        self.best_checkpoint_actions = MappingProxyType(dict(best_checkpoint_actions or {}))
        self._uses_best_checkpoint = any(
            stage.start_from is StartCheckpoint.BEST for stage in plan.stages
        )
        self._validate_best_checkpoint_actions()

        # The runner registers its own scheduler under this name.
        if any("_scheduler" in names for names in (self.components, data_sources, training_state)):
            raise ValueError("_scheduler is reserved for the stage runner.")
        self.observers = tuple(observers)
        self.manifest = dict(manifest or {})
        self.checkpoint_metadata = dict(checkpoint_metadata or {})

        # Reject look-alike values before any of them is used.
        if recovery is not None and not isinstance(recovery, RecoverySelection):
            raise TypeError("recovery requires RecoverySelection or None.")
        require_enums(resume_mode=(resume_mode, ResumeMode))
        if model_metadata is not None and not isinstance(model_metadata, ModelMetadata):
            raise TypeError("model_metadata requires ModelMetadata or None.")
        self.model_metadata = ModelMetadata() if model_metadata is None else model_metadata
        self.recovery = recovery
        self.resume_mode = resume_mode
        self.data_sources = data_sources
        self.training_state = training_state

        # The temporary snapshot folder exists only while run() executes. Each private
        # snapshot maps to the private snapshots that its metadata refers to, so that
        # pruning keeps those.
        self._snapshot_dir: Path | None = None
        self._snapshot_cleanup: Callable[[], None] | None = None
        self.scratch_dir = Path(scratch_dir) if scratch_dir is not None else None
        self._private_dependencies: dict[Path, frozenset[Path]] = {}
        self._score_names: tuple[str, ...] = ()

        # The runner writes its own keys into every checkpoint and into the model metadata.
        # Caller metadata must not shadow them.
        shadowed = sorted(_RUNNER_METADATA_KEYS.intersection(self.checkpoint_metadata))
        if shadowed:
            raise ValueError(f"checkpoint_metadata uses keys reserved by the runner: {shadowed}.")
        self.scheduler: Scheduler | None = None
        self._plateau: ReduceLROnPlateau | None = None
        self._has_run = False

        # Keep the caller's update callback. An update-cadence scheduler wraps it, and
        # every new stage starts again from the caller's callback.
        self._external_on_step_end = engine.on_step_end

        # Input files of the transition into the current stage, saved in the metadata.
        self._transition_source: Path | None = None
        self._transition_source_sha256: str | None = None
        self._transition_extras: dict[str, str] = {}

    @property
    def has_run(self) -> bool:
        """Return whether this runner has started, even if its first attempt failed."""
        return self._has_run

    def _validate_recovery_selection(
        self, selection: RecoverySelection | None, stages: Sequence[TrainingStage]
    ) -> None:
        """Check registered dependencies before any stage factory runs.

        Args:
            selection: Requested state for recovery or initial loading.
            stages: Stages that must all have a scheduler when ``_scheduler`` is selected.

        Raises:
            ValueError: If a component or one of its dependencies is unavailable.
        """
        # Skip selections that do not request a specific set of registered components.
        if selection is None or selection.registered_components is None:
            return

        # Use the scheduler's declaration without building an optimizer or a scheduler.
        registered = components_with_training_step(self.engine.training_step, self.components)
        required = component_dependencies(
            selection, {**registered, "_scheduler": stage_state.SchedulerState}
        )
        if "_scheduler" not in required:
            return

        # Follow the scheduler through the stages: a factory builds one, and a stage
        # without a factory and without carry_scheduler drops it.
        scheduler_available = self.scheduler is not None
        for stage in stages:
            if stage.scheduler_factory is not None:
                scheduler_available = True
            elif not stage.carry_scheduler:
                scheduler_available = False
            if not scheduler_available:
                raise ValueError(
                    f"Selected scheduler recovery is unavailable in stage {stage.name!r}."
                )

    def _training_state_names(self) -> frozenset[str]:
        """Include the runner's scheduler only in stages that have one."""
        if self.scheduler is None:
            return self.training_state
        return self.training_state | {"_scheduler"}

    def _run_epoch_callback(
        self,
        callback: Callable[[_CallbackArg], None] | None,
        argument: _CallbackArg,
        *,
        check_weights: bool = False,
    ) -> None:
        """Protect the stage structure and, after evaluation, the scored weights.

        Args:
            callback: Epoch policy or the post-epoch callback.
            argument: Epoch coordinates or the completed epoch record.
            check_weights: Check for in-place edits to scored parameters and buffers.

        Raises:
            ValueError: If the policy changed a module graph, the trainable set, a module
                or parameter object, or the optimizer parameter groups.
        """
        if callback is None:
            return

        def module_structure() -> dict[
            str, tuple[list[tuple[str, str]], dict[str, bool], tuple[int, ...], tuple[int, ...]]
        ]:
            """Return the graph, trainable flags and object ids of each engine module.

            Returns:
                One entry per module, keyed ``"model"`` or ``"auxiliary.<name>"``.
            """
            # Read the engine attributes on each call, because the policy may replace the
            # model or an auxiliary module.
            modules = {
                "model": self.engine.model,
                **{
                    f"auxiliary.{name}": module
                    for name, module in self.engine.auxiliary_modules.items()
                },
            }

            # Include object ids, which also catch an object replaced by one with the same
            # names and types.
            return {
                name: (
                    named_module_types(module),
                    requires_grad_flags(module),
                    tuple(id(child) for child in module.modules()),
                    tuple(id(parameter) for parameter in module.parameters()),
                )
                for name, module in modules.items()
            }

        def optimizer_parameter_ids_by_group() -> tuple[tuple[int, ...], ...]:
            """Return the parameter ids of each optimizer group, in order.

            The optimizer state is matched to parameters by position, so a change of group
            boundaries or of parameter order counts as a structural change.

            Returns:
                One tuple of parameter ids per parameter group.
            """
            return tuple(
                tuple(id(parameter) for parameter in group["params"])
                for group in self.engine.optimizer.param_groups
            )

        def tensor_versions() -> tuple[tuple[int, int], ...]:
            """Detect ordinary PyTorch mutations without cloning the whole model."""
            if not check_weights:
                return ()
            model = self.engine.model
            # Inference tensors have no version counter. Track replacements by identity.
            return tuple(
                (id(tensor), -1 if tensor.is_inference() else tensor._version)
                for tensors in (model.parameters(), model.buffers())
                for tensor in tensors
            )

        # A change after scoring would pair the wrong weights with the recorded metric.
        structure = module_structure()
        parameters = optimizer_parameter_ids_by_group()
        versions = tensor_versions()
        try:
            callback(argument)
            if module_structure() != structure or parameters != optimizer_parameter_ids_by_group():
                raise ValueError(
                    "An epoch callback changed the modules, requires_grad flags or optimizer "
                    "parameters. Do this with TrainingStage.model_transform, "
                    "trainable_patterns or reset_optimizer."
                )

            if versions != tensor_versions():
                raise ValueError("on_epoch_end cannot change the scored parameters or buffers.")

        # The callback may have changed live state before it failed, so the engine is no
        # longer valid and cannot be checkpointed.
        except BaseException:
            self.engine._invalidate()
            raise

    def _validate_best_checkpoint_actions(self) -> None:
        """Check the declared actions against the registered components.

        Raises:
            TypeError: If an action is not a ``BestCheckpointAction``.
            ValueError: If an action names an unregistered component, or if a BEST stage
                exists and a registered component has no action.
        """
        registered = components_with_training_step(self.engine.training_step, self.components)
        if any(
            not isinstance(action, BestCheckpointAction)
            for action in self.best_checkpoint_actions.values()
        ):
            raise TypeError("Component actions must be BestCheckpointAction values.")
        if set(self.best_checkpoint_actions) - set(registered):
            raise ValueError("Component actions name unregistered components.")
        if self._uses_best_checkpoint and set(self.best_checkpoint_actions) != set(registered):
            raise ValueError("BEST requires explicit actions for every caller/step component.")

    def _serialize_best_actions(self) -> dict[str, str]:
        """Return the actions as name and value strings, sorted by name."""
        return {name: action.value for name, action in sorted(self.best_checkpoint_actions.items())}

    def _transition_prefix(self, prefix: list[str]) -> list[str]:
        """Return the digest list that keys a transition.

        Args:
            prefix: Stage digests up to the current stage.

        Returns:
            The digests, preceded by the digest of the actions when actions are declared.
        """
        # Include the declared component actions in the transition identity.
        return (
            [json_digest(self._serialize_best_actions()), *prefix]
            if self.best_checkpoint_actions
            else prefix
        )

    def _components(self) -> dict[str, Stateful]:
        """Return the caller components and the scheduler of the current stage, if any."""
        components = dict(self.components)
        if self.scheduler is not None:
            components["_scheduler"] = stage_state.SchedulerState(self.scheduler, self._plateau)
        return components

    def _prepare(self, stage: TrainingStage, *, reconstruct: bool = False) -> None:
        """Build the model, the optimizer, the scheduler and the engine of a stage.

        Args:
            stage: Stage to prepare.
            reconstruct: Rebuild a stage that already ran, before a resumed checkpoint
                is loaded. The warm start and the state policy are skipped; the
                checkpoint restores their results.

        Raises:
            ValueError: If the AMP settings change without ``reset_scaler``, if the
                trainable patterns do not match, or if a plateau scheduler steps per
                update.
        """
        # The scaler state belongs to one AMP setting, so a change needs a new scaler.
        if (
            stage.engine_config is not None
            and not stage.reset_scaler
            and (stage.engine_config.amp, stage.engine_config.amp_dtype)
            != (self.engine.config.amp, self.engine.config.amp_dtype)
        ):
            raise ValueError("AMP policy changes require reset_scaler=True.")
        model = self.engine.model
        if stage.warm_start is not None and not reconstruct:
            # Keep the live source intact if a load or later transform fails.
            model = copy.deepcopy(model)
            LoadModel(
                model,
                stage.warm_start,
                expected_metadata=stage.warm_start_metadata or self.model_metadata,
            )

        # Transform a copy, so that a failing transform leaves the current model unchanged.
        if stage.model_transform is not None:
            model = stage.model_transform(copy.deepcopy(model))

        # Check every pattern before freezing any part of the caller's model.
        if stage.trainable_patterns is not None:
            parameters = dict(model.named_parameters())
            selected: set[str] = set()
            for pattern in stage.trainable_patterns:
                matches = {name for name in parameters if fnmatch.fnmatchcase(name, pattern)}
                if not matches:
                    raise ValueError(
                        f"Stage {stage.name!r} pattern {pattern!r} matched no parameter names."
                    )
                selected.update(matches)
            for name, parameter in parameters.items():
                parameter.requires_grad_(name in selected)

        # Let the caller carry over or reset other state before the optimizer is built.
        if stage.on_stage_start is not None and not reconstruct:
            stage.on_stage_start(
                StageStartContext(
                    stage.name,
                    model,
                    self.engine.training_step,
                    self.components,
                    self.engine.auxiliary_modules,
                )
            )
        optimizer = (
            stage.optimizer_factory(model)
            if stage.optimizer_factory is not None
            else self.engine.optimizer
        )

        # Preserve parameter identities and optimizer state across a rate change.
        if stage.learning_rate is not None:
            if len(optimizer.param_groups) != 1:
                raise ValueError("Set rates for multiple groups with an optimizer factory.")
            # A fresh scheduler can reuse initial_lr left by the preceding stage.
            group = optimizer.param_groups[0]
            group["lr"] = stage.learning_rate
            group["initial_lr"] = stage.learning_rate

        # Build a new engine over the stage model and optimizer. The step, the metrics,
        # the update policy, the auxiliary modules and the batch callback carry over. The
        # update callback is the caller's own, not the scheduler wrapper of the previous stage.
        old_engine = self.engine
        self.engine = TrainingEngine(
            model,
            optimizer,
            old_engine.training_step,
            stage.engine_config or old_engine.config,
            metrics=old_engine.metrics,
            update_policy=old_engine.update_policy,
            auxiliary_modules=old_engine.auxiliary_modules,
            mode_setter=stage.mode_setter or old_engine.mode_setter,
            on_step_end=self._external_on_step_end,
            on_batch_end=old_engine.on_batch_end,
        )

        # Warn once per stage without changing PyTorch's treatment of running statistics.
        if (
            not reconstruct
            and stage.trainable_patterns is not None
            and type(self.engine.mode_setter) is DefaultModeSetter
        ):
            frozen = [
                name or "<root>"
                for name, layer in frozen_batchnorm_layers(model)
                if layer.track_running_stats
            ]
            if frozen:
                warnings.warn(
                    f"Stage {stage.name!r} freezes BatchNorm parameters in {', '.join(frozen)}. "
                    "Running statistics can still change. Set "
                    "mode_setter=FrozenBatchNormModeSetter() to keep them fixed.",
                    UserWarning,
                    stacklevel=4,
                )

        # The global counters and, unless reset, the scaler state continue across stages.
        self.engine.stage_name = stage.name
        self.engine.epoch = old_engine.epoch
        self.engine.optimizer_steps = old_engine.optimizer_steps
        self.engine.last_phase = old_engine.last_phase
        if not stage.reset_scaler:
            self.engine.scaler.load_state_dict(old_engine.scaler.state_dict())

        # Bind both schedules to the optimizer that will actually step the model.
        if stage.scheduler_factory is not None:
            schedules = stage.scheduler_factory(optimizer)
            if isinstance(schedules, tuple):
                self.scheduler, self._plateau = schedules
                if isinstance(self.scheduler, ReduceLROnPlateau) or not isinstance(
                    self._plateau, ReduceLROnPlateau
                ):
                    raise ValueError("Use one ordinary schedule followed by one plateau schedule.")
            else:
                self.scheduler, self._plateau = schedules, None
        elif not stage.carry_scheduler:
            self.scheduler, self._plateau = None, None
        for scheduler in (self.scheduler, self._plateau):
            if scheduler is not None and scheduler.optimizer is not optimizer:
                raise ValueError("The scheduler is bound to a different optimizer.")
            # Check supplied and carried schedulers too, before consuming a batch.
            if isinstance(scheduler, ReduceLROnPlateau) and (
                (scheduler.mode == "min") != stage.minimize
            ):
                raise ValueError(
                    f"ReduceLROnPlateau mode={scheduler.mode!r} conflicts with "
                    f"minimize={stage.minimize} in stage {stage.name!r}."
                )

        # Scheduler construction may initialize group metadata or the starting LR. Take the
        # fresh-optimizer reference after it, because recovery without optimizer state
        # compares the groups against this copy.
        self.engine._initial_optimizer_groups = copy.deepcopy(
            optimizer.state_dict()["param_groups"]
        )

        # A plateau scheduler needs an epoch score, so it cannot step per update.
        if stage.scheduler_interval is SchedulerInterval.STEP:
            if isinstance(self.scheduler, ReduceLROnPlateau):
                raise ValueError("Plateau schedulers require epoch selection metrics.")

            # Step the scheduler after each successful update, then call the caller's
            # callback. The scheduler is read at call time.
            def advance_scheduler(updates: int) -> None:
                if self.scheduler is not None:
                    self.scheduler.step()
                if self._external_on_step_end is not None:
                    self._external_on_step_end(updates)

            self.engine.on_step_end = advance_scheduler

    def _evaluate_stage(
        self,
        stage: TrainingStage,
        progress: StageProgress,
        factory: Callable[[StageProgress], Iterable[BatchT]],
    ) -> EpochResult:
        """Run one validation pass and restore the training state afterwards.

        Args:
            stage: Current stage.
            progress: Coordinates of the training epoch that was just run.
            factory: Validation loader factory.

        Returns:
            The validation result.
        """
        # Validation keeps the stage coordinates and reads the counters after the training
        # epoch. Its policy version gets its own suffix.
        validation_progress = StageProgress(
            stage.name,
            progress.stage_index,
            progress.stage_epoch,
            self.engine.epoch,
            self.engine.optimizer_steps,
            TrainingPhase.VALIDATE,
            progress.epoch_id + ":validate",
            batch_size=progress.batch_size,
        )

        def make_loader() -> Iterable[BatchT]:
            # Apply the validation policy inside the same isolation as the validation pass.
            self.engine._epoch_id = validation_progress.epoch_id
            self._run_epoch_callback(stage.on_validation_epoch_start, validation_progress)
            loader = factory(validation_progress)
            deliver_epoch_info(
                loader,
                validation_progress.epoch_info,
                delivery=stage.validation_epoch_info_delivery,
            )
            return loader

        return self.engine._evaluate(
            make_loader, max_batches=stage.max_validation_batches, components=self._components()
        )

    def _metadata(
        self,
        cursor: stage_state.StageState,
        stage_digests: list[str],
        *,
        persistent: bool = False,
    ) -> dict[str, object]:
        """Return the checkpoint metadata of the current boundary.

        Args:
            cursor: Position of the runner.
            stage_digests: Digests of all stages of the plan.
            persistent: The metadata goes into a recovery file that outlives the run.

        Returns:
            The caller metadata followed by the lifecycle keys of the runner.
        """
        # A file that outlives the run must not refer to the temporary snapshot folder.
        # Refer to the recovery copy of the same best file instead.
        best_path = cursor.best_path
        if persistent and best_path is not None and best_path.parent == self._snapshot_dir:
            best_path = self.run_dir / "recovery" / best_path.name
        transition_source = self._transition_source
        transition_sha256 = self._transition_source_sha256
        if persistent and self.recovery is not None and not self.recovery.is_full:
            # Use a partial checkpoint only to start a new stage.
            transition_source = None
            transition_sha256 = None

        # completed_stage_digests holds the digests up to the current stage,
        # stage_digests all of them.
        runner_values: dict[str, object] = {
            "plan_contract": self.plan.version,
            "best_checkpoint_actions": self._serialize_best_actions(),
            "stage_index": cursor.index,
            "stage_epoch": cursor.epoch,
            "best": cursor.best,
            "best_epoch": cursor.best_epoch,
            "bad_epochs": cursor.bad_epochs,
            "stage_complete": cursor.complete,
            "best_path": str(best_path.resolve()) if best_path else None,
            "best_sha256": cursor.best_sha256,
            "score_names": list(self._score_names),
            "completed_stage_digests": stage_digests[: cursor.index + 1],
            "stage_digests": stage_digests,
            "transition_key": cursor.transition_key,
            "transition_source": str(transition_source) if transition_source else None,
            "transition_source_sha256": transition_sha256,
            "transition_extra_sources": dict(self._transition_extras),
        }

        # A key missing from _RUNNER_METADATA_KEYS could silently replace a caller value.
        assert runner_values.keys() <= _RUNNER_METADATA_KEYS
        return {**self.checkpoint_metadata, **runner_values}

    def _record_private_snapshot(self, path: Path, metadata: Mapping[str, object]) -> None:
        """Record the private snapshots that a new private snapshot refers to.

        Args:
            path: The new private snapshot.
            metadata: Its metadata. Only ``best_path`` and ``transition_source`` inside the
                snapshot folder count.
        """
        assert self._snapshot_dir is not None
        root = self._snapshot_dir.resolve()
        references = (
            Path(value).resolve()
            for key in ("best_path", "transition_source")
            if isinstance(value := metadata.get(key), str)
        )
        self._private_dependencies[path.resolve()] = frozenset(
            reference for reference in references if reference.parent == root
        )

    def _prune_private_snapshots(self, roots: Iterable[Path]) -> None:
        """Delete every private snapshot that the roots do not need.

        Args:
            roots: Snapshots to keep, together with everything they refer to.
        """
        # Walk the references from the roots with a stack to find the snapshots to keep.
        reachable: set[Path] = set()
        pending = [path.resolve() for path in roots]
        while pending:
            path = pending.pop()
            if path in reachable:
                continue
            reachable.add(path)
            pending.extend(self._private_dependencies.get(path, ()))

        # Iterate over a copy of the keys, because the loop deletes entries.
        for path in tuple(self._private_dependencies):
            if path not in reachable:
                path.unlink(missing_ok=True)
                del self._private_dependencies[path]

    def _save_boundary(
        self,
        name: str,
        cursor: stage_state.StageState | None,
        stage_digests: list[str],
        *,
        private: bool = True,
    ) -> Path:
        """Save the state at a stage or epoch boundary.

        Args:
            name: File name, such as ``last.pt``.
            cursor: Stage position. Before a transition there is no new cursor yet.
            stage_digests: Digests of all stages of the plan.
            private: Keep an internal snapshot when full recovery is off and
                the runner needs to read this state again.

        Returns:
            The full recovery file, or the private path. A private path is only
            written when ``private`` is true and full recovery is off.
        """
        assert self._snapshot_dir is not None
        path = self._snapshot_dir / name

        # A transition source must hold complete state. It has no new stage metadata yet.
        full_recovery = self.recovery is not None and self.recovery.is_full
        before = {"plan_contract": self.plan.version}
        if private and not full_recovery:
            metadata = before if cursor is None else self._metadata(cursor, stage_digests)
            save_training_snapshot(
                path, self.engine, components=self._components(), metadata=metadata
            )
            self._record_private_snapshot(path, metadata)

        # Selected recovery starts at the initialized boundary. Full recovery doubles
        # as the runner's only snapshot before and after the transition.
        if self.recovery is not None and (cursor is not None or full_recovery):
            metadata = (
                before if cursor is None else self._metadata(cursor, stage_digests, persistent=True)
            )
            save_recovery_checkpoint(
                self.run_dir / "recovery" / name,
                self.engine,
                components=self._components(),
                selection=self.recovery,
                resume_mode=self.resume_mode,
                data_sources=self.data_sources,
                training_state=self._training_state_names(),
                model_metadata=self.model_metadata,
                metadata=metadata,
            )
            if full_recovery:
                return self.run_dir / "recovery" / name
        return path

    def _save_epoch(
        self, cursor: stage_state.StageState, stage_digests: list[str], select_best: bool
    ) -> tuple[Path, nn.Module, bool]:
        """Keep the last training state and identify the model available to the caller."""
        # A previous best already protects the selection against interruption.
        # Only a last-model selection or explicit recovery needs this epoch's file.
        selected = cursor.best_path if select_best else None
        last = self._save_boundary("last.pt", cursor, stage_digests, private=selected is None)
        chosen = selected or last
        self._prune_private_snapshots([chosen])
        return chosen, self.engine.model, selected is not None

    def _save_best(
        self,
        cursor: stage_state.StageState,
        stage_digests: list[str],
        *,
        private: bool,
    ) -> None:
        """Save one score improvement for selection, a BEST transition or recovery."""
        if not private and self.recovery is None:
            return

        # A full recovery file can serve as the selection snapshot too.
        name = f"stage-{cursor.index}-best-epoch-{cursor.epoch}.pt"
        assert self._snapshot_dir is not None
        cursor.best_sha256 = None
        cursor.best_path = self._snapshot_dir / name if private else None
        if self.recovery is not None and self.recovery.is_full:
            cursor.best_path = self.run_dir / "recovery" / name
        self._save_boundary(name, cursor, stage_digests, private=private)
        if cursor.best_path is not None:
            cursor.best_sha256 = Sha256(cursor.best_path)

    def _publish_model(
        self,
        checkpoint: Path,
        model: nn.Module,
        use_best: bool,
        *,
        history: list[EpochRecord],
        status: RunStatus,
    ) -> RunResult:
        """Publish the selected boundary without rewinding the live optimizer."""
        # Read the selection and its metadata from the same completed boundary. On
        # interruption the live parameters may already contain part of the next epoch.
        payload = read_checkpoint(checkpoint, allow_snapshot=True)
        metadata = payload["metadata"]
        index = metadata["stage_index"]
        stage = self.plan.stages[index]
        score_name = self._score_names[index]
        selection = StartCheckpoint.BEST if use_best else StartCheckpoint.LAST
        runner_values: dict[str, object] = {
            "plan_contract": self.plan.version,
            "stage": stage.name,
            "stage_index": index,
            "epoch": metadata["stage_epoch"],
            "global_epoch": payload["epoch"],
            "score": metadata["best"] if use_best else None,
            "score_name": score_name,
            "selection": selection.value,
            "selection_configured": score_name != _TRAINING_LOSS,
        }
        assert runner_values.keys() <= _RUNNER_METADATA_KEYS
        final_metadata = replace(
            self.model_metadata,
            training={**self.model_metadata.training, **self.checkpoint_metadata, **runner_values},
        )

        # Only an earlier or interrupted selection needs a separate model. Never pair
        # the current optimizer moments with parameters from an earlier epoch.
        model_path = self.run_dir / "model.pth"
        save_model_state(model_path, model, payload["model"], final_metadata)
        if status is RunStatus.INTERRUPTED or payload["epoch"] != self.engine.epoch:
            model = copy.deepcopy(model)
            model.load_state_dict(payload["model"])
            model.zero_grad(set_to_none=True)
        return RunResult(
            history=tuple(history),
            status=status,
            best_score=metadata["best"],
            best_epoch=metadata["best_epoch"],
            best_stage=stage.name if metadata["best"] is not None else None,
            model_path=model_path,
            run_dir=self.run_dir,
            model=model,
        )

    def _cleanup_snapshots(self, primary_error: BaseException | None = None) -> None:
        """Delete the temporary snapshot folder once.

        Args:
            primary_error: Error that is already propagating, or ``None``. A cleanup error
                is then attached to it as a note instead of replacing it.

        Raises:
            BaseException: The cleanup error, when no primary error is given.
        """
        # Take the cleanup function and clear it in one step, so that it runs only once.
        cleanup, self._snapshot_cleanup = self._snapshot_cleanup, None
        if cleanup is not None:
            try:
                cleanup()
            except BaseException as error:
                if primary_error is None:
                    raise
                attach_cleanup_note(
                    primary_error, f"Internal snapshot cleanup also failed: {error!r}"
                )

    def run(
        self,
        train_loader: Callable[[StageProgress], Iterable[BatchT]],
        *,
        validation_loader: Callable[[StageProgress], Iterable[BatchT]] | None = None,
        resume: Path | None = None,
        init_checkpoint: Path | None = None,
        init_selection: RecoverySelection | None = None,
        allow_changed_future_stages: bool = False,
    ) -> RunResult:
        """Run the plan once, from the start, from a resumed checkpoint or from selected state.

        ``resume`` restores a complete plan, whatever recovery selection this runner saves.
        ``init_checkpoint`` with a SELECTED ``init_selection`` initializes stage 0
        after its factories run once. The stage epochs then start at 0, and the global
        counters are restored only when the selection includes PROGRESS. A selected load
        never counts as an exact continuation of the plan. The runner does not reset a
        selected optimizer or scheduler afterwards.

        Args:
            train_loader: Returns the training loader of an epoch from its coordinates.
            validation_loader: Returns the validation loader of an epoch. ``None`` skips
                validation.
            resume: Full recovery file, or run directory, to continue the plan from.
            init_checkpoint: Recovery file with the state to load into stage 0.
            init_selection: Subset of state to load from
                ``init_checkpoint``.
            allow_changed_future_stages: Allow a resume when stages after the current one
                changed.

        Returns:
            The selected model, file and completed epoch records for this call.

        Raises:
            RuntimeError: If this runner already ran.
            KeyboardInterrupt: After saving the last available selection in ``runner.result``.
                Without a completed selection, ``runner.result`` remains ``None``.
        """
        if self._has_run:
            raise RuntimeError("Create a fresh runner and attempt directory for every run/resume.")
        self._has_run = True

        # The observer group owns the observers from here on. Any failure closes them with
        # a failed or interrupted status.
        group = ObserverGroup(self.observers)
        try:
            # Keep the private snapshots in a new temporary folder, inside scratch_dir
            # when given.
            if self.scratch_dir is not None:
                self.scratch_dir.mkdir(parents=True, exist_ok=True)
            temporary = TemporaryDirectory(prefix="ptaf-internal-training-", dir=self.scratch_dir)
            self._snapshot_dir = Path(temporary.name)
            self._snapshot_cleanup = temporary.cleanup
            return self._run_stages(
                train_loader,
                observer_group=group,
                validation_loader=validation_loader,
                resume=resume,
                init_checkpoint=init_checkpoint,
                init_selection=init_selection,
                allow_changed_future_stages=allow_changed_future_stages,
            )

        # KeyboardInterrupt and SystemExit are not Exception subclasses: they close the run
        # as interrupted.
        except BaseException as error:
            self._cleanup_snapshots(error)
            group.close(
                RunStatus.from_error(error),
                primary_error=error,
            )
            raise

    def _check_init_checkpoint(
        self,
        init_checkpoint: Path | None,
        init_selection: RecoverySelection | None,
        resume: Path | None,
    ) -> stage_state.InitialCheckpoint | None:
        """Check a selected load before any stage factory changes the model.

        Returns:
            The decoded file and selection to apply once the first stage exists,
            or ``None`` when the caller supplied no initialization checkpoint.
        """
        # A full resume or a warm start would compete with these initial weights.
        if (init_checkpoint is None) != (init_selection is None):
            raise ValueError("Selected loading requires both a checkpoint and load selection.")
        if init_checkpoint is None:
            return None
        if resume is not None:
            raise ValueError("Choose either full plan resume or fresh-stage selected loading.")
        if not isinstance(init_selection, RecoverySelection) or init_selection.is_full:
            raise ValueError("Fresh-stage loading requires RecoverySelection.selected(...).")
        if self.plan.stages[0].warm_start is not None:
            raise ValueError(
                "init_checkpoint cannot be used when stage 0 has a warm_start."
            )

        # Both the file and the receiving stage must provide each selected name.
        selected_payload = read_checkpoint(init_checkpoint)
        saved_selection: RecoverySelection = selected_payload["selection"]
        if not init_selection.components.issubset(saved_selection.components):
            raise ValueError("Recovery file does not contain every requested component.")
        requested_names = init_selection.registered_components or frozenset()
        if not requested_names.issubset(selected_payload["components"]):
            raise ValueError("The checkpoint is missing selected registered components.")
        self._validate_recovery_selection(init_selection, self.plan.stages[:1])

        # Compare the model graph now only when stage 0 has no transform. With a
        # transform, the graph is known only after the transform runs.
        if self.plan.stages[0].model_transform is None and (
            selected_payload.get("model_graph") != named_module_types(self.engine.model)
        ):
            raise ValueError("Reconstructed model graph differs.")
        if ModelMetadata.from_dict(selected_payload["model_metadata"]).to_dict() != (
            self.model_metadata.to_dict()
        ):
            raise ValueError("Declared model metadata differs.")
        return stage_state.InitialCheckpoint(init_checkpoint, init_selection, selected_payload)

    def _restore_resume_checkpoint(
        self, resume: Path, stage_digests: list[str], *, allow_changed_future_stages: bool
    ) -> tuple[stage_state.StageState, bool]:
        """Validate the saved plan and sources, then restore the last initialized stage.

        Returns:
            The saved stage position and whether a future stage changed.
        """
        # Read only a full recovery file. A partial checkpoint starts a fresh stage.
        cursor = stage_state.StageState()
        payload = read_checkpoint(resume, require_full=True)

        # The plan version and the BEST actions must be the same as in the run
        # that saved the file.
        restored_metadata = cast(Mapping[str, object], payload["metadata"])
        if restored_metadata.get("plan_contract") != self.plan.version:
            raise ValueError(
                "The plan version differs from the checkpoint. Resume with the same "
                "TrainingPlan.version."
            )
        if (
            restored_metadata.get("best_checkpoint_actions", {})
            != self._serialize_best_actions()
        ):
            raise ValueError(
                "BEST actions changed. Use the actions recorded in the recovery file."
            )

        # A changed list of stage digests needs explicit permission, and the
        # stage_digests check below limits the change to future stages.
        plan_fork = restored_metadata.get("stage_digests") != stage_digests
        if plan_fork and not allow_changed_future_stages:
            raise ValueError(
                "Resume plan differs from the checkpoint. Pass "
                "allow_changed_future_stages=True to change stages that have not started."
            )
        cursor.index, cursor.epoch, cursor.complete = stage_state.stage_position(
            restored_metadata, payload["epoch"]
        )
        if not 0 <= cursor.index < len(self.plan.stages):
            raise ValueError("Checkpoint stage index is outside this plan.")

        # The completed stages and the current stage must keep their selection basis.
        saved_bases = restored_metadata.get("score_names")
        if not isinstance(saved_bases, list) or saved_bases[: cursor.index + 1] != list(
            self._score_names[: cursor.index + 1]
        ):
            raise ValueError(
                "The score name of a finished or current stage changed (for example a "
                "validation loader was added or removed). Scores cannot be compared."
            )

        # The best file of the current stage must exist and be unchanged. A resume from
        # the best file itself skips the digest check: a file cannot hold its own digest.
        saved_best = restored_metadata.get("best_path")
        if saved_best is not None:
            if not isinstance(saved_best, str):
                raise ValueError("Invalid best checkpoint dependency.")
            cursor.best_path = Path(saved_best)
            if not cursor.best_path.is_file():
                raise ValueError("Required best checkpoint dependency is missing.")
            digest = Sha256(cursor.best_path)
            if (
                cursor.best_path.resolve() != resume.resolve()
                and restored_metadata.get("best_sha256") != digest
            ):
                raise ValueError("Best checkpoint dependency digest differs.")
            cursor.best_sha256 = digest
        if (
            restored_metadata.get("completed_stage_digests")
            != stage_digests[: cursor.index + 1]
        ):
            raise ValueError(
                "A completed/current stage specification changed; refusing resume."
            )

        # Restore the transition inputs of the current stage. Each input file that
        # still exists must be unchanged, and the transition key must match it.
        cursor.transition_key = cast(str | None, restored_metadata.get("transition_key"))
        source_name = restored_metadata.get("transition_source")
        self._transition_source = Path(source_name) if isinstance(source_name, str) else None
        self._transition_source_sha256 = cast(
            str | None, restored_metadata.get("transition_source_sha256")
        )
        extras = restored_metadata.get("transition_extra_sources", {})
        if not isinstance(extras, dict) or any(
            (
                not isinstance(key, str) or not isinstance(value, str)
                for key, value in extras.items()
            )
        ):
            raise ValueError("Invalid transition source identities.")
        self._transition_extras = dict(extras)
        for source, digest in self._transition_extras.items():
            if Path(source).exists() and Sha256(Path(source)) != digest:
                raise ValueError("A transition input artifact changed after initialization.")
        if self._transition_source is not None and self._transition_source.exists():
            # Bind both checks to the same file contents even if the path is replaced.
            digest = Sha256(self._transition_source)
            if (
                digest != self._transition_source_sha256
                or transition_digest(
                    self._transition_prefix(stage_digests[: cursor.index + 1]),
                    digest,
                    extra_sources=self._transition_extras,
                )
                != cursor.transition_key
            ):
                raise ValueError("Transition source/key does not match the saved checkpoint.")

        # Rebuild the stages up to the current one, so that the model graph and the
        # optimizer match the file, then load the full state into the result.
        for stage in self.plan.stages[: cursor.index + 1]:
            self._prepare(stage, reconstruct=True)
        restore_training_state(
            payload,
            self.engine,
            components=self._components(),
            selection=RecoverySelection.full(),
            data_sources=self.data_sources,
            training_state=self._training_state_names(),
            expected_model_metadata=self.model_metadata,
        )
        cursor.best = cast(float | None, restored_metadata.get("best"))
        cursor.best_epoch = cast(int | None, restored_metadata.get("best_epoch"))
        cursor.bad_epochs = cast(int, restored_metadata["bad_epochs"])
        return cursor, plan_fork

    def _start_stage(
        self,
        index: int,
        stage: TrainingStage,
        stage_digests: list[str],
        journal: RunJournal,
        *,
        previous_best: Path | None,
        initial: stage_state.InitialCheckpoint | None,
    ) -> stage_state.StageState:
        """Load the transition source and run the stage factories exactly once.

        The pre-transition checkpoint preserves the last completed state even
        when the next stage chooses an earlier model. The new stage starts with
        fresh local counters and keeps the global training progress.
        """
        self._validate_best_checkpoint_actions()
        cursor = stage_state.StageState(index=index)
        data_progress = None
        source_checkpoint = self._save_boundary(
            f"stage-{index}-before.pt", None, stage_digests
        )

        # Keep the latest data position and counters when loading an earlier
        # model. A LAST checkpoint already contains them.
        if stage.start_from is StartCheckpoint.BEST:
            if index == 0:
                raise ValueError(
                    "The first stage has no previous-stage best checkpoint."
                )
            if previous_best is None:
                raise ValueError("Previous stage has no eligible best checkpoint.")
            source_checkpoint = previous_best
            data_progress = stage_state.DataProgress.capture(
                self.engine,
                components_with_training_step(self.engine.training_step, self._components()),
                self.best_checkpoint_actions,
            )

        # Key the transition by the stage digests and the bytes of its input
        # files, so that a resume can check that the inputs are unchanged.
        self._transition_source = source_checkpoint.resolve()
        self._transition_source_sha256 = Sha256(source_checkpoint)
        self._transition_extras = (
            {str(stage.warm_start.resolve()): Sha256(stage.warm_start)}
            if stage.warm_start is not None
            else {}
        )
        cursor.transition_key = transition_digest(
            self._transition_prefix(stage_digests[: index + 1]),
            self._transition_source_sha256,
            extra_sources=self._transition_extras,
        )
        journal.emit(
            "stage_transition_started",
            {
                "stage_index": index,
                "transition_key": cursor.transition_key,
                "source": str(source_checkpoint),
            },
        )

        # Restore optimizer and model state together before changing stages.
        restore_training_state(
            read_checkpoint(source_checkpoint, allow_snapshot=True, require_full=True),
            self.engine,
            components=self._components(),
            selection=RecoverySelection.full(),
            data_sources=self.data_sources,
            training_state=self._training_state_names(),
        )
        if data_progress is not None:
            data_progress.restore(
                self.engine,
                components_with_training_step(self.engine.training_step, self._components()),
            )
        self._prepare(stage)

        # Load the already checked file once the stage factories have built its targets.
        if initial is not None:
            result = restore_training_state(
                initial.payload,
                self.engine,
                components=self._components(),
                selection=initial.selection,
                expected_model_metadata=self.model_metadata,
            )
            journal.emit(
                "selected_state_loaded",
                {
                    "checkpoint": str(initial.path.resolve()),
                    "resume_mode": result.resume_mode.value,
                    "selection": initial.selection.to_dict(),
                    "stage_local_epoch": 0,
                    "global_epoch": self.engine.epoch,
                },
            )

        self._validate_best_checkpoint_actions()
        return cursor

    def _evaluate_start(
        self,
        stage: TrainingStage,
        cursor: stage_state.StageState,
        stage_digests: list[str],
        validation_loader: Callable[[StageProgress], Iterable[BatchT]],
        journal: RunJournal,
        *,
        private_best: bool,
    ) -> None:
        """Score the starting weights without consuming training batches or stepping schedules."""
        index = cursor.index
        initial = self._evaluate_stage(
            stage,
            StageProgress(
                stage.name,
                index,
                0,
                self.engine.epoch,
                self.engine.optimizer_steps,
                epoch_id=f"{stage_digests[index]}:initial",
                batch_size=stage.batch_size,
            ),
            validation_loader,
        )
        initial_score = stage._score(None, initial)
        journal.emit(
            "initial_evaluation",
            {
                "stage_index": index,
                "global_epoch": self.engine.epoch,
                "score_name": self._score_names[index],
                "score": initial_score,
            },
        )
        if initial_score is not None and math.isfinite(initial_score):
            cursor.best = initial_score
            cursor.best_epoch = self.engine.epoch
            self._save_best(cursor, stage_digests, private=private_best)

    def _run_epoch(
        self,
        stage: TrainingStage,
        cursor: stage_state.StageState,
        digest: str,
        train_loader: Callable[[StageProgress], Iterable[BatchT]],
        validation_loader: Callable[[StageProgress], Iterable[BatchT]] | None,
        journal: RunJournal,
    ) -> EpochRecord:
        """Run one epoch and update the stage's selection and patience counters.

        Returns:
            The same record used for stopping, logging and the run history.
        """
        index = cursor.index
        started = time.monotonic()
        # Train one epoch. The policy version names the stage digest, the stage
        # epoch and the phase.
        progress = StageProgress(
            stage.name,
            index,
            cursor.epoch,
            self.engine.epoch,
            self.engine.optimizer_steps,
            epoch_id=f"{digest}:{cursor.epoch}:train",
            batch_size=stage.batch_size,
        )
        self._run_epoch_callback(stage.on_train_epoch_start, progress)
        self.engine._epoch_id = progress.epoch_id
        loader = train_loader(progress)
        actual_size = getattr(loader, "batch_size", None)
        if stage.batch_size is not None and actual_size not in (None, stage.batch_size):
            raise ValueError(
                f"Stage {stage.name!r} requested batch_size={stage.batch_size}, "
                f"but the loader supplies {actual_size}."
            )
        deliver_epoch_info(
            loader, progress.epoch_info, delivery=stage.epoch_info_delivery
        )
        train_result = self.engine.train_epoch(loader, max_batches=stage.max_batches)
        validation = (
            self._evaluate_stage(stage, progress, validation_loader)
            if validation_loader is not None
            else None
        )

        # Ignore missing or nonfinite scores when counting early-stopping patience.
        score = stage._score(train_result, validation)
        if score is None or not math.isfinite(score):
            reason = "no_eligible_selection" if score is None else "nonfinite_score"
            journal.emit("selection_unavailable", {"stage_index": index, "reason": reason})
            score = None
        self._step_schedulers(stage, score, train_result)
        cursor.epoch += 1

        # Only a strict improvement replaces the best score. The digest of the
        # new best file is set after the file is written below.
        improved = score is not None and (
            cursor.best is None
            or (score < cursor.best if stage.minimize else score > cursor.best)
        )
        if improved:
            cursor.best = score
            cursor.best_epoch = self.engine.epoch
            cursor.bad_epochs = 0
        elif score is not None:
            cursor.bad_epochs += 1

        # Share one immutable record between stopping, reporting and callers.
        record = EpochRecord(
            progress=replace(
                progress,
                stage_epoch=cursor.epoch,
                global_epoch=self.engine.epoch,
                optimizer_steps=self.engine.optimizer_steps,
            ),
            train=train_result,
            validation=validation,
            learning_rates=tuple(
                float(group["lr"]) for group in self.engine.optimizer.param_groups
            ),
            best_score=cursor.best,
            best_epoch=cursor.best_epoch,
            bad_epochs=cursor.bad_epochs,
            score=score,
            score_name=self._score_names[index],
            improved=improved,
            seconds=time.monotonic() - started,
        )
        if self.on_epoch_end is not None:
            self._run_epoch_callback(
                partial(self.on_epoch_end, self.engine.model),
                record,
                check_weights=True,
            )
        return record

    def _step_schedulers(
        self, stage: TrainingStage, score: float | None, result: EpochResult
    ) -> None:
        """Step epoch schedules only after an update, and plateau schedules with a score."""
        if not result.optimizer_steps:
            return

        # A plateau scheduler can run on its own or after a separate rate schedule.
        plateau = self._plateau
        if isinstance(self.scheduler, ReduceLROnPlateau):
            plateau = self.scheduler
        elif self.scheduler is not None and stage.scheduler_interval is SchedulerInterval.EPOCH:
            self.scheduler.step()
        if plateau is not None:
            if score is None:
                raise ValueError("Plateau scheduler requires an eligible selection objective.")
            plateau.step(score)

    @staticmethod
    def _end_reason(
        stage: TrainingStage, cursor: stage_state.StageState, record: EpochRecord
    ) -> str:
        """Return the stopping reason in priority order, or an empty string to continue."""
        # Do not call a user predicate when a built-in limit already ended the stage.
        if cursor.epoch >= stage.epochs:
            return "epoch_budget"
        if (
            stage.early_stopping_patience is not None
            and cursor.bad_epochs >= stage.early_stopping_patience
        ):
            return "early_stopping"
        if stage.stop_when is not None and stage.stop_when(record):
            return "stop_when"
        return ""

    def _run_stages(
        self,
        train_loader: Callable[[StageProgress], Iterable[BatchT]],
        *,
        observer_group: ObserverGroup,
        validation_loader: Callable[[StageProgress], Iterable[BatchT]] | None = None,
        resume: Path | None = None,
        init_checkpoint: Path | None = None,
        init_selection: RecoverySelection | None = None,
        allow_changed_future_stages: bool = False,
    ) -> RunResult:
        """Run the finite stages. The loader factories own data splitting and generation.

        Args:
            train_loader: Training loader factory.
            observer_group: Observers that the journal reports to.
            validation_loader: Validation loader factory, or ``None``.
            resume: Full recovery file, or run directory, to continue from.
            init_checkpoint: Recovery file with the state to load into stage 0.
            init_selection: Subset of state to load.
            allow_changed_future_stages: Allow a resume when later stages changed.

        Returns:
            The selected model, file and completed epoch records for this call.

        Raises:
            TypeError: If a loader factory is not callable.
            ValueError: If the inputs, a checkpoint or a stage transition fail validation.
        """
        # Check the inputs before any stage factory runs.
        require_bools(allow_changed_future_stages=allow_changed_future_stages)
        self._validate_best_checkpoint_actions()
        self._validate_recovery_selection(self.recovery, self.plan.stages)
        for name, factory in (
            ("train_loader", train_loader),
            ("validation_loader", validation_loader),
        ):
            if (factory is not None or name == "train_loader") and not callable(factory):
                raise TypeError(f"{name} must be a callable that returns a loader.")

        # Reject an impossible initial comparison before running stage factories or policies.
        if self.eval_on_start and resume is None and (
            validation_loader is None or callable(self.plan.stages[0].monitor)
        ):
            raise ValueError("Initial comparison requires validation loss or a named metric.")

        initial = self._check_init_checkpoint(init_checkpoint, init_selection, resume)

        # Record the score name for each stage. A resumed run must compare like scores.
        self._score_names = tuple(
            stage._score_name(validation_loader is not None) for stage in self.plan.stages
        )
        stage_digests = [stage_digest(stage) for stage in self.plan.stages]
        if resume is None:
            cursor = stage_state.StageState()
            plan_fork = False
        else:
            if resume.is_dir():
                resume = find_resume_checkpoint(resume)
            cursor, plan_fork = self._restore_resume_checkpoint(
                resume, stage_digests, allow_changed_future_stages=allow_changed_future_stages
            )

        # The journal writes the manifest of this attempt and reports every event to the
        # observers. From here on, a failure also closes the journal.
        journal = RunJournal(
            self.run_dir,
            {
                **self.manifest,
                "plan_contract": self.plan.version,
                "best_checkpoint_actions": self._serialize_best_actions(),
                "stages": [stage.name for stage in self.plan.stages],
                "stage_digests": stage_digests,
                "future_plan_fork": plan_fork,
                "resume": str(resume) if resume else None,
                "recovery": self.recovery.to_dict() if self.recovery is not None else None,
                "model_metadata": self.model_metadata.to_dict(),
                "score_names": list(self._score_names),
            },
            observer_group=observer_group,
            logger_params={
                **self.manifest,
                "plan_contract": self.plan.version,
                "stages": [stage.name for stage in self.plan.stages],
                **{
                    f"engine/{key}": value
                    for key, value in engine_config_values(self.engine.config).items()
                },
            },
        )
        history: list[EpochRecord] = []
        # Retain only the latest completed selection for interrupt handling.
        completed: tuple[Path, nn.Module, bool] | None = None
        try:
            for index in range(cursor.index, len(self.plan.stages)):
                stage = self.plan.stages[index]
                continuing = resume is not None
                select_best = self.load_best_model_at_end and (
                    stage.monitor is not None or validation_loader is not None
                )
                private_best = select_best or (
                    index + 1 < len(self.plan.stages)
                    and self.plan.stages[index + 1].start_from is StartCheckpoint.BEST
                )

                # Protect the restored selection from a new interruption before any
                # epoch in this attempt completes. Only a fresh stage runs its factories.
                if resume is not None:
                    if select_best and cursor.best_path is not None:
                        completed = (cursor.best_path, self.engine.model, True)
                    elif cursor.epoch:
                        completed = (resume, self.engine.model, False)
                else:
                    cursor = self._start_stage(
                        index,
                        stage,
                        stage_digests,
                        journal,
                        previous_best=cursor.best_path,
                        initial=initial,
                    )
                    initial = None

                journal.emit(
                    "stage_started",
                    {
                        "stage_index": index,
                        "stage_name": stage.name,
                        "resumed": continuing,
                        "transition_id": f"{self.plan.version}:{index}",
                    },
                )
                if self.eval_on_start and index == 0 and not continuing:
                    assert validation_loader is not None
                    self._evaluate_start(
                        stage,
                        cursor,
                        stage_digests,
                        validation_loader,
                        journal,
                        private_best=private_best,
                    )
                    if select_best and cursor.best_path is not None:
                        completed = (cursor.best_path, self.engine.model, True)

                # Commit the initialized state before announcing the transition. A resume
                # can recover this boundary even if the journal write is interrupted.
                initialized = self._save_boundary(
                    f"stage-{index}-initialized.pt", cursor, stage_digests, private=False
                )
                journal.emit(
                    "stage_transition_committed",
                    {
                        "stage_index": index,
                        "transition_key": cursor.transition_key,
                        "checkpoint": str(self.run_dir / "recovery" / initialized.name)
                        if self.recovery is not None
                        else None,
                    },
                )
                assert self._transition_source is not None
                # Keep the previous selection until this stage finishes an epoch.
                roots = [self._transition_source]
                # A following BEST stage can require the starting weights even
                # when the caller wants the last epoch for publication.
                if cursor.best_path is not None:
                    roots.append(cursor.best_path)
                if completed is not None:
                    roots.append(completed[0])
                self._prune_private_snapshots(roots)

                # A completed stage may be re-entered after an interrupted journal write.
                end_reason = "resumed_completed_stage"
                start_epoch = cursor.epoch
                while cursor.epoch < stage.epochs and not cursor.complete:
                    record = self._run_epoch(
                        stage,
                        cursor,
                        stage_digests[index],
                        train_loader,
                        validation_loader,
                        journal,
                    )
                    end_reason = self._end_reason(stage, cursor, record)
                    cursor.complete = bool(end_reason)

                    # Set the completed selection before reporting. An interrupt from an
                    # observer must preserve this epoch's successfully saved weights.
                    if record.improved:
                        self._save_best(cursor, stage_digests, private=private_best)
                    history.append(record)
                    completed = self._save_epoch(cursor, stage_digests, select_best)
                    journal.record_epoch(record)

                journal.emit(
                    "stage_finished",
                    {
                        "stage_index": index,
                        "epochs": cursor.epoch,
                        "best": cursor.best,
                        "reason": end_reason,
                    },
                )
                # A resume can start at the end of a stage. Only then is there no
                # last boundary from this attempt yet.
                if cursor.epoch == start_epoch:
                    cursor.complete = True
                    completed = self._save_epoch(cursor, stage_digests, select_best)
                resume = None

            # Publish exactly the weights that the returned model uses.
            assert completed is not None
            self.result = self._publish_model(
                *completed, history=history, status=RunStatus.COMPLETED
            )
            self._cleanup_snapshots()
            journal.close(RunStatus.COMPLETED)
        except BaseException as error:
            status = RunStatus.from_error(error)
            # A critical observer or snapshot cleanup can fail after publication.
            # Keep the selected model and make its reported status agree with the journal.
            if self.result is not None:
                self.result = replace(self.result, status=status)
            elif status is RunStatus.INTERRUPTED and completed is not None:
                try:
                    self.result = self._publish_model(*completed, history=history, status=status)
                except BaseException as secondary:
                    attach_cleanup_note(error, f"Saving selected model failed: {secondary!r}")
            self._cleanup_snapshots(error)
            journal.close(status, primary_error=error)
            raise
        return self.result
