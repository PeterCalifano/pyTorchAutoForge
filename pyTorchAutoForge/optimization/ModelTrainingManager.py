"""Configure supervised or custom training with the shared stage runner."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from functools import partial
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal, TypeAlias, cast
from uuid import uuid4

import torch
from torch import Tensor, nn, optim
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.optim.swa_utils import AveragedModel, update_bn

from pyTorchAutoForge.api.torch import LoadModel, SaveModel
from pyTorchAutoForge.datasets import DataloaderIndex
from pyTorchAutoForge.evaluation.metrics import (
    ClassificationAccuracy,
    RegressionMetrics,
)
from pyTorchAutoForge.monitoring import CompositeRunLogger, MlflowRunLogger, RunLogger
from pyTorchAutoForge.optimization.lossFunctionsClasses import LossOutput
from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    BestCheckpointAction,
    StartCheckpoint,
    EngineConfig,
    EpochRecord,
    EpochResult,
    MetricAccumulator,
    ObserverBinding,
    RecoverySelection,
    RunLoggerObserver,
    RunResult,
    RunStatus,
    StageProgress,
    Stateful,
    SupportsStep,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
)
from pyTorchAutoForge.optimization.training._detail.phase_state import step_modules
from pyTorchAutoForge.optimization.training._detail.argument_checks import (
    require_positive_ints,
    require_bools,
    require_nonnegative_floats,
)
from pyTorchAutoForge.optimization.training.loss_terms import classification_metric_settings
from pyTorchAutoForge.optimization.training_console import ConsoleMode, TrainingConsole
from pyTorchAutoForge.utils import ComputeModelParamsStorageSize

if TYPE_CHECKING:
    from optuna.trial import Trial

# A custom step defines its batch and state types. The manager passes them through.
_Batches: TypeAlias = Iterable[Any]
_LoaderFactory: TypeAlias = Callable[[StageProgress], _Batches]


class TaskType(Enum):
    """Select metrics for the prediction problem, independently of its losses."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    SEGMENTATION = "segmentation"
    CUSTOM = "custom"


class OptimizerType(Enum):
    """Optimizer choices accepted by the dictionary and YAML readers."""

    SGD = 0
    ADAM = 1
    ADAMW = 2


_Optimizer: TypeAlias = optim.Optimizer | type[optim.Optimizer] | OptimizerType
_OPTIMIZERS: dict[OptimizerType, type[optim.Optimizer]] = {
    OptimizerType.SGD: optim.SGD,
    OptimizerType.ADAM: optim.Adam,
    OptimizerType.ADAMW: optim.AdamW,
}


class TrialMetric(Enum):
    """Select and report one objective for a live Optuna trial.

    MEAN_TRAIN_VALIDATION_LOSS gives equal weight to the training and validation epoch means.
    """

    MEAN_TRAIN_VALIDATION_LOSS = "mean_train_validation_loss"
    VALIDATION_LOSS = "validation_loss"
    ACCURACY = "accuracy"


@dataclass
class ReduceLROnPlateauConfig:
    """Settings for the optional PyTorch ReduceLROnPlateau scheduler."""

    patience: int = (
        25  # Number of epochs to wait before reducing learning rate
    )
    factor: float = 0.2
    threshold: float = 1e-3
    threshold_mode: Literal["rel", "abs"] = "rel"
    min_lr: float = 1e-8
    cooldown: int = 5

    def to_scheduler_kwargs(self) -> dict[str, Any]:
        """Translate the existing settings to PyTorch constructor arguments."""
        return {
            "factor": self.factor,
            "patience": self.patience,
            "cooldown": self.cooldown,
            "min_lr": self.min_lr,
            "threshold": self.threshold,
            "threshold_mode": self.threshold_mode,
        }


@dataclass(kw_only=True)
class ModelTrainingManagerConfig:
    """Supply the training settings once, from Python, a mapping or a YAML file.

    Use ``epochs`` for one stage, or ``plan`` for an ordered set of stages.
    YAML uses a list under ``stages``. Models, callbacks, loaders and optimizers
    with live state are supplied by Python callers.

    Attributes:
        tasktype: Prediction problem, or ``TaskType.CUSTOM`` for a custom step.
        batch_size: Training batch size requested from the loader factory.
        plan: Stage settings including trainable parameters and epoch policies.
        target_scale: Divisors that convert raw targets to training units.
        warm_start: Model weights for a fresh run, distinct from a resume.
        checkpoint_dir: Parent of the unique directory created for each run.
        gradient_accumulation_steps: Batches whose gradients one optimizer step averages.
        accumulation_strategy: When accumulated batches call backward. ``None`` calls
            backward after each batch for a supervised loss without augmentation,
            with counts taken from the targets, and keeps the graphs otherwise. A
            loss that returns ``lossCount`` needs ``AccumulationStrategy.RETAIN_GRAPHS``.
        prompt_on_interrupt: Ask whether to stop when the user presses Ctrl+C.
        log_every_n_steps: In plain console output, print a line every N successful
            optimizer updates. Zero prints none.
        console: What the run prints. ``ConsoleMode.AUTO`` shows progress bars on an
            interactive terminal and plain lines in a log file or a worker thread.
        trial_metric: Minimize a loss or maximize classification accuracy. Omit
            this when a live trial should use the plan's explicit selection score.
    """

    tasktype: TaskType
    batch_size: int | None = None
    augmentation: nn.Module | None = None
    augmentation_stages: tuple[str, ...] | None = None
    augment_validation: bool = False
    augmentation_grad_enabled: bool = False
    epochs: int | None = None
    plan: TrainingPlan | None = None
    load_best_model_at_end: bool = True
    enable_early_pruning: bool = False
    pruning_patience: int = 50
    gradient_accumulation_steps: int | None = None
    accumulation_strategy: AccumulationStrategy | None = None
    prompt_on_interrupt: bool = False
    example_eval_size: int = 256
    log_every_n_steps: int = 0
    console: ConsoleMode = ConsoleMode.AUTO

    # Keep the optional plateau reduction independent of ordinary scheduling.
    enable_lr_reduction_on_plateau: bool = False
    lr_reduction_plateau_config: ReduceLROnPlateauConfig = field(
        default_factory=ReduceLROnPlateauConfig
    )
    lr_scheduler: LRScheduler | ReduceLROnPlateau | None = None
    learning_rate: float = 1e-4
    momentum: float = 0.75
    optimizer: _Optimizer = optim.Adam
    max_grad_norm: float | None = None
    swa_start_epoch: int | None = None

    # Use one directory and one run ID per attempt, including parallel Optuna trials.
    mlflow_logging: bool = True
    mlflow_experiment_name: str | None = None
    mlflow_tracking_uri: str | None = None
    eval_example: bool = False
    target_scale: Tensor | None = None
    checkpoint_dir: str | Path = "./checkpoints"
    model_name: str = "trained_model"
    warm_start: str | Path | None = None
    warm_start_strict: bool = True
    device: torch.device | str | None = None
    amp: bool | None = None
    optuna_trial: Trial | None = None
    trial_metric: TrialMetric | None = None

    def __post_init__(self) -> None:
        """Reject conflicting budgets, policies and scheduler settings before setup."""
        if not isinstance(self.tasktype, TaskType) or (
            self.trial_metric is not None and not isinstance(self.trial_metric, TrialMetric)
        ):
            raise TypeError("Use TaskType and TrialMetric members in a Python configuration.")
        if self.accumulation_strategy is not None and not isinstance(
            self.accumulation_strategy, AccumulationStrategy
        ):
            raise TypeError("Use an AccumulationStrategy member for accumulation_strategy.")
        if not isinstance(self.console, ConsoleMode):
            raise TypeError("Use a ConsoleMode member for console.")
        if self.tasktype is TaskType.REGRESSION and self.trial_metric is TrialMetric.ACCURACY:
            raise ValueError("Regression has no classification accuracy. Choose a loss metric.")

        # Keep YAML and direct construction consistent. A string such as "false"
        # would otherwise enable tracking or change how the best model is chosen.
        require_bools(
            mlflow_logging=self.mlflow_logging,
            eval_example=self.eval_example,
            load_best_model_at_end=self.load_best_model_at_end,
            warm_start_strict=self.warm_start_strict,
            augment_validation=self.augment_validation,
            augmentation_grad_enabled=self.augmentation_grad_enabled,
            enable_early_pruning=self.enable_early_pruning,
            enable_lr_reduction_on_plateau=self.enable_lr_reduction_on_plateau,
            prompt_on_interrupt=self.prompt_on_interrupt,
        )
        if self.amp is not None:
            require_bools(amp=self.amp)
        if self.gradient_accumulation_steps is not None:
            require_positive_ints(gradient_accumulation_steps=self.gradient_accumulation_steps)
        require_nonnegative_floats(learning_rate=self.learning_rate, momentum=self.momentum)

        # A serialized list of stages belongs under stages, never the live plan field.
        if self.plan is not None and not isinstance(self.plan, TrainingPlan):
            raise TypeError("Use TrainingPlan for plan or a list of mappings under stages.")
        if self.plan is not None and self.epochs is not None:
            raise ValueError("Choose epochs or a plan with stages, not both.")
        if self.plan is None and self.epochs is None:
            self.epochs = 100
        if self.epochs is not None:
            require_positive_ints(epochs=self.epochs)
        if self.batch_size is not None:
            require_positive_ints(batch_size=self.batch_size)
        if self.enable_early_pruning:
            require_positive_ints(pruning_patience=self.pruning_patience)
        if self.eval_example:
            require_positive_ints(example_eval_size=self.example_eval_size)
        if self.augmentation_stages is not None and (
            not isinstance(self.augmentation_stages, (tuple, list))
            or not all(isinstance(name_, str) and name_.strip() for name_ in self.augmentation_stages)
        ):
            raise ValueError("augmentation_stages requires a list or tuple of stage names.")
        if not isinstance(self.lr_reduction_plateau_config, ReduceLROnPlateauConfig):
            raise TypeError("lr_reduction_plateau_config requires ReduceLROnPlateauConfig.")
        if (
            not isinstance(self.model_name, str)
            or not self.model_name.strip()
            or self.model_name in {".", ".."}
            or Path(self.model_name).name != self.model_name
        ):
            raise ValueError("model_name must be a nonempty file name without directories.")
        if type(self.log_every_n_steps) is not int or self.log_every_n_steps < 0:
            raise ValueError("log_every_n_steps must be a nonnegative integer.")
        if self.swa_start_epoch is not None and (
            type(self.swa_start_epoch) is not int or self.swa_start_epoch < 0
        ):
            raise ValueError("swa_start_epoch must be a zero-based epoch index.")
        if self.swa_start_epoch is not None:
            budget_ = (
                sum(stage_.epochs for stage_ in self.plan.stages)
                if self.plan is not None else self.epochs
            )
            if budget_ is None or self.swa_start_epoch >= budget_:
                raise ValueError("swa_start_epoch must be within the plan's zero-based epoch budget.")
        if self.enable_lr_reduction_on_plateau and isinstance(self.lr_scheduler, ReduceLROnPlateau):
            raise ValueError("Choose one plateau scheduler.")

        # A typed first stage already specifies the initial update. Never drop
        # a conflicting manager option or move weights to a different device.
        first_ = self.plan.stages[0].engine_config if self.plan is not None else None
        if first_ is not None:
            for name_, value_, stage_value_ in (
                ("amp", self.amp, first_.amp),
                ("gradient_accumulation_steps", self.gradient_accumulation_steps, first_.gradient_accumulation_steps),
                ("accumulation_strategy", self.accumulation_strategy, first_.accumulation_strategy),
                ("max_grad_norm", self.max_grad_norm, first_.max_grad_norm),
            ):
                # Python compares True equal to 1. Never accept it as an update count.
                if value_ is not None and (
                    isinstance(value_, bool) != isinstance(stage_value_, bool)
                    or value_ != stage_value_
                ):
                    raise ValueError(f"{name_} conflicts with the first stage's EngineConfig.")

        # Probe accelerators only when neither the caller nor the plan selected a device.
        if self.device is None and self.plan is not None:
            self.device = next(
                (s_.engine_config.device for s_ in self.plan.stages if s_.engine_config is not None), None
            )
        if self.device is None:
            from pyTorchAutoForge.utils import GetDeviceMulti

            self.device = GetDeviceMulti(expected_max_vram_gb=2.0)
        if self.plan is not None:
            for stage_ in self.plan.stages:
                if stage_.engine_config and torch.device(stage_.engine_config.device) != torch.device(self.device):
                    raise ValueError(
                        f"Stage {stage_.name!r} specifies device {stage_.engine_config.device}. "
                        f"Use the same device as the manager ({self.device}) in every stage."
                    )

    def get_config_dict(self) -> dict[str, object]:
        """Return loggable settings without traversing live modules or trial storage."""
        settings_: dict[str, object] = {}
        for item_ in fields(self):
            value_ = getattr(self, item_.name)
            if value_ is None or item_.name in {"optuna_trial", "plan", "mlflow_tracking_uri"}:
                continue
            if isinstance(value_, Tensor):
                value_ = value_.detach().cpu().tolist()
            elif isinstance(value_, Enum):
                value_ = value_.name
            elif isinstance(value_, type):
                value_ = value_.__name__
            elif isinstance(value_, (nn.Module, optim.Optimizer, LRScheduler, ReduceLROnPlateau)):
                value_ = type(value_).__name__
            settings_[item_.name] = value_
        if self.optuna_trial is not None:
            settings_["optuna_trial_ID"] = self.optuna_trial.number
            settings_["optuna"] = self.optuna_trial.params
        return settings_

    @classmethod
    def load_from_yaml(
        cls, yaml_file: str | Path | IO[str], *, num_epochs: int | None = None
    ) -> ModelTrainingManagerConfig:
        """Read a YAML mapping using the dictionary reader.

        Args:
            yaml_file: Local file path or open text stream.
            num_epochs: Explicit CLI override for a single stage.

        Returns:
            A configuration with typed stage and optimizer settings.
        """
        import yaml

        if isinstance(yaml_file, (str, Path)):
            with Path(yaml_file).open(encoding="utf-8") as file_:
                settings_ = yaml.safe_load(file_)
        else:
            settings_ = yaml.safe_load(yaml_file)
        return cls.load_from_dict(settings_, num_epochs=num_epochs)

    @classmethod
    def load_from_dict(
        cls, config_dict: Mapping[str, Any], *, num_epochs: int | None = None
    ) -> ModelTrainingManagerConfig:
        """Decode serialized choices without deep-copying objects supplied by Python.

        Args:
            config_dict: Configuration fields and optionally a list of stage mappings.
            num_epochs: Override the budget of a single stage.

        Returns:
            A configuration with the original optimizer, trial and module instances.

        Raises:
            ValueError: A field is unknown or required settings are missing.
        """
        if not isinstance(config_dict, Mapping) or "tasktype" not in config_dict:
            raise ValueError("Training configuration must be a mapping with tasktype.")
        values_ = dict(config_dict)
        values_["tasktype"] = TaskType(values_["tasktype"])
        if values_.get("trial_metric") is not None:
            values_["trial_metric"] = TrialMetric(values_["trial_metric"])
        if values_.get("accumulation_strategy") is not None:
            values_["accumulation_strategy"] = AccumulationStrategy(values_["accumulation_strategy"])
        if values_.get("console") is not None:
            values_["console"] = ConsoleMode(values_["console"])
        optimizer_ = values_.get("optimizer")
        if isinstance(optimizer_, str):
            try:
                values_["optimizer"] = OptimizerType[optimizer_.upper()]
            except KeyError as error_:
                raise ValueError(
                    f"Unknown optimizer {optimizer_!r}. Use SGD, Adam or AdamW."
                ) from error_
        plateau_ = values_.get("lr_reduction_plateau_config")
        if isinstance(plateau_, Mapping):
            values_["lr_reduction_plateau_config"] = ReduceLROnPlateauConfig(**plateau_)
        if values_.get("target_scale") is not None:
            values_["target_scale"] = torch.as_tensor(values_["target_scale"])

        # Keep transforms and factories in Python. A file can only declare data.
        if "stages" in values_:
            if "plan" in values_ or "epochs" in values_:
                raise ValueError("Use stages without a second plan or epochs.")
            rows_ = values_.pop("stages")
            if not isinstance(rows_, list) or not rows_:
                raise ValueError("stages must be a nonempty list.")
            stages_ = tuple(_Read_stage(row_) for row_ in rows_)
            values_["plan"] = TrainingPlan(values_.pop("version", "supervised"), stages_)

        # Preserve stage names as complete strings, including for a one-stage transform.
        if (names_ := values_.get("augmentation_stages")) is not None:
            if not isinstance(names_, (tuple, list)) or not all(
                isinstance(name_, str) for name_ in names_
            ):
                raise ValueError("augmentation_stages requires a list of stage names.")
            values_["augmentation_stages"] = tuple(names_)

        # A single CLI count cannot specify how to distribute epochs across stages.
        if num_epochs is not None:
            plan_ = values_.get("plan")
            if plan_ is None:
                values_["epochs"] = num_epochs
            elif isinstance(plan_, TrainingPlan) and len(plan_.stages) == 1:
                stage_ = replace(plan_.stages[0], epochs=num_epochs)
                values_["plan"] = replace(plan_, stages=(stage_,))
            else:
                raise ValueError("--num_epochs can only override a single stage.")
        unknown_ = values_.keys() - {item_.name for item_ in fields(cls)}
        if unknown_:
            raise ValueError(f"Unknown training settings {sorted(unknown_)}.")
        return cls(**values_)


def _Read_stage(settings: Mapping[str, Any]) -> TrainingStage:
    """Decode a declarative subset of TrainingStage without importing executable code."""
    allowed_ = {
        "name",
        "epochs",
        "max_batches",
        "max_validation_batches",
        "monitor",
        "learning_rate",
        "batch_size",
        "start_from",
        "minimize",
        "early_stopping_patience",
        "version",
    }
    if not isinstance(settings, Mapping) or not {"name", "epochs"}.issubset(settings):
        raise ValueError("Each stage must specify a name and epochs.")
    unknown_ = settings.keys() - allowed_
    if unknown_:
        raise ValueError(
            f"Unknown stage settings {sorted(unknown_)}. Use a typed plan for callbacks."
        )
    values_ = dict(settings)
    if "start_from" in values_:
        values_["start_from"] = StartCheckpoint(values_["start_from"])
    return TrainingStage(**values_)


def _Mean_loss(train: EpochResult, validation: EpochResult | None) -> float | None:
    """Give the two epoch means equal weight for selection and pruning."""
    if validation is None or train.loss is None or validation.loss is None:
        return None
    return (train.loss + validation.loss) / 2


def _Trial_stages(
    stages: tuple[TrainingStage, ...], trial: Trial, metric: TrialMetric | None
) -> tuple[TrainingStage, ...]:
    """Resolve the single score shared by a study, its pruner and its checkpoints.

    Args:
        stages: Plan supplied by the caller or constructed from flat settings.
        trial: Live Optuna trial.
        metric: Explicit objective, or None to follow the plan's score.

    Returns:
        Stages whose scores match the study direction.

    Raises:
        ValueError: If the requested scores or directions disagree.
    """
    # Optuna does not implement report() or should_prune() for multiple objectives.
    directions_ = trial.study.directions
    if len(directions_) != 1:
        raise ValueError(
            "Optuna trial reporting needs a single objective. For multiple objectives "
            "omit optuna_trial and return the values from the study objective."
        )
    minimize_ = directions_[0].name == "MINIMIZE"

    # Preserve the manager's mean-loss objective when no score has been declared.
    if metric is None and all(s_.monitor is None for s_ in stages):
        metric = TrialMetric.MEAN_TRAIN_VALIDATION_LOSS
    if metric is None:
        first_ = stages[0].monitor
        if any(s_.monitor != first_ or s_.minimize != minimize_ for s_ in stages):
            raise ValueError("Use the same selection score and study direction in every trial stage.")
        return stages

    # A caller's explicit stage score must never be silently replaced by the trial.
    accuracy_ = metric is TrialMetric.ACCURACY
    if accuracy_ == minimize_:
        direction_ = "maximize" if accuracy_ else "minimize"
        raise ValueError(f"Optuna must {direction_} {metric.value}. Check the study direction.")
    score_: str | Callable[[EpochResult, EpochResult | None], float | None] | None = None
    if accuracy_:
        score_ = "accuracy"
    elif metric is TrialMetric.MEAN_TRAIN_VALIDATION_LOSS:
        score_ = _Mean_loss
    for stage_ in stages:
        if stage_.monitor is not None and (
            stage_.monitor != score_ or stage_.minimize != minimize_
        ):
            raise ValueError(
                f"Stage {stage_.name!r} conflicts with trial_metric={metric.value!r}. "
                "Omit trial_metric to use the plan's score."
            )
    return tuple(replace(s_, monitor=score_, minimize=minimize_) for s_ in stages)


class _PruneTrial(BaseException):
    """Stop the runner as interrupted and let the manager signal Optuna."""


class _ProgressObserver:
    """Report stage settings and completed epochs to the console, the logger and the trial."""

    def __init__(
        self,
        config: ModelTrainingManagerConfig,
        logger: MlflowRunLogger | None,
        save_average: Callable[[], None] | None,
        log_stage: Callable[[int], None] | None,
        console: TrainingConsole,
        show_stage: Callable[[int], None],
    ) -> None:
        self.config = config
        self.logger = logger
        self._save_swa_model = save_average
        self._log_stage = log_stage
        self._console = console
        self._show_stage = show_stage

    def emit(self, event: Mapping[str, object]) -> None:
        """Link the trial to its run and report the same score that the study optimizes."""
        trial_ = self.config.optuna_trial
        if event["kind"] == "run_started" and trial_ is not None and self.logger is not None:
            trial_.set_user_attr("mlflow_name", self.config.model_name)
            trial_.set_user_attr("mlflow_ID", self.logger.run_id)

        # A stage can replace the model and optimizer before its first training batch.
        if event["kind"] == "stage_started":
            index_ = cast(Mapping[str, int], event["payload"])["stage_index"]
            self._show_stage(index_)
            if self._log_stage is not None:
                self._log_stage(index_)
        if event["kind"] != "epoch_finished":
            return

        # The journal has already converted missing and nonfinite scores to None.
        data_ = cast(Mapping[str, Any], event["payload"])
        self._console.finish_epoch(data_)
        self._report_trial(data_)

    def _report_trial(self, data: Mapping[str, Any]) -> None:
        """Give Optuna the value used for model selection at this epoch."""
        trial_ = self.config.optuna_trial
        if trial_ is None:
            return

        # Optuna steps start at zero. Never substitute zero for an unavailable score.
        value_ = data["score"]
        if value_ is None:
            raise ValueError("No selection score available to report to Optuna.")
        trial_.report(float(value_), step=data["global_epoch"] - 1)
        if trial_.should_prune():
            raise _PruneTrial

    def close(self, status: RunStatus) -> None:
        """Finish averaging before loggers report success to the study."""
        if status is RunStatus.COMPLETED and self._save_swa_model is not None:
            self._save_swa_model()


class ModelTrainingManager:
    """Configure one training run without maintaining a second set of training state.

    The manager resolves configuration, devices, loaders and run loggers. The runner
    handles stages, selection and recovery. The engine executes every phase.

    Attributes:
        config: Settings supplied by the caller.
        runner: The stage runner used by ``fit``.
        result: Run history and selected weights, once available.
        swa_model: Optional PyTorch stochastic weight average after completed epochs.
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: Callable[[Tensor, Tensor], LossOutput] | None,
        config: ModelTrainingManagerConfig | Mapping[str, Any] | str | Path,
        optimizer: _Optimizer | None = None,
        dataloader_index: DataloaderIndex | None = None,
        params_to_log: Mapping[str, object] | None = None,
        *,
        training_step: SupportsStep[Any, Any] | None = None,
        metrics: MetricAccumulator[Any] | None = None,
        auxiliary_modules: Mapping[str, nn.Module] | None = None,
        run_logger: RunLogger | None = None,
        recovery: RecoverySelection | None = None,
        components: Mapping[str, Stateful] | None = None,
        best_checkpoint_actions: Mapping[str, BestCheckpointAction] | None = None,
        swa_bn_loader: _Batches | None = None,
    ) -> None:
        """Bind the model and build the same engine used by custom step callers.

        Args:
            model: Constructed model. A checkpoint supplies weights only.
            loss_fn: Mean loss for paired batches. Pass None with a custom step.
            config: Settings, mapping or YAML path.
            optimizer: Override the configured optimizer, preserving an instance in place.
            dataloader_index: Existing training and validation loaders.
            params_to_log: Additional run parameters, including nested mappings.
            training_step: Custom step that controls its forward pass, targets and losses.
            metrics: Optional accumulator for the whole training or validation phase.
            auxiliary_modules: Trainable losses, teachers or other registered modules.
            run_logger: Additional run logger, for example TensorBoard.
            recovery: Components to persist in addition to the selected weights.
            components: Caller state needed at an epoch boundary.
            best_checkpoint_actions: What to restore on a BEST transition.
            swa_bn_loader: Separate input batches for PyTorch BatchNorm recalibration.

        Raises:
            ValueError: If the settings disagree or the optimizer targets another model.
        """
        # Keep live Python objects intact across every configuration entry point.
        if isinstance(config, (str, Path)):
            config = ModelTrainingManagerConfig.load_from_yaml(config)
        elif isinstance(config, Mapping):
            config = ModelTrainingManagerConfig.load_from_dict(config)
        self.config = config
        self._params = dict(params_to_log or {})
        self._run_logger = run_logger
        self._loaders: DataloaderIndex | None = None
        if dataloader_index is not None:
            self.set_dataloaders(dataloader_index)
        if not isinstance(model, nn.Module):
            raise ValueError("Construct a model before loading weights or starting training.")
        if config.warm_start is not None:
            if config.plan is not None and config.plan.stages[0].warm_start is not None:
                raise ValueError("Choose warm_start or the first stage's warm_start.")
            LoadModel(model, config.warm_start, strict=config.warm_start_strict)
        device_ = torch.device(str(config.device))
        model.to(device_)

        # Configure a single step and reuse its criterion for prediction metrics.
        step_, metrics_ = self._build_training_step(loss_fn, training_step, metrics)

        # Register learned losses before building the optimizer. Never reconstruct
        # an optimizer that already contains momentum or distinct parameter groups.
        modules_ = step_modules(step_, auxiliary_modules, device=device_)
        optimizer_ = self._build_optimizer(
            model, modules_, optimizer if optimizer is not None else config.optimizer
        )
        plan_ = self._build_plan(optimizer_)

        # Give an explicit first-stage configuration precedence over manager settings.
        engine_config_ = plan_.stages[0].engine_config
        if engine_config_ is None:
            engine_config_ = self._default_engine_config(step_, device_)

        # The console follows each batch for its progress bar, which only AUTO and LIVE
        # can show, and each update for the counter of log_every_n_steps.
        self._console = TrainingConsole(config.console, log_every_n_steps=config.log_every_n_steps)
        self._loss_name = _Loss_name(loss_fn, step_)
        shows_bar_ = config.console in (ConsoleMode.AUTO, ConsoleMode.LIVE)

        # Bind the driver to the same step for training and evaluation.
        engine_ = TrainingEngine(
            model,
            optimizer_,
            step_,
            engine_config_,
            metrics=metrics_,
            auxiliary_modules=modules_,
            on_step_end=self._console.on_step_end if config.log_every_n_steps else None,
            on_batch_end=self._console.on_batch_end if shows_bar_ else None,
        )

        # Add the optional weight average without changing caller-supplied dictionaries.
        state_ = dict(components or {})
        actions_ = dict(best_checkpoint_actions or {})
        self._swa_bn_loader = swa_bn_loader
        self.swa_model: AveragedModel | None = self._register_swa(model, plan_, state_, actions_)

        # Isolate each attempt so no trial overwrites a different trial's files.
        run_dir_ = Path(config.checkpoint_dir) / f"{config.model_name}-{uuid4().hex}"
        self.runner = TrainingPlanRunner(
            engine_,
            plan_,
            run_dir=run_dir_,
            recovery=recovery,
            components=state_,
            best_checkpoint_actions=actions_,
            load_best_model_at_end=config.load_best_model_at_end,
            # A custom score can depend on training metrics unavailable at epoch zero.
            eval_on_start=(
                config.load_best_model_at_end
                and config.warm_start is not None
                and not callable(plan_.stages[0].monitor)
            ),
            on_epoch_end=self._update_swa_model if self.swa_model is not None else None,
        )

    @property
    def result(self) -> RunResult | None:
        """Return the runner's history and selection after a completed boundary."""
        return self.runner.result

    @property
    def optimizer(self) -> optim.Optimizer:
        """Return the live optimizer, including any explicit stage reset."""
        return self.runner.engine.optimizer

    @property
    def model(self) -> nn.Module:
        """Return the last training model paired with the current optimizer."""
        return self.runner.engine.model

    @property
    def training_step(self) -> SupportsStep[Any, Any]:
        """Return the step used for prediction and losses in the current stage."""
        return self.runner.engine.training_step

    def _build_training_step(
        self,
        loss_fn: Callable[[Tensor, Tensor], LossOutput] | None,
        training_step: SupportsStep[Any, Any] | None,
        metrics: MetricAccumulator[Any] | None,
    ) -> tuple[SupportsStep[Any, Any], MetricAccumulator[Any] | None]:
        """Resolve the loss, transforms and metrics for a single training step."""
        config_ = self.config

        # Treat the manager's paired interface as one configuration of TrainingStep.
        if training_step is None:
            if loss_fn is None:
                raise ValueError("Pass a mean loss function or a training step.")

            training_step = TrainingStep.paired(
                loss_fn,
                augmentation=config_.augmentation,
                augment_validation=config_.augment_validation,
                augmentation_grad_enabled=config_.augmentation_grad_enabled,
                augmentation_stages=config_.augmentation_stages,
                target_scale=config_.target_scale,
            )

        # Refuse a second criterion or conflicting transforms on a supplied step.
        elif (
            loss_fn is not None
            or config_.augmentation is not None
            or config_.target_scale is not None
            or config_.augmentation_stages is not None
            or config_.augment_validation
            or config_.augmentation_grad_enabled
        ):
            raise ValueError("A custom step must handle its own loss, transforms and target units.")

        # Use the paired criterion for accuracy even when the caller adds other signals.
        if metrics is None and isinstance(training_step, TrainingStep):
            criterion_ = training_step.paired_loss
            if config_.tasktype in (TaskType.CLASSIFICATION, TaskType.SEGMENTATION):
                if criterion_ is not None:
                    ignore_index_, threshold_ = classification_metric_settings(criterion_.loss_fn)
                    metrics = ClassificationAccuracy(
                        ignore_index=ignore_index_, threshold=threshold_
                    )

            # Express sampled regression errors in the same units as the original labels.
            elif config_.eval_example and training_step.paired_batch is not None:
                metrics = RegressionMetrics(
                    target_scale=training_step.target_scale,
                    max_samples=config_.example_eval_size,
                )

        # A custom step can supply its own accuracy, but the manager cannot infer
        # classes from an arbitrary output structure.
        if (
            config_.trial_metric is TrialMetric.ACCURACY
            and (config_.plan is None or config_.optuna_trial is not None)
            and metrics is None
        ):
            raise ValueError("Provide a validation metric that reports accuracy.")

        return training_step, metrics

    def _default_engine_config(
        self, training_step: SupportsStep[Any, Any], device: torch.device
    ) -> EngineConfig:
        """Use the manager settings when the first stage supplies no engine configuration."""
        steps_ = self.config.gradient_accumulation_steps
        if steps_ is None:
            steps_ = 1

        # Release each graph early only for means that can use the original targets.
        # A loss that reports lossCount after the forward pass needs RETAIN_GRAPHS.
        strategy_ = self.config.accumulation_strategy
        if strategy_ is None:
            strategy_ = AccumulationStrategy.RETAIN_GRAPHS
            can_precount_ = (
                isinstance(training_step, TrainingStep) and training_step.can_count_before_forward
            )
            if steps_ > 1 and can_precount_:
                strategy_ = AccumulationStrategy.BACKWARD_PER_MICROBATCH

        return EngineConfig(
            device=str(device),
            amp=self.config.amp or False,
            amp_dtype=torch.bfloat16 if device.type == "cpu" else torch.float16,
            gradient_accumulation_steps=steps_,
            accumulation_strategy=strategy_,
            max_grad_norm=self.config.max_grad_norm,
        )

    def _register_swa(
        self,
        model: nn.Module,
        plan: TrainingPlan,
        state: dict[str, Stateful],
        actions: dict[str, BestCheckpointAction],
    ) -> AveragedModel | None:
        """Register the weight average for both recovery and best-model transitions."""
        if self.config.swa_start_epoch is None:
            return None

        # Keep the same parameter layout and never replay online training data for BatchNorm.
        if any(stage_.model_transform for stage_ in plan.stages):
            raise ValueError("Stochastic weight averaging requires the same model graph.")
        if self._swa_bn_loader is None and any(
            isinstance(layer_, nn.modules.batchnorm._BatchNorm) and layer_.track_running_stats
            for layer_ in model.modules()
        ):
            raise ValueError("Provide swa_bn_loader to recalibrate BatchNorm after averaging.")

        # Restore the average together with the parameters it summarizes.
        if "swa" in state:
            raise ValueError("The component name 'swa' is already in use.")
        average_ = AveragedModel(model)
        state["swa"] = average_
        actions["swa"] = BestCheckpointAction.RESTORE
        return average_

    def _build_optimizer(
        self,
        model: nn.Module,
        modules: Mapping[str, nn.Module],
        specification: _Optimizer,
    ) -> optim.Optimizer:
        """Build one optimizer over the model and trainable auxiliary parameters."""
        if isinstance(specification, optim.Optimizer):
            return specification
        if isinstance(specification, OptimizerType):
            specification = _OPTIMIZERS[specification]
        if not isinstance(specification, type) or not issubclass(specification, optim.Optimizer):
            raise ValueError("Provide an optimizer instance, optimizer class or optimizer name.")

        # Some modules share parameters. Give a parameter to the optimizer only once.
        parameters_ = list(
            dict.fromkeys(
                parameter_
                for module_ in (model, *modules.values())
                for parameter_ in module_.parameters()
                if parameter_.requires_grad
            )
        )

        # A frozen starting model still needs parameter identities in the initial
        # snapshot. The first stage rebuilds the optimizer after unfreezing its layers.
        plan_ = self.config.plan
        if not parameters_ and plan_ is not None and plan_.stages[0].reset_optimizer:
            parameters_ = list(model.parameters())
        if not parameters_:
            raise ValueError("Unfreeze parameters or supply a first stage that trains a layer.")
        if specification is optim.SGD:
            return optim.SGD(
                parameters_,
                lr=self.config.learning_rate,
                momentum=self.config.momentum,
            )
        # Concrete optimizers accept a learning rate. The abstract Optimizer base
        # only declares a defaults dictionary, so narrow the constructor here.
        constructor_ = cast(Callable[..., optim.Optimizer], specification)
        return constructor_(parameters_, lr=self.config.learning_rate)

    def _build_scheduler(
        self, optimizer: optim.Optimizer, *, minimize: bool
    ) -> LRScheduler | ReduceLROnPlateau | tuple[LRScheduler, ReduceLROnPlateau]:
        """Configure the stage scheduler without taking any learning-rate steps."""
        schedule_ = self.config.lr_scheduler
        if self.config.enable_lr_reduction_on_plateau:
            settings_ = self.config.lr_reduction_plateau_config.to_scheduler_kwargs()
            # A rise in accuracy and a drop in loss are both improvements.
            plateau_ = ReduceLROnPlateau(optimizer, mode="min" if minimize else "max", **settings_)
            return plateau_ if schedule_ is None else (schedule_, plateau_)
        if schedule_ is None:
            raise ValueError("No learning-rate schedule was configured.")
        return schedule_

    def _build_plan(self, optimizer: optim.Optimizer) -> TrainingPlan:
        """Map flat settings to one stage or use the supplied stage declarations."""
        config_ = self.config
        if config_.plan is None:
            assert config_.epochs is not None
            # Honor explicit accuracy selection outside a study too.
            accuracy_ = config_.optuna_trial is None and config_.trial_metric is TrialMetric.ACCURACY
            stage_ = TrainingStage(
                "train", config_.epochs,
                monitor="accuracy" if accuracy_ else None,
                minimize=not accuracy_,
            )
            plan_ = TrainingPlan("supervised", (stage_,))
        else:
            plan_ = config_.plan
        if config_.optuna_trial is not None:
            trial_stages_ = _Trial_stages(plan_.stages, config_.optuna_trial, config_.trial_metric)
            plan_ = replace(plan_, stages=trial_stages_)
        if config_.augmentation_stages is not None:
            names_ = {stage_.name for stage_ in plan_.stages}
            if set(config_.augmentation_stages) - names_:
                raise ValueError("augmentation_stages contains an unknown stage name.")

        # A scheduler supplied by the caller is already bound to its optimizer.
        scheduler_ = config_.lr_scheduler
        if scheduler_ is not None and scheduler_.optimizer is not optimizer:
            raise ValueError(
                "To use lr_scheduler, pass an optimizer instance and build the scheduler on it."
            )
        scheduled_ = scheduler_ is not None or config_.enable_lr_reduction_on_plateau
        # The same plateau schedule cannot minimize one stage and maximize another.
        if config_.enable_lr_reduction_on_plateau or isinstance(scheduler_, ReduceLROnPlateau):
            if any(s_.minimize != plan_.stages[0].minimize for s_ in plan_.stages[1:]):
                raise ValueError(
                    "A carried plateau scheduler needs the same direction in every stage. "
                    "Use a scheduler_factory for each change of direction."
                )
        stages_: list[TrainingStage] = []
        for index_, stage_ in enumerate(plan_.stages):
            if scheduled_ and (stage_.scheduler_factory is not None or stage_.reset_optimizer):
                raise ValueError(
                    "Remove the manager's schedule when using a stage scheduler_factory "
                    "or resetting the optimizer. Build each schedule on its stage optimizer."
                )
            patience_ = stage_.early_stopping_patience
            if patience_ is None and config_.enable_early_pruning:
                patience_ = config_.pruning_patience
            stages_.append(
                replace(
                    stage_,
                    batch_size=stage_.batch_size
                    if stage_.batch_size is not None
                    else config_.batch_size,
                    early_stopping_patience=patience_,
                    scheduler_factory=partial(self._build_scheduler, minimize=stage_.minimize)
                    if scheduled_ and index_ == 0
                    else stage_.scheduler_factory,
                    carry_scheduler=(scheduled_ and index_ > 0) or stage_.carry_scheduler,
                )
            )
        return replace(plan_, stages=tuple(stages_))

    def set_dataloaders(self, dataloader_index: DataloaderIndex) -> None:
        """Use an existing set of loaders without changing its sampler or collation."""
        if not isinstance(dataloader_index, DataloaderIndex):
            raise TypeError("Pass a DataloaderIndex or supply loaders to fit.")
        self._loaders = dataloader_index

    def _update_swa_model(self, model: nn.Module, record: EpochRecord) -> None:
        """Average once per completed training epoch that actually changed the model."""
        start_ = self.config.swa_start_epoch
        if self.swa_model is not None and start_ is not None:
            if record.progress.global_epoch > start_ and record.train.optimizer_steps:
                self.swa_model.update_parameters(model)

    def _show_stage(self, index: int) -> None:
        """Show the stage on the console with the optimizer and parameters it trains."""
        engine_ = self.runner.engine
        trainable_ = sum(p_.numel() for p_ in engine_.model.parameters() if p_.requires_grad)
        self._console.start_stage(
            name=self.runner.plan.stages[index].name,
            trainable_parameters=trainable_,
            optimizer=type(engine_.optimizer).__name__,
            learning_rate=float(engine_.optimizer.param_groups[0]["lr"]),
            loss=self._loss_name,
            completed_epochs=engine_.epoch,
        )

    def _log_stage(self, logger: RunLogger, index: int) -> None:
        """Record effective parameters after freezing, scheduler setup and any restore."""
        # Read the optimizer that will step. A factory or an existing optimizer
        # can override every construction setting in the manager configuration.
        params_: dict[str, object] = {
            "optimizer": type(self.optimizer).__name__,
            "num_total_parameters": sum(p_.numel() for p_ in self.model.parameters()),
            "num_trainable_parameters": sum(
                p_.numel() for p_ in self.model.parameters() if p_.requires_grad
            ),
            "model_storage_MB": ComputeModelParamsStorageSize(self.model),
        }
        for group_index_, group_ in enumerate(self.optimizer.param_groups):
            # A file store cannot use one path as both a scalar and a directory.
            key_ = f"param_groups/{group_index_}"
            params_[f"{key_}/lr"] = float(group_["lr"])
            if "momentum" in group_:
                params_[f"{key_}/momentum"] = float(group_["momentum"])

        # MLflow parameters cannot change during a run. Keep each stage distinct.
        logger.log_run_params({f"stage/{index}": params_})

    def _build_observers(self) -> tuple[ObserverBinding, ...]:
        """Bind run-specific loggers only after loader and trial validation."""
        config_ = self.config
        bindings_: list[ObserverBinding] = []
        log_stage_: Callable[[int], None] | None = None
        logger_ = None
        if self._run_logger is not None or config_.mlflow_logging:
            # Keep requested optimizer defaults out of records of the actual run.
            params_ = config_.get_config_dict()
            for key_ in ("optimizer", "learning_rate", "momentum"):
                params_.pop(key_, None)

            # Resolve the study objective when it came from the plan or paired losses.
            if config_.optuna_trial is not None and config_.trial_metric is None:
                selection_ = self.runner.plan.stages[0].monitor
                if selection_ is _Mean_loss:
                    params_["trial_metric"] = TrialMetric.MEAN_TRAIN_VALIDATION_LOSS.name
                elif isinstance(selection_, str):
                    params_["trial_metric"] = selection_

            # Do not advertise parameters of policies that never run.
            if not config_.enable_lr_reduction_on_plateau:
                params_.pop("lr_reduction_plateau_config", None)
            if not config_.enable_early_pruning:
                params_.pop("pruning_patience", None)
            if not config_.eval_example:
                params_.pop("example_eval_size", None)
            if config_.augmentation is None:
                params_.pop("augment_validation", None)
                params_.pop("augmentation_grad_enabled", None)
            if config_.warm_start is None:
                params_.pop("warm_start_strict", None)
            params_.update(self._params)
            if self._run_logger is not None and not isinstance(self._run_logger, RunLogger):
                raise TypeError("run_logger must implement the PTAF RunLogger methods.")

            # Give both stores exactly the same configuration, metrics and outcome.
            if config_.mlflow_logging:
                logger_ = MlflowRunLogger.create_run(
                    config_.mlflow_tracking_uri,
                    config_.mlflow_experiment_name or "Default",
                    run_name=config_.model_name,
                )
            loggers_ = CompositeRunLogger(self._run_logger, logger_)
            log_stage_ = partial(self._log_stage, loggers_)
            bindings_.append(
                ObserverBinding(
                    RunLoggerObserver(loggers_, params=params_, raise_errors=True),
                    critical=True,
                )
            )

        # Close the average before the loggers so calibration errors mark the run failed.
        save_average_ = self._save_swa_model if self.swa_model is not None else None
        progress_ = _ProgressObserver(
            config_, logger_, save_average_, log_stage_, self._console, self._show_stage
        )
        return (ObserverBinding(progress_, critical=True), *bindings_)

    def fit(
        self,
        train_loader: _Batches | _LoaderFactory | None = None,
        validation_loader: _Batches | _LoaderFactory | None = None,
        *,
        resume: Path | None = None,
    ) -> nn.Module | None:
        """Execute all stages once and return the selected model.

        Args:
            train_loader: Training batches or a factory called with each StageProgress.
            validation_loader: Validation batches or factory. Omit for training alone.
            resume: Full recovery file or prior run directory for continuation.

        Returns:
            The selected model, or None after a handled interrupt before any
            model could be selected. The epoch history is available in ``result``.

        Raises:
            ValueError: A loader is missing or incompatible with the plan.
            KeyboardInterrupt: When the run is interrupted and the caller should stop.
            optuna.TrialPruned: When the study prunes a trial.
        """
        # Validate fixed loaders before a partial run can consume online data.
        if resume is not None and self.config.warm_start is not None:
            raise ValueError("Choose warm_start for a new run or resume for continuation.")
        if self._loaders is not None:
            if train_loader is not None or validation_loader is not None:
                raise ValueError("Choose DataloaderIndex or explicit loaders.")
            train_loader = self._loaders.train_loader
            validation_loader = self._loaders.val_loader
        if train_loader is None:
            raise ValueError("Provide training batches or a training loader factory.")
        if not callable(train_loader):
            sizes_ = {stage_.batch_size for stage_ in self.runner.plan.stages} - {None}
            size_ = getattr(train_loader, "batch_size", None)
            if len(sizes_) > 1:
                raise ValueError("Supply a loader factory for the different stage batch sizes.")
            if sizes_ and size_ is not None and size_ not in sizes_:
                raise ValueError(
                    f"The training loader has batch_size={size_}. Match or omit the configured "
                    f"batch_size={next(iter(sizes_))}, or pass a loader factory."
                )
        if validation_loader is None:
            if self.config.optuna_trial is not None:
                raise ValueError("Optuna reporting requires a validation loader.")
            self.runner.eval_on_start = False
        if self.runner.has_run:
            raise RuntimeError("Create a fresh manager for a new run.")

        # Let the runner close all observers and publish a completed selection before
        # converting pruning or prompting on Ctrl+C at this interactive boundary.
        self.runner.observers = self._build_observers()
        try:
            result_ = self._run_and_report(
                _As_factory(train_loader),
                _As_factory(validation_loader) if validation_loader is not None else None,
                resume,
            )
        except _PruneTrial as error_:
            from optuna import TrialPruned

            raise TrialPruned("Trial pruned after reporting its epoch score.") from error_
        except KeyboardInterrupt:
            if not self.config.prompt_on_interrupt or self._ask_to_stop_after_interrupt(
                "Stop the program? [Y/N] "
            ):
                raise
            if self.config.optuna_trial is not None:
                from optuna import TrialPruned

                raise TrialPruned("Trial interrupted by the user.") from None
            return self.result.model if self.result is not None else None

        return result_.model

    def _run_and_report(
        self,
        train_loader: _LoaderFactory,
        validation_loader: _LoaderFactory | None,
        resume: Path | None,
    ) -> RunResult:
        """Run the plan once and show its outcome on the console before any error propagates."""
        plan_ = self.runner.plan
        self._console.start_run(
            title=self.config.model_name,
            device=str(self.runner.engine.device),
            stages=len(plan_.stages),
            epochs=sum(stage_.epochs for stage_ in plan_.stages),
            run_dir=self.runner.run_dir,
        )

        # The console only reports. The caller converts pruning and asks after Ctrl+C.
        try:
            result_ = self.runner.run(
                train_loader, validation_loader=validation_loader, resume=resume
            )
        except BaseException as error_:
            self._console.stop_run(error_)
            raise
        self._console.finish_run(result_)
        return result_

    def _save_swa_model(self) -> None:
        """Recalibrate BatchNorm with an explicit loader and save the separate SWA model."""
        if self.swa_model is not None and int(self.swa_model.n_averaged) > 0:
            if self._swa_bn_loader is not None:
                update_bn(
                    self._swa_bn_loader,
                    self.swa_model,
                    device=self.runner.engine.device,
                )
            SaveModel(self.swa_model.module, self.runner.run_dir / "swa.pth")

    def _ask_to_stop_after_interrupt(self, question: str) -> bool:
        """Ask on the terminal whether to stop the program after Ctrl+C.

        Args:
            question: Question shown to the user.

        Returns:
            True to stop: answer Y, no answer within 60 s, or no terminal input.
            False to continue: answer N.
        """
        from inputimeout import TimeoutOccurred, inputimeout

        # Ask again until the answer is Y or N
        while True:
            try:
                answer_ = (
                    inputimeout(f"\n\n\033[38;5;208m{question}\033[0m", timeout=60).strip().lower()
                )
            except TimeoutOccurred:
                print("\033[31mNo answer within 60 s, program stop.\033[0m")
                return True
            except EOFError:
                print("\033[31mNo input available, program stop.\033[0m")
                return True

            if answer_ in ("y", "yes"):
                return True
            if answer_ in ("n", "no"):
                return False
            print("Invalid choice: type Y or N (timeout 60 s).")


def _Loss_name(
    loss_fn: Callable[[Tensor, Tensor], LossOutput] | None,
    training_step: SupportsStep[Any, Any],
) -> str | None:
    """Name the paired criterion, or join the names of the loss terms of a training step.

    Returns:
        A name such as ``CrossEntropyLoss``, names such as ``target + reconstruction``,
        or ``None`` for a step without loss terms.
    """
    if loss_fn is not None:
        return _Callable_name(loss_fn)

    # MeanLoss, DistillationLoss and NTXentLoss carry their names before the first forward.
    if isinstance(training_step, TrainingStep) and training_step.losses:
        names_ = (
            getattr(loss_, "name", None) or _Callable_name(loss_) for loss_ in training_step.losses
        )
        return " + ".join(names_)
    return None


def _Callable_name(function: object) -> str:
    """Return the name of a function, or the class name of a module or callable object."""
    if isinstance(function, partial):
        function = function.func

    # Module instances have no __name__ of their own, unlike functions and classes.
    name_ = getattr(function, "__name__", None)
    return name_ if isinstance(name_, str) else type(function).__name__


def _As_factory(loader: _Batches | _LoaderFactory) -> _LoaderFactory:
    """Keep a fixed iterable intact or delegate stage-specific loading to the caller."""
    if callable(loader):
        return loader
    return lambda progress: loader


def Freeze_model(model: nn.Module) -> nn.Module:
    """Disable gradients for all parameters and return the same module."""
    model.requires_grad_(False)
    return model
