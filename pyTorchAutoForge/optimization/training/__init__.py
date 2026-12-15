"""Training steps, stages and recovery with optional run logging."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

# Expose the actual types to editors without loading the engine during model I/O.
if TYPE_CHECKING:
    from .checkpoint_records import BestCheckpointAction as BestCheckpointAction
    from .checkpoint_records import CheckpointLoadResult as CheckpointLoadResult
    from .checkpoint_records import LoaderState as LoaderState
    from .checkpoint_records import PhaseRecord as PhaseRecord
    from .checkpoint_records import RecoveryComponent as RecoveryComponent
    from .checkpoint_records import RecoverySelection as RecoverySelection
    from .checkpoint_records import ResumeMode as ResumeMode
    from .checkpoint_records import SupportsRecoveryDependencies as SupportsRecoveryDependencies
    from .engine import EngineConfig as EngineConfig
    from .engine import TrainingEngine as TrainingEngine
    from .epoch_info import EpochInfo as EpochInfo
    from .epoch_info import EpochInfoDelivery as EpochInfoDelivery
    from .epoch_info import EpochInfoListener as EpochInfoListener
    from .loaders import LoaderConfig as LoaderConfig
    from .loaders import WorkerStartMethod as WorkerStartMethod
    from .loaders import build_loader as build_loader
    from .loaders import move_data_to_device as move_data_to_device
    from .loss_terms import DistillationLoss as DistillationLoss
    from .loss_terms import LossTerm as LossTerm
    from .loss_terms import MeanLoss as MeanLoss
    from .loss_terms import NTXentLoss as NTXentLoss
    from .mode_setters import FrozenBatchNormModeSetter as FrozenBatchNormModeSetter
    from .mode_setters import ModeSetter as ModeSetter
    from .model_metadata import ModelFactory as ModelFactory
    from .model_metadata import ModelMetadata as ModelMetadata
    from .model_metadata import TensorSpec as TensorSpec
    from .model_metadata import read_model_metadata as read_model_metadata
    from .model_metadata import to_json_dict as to_json_dict
    from .recovery_checkpoints import load_recovery_checkpoint as load_recovery_checkpoint
    from .recovery_checkpoints import save_recovery_checkpoint as save_recovery_checkpoint
    from .run_observers import Observer as Observer
    from .run_observers import ObserverBinding as ObserverBinding
    from .run_observers import RunJournal as RunJournal
    from .run_observers import RunLoggerObserver as RunLoggerObserver
    from .run_observers import RunStatus as RunStatus
    from .run_observers import read_run_status as read_run_status
    from .sample_requests import CommittableSource as CommittableSource
    from .sample_requests import ExactReplaySource as ExactReplaySource
    from .sample_requests import RequestSource as RequestSource
    from .sample_requests import SampleRequest as SampleRequest
    from .sample_requests import Stateful as Stateful
    from .step_protocols import AccumulationStrategy as AccumulationStrategy
    from .step_protocols import BatchProgress as BatchProgress
    from .step_protocols import BpttMode as BpttMode
    from .step_protocols import BpttModeValidator as BpttModeValidator
    from .step_protocols import EpochResult as EpochResult
    from .step_protocols import IncompleteWindowPolicy as IncompleteWindowPolicy
    from .step_protocols import MetricAccumulator as MetricAccumulator
    from .step_protocols import ScalarAccumulation as ScalarAccumulation
    from .step_protocols import StepOutcome as StepOutcome
    from .step_protocols import StepResult as StepResult
    from .step_protocols import SupportsLossCounts as SupportsLossCounts
    from .step_protocols import SupportsSequenceChunks as SupportsSequenceChunks
    from .step_protocols import SupportsStep as SupportsStep
    from .step_protocols import TrainingPhase as TrainingPhase
    from .step_protocols import WindowReducer as WindowReducer
    from .training_checks import EpochParameterChanges as EpochParameterChanges
    from .training_checks import FrozenNormRule as FrozenNormRule
    from .training_checks import FrozenParameterCheck as FrozenParameterCheck
    from .training_checks import count_changes_by_group as count_changes_by_group
    from .training_checks import summarize_changes as summarize_changes
    from .training_plan import EpochRecord as EpochRecord
    from .training_plan import LinearSchedule as LinearSchedule
    from .training_plan import RunResult as RunResult
    from .training_plan import SchedulerInterval as SchedulerInterval
    from .training_plan import StageProgress as StageProgress
    from .training_plan import StageStartContext as StageStartContext
    from .training_plan import StartCheckpoint as StartCheckpoint
    from .training_plan import TrainingPlan as TrainingPlan
    from .training_plan import TrainingPlanRunner as TrainingPlanRunner
    from .training_plan import TrainingStage as TrainingStage
    from .training_plan import find_resume_checkpoint as find_resume_checkpoint
    from .training_step import PairedOutput as PairedOutput
    from .training_step import SequenceConfig as SequenceConfig
    from .training_step import TrainingStep as TrainingStep
    from .update_policies import AutomaticOptimization as AutomaticOptimization
    from .update_policies import StepContext as StepContext
    from .update_policies import StepListener as StepListener
    from .update_policies import SupportsStepContext as SupportsStepContext
    from .update_policies import UpdatePolicy as UpdatePolicy

# Use the same module table for discovery and lookup. Loading a model only
# needs its metadata. The stage runner and observers can stay unloaded.
_MODULES = {
    # Basic
    "TrainingEngine": ".engine",
    "EngineConfig": ".engine",
    "StepResult": ".step_protocols",
    "LossTerm": ".loss_terms",
    "TrainingStep": ".training_step",
    "MeanLoss": ".loss_terms",
    "DistillationLoss": ".loss_terms",
    "NTXentLoss": ".loss_terms",
    "SequenceConfig": ".training_step",
    "PairedOutput": ".training_step",
    "TrainingStage": ".training_plan",
    "TrainingPlan": ".training_plan",
    "TrainingPlanRunner": ".training_plan",

    # Stages and files
    "read_model_metadata": ".model_metadata",
    "ModelMetadata": ".model_metadata",
    "ModelFactory": ".model_metadata",
    "TensorSpec": ".model_metadata",
    "to_json_dict": ".model_metadata",
    "StartCheckpoint": ".training_plan",
    "SchedulerInterval": ".training_plan",
    "LinearSchedule": ".training_plan",
    "StageProgress": ".training_plan",
    "EpochRecord": ".training_plan",
    "RunResult": ".training_plan",
    "StageStartContext": ".training_plan",
    "EpochResult": ".step_protocols",
    "BatchProgress": ".step_protocols",
    "RunStatus": ".run_observers",
    "ObserverBinding": ".run_observers",
    "Observer": ".run_observers",
    "RunJournal": ".run_observers",
    "RunLoggerObserver": ".run_observers",
    "FrozenBatchNormModeSetter": ".mode_setters",
    "LoaderState": ".checkpoint_records",
    "PhaseRecord": ".checkpoint_records",
    "BestCheckpointAction": ".checkpoint_records",
    "ResumeMode": ".checkpoint_records",
    "CheckpointLoadResult": ".checkpoint_records",
    "RecoveryComponent": ".checkpoint_records",
    "SupportsRecoveryDependencies": ".checkpoint_records",
    "RecoverySelection": ".checkpoint_records",
    "find_resume_checkpoint": ".training_plan",
    "load_recovery_checkpoint": ".recovery_checkpoints",
    "save_recovery_checkpoint": ".recovery_checkpoints",
    "read_run_status": ".run_observers",

    # Advanced
    "SupportsStep": ".step_protocols",
    "SupportsSequenceChunks": ".step_protocols",
    "BpttMode": ".step_protocols",
    "BpttModeValidator": ".step_protocols",
    "AccumulationStrategy": ".step_protocols",
    "ScalarAccumulation": ".step_protocols",
    "IncompleteWindowPolicy": ".step_protocols",
    "WindowReducer": ".step_protocols",
    "MetricAccumulator": ".step_protocols",
    "AutomaticOptimization": ".update_policies",
    "UpdatePolicy": ".update_policies",
    "StepListener": ".update_policies",
    "StepOutcome": ".step_protocols",
    "StepContext": ".update_policies",
    "SupportsStepContext": ".update_policies",
    "TrainingPhase": ".step_protocols",
    "ModeSetter": ".mode_setters",
    "RequestSource": ".sample_requests",
    "SampleRequest": ".sample_requests",
    "Stateful": ".sample_requests",
    "ExactReplaySource": ".sample_requests",
    "CommittableSource": ".sample_requests",
    "SupportsLossCounts": ".step_protocols",
    "EpochInfo": ".epoch_info",
    "EpochInfoDelivery": ".epoch_info",
    "EpochInfoListener": ".epoch_info",
    "LoaderConfig": ".loaders",
    "WorkerStartMethod": ".loaders",
    "build_loader": ".loaders",
    "move_data_to_device": ".loaders",
    "FrozenParameterCheck": ".training_checks",
    "FrozenNormRule": ".training_checks",
    "EpochParameterChanges": ".training_checks",
    "summarize_changes": ".training_checks",
    "count_changes_by_group": ".training_checks",
}

# Export every name of the table and load its module on first use.
__all__ = list(_MODULES)
Install_lazy_exports(__name__, _MODULES)
