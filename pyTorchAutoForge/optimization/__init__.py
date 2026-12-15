"""Configure training runs, execute individual epochs and define losses."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

# Show the real types to editors and type checkers, without importing the modules at run time.
if TYPE_CHECKING:
    from .lossFunctionsClasses import CustomLossFcn
    from .ModelTrainingManager import (
        Freeze_model,
        ModelTrainingManager,
        ModelTrainingManagerConfig,
        OptimizerType,
        TaskType,
        TrialMetric,
    )
    from .training.engine import EngineConfig, TrainingEngine
    from .training.training_step import TrainingStep
    from .training_console import ConsoleMode, TrainingConsole

# Keep this a literal list: the top-level package parses it to build its lazy exports.
__all__ = [
    "ConsoleMode",
    "CustomLossFcn",
    "EngineConfig",
    "Freeze_model",
    "ModelTrainingManager",
    "ModelTrainingManagerConfig",
    "OptimizerType",
    "TrainingStep",
    "TaskType",
    "TrainingConsole",
    "TrainingEngine",
    "TrialMetric",
]

# Say which module defines each public name, so that using one name loads only that module.
Install_lazy_exports(
    __name__,
    {
        "CustomLossFcn": ".lossFunctionsClasses",
        "ModelTrainingManager": ".ModelTrainingManager",
        "ModelTrainingManagerConfig": ".ModelTrainingManager",
        "Freeze_model": ".ModelTrainingManager",
        "TaskType": ".ModelTrainingManager",
        "TrialMetric": ".ModelTrainingManager",
        "OptimizerType": ".ModelTrainingManager",
        "EngineConfig": ".training.engine",
        "TrainingEngine": ".training.engine",
        "TrainingStep": ".training.training_step",
        "ConsoleMode": ".training_console",
        "TrainingConsole": ".training_console",
    },
)
