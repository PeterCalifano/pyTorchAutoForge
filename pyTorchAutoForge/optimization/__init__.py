"""Training manager, its configuration and custom loss functions."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

# Show the real types to editors and type checkers, without importing the modules at run time.
if TYPE_CHECKING:
    from .lossFunctionsClasses import CustomLossFcn
    from .ModelTrainingManager import ModelTrainingManager, ModelTrainingManagerConfig, FreezeModel, TaskType, enumOptimizerType

# DEVNOTE: torch has __all__ defined for all classes in files. What is its purpose?
# Keep this a literal list: the top-level package parses it to build its lazy exports.
__all__ = ['ModelTrainingManager',
           'ModelTrainingManagerConfig', 
           'FreezeModel', 
           'TaskType', 
           'enumOptimizerType', 
           'CustomLossFcn']

# Say which module defines each public name, so that using one name loads only that module.
Install_lazy_exports(__name__, {
    "CustomLossFcn": ".lossFunctionsClasses",
    "ModelTrainingManager": ".ModelTrainingManager",
    "ModelTrainingManagerConfig": ".ModelTrainingManager",
    "FreezeModel": ".ModelTrainingManager",
    "TaskType": ".ModelTrainingManager",
    "enumOptimizerType": ".ModelTrainingManager",
})
