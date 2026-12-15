"""Load and visualize Optuna studies without importing Optuna at package import."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

if TYPE_CHECKING:
    from .OptunaStudyAnalyzer import (
        GetOptunaStudy,
        VisualizeStudy_HyperparamsImportance,
        VisualizeStudy_OptimHistory,
        VisualizeStudy_Timeline,
    )

__all__ = [
    "GetOptunaStudy",
    "VisualizeStudy_OptimHistory",
    "VisualizeStudy_HyperparamsImportance",
    "VisualizeStudy_Timeline",
]

# Let the training manager report trials and keep analysis independent of training.
Install_lazy_exports(__name__, {name_: ".OptunaStudyAnalyzer" for name_ in __all__})
