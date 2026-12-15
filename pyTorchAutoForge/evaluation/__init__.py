"""Evaluation, plots, profiling and explanation of models."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

# Show the real types to editors and type checkers, without importing the modules at run time.
if TYPE_CHECKING:
    from .explainability import DeletionTestResult, ExplainerResult, ModelExplainer, Patch_groups, Time_groups
    from .metrics import ClassificationAccuracy, RegressionMetrics
    from .ModelEvaluator import ModelEvaluator, ModelEvaluatorConfig
    from .ModelProfiler import ModelProfilerHelper
    from .ResultsPlotter import ResultsPlotterConfig, ResultsPlotterHelper

# Keep this a literal list: the top-level package parses it to build its lazy exports.
__all__ = [
    "ClassificationAccuracy",
    "DeletionTestResult",
    "ExplainerResult",
    "ModelEvaluator",
    "ModelEvaluatorConfig",
    "ModelExplainer",
    "ModelProfilerHelper",
    "Patch_groups",
    "RegressionMetrics",
    "ResultsPlotterConfig",
    "ResultsPlotterHelper",
    "Time_groups",
]

# Say which module defines each public name, so that using one name loads only that module.
Install_lazy_exports(__name__, {
    "ClassificationAccuracy": ".metrics",
    "RegressionMetrics": ".metrics",
    "DeletionTestResult": ".explainability",
    "ExplainerResult": ".explainability",
    "ModelExplainer": ".explainability",
    "Patch_groups": ".explainability",
    "Time_groups": ".explainability",
    "ModelEvaluator": ".ModelEvaluator",
    "ModelEvaluatorConfig": ".ModelEvaluator",
    "ModelProfilerHelper": ".ModelProfiler",
    "ResultsPlotterConfig": ".ResultsPlotter",
    "ResultsPlotterHelper": ".ResultsPlotter",
})
