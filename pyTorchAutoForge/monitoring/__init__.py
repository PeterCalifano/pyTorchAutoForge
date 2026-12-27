"""Experiment monitoring helpers with import-safe public exports."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

from .run_logger_protocol import MetricInput, MetricSplit, MetricsAsDict, RunLogger

if TYPE_CHECKING:
    from .run_loggers import CompositeRunLogger, MlflowRunLogger, TensorBoardRunLogger

__all__ = [
    "CompositeRunLogger",
    "MetricInput",
    "MetricSplit",
    "MetricsAsDict",
    "MlflowRunLogger",
    "RunLogger",
    "TensorBoardRunLogger",
]

# Expose the logger classes without importing the tracking backends.
Install_lazy_exports(__name__, {
    "CompositeRunLogger": ".run_loggers",
    "MlflowRunLogger": ".run_loggers",
    "TensorBoardRunLogger": ".run_loggers",
})
