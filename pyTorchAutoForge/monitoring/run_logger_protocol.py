"""Shared monitoring type definitions."""

from __future__ import annotations

from enum import Enum
from typing import Any, Protocol, TypeAlias, runtime_checkable
from collections.abc import Mapping

class MetricSplit(Enum):
    """Common metric namespace prefixes."""

    TRAIN = "train"
    VALID = "valid"
    EVAL = "eval"


@runtime_checkable
class MetricsAsDict(Protocol):
    """Protocol for metric containers accepted by run loggers."""

    def as_dict(self) -> Mapping[str, Any]:
        """Return metric values keyed by metric name."""


MetricInput: TypeAlias = Mapping[str, Any] | MetricsAsDict
"""Metric payload accepted by monitoring loggers."""


@runtime_checkable
class RunLogger(Protocol):
    """Parameter, epoch and run status methods shared by PTAF run loggers.

    ``isinstance`` checks against this protocol only test that the methods exist. It does not
    check their signatures.
    """

    def log_run_params(self, params_dict: Mapping[str, object]) -> None:
        """Record parameters for the current run.

        Args:
            params_dict: Parameter values keyed by name.
        """
        ...

    def log_epoch_data(
        self,
        epoch_num: int,
        train_metrics: MetricInput,
        valid_metrics: MetricInput | None = None,
        current_lr: float | None = None,
        best_valid_loss: float | None = None,
    ) -> None:
        """Record split metrics and optional optimizer statistics for one epoch.

        Args:
            epoch_num: Epoch index, used as the step of every value.
            train_metrics: Training metrics keyed by name, or an object with ``as_dict``.
            valid_metrics: Validation metrics in the same form, if the epoch has any.
            current_lr: Learning rate of the epoch, if known.
            best_valid_loss: Best validation loss so far, if known.
        """
        ...

    def mark_run_finished(self) -> None:
        """Mark the run completed."""
        ...

    def mark_run_failed(self) -> None:
        """Mark the run failed."""
        ...

    def mark_run_killed(self) -> None:
        """Mark the run interrupted."""
        ...
