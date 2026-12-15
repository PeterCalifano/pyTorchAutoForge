"""Finalize run observers and encode their local event payloads.

``ObserverGroup`` closes each observer once and then reports one final status to every
observer, even when a cleanup step fails. ``json_safe`` turns event values into values
that the journal can write as strict JSON.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import TYPE_CHECKING

from .exception_notes import attach_cleanup_note

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.run_observers import ObserverBinding, RunStatus
    from pyTorchAutoForge.optimization.training.step_protocols import EpochResult


@dataclass(frozen=True)
class CloseOutcome:
    """Report the final run status and any errors raised while closing observers.

    Attributes:
        status: Final status, after cleanup failures are taken into account.
        error: Error that decides the outcome, or ``None`` for a clean finish.
        failures: Cleanup errors that count as failures, in the order they happened.
    """

    status: RunStatus
    error: BaseException | None
    failures: tuple[BaseException, ...] = ()


class ObserverGroup:
    """Close each observer once and report the same final status to every backend.

    Args:
        observers: Observer bindings. The group closes each one exactly once.
    """

    def __init__(self, observers: Sequence[ObserverBinding]) -> None:
        """Keep the observers available even when a run fails during setup."""
        self.bindings = tuple(observers)
        self.closed = False
        self.outcome: CloseOutcome | None = None

    def finish(
        self,
        status: RunStatus,
        *,
        primary_error: BaseException | None = None,
        record: Callable[[Mapping[str, object]], None] | None = None,
    ) -> CloseOutcome:
        """Close all observers and report the final status while preserving the first error.

        The first call closes the observers. A later call closes nothing again. It returns
        the saved outcome, or, when a new error arrives after a clean outcome, sets the
        observers to the failed status.

        Args:
            status: Requested terminal status.
            primary_error: Error that the caller is already raising, if any.
            record: Function that writes a failure record to the journal.

        Returns:
            The final outcome. It is also saved in ``self.outcome``.

        Raises:
            TypeError: If ``status`` is not a ``RunStatus``.
        """
        # Import here: the public monitoring module imports this one.
        from pyTorchAutoForge.optimization.training.run_observers import RunStatus

        if not isinstance(status, RunStatus):
            raise TypeError("Observer finalization requires RunStatus.")

        # Return the saved outcome if it already has an error, or if no new error arrived.
        # A different later error is attached to the saved error as a note. Only a new
        # error after a clean outcome goes on, to correct the observer statuses.
        if (
            self.closed
            and self.outcome is not None
            and (self.outcome.error is not None or primary_error is None)
        ):
            if (
                primary_error is not None
                and self.outcome.error is not None
                and primary_error is not self.outcome.error
            ):
                attach_cleanup_note(
                    self.outcome.error, f"Later finalization error: {primary_error!r}"
                )
            return self.outcome
        failures = list(self.outcome.failures if self.outcome is not None else ())


        # Close each observer once. Catch BaseException so that every observer is closed,
        # even after a KeyboardInterrupt in an earlier one.
        if not self.closed:
            self.closed = True
            for binding in self.bindings:
                try:
                    binding.observer.close(status)
                except BaseException as cleanup_error:
                    self._report_failure(
                        "observer_close_failed", cleanup_error, binding, record, failures
                    )
                    # A later logger must not announce success after a critical
                    # failure, even if it can correct that status afterwards.
                    if failures and primary_error is None:
                        status = RunStatus.from_error(failures[0])

        # Prefer the error already propagating. Otherwise use the first critical failure.
        error = primary_error
        if error is None and failures:
            error = failures[0]
        effective = RunStatus.from_error(error) if error is not None else status

        # A failed status write can turn success into failure. Tell the other observers
        # once more with the corrected outcome, without closing their resources again.
        self._sync_status(effective, record, failures)
        if error is None and failures:
            error = failures[0]
            effective = RunStatus.from_error(error)
            self._sync_status(effective, record, failures)

        # Keep the other failures visible as notes on the deciding error.
        if error is not None:
            for secondary in failures:
                if secondary is not error:
                    attach_cleanup_note(error, f"Observer finalization also failed: {secondary!r}")
        self.outcome = CloseOutcome(effective, error, tuple(failures))
        return self.outcome

    @staticmethod
    def _report_failure(
        kind: str,
        error: BaseException,
        binding: ObserverBinding,
        record: Callable[[Mapping[str, object]], None] | None,
        failures: list[BaseException],
    ) -> None:
        """Journal the error and keep failures that affect the outcome, in order."""
        # Optional backend errors remain visible. Losing the local record is critical.
        control_flow = not isinstance(error, Exception)
        if record is not None:
            try:
                record(
                    {
                        "kind": kind,
                        "error": repr(error),
                        "critical": binding.critical,
                        "control_flow": control_flow,
                    }
                )
            except BaseException as journal_error:
                failures.append(journal_error)
        if binding.critical or control_flow:
            failures.append(error)

    def _sync_status(
        self,
        status: RunStatus,
        record: Callable[[Mapping[str, object]], None] | None,
        failures: list[BaseException],
    ) -> None:
        """Correct every backend that supports changing its terminal status."""
        for binding in self.bindings:
            # Looking up a method on a disconnected client can itself fail.
            try:
                setter = getattr(binding.observer, "set_terminal_status", None)
                if callable(setter):
                    setter(status)
            except BaseException as error:
                self._report_failure("observer_status_failed", error, binding, record, failures)

    def close(
        self,
        status: RunStatus,
        *,
        primary_error: BaseException | None = None,
        record: Callable[[Mapping[str, object]], None] | None = None,
    ) -> None:
        """Finalize once, propagating cleanup/control-flow failures when no primary exists.

        Args:
            status: Requested terminal status.
            primary_error: Error that the caller is already raising, if any.
            record: Function that writes a failure record to the journal.

        Raises:
            BaseException: The deciding cleanup failure, only when ``primary_error`` is
                ``None``.
        """
        outcome = self.finish(status, primary_error=primary_error, record=record)
        if outcome.error is not None and primary_error is None:
            raise outcome.error


def json_safe(value: object, path: str = "event", depth: int = 0) -> tuple[object, list[str]]:
    """Copy a value into strict JSON values and list what had to be dropped.

    Args:
        value: Value to copy.
        path: Location of ``value`` in the event, used in the issue texts.
        depth: Nesting depth of ``value``.

    Returns:
        The copy, and the issues as ``"<path>:<reason>"`` strings. A dropped value
        becomes ``None``; an entry with a non-string key is left out.
    """
    # Stop at 16 levels, so a deep or self-referencing payload cannot exhaust the stack.
    if depth > 16:
        return None, [f"{path}:depth_limit"]
    if isinstance(value, Enum):
        return json_safe(value.value, path, depth + 1)
    if value is None or isinstance(value, (str, bool, int)):
        return value, []

    # Real matches float and also NumPy scalars and other registered number types. Store
    # them as floats. Strict JSON has no NaN or infinity, so those become None.
    if isinstance(value, Real):
        number = float(value)
        return (number, []) if math.isfinite(number) else (None, [f"{path}:nonfinite"])

    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        issues: list[str] = []
        for key, item in value.items():
            if not isinstance(key, str):
                issues.append(f"{path}:nonstring_key")
                continue
            result[key], problems = json_safe(item, f"{path}.{key}", depth + 1)
            issues.extend(problems)
        return result, issues
    if isinstance(value, (list, tuple)):
        items: list[object] = []
        issues = []
        for index, item in enumerate(value):
            safe, problems = json_safe(item, f"{path}[{index}]", depth + 1)
            items.append(safe)
            issues.extend(problems)
        return items, issues
    return None, [f"{path}:unsupported_type"]


def loss_term_summaries(result: EpochResult) -> dict[str, dict[str, float | None]]:
    """Describe each loss term of a phase by its mean, its weight and its part of the loss.

    Args:
        result: Epoch result.

    Returns:
        Per term name, the unweighted ``mean``, the ``coefficient`` (``None`` when it
        changed during the phase) and the ``contribution``, the weighted mean. The
        contributions add up to ``result.loss``.
    """
    summaries: dict[str, dict[str, float | None]] = {}
    for name, (total, count, coefficient) in result.term_totals.items():
        # The engine records a term only with a positive count.
        if count <= 0:
            continue

        # A result built without weighted totals still has a constant coefficient.
        weighted = result.weighted_term_totals.get(name)
        if weighted is None and coefficient is not None:
            weighted = coefficient * total

        summaries[name] = {
            "mean": total / count,
            "coefficient": coefficient,
            "contribution": weighted / count if weighted is not None else None,
        }
    return summaries


def result_metrics(
    result: EpochResult, counters: Mapping[str, float] | None = None
) -> dict[str, float]:
    """Collect finite metrics under distinct names for one logger split.

    Args:
        result: Epoch result.
        counters: Stage, optimizer and best-score values supplied by the runner.

    Returns:
        Step and phase metrics, unweighted means under ``loss_term/<name>``
        and the combined objective under ``loss``.

    Raises:
        ValueError: Two measurements would write to the same logger key.
    """
    # Keep a term's unweighted mean distinct from the pooled training objective.
    losses = {
        f"loss_term/{name}": total / count
        for name, (total, count, _) in result.term_totals.items()
        if count > 0
    }
    if result.loss is not None:
        losses["loss"] = result.loss

    # Reject collisions before either backend can silently replace a measurement.
    metrics: dict[str, float] = {}
    for group in (result.step_metrics, result.metrics, losses, counters or {}):
        for name, value in group.items():
            if value is None or not math.isfinite(value):
                continue

            if name in metrics:
                raise ValueError(f"Duplicate logged metric name {name!r}.")

            metrics[name] = value

    return metrics
