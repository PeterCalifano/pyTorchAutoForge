"""Run journaling and logging interfaces for training plans.

Each run attempt writes a local journal: ``manifest.json`` and one JSON line per event in
``events.jsonl``. The journal is written before any observer sees an event, so it stays
complete when a remote tracker fails. ``RunLoggerObserver`` forwards parameters and epoch
metrics to a PTAF ``RunLogger``.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from ._detail import observers as _observers
from ._detail.exception_notes import attach_cleanup_note

if TYPE_CHECKING:
    from pyTorchAutoForge.monitoring import RunLogger

    from .training_plan import EpochRecord


class RunStatus(Enum):
    """Select a terminal run outcome; external event files store canonical values.

    Attributes:
        COMPLETED: The run finished normally.
        FAILED: The run raised an ``Exception``.
        INTERRUPTED: The run stopped on a ``BaseException`` that is not an
            ``Exception``, such as ``KeyboardInterrupt``.

    Example:
        >>> RunStatus.COMPLETED.value
        'completed'
    """

    COMPLETED = "completed"
    FAILED = "failed"
    INTERRUPTED = "interrupted"

    @classmethod
    def from_error(cls, error: BaseException) -> RunStatus:
        """Distinguish control-flow interruptions from failed training operations."""
        return cls.FAILED if isinstance(error, Exception) else cls.INTERRUPTED


class Observer(Protocol):
    """Optional consumer of semantic events; owns its backend lifecycle.

    An observer may also define ``set_terminal_status(status)``. The journal calls it
    again when cleanup changes the final status after ``close``.
    """

    def emit(self, event: Mapping[str, object]) -> None:
        """Observe a bounded semantic training fact.

        Args:
            event: Event record, as written to the journal.
        """
        ...

    def close(self, status: RunStatus) -> None:
        """Flush and finalize this observer exactly once.

        Args:
            status: Terminal status of the run.
        """
        ...


@dataclass(frozen=True)
class ObserverBinding:
    """Associate explicit failure criticality with an observer.

    Attributes:
        observer: The observer.
        critical: Fail the run when the observer raises. A non-critical observer error
            is only recorded in the journal.
    """

    observer: Observer
    critical: bool = False


class RunJournal:
    """Required local manifest/events for a plan, independent of remote trackers.

    Existing run directories are rejected to avoid accidentally overwriting an
    earlier attempt. Resume uses a new directory and records attempt ancestry.

    Args:
        directory: New attempt directory. It must not exist yet.
        manifest: JSON-compatible run description, written to ``manifest.json``.
        observers: Observers to notify. Ignored when ``observer_group`` is given.
        observer_group: Existing group that owns the observers, shared with the caller.
        logger_params: Run parameters sent only to ``RunLoggerObserver`` observers.

    Raises:
        FileExistsError: If ``directory`` already exists.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as root:
        ...     journal = RunJournal(Path(root) / "run", {"recipe": "tiny"})
        ...     journal.close(RunStatus.COMPLETED)
        ...     (journal.directory / "events.jsonl").exists()
        True
    """

    def __init__(
        self,
        directory: Path,
        manifest: Mapping[str, object],
        *,
        observers: Sequence[ObserverBinding] = (),
        observer_group: _observers.ObserverGroup | None = None,
        logger_params: Mapping[str, object] | None = None,
    ) -> None:
        """Create a new attempt directory before delivering startup events."""
        self.directory = Path(directory)
        self._group = observer_group or _observers.ObserverGroup(observers)
        self._observers = self._group.bindings

        # Journal state. _sequence numbers every written line; _initialized tells the
        # terminal record whether startup finished.
        self._closed = False
        self._started = time.monotonic()
        self._sequence = 0
        self._initialized = False

        # manifest_ready marks that the directory and manifest belong to this attempt, so a
        # failure from then on can be written to its journal.
        manifest_ready = False
        try:
            # Never reuse a directory: it may hold the journal of an earlier attempt.
            try:
                self.directory.mkdir(parents=True, exist_ok=False)
            except FileExistsError as error:
                raise FileExistsError(
                    f"Run directory already exists: {self.directory}. "
                    "Choose a new directory. To continue, pass resume= with the previous run "
                    "directory or a recovery checkpoint and use a new run directory."
                ) from error
            (self.directory / "manifest.json").write_text(
                json.dumps(dict(manifest), indent=2, allow_nan=False), encoding="utf-8"
            )
            manifest_ready = True

            # Startup events. Logger parameters go only to RunLoggerObserver observers.
            self._record("run_started", {}, logger_params or {})
            self._initialized = True
        except BaseException as error:
            # Close the observers before re-raising. A BaseException that is not an
            # Exception, such as KeyboardInterrupt, marks the run interrupted. Without a
            # manifest there is no journal of this attempt to write to, so only the
            # observers are closed.
            status = RunStatus.from_error(error)
            if manifest_ready:
                self.close(status, primary_error=error)
            else:
                self._closed = True
                self._group.close(status, primary_error=error)
            raise

    def emit(self, kind: str, payload: Mapping[str, object]) -> None:
        """Persist a semantic event before optional observer delivery.

        Values that JSON cannot hold, such as NaN, are replaced by ``None``. A second
        ``event_values_replaced`` record then lists them.

        Args:
            kind: Event name, for example ``"epoch_finished"``.
            payload: Event values.

        Raises:
            RuntimeError: If the journal is closed.
            Exception: The error of a critical observer.
        """
        self._record(kind, payload)

    def _record(
        self,
        kind: str,
        payload: Mapping[str, object],
        logger_data: Mapping[str, object] | EpochRecord | None = None,
    ) -> None:
        """Write each event once, then log it before observers can prune a trial."""
        if self._closed:
            raise RuntimeError("Journal already finalized.")
        event = {
            "sequence": self._sequence,
            "kind": kind,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": time.monotonic() - self._started,
            "payload": dict(payload),
        }
        self._sequence += 1

        # Replace values that JSON cannot hold, so the write below cannot fail on them.
        normalized, issues = _observers.json_safe(event)
        assert isinstance(normalized, dict)
        event = normalized

        # Write the journal first. Observers are optional and may fail afterwards.
        self._write(event)
        if issues:
            self._write({"kind": "event_values_replaced", "issues": issues})

        # Send typed metrics to loggers before an observer can request pruning.
        if logger_data is not None:
            for binding in self._observers:
                if isinstance(binding.observer, RunLoggerObserver):
                    self._notify(binding, {"kind": kind, "logger_data": logger_data})
        for binding in self._observers:
            if not isinstance(binding.observer, RunLoggerObserver):
                self._notify(binding, event)

    def record_epoch(self, record: EpochRecord) -> None:
        """Write a completed epoch and send its scores to run loggers.

        Args:
            record: Results from the same boundary used for stopping and selection.
        """
        # Only scalar summaries go into the journal. Keep the typed results for loggers.
        progress = record.progress
        self._record(
            "epoch_finished",
            {
                "stage_index": progress.stage_index,
                "stage_name": progress.stage_name,
                "stage_epoch": progress.stage_epoch,
                "global_epoch": progress.global_epoch,
                "train_loss": record.train.loss,
                "validation_loss": record.validation.loss if record.validation else None,
                "train_loss_terms": _observers.loss_term_summaries(record.train),
                "train_metrics": dict(record.train.metrics),
                "validation_metrics": dict(record.validation.metrics) if record.validation else {},
                "train_step_metrics": dict(record.train.step_metrics),
                "validation_step_metrics": (
                    dict(record.validation.step_metrics) if record.validation else {}
                ),
                "optimizer_steps": progress.optimizer_steps,
                "consumed_batches": record.train.batches,
                "updates_without_loss": record.train.updates_without_loss,
                "skipped_steps": record.train.skipped_steps,
                "learning_rates": record.learning_rates,
                "score": record.score,
                "score_name": record.score_name,
                "best_score": record.best_score,
                "best_epoch": record.best_epoch,
                "improved": record.improved,
                "seconds": record.seconds,
            },
            record,
        )

    def _notify(self, binding: ObserverBinding, event: Mapping[str, object]) -> None:
        """Deliver one event, recording an observer error in the journal.

        Args:
            binding: Observer to notify.
            event: Event to deliver.

        Raises:
            Exception: The observer's error, if the binding is critical.
        """
        try:
            binding.observer.emit(event)
        except Exception as error:
            # Record every observer error. Only a critical observer fails the run.
            self._write(
                {
                    "kind": "observer_error",
                    "error": repr(error),
                    "observer": type(binding.observer).__name__,
                    "critical": binding.critical,
                }
            )
            if binding.critical:
                raise

    def _write(self, event: Mapping[str, object]) -> None:
        """Append one record to ``events.jsonl`` and sync it to disk.

        Args:
            event: Either an event built by ``emit``, which has a ``"sequence"`` key, or an
                internal record with a ``"kind"`` key and its fields.
        """
        # Wrap an internal record in the same envelope as an emitted event: the record's
        # fields other than "kind" become its payload.
        if "sequence" not in event:
            event = {
                "sequence": self._sequence,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": time.monotonic() - self._started,
                "kind": event["kind"],
                "payload": {key: value for key, value in event.items() if key != "kind"},
            }
            self._sequence += 1

        # Open, append and fsync for each record, so a crash keeps every line written before.
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def read_events(directory: Path) -> Iterator[dict[str, object]]:
        """Read a run journal in publication order.

        Args:
            directory: Folder of the attempt to inspect.

        Yields:
            One event at a time, or no events if the journal does not exist.

        Raises:
            ValueError: A line does not contain a JSON object.
        """
        # Stream events so checking the final status also works for long online runs.
        path = Path(directory) / "events.jsonl"
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, start=1):
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise ValueError(f"Expected a JSON object in {path} at line {number}.")
                    yield event

    def close(self, status: RunStatus, *, primary_error: BaseException | None = None) -> None:
        """Close the observers and write the final status.

        An observer that must change its status after ``close``, for example after a later
        critical failure, implements ``set_terminal_status``.

        Args:
            status: Requested terminal status.
            primary_error: Error that the caller is already raising. When given, cleanup
                errors are attached to it as notes and not raised.

        Raises:
            BaseException: An observer cleanup error or a journal write error, only when
                ``primary_error`` is ``None``.
        """
        # A second call writes nothing, but it still lets the group attach a later error
        # and correct the observer statuses.
        if self._closed:
            self._group.finish(status, primary_error=primary_error)
            return

        # Close the observers first and journal their failures, so the terminal record
        # holds the final status.
        outcome = self._group.finish(status, primary_error=primary_error, record=self._write)
        try:
            self._write(
                {
                    "kind": "run_finished",
                    "status": outcome.status.value,
                    "error": repr(outcome.error) if outcome.error is not None else None,
                    "cleanup_failures": [repr(error) for error in outcome.failures],
                    "initialization_failed": not self._initialized,
                }
            )
        except BaseException as publication_error:
            # The terminal record is missing, so the run failed. Keep the first error as the
            # primary one, note the write error on it, and set the observers to FAILED.
            primary = outcome.error if outcome.error is not None else publication_error
            if primary is not publication_error:
                attach_cleanup_note(
                    primary, f"Terminal journal publication failed: {publication_error!r}"
                )
            self._group.finish(RunStatus.FAILED, primary_error=primary)

            # A caller that is already raising keeps its own error.
            if primary_error is None:
                raise primary from None
        finally:
            self._closed = True

        # Raise an observer cleanup failure only when the caller has no error of its own.
        if outcome.error is not None and primary_error is None:
            raise outcome.error


def read_run_status(directory: Path) -> RunStatus | None:
    """Read the final run status from ``directory/events.jsonl``.

    The LAST ``run_finished`` record wins (a journal is finalized once); ``None`` means
    the attempt never published a terminal record.

    Args:
        directory: Run attempt directory.

    Returns:
        The status of the last ``run_finished`` record, or ``None``.

    Raises:
        ValueError: A journal line is not JSON or the recorded status is unknown.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as root:
        ...     journal = RunJournal(Path(root) / "run", {"recipe": "tiny"})
        ...     journal.close(RunStatus.INTERRUPTED)
        ...     read_run_status(journal.directory)
        <RunStatus.INTERRUPTED: 'interrupted'>
    """
    # A critical observer can correct the terminal status after other observers finish.
    status: RunStatus | None = None
    for event in RunJournal.read_events(directory):
        if event.get("kind") == "run_finished":
            payload = event.get("payload")
            value = payload.get("status") if isinstance(payload, dict) else None
            status = RunStatus(value)
    return status


class RunLoggerObserver:
    """Forward runner events to a PTAF logger through an ObserverBinding.

    Backend errors warn once by default. Set raise_errors and use a critical
    ObserverBinding to make backend errors fail the run.

    Args:
        run_logger: Logger that receives the parameters, metrics and final status.
        params: Run parameters. They override startup parameters with the same name.
        raise_errors: Raise backend errors instead of warning.

    Raises:
        TypeError: If ``run_logger`` does not implement ``RunLogger``.
    """

    def __init__(
        self,
        run_logger: RunLogger,
        *,
        params: Mapping[str, object] | None = None,
        raise_errors: bool = False,
    ) -> None:
        """Bind the logger and optional parameters for one run."""
        # Import here: pyTorchAutoForge.monitoring is loaded only when a callback is built.
        from pyTorchAutoForge.monitoring import RunLogger

        if not isinstance(run_logger, RunLogger):
            raise TypeError("run_logger must implement the PTAF RunLogger methods.")
        self._logger: RunLogger = run_logger
        self._params: dict[str, object] = dict(params or {})
        self._raise_errors: bool = raise_errors

        # _warned limits the backend warning to one per run. _status is the last status
        # that the logger accepted.
        self._warned: bool = False
        self._status: RunStatus | None = None

    def _call(self, operation: Callable[[], None]) -> bool:
        """Run one logger call, warning once on failure unless errors are raised.

        Args:
            operation: Logger call to run.

        Returns:
            ``True`` if the call succeeded.
        """
        try:
            operation()
        except Exception as error:
            if self._raise_errors:
                raise

            # Warn only on the first failure, so a broken backend does not repeat it at
            # every epoch.
            if not self._warned:
                self._warned = True
                warnings.warn(f"Run logger failed: {error}", RuntimeWarning, stacklevel=3)
            return False
        return True

    def emit(self, event: Mapping[str, object]) -> None:
        """Forward parameters at startup and metrics at each global epoch.

        Args:
            event: Event with a ``"logger_data"`` entry: the startup parameters, or the
                epoch data. Other events are ignored.
        """
        # Import here because the runner also uses the journal at startup.
        from .training_plan import _VALIDATION_LOSS, EpochRecord

        data = event.get("logger_data")
        if event.get("kind") == "run_started":
            # Parameters given to this callback override the startup parameters.
            params = {**(data if isinstance(data, Mapping) else {}), **self._params}
            if params:
                self._call(lambda: self._logger.log_run_params(params))
        elif isinstance(data, EpochRecord):
            # Keep the stage counters separate until all logger keys are checked.
            counters = {
                "stage_index": float(data.progress.stage_index),
                "stage_epoch": float(data.progress.stage_epoch),
                "optimizer_steps": float(data.progress.optimizer_steps),
            }

            # Pass the rate of group zero as current_lr and name the other groups by index.
            for index, rate in enumerate(data.learning_rates[1:], start=1):
                counters[f"learning_rate/{index}"] = rate

            # Report the best score and epoch as soon as the runner has selected them.
            if data.best_score is not None:
                counters["best_score"] = data.best_score

            if data.best_epoch is not None:
                counters["best_epoch"] = float(data.best_epoch)

            # Share the same split and loss names across run loggers.
            train = _observers.result_metrics(data.train, counters)
            valid = (
                _observers.result_metrics(data.validation) if data.validation is not None else None
            )

            # Report best_valid_loss only when the best score is a validation loss.
            self._call(
                lambda: self._logger.log_epoch_data(
                    data.progress.global_epoch,
                    train,
                    valid_metrics=valid,
                    current_lr=data.learning_rates[0] if data.learning_rates else None,
                    best_valid_loss=data.best_score
                    if data.score_name == _VALIDATION_LOSS
                    else None,
                )
            )

    def close(self, status: RunStatus) -> None:
        """Mark the run finished, failed or killed and let the logger finish its output.

        Args:
            status: Terminal status of the run.
        """
        self.set_terminal_status(status)

    def set_terminal_status(self, status: RunStatus) -> None:
        """Keep the backend consistent if observer cleanup changes the outcome.

        Args:
            status: Final status. A status equal to the last accepted one is ignored.
        """
        if status is self._status:
            return
        terminal = {
            RunStatus.COMPLETED: self._logger.mark_run_finished,
            RunStatus.FAILED: self._logger.mark_run_failed,
            RunStatus.INTERRUPTED: self._logger.mark_run_killed,
        }

        # Remember the status only if the logger accepted it, so a later call can retry.
        if self._call(terminal[status]):
            self._status = status
