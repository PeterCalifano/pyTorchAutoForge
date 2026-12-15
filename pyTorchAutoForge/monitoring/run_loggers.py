"""Generic MLflow and TensorBoard run loggers."""

from __future__ import annotations

import json
import time
from contextlib import ExitStack, closing
from dataclasses import fields, is_dataclass
from enum import Enum
from numbers import Number, Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping

from .run_logger_protocol import MetricInput, MetricSplit, MetricsAsDict, RunLogger

# The loggers import MLflow and TensorBoard inside the methods that use them, so that importing
# this module does not load either package. These imports serve the type annotations only.
if TYPE_CHECKING:
    from mlflow import MlflowClient
    from torch.utils.tensorboard import SummaryWriter


def _Flatten_run_params(params: Mapping[str, object]) -> dict[str, object]:
    """Keep nested parameter names distinct without copying live objects.

    Args:
        params: Parameters that can contain mappings and dataclass instances.

    Returns:
        Scalar values keyed by their slash-separated paths.

    Raises:
        ValueError: A nested path conflicts with an explicit parameter key.
    """
    values_: dict[str, object] = {}

    def _Add_value(key: str, value: object) -> None:
        # Read fields in place. Dataclass asdict would copy models and optimizers.
        if is_dataclass(value) and not isinstance(value, type):
            value = {item_.name: getattr(value, item_.name) for item_ in fields(value)}
        if isinstance(value, Mapping):
            for name_, entry_ in value.items():
                _Add_value(f"{key}/{name_}" if key else str(name_), entry_)
            return

        # Do not let a caller-supplied path overwrite a nested value.
        if key in values_:
            raise ValueError(f"Duplicate run parameter {key!r}.")
        values_[key] = value.value if isinstance(value, Enum) else value

    _Add_value("", params)
    return values_


def _Epoch_metrics(
    train: MetricInput,
    valid: MetricInput | None,
    current_lr: float | None,
    best_valid_loss: float | None,
) -> dict[str, float]:
    """Name scalar metrics once for every tracking backend.

    Args:
        train: Metrics of the training epoch.
        valid: Optional validation metrics.
        current_lr: Learning rate of the first parameter group.
        best_valid_loss: Best validation loss through this epoch.

    Returns:
        Scalar metrics with the split prefix and separate x and y values for pairs.

    Raises:
        TypeError: A metric container provides neither a mapping nor ``as_dict()``.
    """
    values_: dict[str, float] = {}
    for split_, metrics_ in ((MetricSplit.TRAIN, train), (MetricSplit.VALID, valid)):
        if metrics_ is None:
            continue
        if isinstance(metrics_, MetricsAsDict):
            metrics_ = metrics_.as_dict()
        if not isinstance(metrics_, Mapping):
            raise TypeError("Pass a mapping of metrics or an object with as_dict().")

        # Keep per-sample data out of run logs. Read scalar tensors without
        # requiring PyTorch to import a logger or converting an entire array.
        for key_, value_ in metrics_.items():
            if key_.startswith("sample_"):
                continue
            name_ = f"{split_.value}/{key_}"
            if getattr(value_, "ndim", None) == 0 and callable(getattr(value_, "item", None)):
                value_ = value_.item()
            if isinstance(value_, Real):
                values_[name_] = float(value_)
            elif isinstance(value_, tuple) and len(value_) == 2 and all(
                isinstance(component_, Real) for component_ in value_
            ):
                values_[f"{name_}_x"] = float(value_[0])
                values_[f"{name_}_y"] = float(value_[1])

    # The scheduler and selection have precedence over metrics with the same keys.
    if current_lr is not None:
        values_["train/lr"] = float(current_lr)
    if best_valid_loss is not None:
        values_["valid/best_loss"] = float(best_valid_loss)
    return values_


_TerminalStatus = Literal["FINISHED", "FAILED", "KILLED"]


class MlflowRunLogger:
    """Logger for MLflow experiment tracking."""

    # Public API
    def __init__(self,
                 run_id: str | None = None,
                 experiment_id: str | None = None,
                 tracking_uri: str | None = None,
                 mlflow_client: MlflowClient | None = None,
                 ) -> None:
        """Create MLflow logger bound to optional run context.

        Parameters
        ----------
        run_id
            Explicit MLflow run identifier. If omitted, active run is used.
        experiment_id
            Optional MLflow experiment identifier.
        tracking_uri
            Optional tracking URI. Defaults to the MLflow tracking URI at
            construction time. Params, metrics and run status are written
            to this store.
        mlflow_client
            Optional preconfigured client, useful for tests. Replaces the
            client built from ``tracking_uri``.
        """
        import mlflow
        from mlflow import MlflowClient

        # Only create_run sets this flag. It marks a run that this logger created through its
        # own client, so that its terminal status bypasses the fluent active-run stack.
        self._created_by_logger: bool = False
        self.run_id = run_id
        self.experiment_id = experiment_id
        self.tracking_uri = tracking_uri if tracking_uri is not None else mlflow.get_tracking_uri()
        self.mlflow_client = (
            mlflow_client
            if mlflow_client is not None
            else MlflowClient(tracking_uri=self.tracking_uri)
        )

    @classmethod
    def create_run(
        cls, tracking_uri: str | None, experiment_name: str, *, run_name: str = "training"
    ) -> MlflowRunLogger:
        """Create a named run through a dedicated client.

        Args:
            tracking_uri: Store URI for all writes, or None for the current store.
            experiment_name: Existing or new experiment name in the store.
            run_name: Display name for the new run.

        Returns:
            A logger bound to the new run. Marking it terminal uses the client
            without changing MLflow's fluent tracking URI or active-run stack.
        """
        from mlflow import MlflowClient
        from mlflow.exceptions import MlflowException

        # Write through a dedicated client, so that the fluent tracking URI and active run of
        # the caller stay unchanged.
        client_ = MlflowClient(tracking_uri=tracking_uri)

        # Two Optuna jobs can create the same experiment concurrently. Only retry
        # the lookup if another process could have created it since the first read.
        experiment_ = client_.get_experiment_by_name(experiment_name)
        if experiment_ is None:
            try:
                experiment_id_ = client_.create_experiment(experiment_name)
            except MlflowException as error_:
                if error_.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
                experiment_ = client_.get_experiment_by_name(experiment_name)
                if experiment_ is None:
                    raise
                experiment_id_ = experiment_.experiment_id
        else:
            experiment_id_ = experiment_.experiment_id

        # Create the run and mark the logger as its owner.
        run_ = client_.create_run(experiment_id_, run_name=run_name)
        logger_ = cls(run_.info.run_id, experiment_id_, tracking_uri, client_)
        logger_._created_by_logger = True
        return logger_

    def log_run_params(self,
                       params_dict: Mapping[str, Any],
                       run_id: str | None = None,
                       experiment_id: str | None = None,
                       ) -> None:
        """Log run parameters to MLflow."""
        from mlflow.entities import Param

        if not params_dict:
            print(
                "\033[38;5;208mWarning: Empty params_dict passed to log_run_params. Nothing logged.\033[0m"
            )
            return

        resolved_run_id_, _ = self._resolve_run_context(
            run_id=run_id,
            experiment_id=experiment_id,
            operation_name="run-params logging",
        )
        if resolved_run_id_ is None:
            return

        # Write through the bound client so the run is found in its own store.
        self.mlflow_client.log_batch(
            run_id=resolved_run_id_,
            params=[
                Param(key_, str(value_)) for key_, value_ in _Flatten_run_params(params_dict).items()
            ],
        )

    def log_epoch_data(self,
                       epoch_num: int,
                       train_metrics: MetricInput,
                       valid_metrics: MetricInput | None = None,
                       current_lr: float | None = None,
                       best_valid_loss: float | None = None,
                       run_id: str | None = None,
                       experiment_id: str | None = None,
                       ) -> None:
        """Write epoch metrics under their original names in the bound store.

        Raises:
            ValueError: MLflow cannot store a metric name. The logger sends the
                valid metrics first, then identifies the rejected names.
        """
        from mlflow.entities import Metric
        from mlflow.utils.validation import (
            MAX_ENTITY_KEY_LENGTH,
            path_not_unique,
            validate_param_and_metric_name,
        )

        # Resolve the run and record a single timestamp for all measurements.
        resolved_id_, _ = self._resolve_run_context(run_id, experiment_id, "epoch logging")
        if resolved_id_ is None:
            return
        values_ = _Epoch_metrics(train_metrics, valid_metrics, current_lr, best_valid_loss)
        # A single invalid key would cause MLflow to reject the other metrics as well.
        # Apply its own naming rules, including the platform-dependent character set.
        time_ms_ = int(time.time() * 1000)
        metrics_: list[Metric] = []
        invalid_: list[str] = []
        for key_, value_ in values_.items():
            if (
                len(key_) > MAX_ENTITY_KEY_LENGTH
                or not validate_param_and_metric_name(key_)
                or path_not_unique(key_)
            ):
                invalid_.append(key_)
            else:
                metrics_.append(Metric(key_, value_, time_ms_, epoch_num))

        # Keep the original names. Replacing characters can merge two different series.
        if metrics_:
            self.mlflow_client.log_batch(run_id=resolved_id_, metrics=metrics_)
        if invalid_:
            raise ValueError(
                f"Invalid MLflow metric names {invalid_!r}. Use unique paths of at most "
                f"{MAX_ENTITY_KEY_LENGTH} characters with letters, digits, spaces, underscores, "
                "hyphens, periods or slashes. Other metrics were submitted."
            )

    def mark_run_finished(self,
                          run_id: str | None = None,
                          experiment_id: str | None = None,
                          use_end_run: bool = True,
                          ) -> None:
        """Mark MLflow run as finished."""
        self._set_run_status("FINISHED", run_id, experiment_id, use_end_run)

    def mark_run_failed(self,
                        run_id: str | None = None,
                        experiment_id: str | None = None,
                        use_end_run: bool = True,
                        ) -> None:
        """Mark MLflow run as failed."""
        self._set_run_status("FAILED", run_id, experiment_id, use_end_run)

    def mark_run_killed(self,
                        run_id: str | None = None,
                        experiment_id: str | None = None,
                        use_end_run: bool = True,
                        ) -> None:
        """Mark MLflow run as killed."""
        self._set_run_status("KILLED", run_id, experiment_id, use_end_run)

    # Internal methods
    def _resolve_run_context(self,
                             run_id: str | None = None,
                             experiment_id: str | None = None,
                             operation_name: str = "logging",
                             ) -> tuple[str | None, str | None]:
        """Resolve explicit or active MLflow run context."""
        # Explicit call-level context has precedence over logger defaults.
        resolved_run_id_ = run_id or self.run_id
        resolved_experiment_id_ = experiment_id or self.experiment_id

        if resolved_run_id_ is not None:
            return resolved_run_id_, resolved_experiment_id_

        import mlflow

        active_run_ = mlflow.active_run()
        if active_run_ is None:
            print(
                f"\033[38;5;208mWarning: Skipping MLflow {operation_name}. "
                "No run_id provided and no active MLflow run.\033[0m"
            )
            return None, None

        resolved_run_id_ = active_run_.info.run_id
        if resolved_experiment_id_ is None:
            resolved_experiment_id_ = active_run_.info.experiment_id
        return resolved_run_id_, resolved_experiment_id_

    def _set_run_status(self,
                        status: _TerminalStatus,
                        run_id: str | None = None,
                        experiment_id: str | None = None,
                        use_end_run: bool = True,
                        ) -> None:
        """Set terminal MLflow run status."""
        resolved_run_id_, _ = self._resolve_run_context(
            run_id=run_id,
            experiment_id=experiment_id,
            operation_name=f"setting terminated state ({status})",
        )
        if resolved_run_id_ is None:
            return

        # A run made by create_run is ended through its own client. end_run would act on the
        # fluent active run, which belongs to the caller.
        if self._created_by_logger and resolved_run_id_ == self.run_id:
            self.mlflow_client.set_terminated(run_id=resolved_run_id_, status=status)
            return

        if use_end_run:
            import mlflow

            active_run_ = mlflow.active_run()
            if active_run_ is None:
                # No fluent run to pop, so terminate the run in the bound store.
                self.mlflow_client.set_terminated(
                    run_id=resolved_run_id_, status=status)
                return

            active_run_id_ = active_run_.info.run_id
            if active_run_id_ == resolved_run_id_:
                # Use end_run so the fluent active-run stack is cleared too. end_run writes to the
                # global store, so point the global URI at the bound store until it returns.
                global_uri_ = mlflow.get_tracking_uri()
                mlflow.set_tracking_uri(self.mlflow_client.tracking_uri)
                try:
                    mlflow.end_run(status=status)
                finally:
                    mlflow.set_tracking_uri(global_uri_)
                return

            print(
                f"\033[38;5;208mWarning: Requested end_run for run_id "
                f"'{resolved_run_id_}', but active run is '{active_run_id_}'. "
                "Ending the requested run through the client instead.\033[0m"
            )

        # Use set_terminated, which also records the end time. update_run sets the status only.
        self.mlflow_client.set_terminated(run_id=resolved_run_id_, status=status)


class TensorBoardRunLogger:
    """TensorBoard logger with MLflow-like run context."""

    # Public API
    def __init__(self,
                 run_id: str | None = None,
                 experiment_id: str | None = None,
                 root_dir: str = "runs/tensorboard",
                 flush_secs: int = 30,
                 max_queue: int = 50,
                 run_context: Any | None = None,
                 ) -> None:
        """Create TensorBoard logger bound to optional run context."""
        self.run_id = run_id
        self.experiment_id = experiment_id
        self.root_dir = root_dir
        self.flush_secs = flush_secs
        self.max_queue = max_queue
        self._writer_by_run_key: dict[tuple[str, str], SummaryWriter] = {}

        if run_context is not None:
            self.set_run_context_from_object(run_context)

    def set_run_context_from_object(self, run_context: Any) -> None:
        """Update logger run context from object exposing ``.info``."""
        resolved_run_id_, resolved_experiment_id_ = self._extract_run_info(
            run_context)
        if resolved_run_id_ is not None:
            self.run_id = resolved_run_id_
        if resolved_experiment_id_ is not None:
            self.experiment_id = resolved_experiment_id_

    def log_run_params(self,
                       params_dict: Mapping[str, Any],
                       run_id: str | None = None,
                       experiment_id: str | None = None,
                       ) -> None:
        """Log run parameters to TensorBoard text and scalar streams."""
        writer_, _, _ = self._resolve_writer(
            run_id=run_id,
            experiment_id=experiment_id,
            operation_name="run-params logging",
        )
        if writer_ is None:
            return

        # Keep a stage update separate from the run configuration in the text tab.
        summary_name_ = "params/all"
        if len(params_dict) == 1:
            name_, group_ = next(iter(params_dict.items()))
            if name_.startswith("stage/") and isinstance(group_, Mapping):
                summary_name_ = f"params/{name_}"

        # Use the same keys in the text summary and both scalar backends.
        flat_params_ = _Flatten_run_params(params_dict)
        for key_, value_ in flat_params_.items():
            if isinstance(value_, bool):
                writer_.add_scalar(f"params/{key_}", int(value_), global_step=0)
            elif isinstance(value_, Number):
                writer_.add_scalar(f"params/{key_}", float(value_), global_step=0)

        params_json_ = json.dumps(flat_params_, indent=2, default=str, sort_keys=True)
        writer_.add_text(summary_name_, params_json_, global_step=0)

    def log_epoch_data(self,
                       epoch_num: int,
                       train_metrics: MetricInput,
                       valid_metrics: MetricInput | None = None,
                       current_lr: float | None = None,
                       best_valid_loss: float | None = None,
                       run_id: str | None = None,
                       experiment_id: str | None = None,
                       ) -> None:
        """Write the same scalar series to TensorBoard, flushing once per epoch."""
        writer_, _, _ = self._resolve_writer(run_id, experiment_id, "epoch logging")
        if writer_ is None:
            return

        # Use the same names as the MLflow log so plots can compare both stores.
        values_ = _Epoch_metrics(train_metrics, valid_metrics, current_lr, best_valid_loss)
        for key_, value_ in values_.items():
            writer_.add_scalar(key_, value_, epoch_num)
        writer_.flush()

    def mark_run_finished(self,
                          run_id: str | None = None,
                          experiment_id: str | None = None,
                          ) -> None:
        """Mark TensorBoard run as finished."""
        self._set_run_status("FINISHED", run_id, experiment_id)

    def mark_run_failed(self,
                        run_id: str | None = None,
                        experiment_id: str | None = None,
                        ) -> None:
        """Mark TensorBoard run as failed."""
        self._set_run_status("FAILED", run_id, experiment_id)

    def mark_run_killed(self,
                        run_id: str | None = None,
                        experiment_id: str | None = None,
                        ) -> None:
        """Mark TensorBoard run as killed."""
        self._set_run_status("KILLED", run_id, experiment_id)

    def close(self) -> None:
        """Flush and close all open TensorBoard writers."""
        # SummaryWriter.close flushes pending events. Attempt every writer even if
        # one event file has failed, and leave no closed writer in the cache.
        with ExitStack() as cleanup_:
            for writer_ in self._writer_by_run_key.values():
                cleanup_.callback(writer_.close)
            self._writer_by_run_key.clear()

    # Internal methods
    @staticmethod
    def _extract_run_info(run_context: Any) -> tuple[str | None, str | None]:
        """Extract ``run_id`` and ``experiment_id`` from MLflow-like object."""
        run_info_ = getattr(run_context, "info", None)
        if run_info_ is None:
            return None, None
        return (
            getattr(run_info_, "run_id", None),
            getattr(run_info_, "experiment_id", None),
        )

    def _resolve_run_context(self,
                             run_id: str | None = None,
                             experiment_id: str | None = None,
                             operation_name: str = "logging",
                             ) -> tuple[str | None, str | None]:
        """Resolve TensorBoard run context from call overrides or defaults."""
        resolved_run_id_ = run_id or self.run_id
        resolved_experiment_id_ = experiment_id or self.experiment_id

        if resolved_run_id_ is not None:
            return resolved_run_id_, resolved_experiment_id_

        print(
            f"\033[38;5;208mWarning: Skipping TensorBoard {operation_name}. "
            "No run_id provided. Set one explicitly or provide an MLflow-like run context object.\033[0m"
        )
        return None, None

    @staticmethod
    def _is_uri_path(path_str: str) -> bool:
        """Return True for URI-like root paths."""
        return "://" in path_str

    def _build_log_dir(self, resolved_run_id: str, resolved_experiment_id: str | None) -> str:
        """Build TensorBoard log directory for run context."""
        experiment_component_ = resolved_experiment_id or "default_experiment"
        if self._is_uri_path(self.root_dir):
            root_dir_ = self.root_dir.rstrip("/")
            return f"{root_dir_}/{experiment_component_}/{resolved_run_id}"

        # Local paths are created immediately so SummaryWriter can open event files.
        log_dir_ = str(Path(self.root_dir) / experiment_component_ / resolved_run_id)
        Path(log_dir_).mkdir(parents=True, exist_ok=True)
        return log_dir_

    def _resolve_writer(self,
                        run_id: str | None = None,
                        experiment_id: str | None = None,
                        operation_name: str = "logging",
                        ) -> tuple[SummaryWriter | None, str | None, str | None]:
        """Return cached writer or create one for resolved run context."""
        resolved_run_id_, resolved_experiment_id_ = self._resolve_run_context(
            run_id=run_id,
            experiment_id=experiment_id,
            operation_name=operation_name,
        )
        if resolved_run_id_ is None:
            return None, None, None

        run_key_ = (resolved_experiment_id_ or "default_experiment", resolved_run_id_)
        writer_ = self._writer_by_run_key.get(run_key_)
        if writer_ is not None:
            return writer_, resolved_run_id_, resolved_experiment_id_

        from torch.utils.tensorboard import SummaryWriter

        # Reuse the writer to keep each run in a single event stream.
        writer_ = SummaryWriter(
            log_dir=self._build_log_dir(
                resolved_run_id=resolved_run_id_,
                resolved_experiment_id=resolved_experiment_id_,
            ),
            max_queue=self.max_queue,
            flush_secs=self.flush_secs,
        )
        # A failed header must still release the event writer and its background thread.
        with ExitStack() as cleanup_:
            cleanup_.callback(writer_.close)
            writer_.add_text("run/run_id", resolved_run_id_, global_step=0)
            writer_.add_text(
                "run/experiment_id", resolved_experiment_id_ or "default_experiment", global_step=0,
            )
            self._writer_by_run_key[run_key_] = writer_
            cleanup_.pop_all()
        return writer_, resolved_run_id_, resolved_experiment_id_

    def _set_run_status(self,
                           status: _TerminalStatus,
                           run_id: str | None = None,
                           experiment_id: str | None = None,
                           ) -> None:
        """Write terminal run status and close TensorBoard writer."""
        writer_, resolved_run_id_, resolved_experiment_id_ = self._resolve_writer(
            run_id=run_id,
            experiment_id=experiment_id,
            operation_name=f"setting terminated state ({status})",
        )
        if writer_ is None or resolved_run_id_ is None:
            return

        # Release the writer even if the status cannot be recorded. A subsequent
        # status correction must open a new stream instead of reusing a failed writer.
        run_key_ = (resolved_experiment_id_ or "default_experiment", resolved_run_id_)
        self._writer_by_run_key.pop(run_key_, None)
        with closing(writer_):
            writer_.add_text("run/status", status, global_step=0)


class CompositeRunLogger:
    """Send each event to every logger before raising the first backend error."""

    # Public API
    def __init__(self, *loggers: RunLogger | None) -> None:
        """Create composite logger from non-null backends."""
        self.loggers = tuple(logger_ for logger_ in loggers if logger_ is not None)

    def log_run_params(self, params_dict: Mapping[str, Any], **kwargs: Any) -> None:
        """Forward parameter logging to every backend."""
        self._call_all("log_run_params", params_dict, **kwargs)

    def log_epoch_data(self,
                       epoch_num: int,
                       train_metrics: MetricInput,
                       valid_metrics: MetricInput | None = None,
                       current_lr: float | None = None,
                       best_valid_loss: float | None = None,
                       **kwargs: Any,
                       ) -> None:
        """Forward epoch logging to every backend."""
        self._call_all(
            "log_epoch_data",
            epoch_num=epoch_num,
            train_metrics=train_metrics,
            valid_metrics=valid_metrics,
            current_lr=current_lr,
            best_valid_loss=best_valid_loss,
            **kwargs,
        )

    def _call_all(self, method_name: str, *args: Any, **kwargs: Any) -> None:
        """Send an event to all backends, including those after a failure.

        Args:
            method_name: RunLogger method or the optional close method.
            *args: Positional arguments of the selected logger method.
            **kwargs: Keyword arguments, including backend run identifiers.

        Raises:
            Exception: The first backend error, after all loggers were called.
        """
        # A temporary outage in one store must not erase the other store's history.
        first_error_: Exception | None = None
        for logger_ in self.loggers:
            try:
                if method_name == "close" and getattr(logger_, "close", None) is None:
                    continue
                getattr(logger_, method_name)(*args, **kwargs)
            except Exception as error_:
                if first_error_ is None:
                    first_error_ = error_

        if first_error_ is not None:
            raise first_error_

    def mark_run_finished(self, **kwargs: Any) -> None:
        """Mark all backends finished.

        Raises:
            Exception: The first backend failure, after every backend was called.
        """
        self._call_all("mark_run_finished", **kwargs)

    def mark_run_failed(self, **kwargs: Any) -> None:
        """Mark all backends failed.

        Raises:
            Exception: The first backend failure, after every backend was called.
        """
        self._call_all("mark_run_failed", **kwargs)

    def mark_run_killed(self, **kwargs: Any) -> None:
        """Mark all backends killed.

        Raises:
            Exception: The first backend failure, after every backend was called.
        """
        self._call_all("mark_run_killed", **kwargs)

    def close(self) -> None:
        """Close backend loggers that expose ``close``."""
        self._call_all("close")
