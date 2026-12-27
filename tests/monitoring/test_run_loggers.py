"""Tests for monitoring run logger backends."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import mlflow
import pytest
import torch
from mlflow.exceptions import MlflowException

from pyTorchAutoForge.monitoring import (
    CompositeRunLogger,
    MetricSplit,
    MlflowRunLogger,
    RunLogger,
    TensorBoardRunLogger,
)


@dataclass
class DummyMetrics:
    """Metric container exposing scalar and non-scalar values."""

    loss: float = 1.0
    mean_abs_err: tuple[float, float] = (2.0, 3.0)
    sample_values: tuple[float, ...] = (4.0, 5.0)
    label: str = "ignored"

    def as_dict(self) -> dict[str, Any]:
        """Return metric mapping for logger protocol."""
        return {
            "loss": self.loss,
            "mean_abs_err": self.mean_abs_err,
            "sample_values": self.sample_values,
            "label": self.label,
        }


def _reset_mlflow() -> None:
    """Close active MLflow run if one is open."""
    if mlflow.active_run() is not None:
        mlflow.end_run()


def test_mlflow_run_logger_logs_params_metrics_and_terminal_state(tmp_path: Path) -> None:
    """MLflow logger writes params, metrics, and terminal status."""
    _reset_mlflow()
    old_tracking_uri = mlflow.get_tracking_uri()
    tracking_uri = f"file://{tmp_path / 'mlruns'}"

    try:
        mlflow.set_tracking_uri(tracking_uri)
        experiment = mlflow.set_experiment("monitoring-test")
        run = mlflow.start_run(run_name="logger-test")

        logger = MlflowRunLogger(
            run_id=run.info.run_id,
            experiment_id=experiment.experiment_id,
            tracking_uri=tracking_uri,
        )
        logger.log_run_params({"batch_size": 8, "model/name": "demo"})
        logger.log_epoch_data(
            epoch_num=7,
            train_metrics=DummyMetrics(loss=0.5),
            valid_metrics={"loss": torch.tensor(0.25), "offset": (1, 2), "sample_debug": 9.0},
            current_lr=1e-3,
            best_valid_loss=0.25,
        )
        logger.mark_run_finished()

        fetched_run = mlflow.MlflowClient(
            tracking_uri=tracking_uri).get_run(run.info.run_id)
        assert fetched_run.info.status == "FINISHED"
        assert fetched_run.data.params["batch_size"] == "8"
        assert fetched_run.data.params["model/name"] == "demo"
        assert fetched_run.data.metrics["train/loss"] == 0.5
        assert fetched_run.data.metrics["train/mean_abs_err_x"] == 2.0
        assert fetched_run.data.metrics["train/mean_abs_err_y"] == 3.0
        assert "train/sample_values" not in fetched_run.data.metrics
        assert fetched_run.data.metrics["valid/loss"] == 0.25
        assert fetched_run.data.metrics["valid/offset_x"] == 1.0
        assert fetched_run.data.metrics["valid/offset_y"] == 2.0
        assert "valid/sample_debug" not in fetched_run.data.metrics
        assert fetched_run.data.metrics["train/lr"] == 1e-3
        assert fetched_run.data.metrics["valid/best_loss"] == 0.25
    finally:
        _reset_mlflow()
        mlflow.set_tracking_uri(old_tracking_uri)


def test_mlflow_run_logger_writes_to_its_tracking_uri_not_the_global_one(tmp_path: Path) -> None:
    """MLflow logger writes to the store given by tracking_uri."""
    _reset_mlflow()
    old_tracking_uri = mlflow.get_tracking_uri()
    global_uri = f"file://{tmp_path / 'mlruns_global'}"
    logger_uri = f"file://{tmp_path / 'mlruns_logger'}"

    try:
        mlflow.set_tracking_uri(global_uri)
        logger_store = mlflow.MlflowClient(tracking_uri=logger_uri)
        experiment_id = logger_store.create_experiment("logger-store")
        run_id = logger_store.create_run(experiment_id).info.run_id

        logger = MlflowRunLogger(run_id=run_id, tracking_uri=logger_uri)
        logger.log_run_params({"batch_size": 16})
        logger.log_epoch_data(
            epoch_num=2,
            train_metrics={"loss": 0.75},
            valid_metrics={"loss": 0.5},
            current_lr=0.01,
            best_valid_loss=0.5,
        )
        logger.mark_run_failed()

        fetched_run = logger_store.get_run(run_id)
        assert fetched_run.info.status == "FAILED"
        assert fetched_run.data.params == {"batch_size": "16"}
        assert fetched_run.data.metrics == {
            "train/lr": 0.01,
            "train/loss": 0.75,
            "valid/loss": 0.5,
            "valid/best_loss": 0.5,
        }
        loss_history = logger_store.get_metric_history(run_id, "train/loss")
        assert [metric.step for metric in loss_history] == [2]

        with pytest.raises(MlflowException):
            mlflow.MlflowClient(tracking_uri=global_uri).get_run(run_id)
    finally:
        _reset_mlflow()
        mlflow.set_tracking_uri(old_tracking_uri)


def test_mlflow_run_logger_ends_the_active_run_in_its_own_store(tmp_path: Path) -> None:
    """Ending the active run writes the status to the logger's store after the global URI changed."""
    _reset_mlflow()
    old_tracking_uri = mlflow.get_tracking_uri()
    logger_uri = f"file://{tmp_path / 'mlruns_logger'}"
    other_uri = f"file://{tmp_path / 'mlruns_other'}"

    try:
        mlflow.set_tracking_uri(logger_uri)
        experiment_id = mlflow.MlflowClient(tracking_uri=logger_uri).create_experiment("logger-store")
        run_id = mlflow.start_run(experiment_id=experiment_id).info.run_id
        logger = MlflowRunLogger(run_id=run_id, tracking_uri=logger_uri)

        # Change the global store while the logger's run is still active.
        mlflow.set_tracking_uri(other_uri)
        logger.mark_run_finished()

        assert mlflow.MlflowClient(tracking_uri=logger_uri).get_run(run_id).info.status == "FINISHED"
        assert mlflow.active_run() is None
        assert mlflow.get_tracking_uri() == other_uri
    finally:
        _reset_mlflow()
        mlflow.set_tracking_uri(old_tracking_uri)


def test_mlflow_run_logger_records_the_end_time_outside_end_run(tmp_path: Path) -> None:
    """A status set while another fluent run is active, or without end_run, has an end time."""
    _reset_mlflow()
    old_tracking_uri = mlflow.get_tracking_uri()
    store_uri = f"file://{tmp_path / 'mlruns'}"

    try:
        mlflow.set_tracking_uri(store_uri)
        client_ = mlflow.MlflowClient(tracking_uri=store_uri)
        experiment_id_ = client_.create_experiment("end-times")
        fluent_run_id_ = mlflow.start_run(experiment_id=experiment_id_).info.run_id
        run_ids_ = [client_.create_run(experiment_id_).info.run_id for _ in range(2)]
        logger_ = MlflowRunLogger(tracking_uri=store_uri)

        # The first run is not the active fluent run. The second call skips end_run.
        start_ms_ = int(time.time() * 1000)
        logger_.mark_run_killed(run_id=run_ids_[0])
        logger_.mark_run_failed(run_id=run_ids_[1], use_end_run=False)
        stop_ms_ = int(time.time() * 1000)

        for run_id_, status_ in zip(run_ids_, ("KILLED", "FAILED")):
            info_ = client_.get_run(run_id_).info
            assert info_.status == status_
            assert info_.end_time is not None and start_ms_ <= info_.end_time <= stop_ms_
        active_ = mlflow.active_run()
        assert active_ is not None and active_.info.run_id == fluent_run_id_
    finally:
        _reset_mlflow()
        mlflow.set_tracking_uri(old_tracking_uri)


def test_create_run_writes_to_its_tracking_uri(tmp_path: Path) -> None:
    """Logger-created runs reuse the experiment and leave the fluent run active."""
    # Use two stores: the fluent run lives in one, the run created by the loggers in the other.
    old_tracking_uri_ = mlflow.get_tracking_uri()
    fluent_uri_ = (tmp_path / "mlruns_fluent").as_uri()
    logger_uri_ = (tmp_path / "mlruns_logger").as_uri()
    experiment_name_ = "logger-experiment"
    mlflow.set_tracking_uri(fluent_uri_)

    try:
        fluent_client_ = mlflow.MlflowClient(tracking_uri=fluent_uri_)
        fluent_experiment_id_ = fluent_client_.create_experiment("fluent-experiment")
        with mlflow.start_run(
            experiment_id=fluent_experiment_id_, run_name="fluent-run", nested=True,
        ) as active_run_:
            # Two calls with the same experiment name give two distinct runs.
            first_logger_ = MlflowRunLogger.create_run(
                logger_uri_, experiment_name_, run_name="logger-run")
            second_logger_ = MlflowRunLogger.create_run(logger_uri_, experiment_name_)
            assert first_logger_.run_id is not None
            assert second_logger_.run_id is not None
            assert second_logger_.run_id != first_logger_.run_id

            # Both runs share one experiment in the logger store and keep their names. The
            # second run has the default name. The fluent run is still active.
            client_ = mlflow.MlflowClient(tracking_uri=logger_uri_)
            experiment_ = client_.get_experiment_by_name(experiment_name_)
            assert experiment_ is not None
            assert (first_logger_.experiment_id == second_logger_.experiment_id
                    == experiment_.experiment_id)
            assert client_.get_run(first_logger_.run_id).info.run_name == "logger-run"
            assert client_.get_run(second_logger_.run_id).info.run_name == "training"
            assert mlflow.active_run() is active_run_

            # Parameters and terminal states reach the logger store. Ending the run created by the loggers
            # leaves the fluent run and the global tracking URI unchanged.
            first_logger_.log_run_params({"batch_size": 8})
            first_logger_.mark_run_finished()
            second_logger_.mark_run_killed()
            finished_run_ = client_.get_run(first_logger_.run_id)
            assert finished_run_.info.status == "FINISHED"
            assert finished_run_.data.params == {"batch_size": "8"}
            assert client_.get_run(second_logger_.run_id).info.status == "KILLED"
            assert mlflow.active_run() is active_run_
            assert mlflow.get_tracking_uri() == fluent_uri_
    finally:
        mlflow.set_tracking_uri(old_tracking_uri_)


def test_mlflow_reports_invalid_names_without_losing_other_metrics(tmp_path: Path) -> None:
    """Read back the other series after MLflow rejects a custom name."""
    uri_ = (tmp_path / "tracking").as_uri()
    logger_ = MlflowRunLogger.create_run(uri_, "measurements")
    assert logger_.run_id is not None
    try:
        # Keep a valid name that could collide with a sanitized copy of acc@1.
        with pytest.raises(ValueError, match="train/acc@1"):
            logger_.log_epoch_data(
                3, {"loss": 1.0, "acc@1": 0.8, "acc_1": 0.5}, current_lr=0.125,
            )
        run_ = mlflow.MlflowClient(tracking_uri=uri_).get_run(logger_.run_id)
        assert run_.data.metrics == {"train/loss": 1.0, "train/acc_1": 0.5, "train/lr": 0.125}
    finally:
        logger_.mark_run_failed()


def test_tensorboard_run_logger_writes_run_directory_and_event_file(tmp_path: Path) -> None:
    """TensorBoard logger creates run directory and event file."""
    logger = TensorBoardRunLogger(
        run_id="run-1",
        experiment_id="exp-1",
        root_dir=str(tmp_path),
        flush_secs=1,
        max_queue=1,
    )

    logger.log_run_params({"batch_size": 4, "flag": True, "name": "demo"})
    logger.log_epoch_data(
        epoch_num=2,
        train_metrics=DummyMetrics(loss=0.75),
        valid_metrics={"loss": 0.5},
        current_lr=1e-4,
        best_valid_loss=0.5,
    )
    logger.mark_run_finished()

    log_dir = tmp_path / "exp-1" / "run-1"
    assert log_dir.is_dir()
    # Read the persisted series after the terminal status has closed the stream.
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events_ = EventAccumulator(str(log_dir)).Reload()
    assert [(item_.step, item_.value) for item_ in events_.Scalars("train/loss")] == [(2, 0.75)]
    assert [(item_.step, item_.value) for item_ in events_.Scalars("valid/loss")] == [(2, 0.5)]


def test_tensorboard_closes_each_writer_once_after_write_or_close_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate event storage failures during creation, shutdown and final cleanup."""
    writers_ = [Mock() for _ in range(4)]
    monkeypatch.setattr("torch.utils.tensorboard.SummaryWriter", Mock(side_effect=writers_))
    logger_ = TensorBoardRunLogger(root_dir=str(tmp_path), experiment_id="experiment")
    writers_[0].add_text.side_effect = OSError("header")
    with pytest.raises(OSError, match="header"):
        logger_.log_epoch_data(1, {"loss": 0.5}, run_id="first")

    # Finalization must still release the stream when the status write fails.
    logger_.log_epoch_data(1, {"loss": 0.5}, run_id="second")
    writers_[1].add_text.side_effect = OSError("status")
    with pytest.raises(OSError, match="status"):
        logger_.mark_run_killed(run_id="second")

    # A broken file must not prevent closure of the other run in the same logger.
    for name_ in ("third", "fourth"):
        logger_.log_epoch_data(1, {"loss": 0.25}, run_id=name_)
    writers_[2].close.side_effect = OSError("close")
    with pytest.raises(OSError, match="close"):
        logger_.close()
    logger_.close()
    for writer_ in writers_:
        writer_.close.assert_called_once_with()


def test_composite_logger_fans_out_to_backends() -> None:
    """Composite logger forwards calls to each backend."""

    class SpyLogger:
        """Small spy backend used to verify fan-out behavior."""

        def __init__(self) -> None:
            """Create empty call recorder."""
            self.params: list[dict[str, Any]] = []
            self.epochs: list[int] = []
            self.closed = False

        def log_run_params(self, params_dict: dict[str, Any], **_: Any) -> None:
            """Record parameter payload."""
            self.params.append(params_dict)

        def log_epoch_data(self,
                           epoch_num: int,
                           train_metrics: Any,
                           valid_metrics: Any | None = None,
                           current_lr: float | None = None,
                           best_valid_loss: float | None = None,
                           **_: Any,
                           ) -> None:
            """Record epoch number."""
            self.epochs.append(epoch_num)

        def mark_run_finished(self, **_: Any) -> None:
            """Record terminal marker."""
            self.epochs.append(-1)

        def close(self) -> None:
            """Record close call."""
            self.closed = True

    # The spies implement only the methods that this test calls.
    first = SpyLogger()
    second = SpyLogger()
    logger = CompositeRunLogger(cast(RunLogger, first), cast(RunLogger, second))

    logger.log_run_params({"x": 1})
    logger.log_epoch_data(epoch_num=3, train_metrics={"loss": 1.0})
    logger.mark_run_finished()
    logger.close()

    assert first.params == [{"x": 1}]
    assert second.params == [{"x": 1}]
    assert first.epochs == [3, -1]
    assert second.epochs == [3, -1]
    assert first.closed is True
    assert second.closed is True


@pytest.mark.parametrize(
    ("method_name", "args", "kwargs"),
    [
        ("log_run_params", ({"batch_size": 4},), {}),
        ("log_epoch_data", (), dict(
            epoch_num=3, train_metrics={"loss": 1.0}, valid_metrics={"loss": 2.0},
            current_lr=0.1, best_valid_loss=1.5,
        )),
        ("mark_run_finished", (), {}),
        ("mark_run_failed", (), {}),
        ("mark_run_killed", (), {}),
        ("close", (), {}),
    ],
)
def test_composite_logger_reaches_all_backends_after_a_failure(
    method_name: str, args: tuple[object, ...], kwargs: dict[str, object],
) -> None:
    """Keep the original event intact and report the first storage error."""
    # The first two backends fail and the third one succeeds.
    first_, second_, third_ = (Mock(spec=RunLogger if method_name != "close" else ["close"])
                                for _ in range(3))
    error_ = RuntimeError("first backend failed")
    getattr(first_, method_name).side_effect = error_
    getattr(second_, method_name).side_effect = RuntimeError("second backend failed")
    logger_ = CompositeRunLogger(first_, second_, third_)

    with pytest.raises(RuntimeError) as raised_:
        getattr(logger_, method_name)(*args, **kwargs)

    # Deliver the same event exactly once to every logger.
    assert raised_.value is error_
    for backend_ in (first_, second_, third_):
        getattr(backend_, method_name).assert_called_once_with(*args, **kwargs)


def test_monitoring_exports_are_available_from_top_level() -> None:
    """Top-level package exposes monitoring symbols through lazy export map."""
    import pyTorchAutoForge

    assert pyTorchAutoForge.MetricSplit is MetricSplit
    assert pyTorchAutoForge.MlflowRunLogger is MlflowRunLogger
    assert pyTorchAutoForge.TensorBoardRunLogger is TensorBoardRunLogger
