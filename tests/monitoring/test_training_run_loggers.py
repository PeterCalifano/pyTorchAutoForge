"""Test the MLflow, TensorBoard and composite run loggers through the staged training API.

The tests drive real MLflow and TensorBoard backends from ``TrainingPlanRunner`` and
``RunJournal``. They check the logged metrics, the terminal run status after failures and
interruptions, and that a resumed attempt and an unrelated run keep their own status.
"""

import copy
import json
from pathlib import Path
from typing import cast

import pytest
import torch
from torch import nn

from pyTorchAutoForge.monitoring import (
    CompositeRunLogger,
    MlflowRunLogger,
    RunLogger,
    TensorBoardRunLogger,
)
from pyTorchAutoForge.optimization.training import (
    MeanLoss,
    ObserverBinding,
    RecoverySelection,
    RunJournal,
    RunLoggerObserver,
    RunStatus,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
)
from tests.training_helpers import Build_tensor_dataset_step

pytestmark = pytest.mark.integration


def test_manager_logs_the_optimizer_and_trainable_weights_of_each_stage(tmp_path: Path) -> None:
    """Check effective stage parameters in both backends using a two-weight network."""
    from pyTorchAutoForge.optimization import ModelTrainingManager, ModelTrainingManagerConfig, TaskType

    mlflow_ = pytest.importorskip("mlflow")
    events_ = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")

    # Freeze the first weight, then unfreeze it with a lower learning rate than the head.
    def Train_head(model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.SGD(model.get_submodule("1").parameters(), lr=0.25, momentum=0.5)

    def Train_both(model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.AdamW([
            {"params": model.get_submodule("0").parameters(), "lr": 0.0625},
            {"params": model.get_submodule("1").parameters(), "lr": 0.125},
        ])

    plan_ = TrainingPlan("transfer", (
        TrainingStage("head", 1, trainable_patterns=("1.*",), optimizer_factory=Train_head,
                      reset_optimizer=True),
        TrainingStage("both", 1, trainable_patterns=("*",), optimizer_factory=Train_both,
                      reset_optimizer=True),
    ))
    # The stage factories replace the optimizer requested in the configuration.
    uri_ = (tmp_path / "store").as_uri()
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION, plan=plan_, device="cpu", checkpoint_dir=tmp_path,
        optimizer=torch.optim.Adam, learning_rate=0.006, momentum=0.9,
        mlflow_logging=True, mlflow_experiment_name="transfer", mlflow_tracking_uri=uri_,
    )
    logger_ = TensorBoardRunLogger(root_dir=str(tmp_path / "events"), run_id="fit")
    network_ = nn.Sequential(nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False))
    manager_ = ModelTrainingManager(network_, nn.MSELoss(), config_, run_logger=logger_)
    batch_ = [(torch.ones(1, 1), torch.ones(1, 1))]
    manager_.fit(batch_, batch_)

    # Read the stores independently. Each stage has its own immutable parameter keys.
    client_ = mlflow_.MlflowClient(tracking_uri=uri_)
    experiment_ = client_.get_experiment_by_name("transfer")
    run_, = client_.search_runs([experiment_.experiment_id])
    params_ = run_.data.params
    assert params_["stage/0/optimizer"] == "SGD"
    assert params_["stage/1/optimizer"] == "AdamW"
    assert "optimizer" not in params_ and "stage/1/param_groups/0/momentum" not in params_
    path_, = (tmp_path / "events").rglob("events.out.tfevents.*")
    stream_ = events_.EventAccumulator(str(path_)).Reload()
    for key_, value_ in {
        "stage/0/num_trainable_parameters": 1,
        "stage/1/num_trainable_parameters": 2,
        "stage/0/param_groups/0/lr": 0.25,
        "stage/0/param_groups/0/momentum": 0.5,
        "stage/1/param_groups/0/lr": 0.0625,
        "stage/1/param_groups/1/lr": 0.125,
    }.items():
        assert float(params_[key_]) == value_
        point_, = stream_.Scalars(f"params/{key_}")
        assert point_.value == value_
    for index_, optimizer_ in enumerate(("SGD", "AdamW")):
        text_, = stream_.Tensors(f"params/stage/{index_}/text_summary")
        assert json.loads(text_.tensor_proto.string_val[0])[f"stage/{index_}/optimizer"] == optimizer_


def test_real_loggers_record_stage_epochs_metrics_and_run_status(tmp_path):
    mlflow_module = pytest.importorskip("mlflow")
    accumulator_module = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )

    # Log to a local MLflow store and a TensorBoard folder through one composite logger.
    tracking_uri = (tmp_path / "mlruns").as_uri()
    logger = MlflowRunLogger.create_run(
        tracking_uri, "integration", run_name="staged training"
    )
    tensorboard_root = tmp_path / "tensorboard"
    tensorboard = TensorBoardRunLogger(
        run_id="integration", root_dir=str(tensorboard_root)
    )
    callback = RunLoggerObserver(
        CompositeRunLogger(logger, tensorboard), params={"seed": 7}, raise_errors=True
    )

    # The learning rate is 0, so the weight stays 1 and every epoch has the same losses.
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1)
    # Add a penalty independent of the labels and log both unweighted means.
    penalty = MeanLoss("magnitude", nn.L1Loss(), target=lambda batch: batch[2], coefficient=0.5)
    step = TrainingStep.paired(nn.MSELoss(), name="mse", losses=[penalty])
    runner = TrainingPlanRunner(
        TrainingEngine(model, torch.optim.SGD(model.parameters(), lr=0), step),
        TrainingPlan(
            "real-loggers", (TrainingStage("first", 1), TrainingStage("second", 1))
        ),
        run_dir=tmp_path / "run",
        observers=[ObserverBinding(callback, critical=True)],
    )

    # Compare predictions to one for supervision and zero for the magnitude penalty.
    ones = torch.ones(2, 1)
    zeros = torch.zeros(2, 1)
    runner.run(
        lambda progress: [(2 * ones, ones, zeros)],
        validation_loader=lambda progress: [(3 * ones, ones, zeros)],
    )

    # Read the weighted objectives with their component means from each backend.
    # Training gives (2 - 1)^2 + 2/2 = 2. Validation gives (3 - 1)^2 + 3/2 = 5.5.
    client = mlflow_module.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(logger.run_id)
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "staged training"
    assert run.data.params["seed"] == "7"
    assert run.data.params["stages"] == "['first', 'second']"
    assert [
        (row.step, row.value)
        for row in client.get_metric_history(logger.run_id, "train/stage_index")
    ] == [(1, 0), (2, 1)]
    assert run.data.metrics["train/best_score"] == 5.5

    # Read the same two global epochs from the single TensorBoard event file.
    path, = tensorboard_root.rglob("events.out.tfevents.*")
    accumulator = accumulator_module.EventAccumulator(str(path)).Reload()
    for key, value in {
        "train/loss_term/mse": 1.0,
        "train/loss_term/magnitude": 2.0,
        "train/loss": 2.0,
        "valid/loss_term/mse": 4.0,
        "valid/loss_term/magnitude": 3.0,
        "valid/loss": 5.5,
    }.items():
        assert run.data.metrics[key] == value
        assert [(row.step, row.value) for row in accumulator.Scalars(key)] == [
            (1, value),
            (2, value),
        ]


@pytest.mark.parametrize("interrupted", [False, True])
def test_real_backend_failed_interrupted_and_resumed_attempts_remain_isolated(
    tmp_path, interrupted
):
    mlflow = pytest.importorskip("mlflow")
    MlflowClient = mlflow.MlflowClient
    pytest.importorskip("tensorboard")


    # The test sets the global MLflow tracking URI, so it keeps the original one to restore
    # it at the end. The unrelated run lives in another store and must stay RUNNING.
    original_uri = mlflow.get_tracking_uri()
    external_uri = (tmp_path / "external").as_uri()
    logger_uri = (tmp_path / "logger").as_uri()
    unrelated = MlflowRunLogger.create_run(external_uri, "unrelated")
    initial = nn.Linear(2, 1)
    plan = TrainingPlan("lifecycle-v1", (TrainingStage("train", 2),))

    # The loader fails in the first epoch, with an interruption or a plain error.
    def failed_loader(progress):
        if progress.stage_epoch == 1:
            if interrupted:
                raise KeyboardInterrupt("requested interruption")
            raise RuntimeError("training input failure")
        return [(torch.ones(2, 2),)]

    try:
        # First attempt: the run created by the logger must end KILLED or FAILED.
        mlflow.set_tracking_uri(external_uri)
        run_logger = MlflowRunLogger.create_run(logger_uri, "logger")
        tensorboard = TensorBoardRunLogger(
            run_id=run_logger.run_id, root_dir=str(tmp_path / "failed-events")
        )
        callback = RunLoggerObserver(
            CompositeRunLogger(run_logger, tensorboard), raise_errors=True
        )
        model = copy.deepcopy(initial)
        failed = TrainingPlanRunner(
            TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), Build_tensor_dataset_step()),
            plan,
            run_dir=tmp_path / "failed",
            observers=[
                ObserverBinding(callback, critical=True),
            ],
            recovery=RecoverySelection.full(),
        )
        expected_exception = KeyboardInterrupt if interrupted else RuntimeError
        with pytest.raises(expected_exception):
            failed.run(failed_loader)

        client = MlflowClient(tracking_uri=logger_uri)
        assert client.get_run(run_logger.run_id).info.status == (
            "KILLED" if interrupted else "FAILED"
        )
        assert (
            MlflowClient(tracking_uri=external_uri)
            .get_run(unrelated.run_id)
            .info.status
            == "RUNNING"
        )

        # Second attempt: resume from the recovery checkpoint of the failed attempt in a
        # new run directory and with a new MLflow run.
        resumed_backend = MlflowRunLogger.create_run(logger_uri, "logger")
        restored_model = copy.deepcopy(initial)
        resumed = TrainingPlanRunner(
            TrainingEngine(
                restored_model,
                torch.optim.SGD(restored_model.parameters(), 0.01),
                Build_tensor_dataset_step(),
            ),
            plan,
            run_dir=tmp_path / "resumed",
            observers=[
                ObserverBinding(
                    RunLoggerObserver(resumed_backend, raise_errors=True), critical=True
                )
            ],
            recovery=RecoverySelection.full(),
        )
        resumed.run(lambda progress: [(torch.ones(2, 2),)], resume=tmp_path / "failed")

        # The resumed run finishes, the failed run keeps its status, the global tracking URI
        # is unchanged, and the manifest names the checkpoint the run resumed from.
        assert client.get_run(resumed_backend.run_id).info.status == "FINISHED"
        assert client.get_run(run_logger.run_id).info.status == (
            "KILLED" if interrupted else "FAILED"
        )
        assert mlflow.get_tracking_uri() == external_uri
        manifest = json.loads((tmp_path / "resumed" / "manifest.json").read_text())
        assert manifest["resume"].endswith("last.pt")
    finally:
        unrelated.mark_run_finished()
        mlflow.set_tracking_uri(original_uri)


@pytest.mark.parametrize(
    ("error", "critical", "status", "remote"),
    [
        (RuntimeError("critical close"), True, RunStatus.FAILED, "FAILED"),
        (
            KeyboardInterrupt("close interrupted"),
            False,
            RunStatus.INTERRUPTED,
            "KILLED",
        ),
        (SystemExit(7), False, RunStatus.INTERRUPTED, "KILLED"),
    ],
)
def test_real_mlflow_terminal_state_is_corrected_after_later_close_failure(
    tmp_path, error, critical, status, remote
):
    MlflowClient = pytest.importorskip("mlflow").MlflowClient

    class CountingCallback(RunLoggerObserver):
        """MLflow callback that counts its close calls."""

        closes = 0

        def close(self, status):
            self.closes += 1
            super().close(status)

    class LaterFailure:
        """Observer that raises the parametrized error when it is closed."""

        closes = 0

        def emit(self, event):
            pass

        def close(self, status):
            self.closes += 1
            raise error

    class Tail:
        """Observer after the failing one, which must still be closed."""

        closes = 0

        def emit(self, event):
            pass

        def close(self, status):
            self.closes += 1


    # The MLflow callback closes before the failing observer, so it first reports the
    # requested status and must be corrected afterwards.
    uri = (tmp_path / "mlruns").as_uri()
    logger = MlflowRunLogger.create_run(uri, "terminal")
    backend, failing, tail = (
        CountingCallback(logger, raise_errors=True),
        LaterFailure(),
        Tail(),
    )
    journal = RunJournal(
        tmp_path / "run",
        {},
        observers=[
            ObserverBinding(backend, critical=True),
            ObserverBinding(failing, critical=critical),
            ObserverBinding(tail),
        ],
    )

    # The NaN metric makes the journal write an event_values_replaced record.
    journal.emit(
        "epoch_finished",
        {
            "global_epoch": 1,
            "train_loss": 0.1,
            "train_metrics": {"undefined": float("nan")},
        },
    )

    # The first close raises the observer error. The second close, as a caller would do in
    # its error handler, only corrects the statuses and closes nothing again.
    with pytest.raises(type(error)) as captured:
        journal.close(RunStatus.COMPLETED)
    journal.close(status, primary_error=captured.value)

    assert backend.closes == failing.closes == tail.closes == 1
    assert MlflowClient(tracking_uri=uri).get_run(logger.run_id).info.status == remote

    # The journal holds one terminal record with the final status. The degraded record
    # lists the issues without a copy of the original payload.
    events = [
        json.loads(line)
        for line in (journal.directory / "events.jsonl").read_text().splitlines()
    ]
    terminal = [event for event in events if event["kind"] == "run_finished"]
    assert len(terminal) == 1
    assert terminal[0]["payload"]["status"] == status.value
    degraded = next(
        event for event in events if event["kind"] == "event_values_replaced"
    )
    assert degraded["payload"]["issues"]
    assert "payload" not in degraded["payload"]


def test_composite_finalizes_later_backends_after_a_terminal_failure():
    class FailingLogger:
        """Logger that cannot write its terminal status."""

        def mark_run_failed(self):
            raise OSError("cannot write status")

    class RecordingLogger:
        """Logger that records that it was marked failed."""

        failed = False

        def mark_run_failed(self):
            self.failed = True

    # Both doubles implement only mark_run_failed, the one method this test calls.
    recording = RecordingLogger()
    logger = CompositeRunLogger(cast(RunLogger, FailingLogger()), cast(RunLogger, recording))

    # The composite raises the first error only after it has reached every backend.
    with pytest.raises(OSError, match="cannot write status"):
        logger.mark_run_failed()
    assert recording.failed
