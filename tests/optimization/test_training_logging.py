"""Test how the training runner reports metrics, events and the terminal run status.

The tests cover the ``RunLoggerObserver`` bridge to a run logger and the handling of
non-finite or unsupported metric values in the event journal.
"""

import json

import pytest
import torch
from torch import nn

from pyTorchAutoForge.optimization.training import (
    ObserverBinding,
    RecoverySelection,
    RunLoggerObserver,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
)
from tests.training_helpers import (
    Build_supervised_engine,
    SquareStep,
    Supervised_batches,
)


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (None, "finished"),
        (ValueError("input"), "failed"),
        (KeyboardInterrupt(), "killed"),
    ],
)
def test_run_logger_observer_reports_metrics_and_terminal_status(tmp_path, error, status):
    class RecordingLogger:
        """Run logger that records every call instead of writing anywhere."""

        def __init__(self):
            self.params = []
            self.epochs = []
            self.statuses = []

        def log_run_params(self, params_dict):
            self.params.append(params_dict)

        def log_epoch_data(
            self, epoch_num, train_metrics, valid_metrics, current_lr, best_valid_loss
        ):
            self.epochs.append(
                (epoch_num, train_metrics, valid_metrics, current_lr, best_valid_loss)
            )

        def mark_run_finished(self):
            self.statuses.append("finished")

        def mark_run_failed(self):
            self.statuses.append("failed")

        def mark_run_killed(self):
            self.statuses.append("killed")

    logger = RecordingLogger()
    callback = RunLoggerObserver(logger, params={"seed": 71})
    runner = TrainingPlanRunner(
        Build_supervised_engine(),
        TrainingPlan("recording", (TrainingStage("fit", 1),)),
        run_dir=tmp_path / "run",
        observers=[ObserverBinding(callback, critical=True)],
    )

    # The loader factory raises the parametrized error before the first batch, so a
    # failing run logs no epoch.
    def batches(progress):
        if error is not None:
            raise error
        return Supervised_batches()

    if error is None:
        runner.run(batches, validation_loader=batches)

        # Hand-derived values for weight w = 1, input 1 and target 0:
        # - train loss before the step: (1 * 1 - 0)^2 = 1.
        # - MSE gradient 2 * w = 2, so SGD at lr 0.25 gives w = 1 - 0.25 * 2 = 0.5.
        # - validation loss after the step: 0.5^2 = 0.25, which is also the best score.
        # - the fourth entry is the learning rate 0.25.
        assert logger.epochs == [
            (
                1,
                {
                    "loss": 1.0,
                    "loss_term/target": 1.0,
                    "stage_index": 0,
                    "stage_epoch": 1,
                    "optimizer_steps": 1,
                    "best_score": 0.25,
                    "best_epoch": 1,
                },
                {"loss": 0.25, "loss_term/target": 0.25},
                0.25,
                0.25,
            ),
        ]
    else:
        with pytest.raises(type(error)):
            runner.run(batches, validation_loader=batches)
        assert logger.epochs == []

    # Every run logs its parameters once and ends with the matching terminal status.
    # Logger data goes to the callback only and stays out of the event journal.
    assert len(logger.params) == 1
    assert logger.params[0]["seed"] == 71
    assert logger.params[0]["stages"] == ["fit"]
    assert logger.statuses == [status]
    assert "logger_data" not in (runner.run_dir / "events.jsonl").read_text()


@pytest.mark.integration
def test_nonfinite_metric_is_null_and_flagged_without_losing_checkpoint(tmp_path):
    from pyTorchAutoForge.optimization.training import TrainingPlan, TrainingPlanRunner

    # The metrics return a NaN and an object that JSON cannot encode.
    class Metrics:
        """Metrics stub whose final values cannot be written as finite JSON numbers."""

        def reset(self):
            pass

        def update(self, result):
            pass

        def compute(self):
            return {"undefined": float("nan"), "unsupported": object()}

    model = nn.Linear(1, 1)
    engine = TrainingEngine(
        model, torch.optim.SGD(model.parameters(), 0.01), SquareStep(), metrics=Metrics()
    )
    runner = TrainingPlanRunner(
        engine,
        TrainingPlan("metrics-v1", (TrainingStage("train", 1),)),
        run_dir=tmp_path / "run",
        recovery=RecoverySelection.full(),
    )
    runner.run(lambda progress: [torch.ones(1, 1)])

    # The bad metric values must not stop the recovery checkpoint from being written.
    assert (tmp_path / "run" / "recovery" / "last.pt").exists()

    # The journal stores both bad values as null and records one degradation event.
    events = [
        json.loads(line) for line in (tmp_path / "run" / "events.jsonl").read_text().splitlines()
    ]
    epoch = next(event for event in events if event["kind"] == "epoch_finished")
    assert epoch["payload"]["train_metrics"]["undefined"] is None
    assert epoch["payload"]["train_metrics"]["unsupported"] is None
    assert any(event["kind"] == "event_values_replaced" for event in events)
