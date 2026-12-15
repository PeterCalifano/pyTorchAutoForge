"""Check the training console output and the engine's batch hook on runs with known losses."""

import io
import re
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from pyTorchAutoForge.optimization import (
    ConsoleMode,
    ModelTrainingManager,
    ModelTrainingManagerConfig,
    TaskType,
    TrainingEngine,
    TrainingStep,
)
from pyTorchAutoForge.optimization.training import BatchProgress, MeanLoss, TrainingPhase

# One sample with input 1 and target 3. A zero weight predicts 0 before the first update.
_BATCHES = [(torch.ones(1, 1), torch.tensor([[3.0]]))]


class _Terminal(io.StringIO):
    """Text stream that reports itself as an interactive terminal."""

    def isatty(self) -> bool:
        return True


def _Fit_two_terms(config: ModelTrainingManagerConfig) -> None:
    """Fit w on (w - 3)^2 + 0.5 (w - 1)^2 from w = 0, validating on the same batch."""
    model_ = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model_.weight)

    # Reconstruct the input with half the weight of the target term.
    reconstruction_ = MeanLoss(
        "reconstruction", nn.MSELoss(), target=lambda batch: batch[0], coefficient=0.5
    )
    step_ = TrainingStep.paired(nn.MSELoss(), losses=[reconstruction_])
    ModelTrainingManager(model_, None, config, training_step=step_).fit(_BATCHES, _BATCHES)


def _Config(
    tmp_path: Path, console: ConsoleMode, log_every_n_steps: int = 0
) -> ModelTrainingManagerConfig:
    """Train two epochs with plain SGD, so that each loss follows from w = 0 by hand."""
    return ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        epochs=2,
        optimizer=torch.optim.SGD,
        learning_rate=0.1,
        momentum=0.0,
        mlflow_logging=False,
        device="cpu",
        checkpoint_dir=tmp_path,
        console=console,
        log_every_n_steps=log_every_n_steps,
    )


def test_plain_console_prints_header_epochs_terms_and_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _Fit_two_terms(_Config(tmp_path, ConsoleMode.PLAIN, log_every_n_steps=1))
    lines_ = capsys.readouterr().out.splitlines()

    # The gradient at w = 0 is 2 (0 - 3) + (0 - 1) = -7, so w = 0.7 after the first update
    # and 1.19 after the second. Training sees w = 0 and 0.7, validation 0.7 and 1.19.
    assert lines_[0] == (
        "PTAF training  trained_model  │  cpu  │  1 trainable parameter  │  1 stage, 2 epochs"
    )
    assert re.fullmatch(r"run folder .*/trained_model-[0-9a-f]{32}", lines_[1])
    assert lines_[2] == "stage train  target + reconstruction, SGD, lr 1.0e-01"
    assert lines_[3] == "train │ 1 optimizer update"
    assert re.fullmatch(
        r"epoch 1/2 │ train 9\.5 │ valid 5\.335 ★ best │ lr 1\.0e-01 │ \d+\.\d\d s", lines_[4]
    )
    assert lines_[5] == "          └ train = target 9 + 0.5 × reconstruction 1"
    assert lines_[6] == "train │ 2 optimizer updates"
    assert re.fullmatch(
        r"epoch 2/2 │ train 5\.335 │ valid 3\.294 ★ best │ lr 1\.0e-01 │ \d+\.\d\d s", lines_[7]
    )
    assert lines_[8] == "          └ train = target 5.29 + 0.5 × reconstruction 0.09"
    assert re.fullmatch(
        r"✔ done in \d+\.\d s  │  best valid 3\.294 at epoch 2  │  saved .*/model\.pth", lines_[9]
    )
    assert len(lines_) == 10

    # Plain output never contains an escape code.
    assert not any("\033" in line_ for line_ in lines_)


def test_quiet_console_from_yaml_prints_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Read the mode as a YAML value, as the other enum settings are.
    settings_ = tmp_path / "training.yaml"
    settings_.write_text(
        "tasktype: regression\n"
        "epochs: 2\n"
        "optimizer: SGD\n"
        "learning_rate: 0.1\n"
        "momentum: 0.0\n"
        "mlflow_logging: false\n"
        "device: cpu\n"
        f"checkpoint_dir: '{tmp_path}'\n"
        "console: quiet\n"
        "log_every_n_steps: 1\n"
    )
    config_ = ModelTrainingManagerConfig.load_from_yaml(settings_)
    assert config_.console is ConsoleMode.QUIET

    _Fit_two_terms(config_)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("no_color", ["", "1"])
def test_auto_console_on_a_terminal_draws_bars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_color: str
) -> None:
    # On the main thread, a terminal turns AUTO into LIVE. An empty NO_COLOR keeps colors.
    terminal_ = _Terminal()
    monkeypatch.setattr(sys, "stdout", terminal_)
    monkeypatch.setenv("NO_COLOR", no_color)
    _Fit_two_terms(_Config(tmp_path, ConsoleMode.AUTO))
    output_ = terminal_.getvalue()
    text_ = _Strip_ansi(output_)

    # Each one-batch phase draws its full bar with the running loss once, then clears it.
    assert re.search(r"epoch 1/2 │ training ━+ 1/1 batches \S+ │ loss 9\.5", text_)
    assert re.search(r"epoch 1/2 │ validating ━+ 1/1 batches \S+ │ loss 5\.335", text_)
    assert re.search(r"epoch 2/2 │ train 5\.335 │ valid 3\.294 ★ best", text_)
    assert "✔ done in" in text_

    # NO_COLOR removes every escape code, including the color of the bar.
    assert ("\033[" in output_) is (no_color == "")


def test_engine_reports_each_batch_and_running_loss() -> None:
    # Fit w * 1 to the target 2 from w = 0 with SGD at rate 0.25: w becomes 1, then 1.5.
    model_ = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model_.weight)
    reports_: list[BatchProgress] = []
    engine_ = TrainingEngine(
        model_,
        torch.optim.SGD(model_.parameters(), lr=0.25),
        TrainingStep.paired(nn.MSELoss()),
        on_batch_end=reports_.append,
    )

    # The batch limit caps the expected length of the three-batch loader.
    ones_ = torch.ones(1, 1)
    train_ = [(ones_, torch.tensor([[2.0]]))] * 3
    trained_ = engine_.train_epoch(train_, max_batches=2)

    # Validate w = 1.5 on targets 2, 3 and 1.5: squared errors 0.25, 2.25 and 0.
    valid_ = [(ones_, torch.tensor([[target_]])) for target_ in (2.0, 3.0, 1.5)]
    validated_ = engine_.evaluate(valid_)

    seen_ = [
        (report_.phase, report_.batches_done, report_.total_batches, report_.running_loss())
        for report_ in reports_
    ]
    assert seen_ == [
        (TrainingPhase.TRAIN, 1, 2, 4.0),
        (TrainingPhase.TRAIN, 2, 2, 2.5),
        (TrainingPhase.VALIDATE, 1, 3, 0.25),
        (TrainingPhase.VALIDATE, 2, 3, 1.25),
        (TrainingPhase.VALIDATE, 3, 3, pytest.approx(2.5 / 3)),
    ]

    # The last report of each phase holds the phase loss.
    assert reports_[1].running_loss() == trained_.loss
    assert reports_[-1].running_loss() == pytest.approx(validated_.loss)


def _Strip_ansi(text: str) -> str:
    """Remove the ANSI escape codes from the text."""
    return re.sub(r"\033\[[0-9;]*m", "", text)
