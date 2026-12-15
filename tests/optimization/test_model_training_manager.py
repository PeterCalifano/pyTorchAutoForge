"""Exercise the training manager through supervised fits, selections and trials."""

import json
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.api.torch import LoadModel, SaveModel
from pyTorchAutoForge.datasets import DataloaderIndex
from pyTorchAutoForge.monitoring import RunLogger
from pyTorchAutoForge.optimization import (
    CustomLossFcn,
    Freeze_model,
    ModelTrainingManager,
    ModelTrainingManagerConfig,
    TaskType,
    TrialMetric,
)
from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    EngineConfig,
    FrozenBatchNormModeSetter,
    MeanLoss,
    StageProgress,
    TrainingPlan,
    TrainingStage,
    TrainingStep,
)
from pyTorchAutoForge.utils import PTAF_training_parser


def test_fine_tune_a_resnet_head_without_changing_the_encoder(tmp_path: Path) -> None:
    from torchvision.models import resnet18

    # Start with a torchvision model without downloading ImageNet weights.
    model_ = resnet18(weights=None)
    model_.fc = nn.Linear(model_.fc.in_features, 2)
    Freeze_model(model_)
    assert all(not parameter_.requires_grad for parameter_ in model_.parameters())
    with torch.no_grad():
        model_.fc.weight.zero_()
        model_.fc.bias.zero_()
    before_ = model_.conv1.weight.detach().clone()

    # Let the first stage unfreeze the head after the model is fully frozen.
    def Train_head(model: nn.Module) -> torch.optim.Optimizer:
        return torch.optim.SGD((p_ for p_ in model.parameters() if p_.requires_grad), lr=0.25)

    stage_ = TrainingStage(
        "classifier",
        1,
        mode_setter=FrozenBatchNormModeSetter(),
        trainable_patterns=("fc.*",),
        reset_optimizer=True,
        optimizer_factory=Train_head,
    )
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CLASSIFICATION,
        plan=TrainingPlan("resnet", (stage_,)),
        mlflow_logging=False,
        device="cpu",
        checkpoint_dir=tmp_path,
    )
    batches_ = [(torch.zeros(2, 3, 32, 32), torch.zeros(2, dtype=torch.long))]
    manager_ = ModelTrainingManager(model_, nn.CrossEntropyLoss(), config_)
    manager_.fit(batches_, batches_)

    # The logits start equal. The bias gradient is (-1/2, 1/2) for label zero.
    torch.testing.assert_close(model_.fc.bias, torch.tensor([0.125, -0.125]))
    assert {name_ for name_, p_ in model_.named_parameters() if p_.requires_grad} == {
        "fc.weight",
        "fc.bias",
    }
    torch.testing.assert_close(model_.conv1.weight, before_)
    assert model_.bn1.num_batches_tracked.item() == 0
    assert manager_.result is not None
    validation_ = manager_.result.history[0].validation
    assert validation_ is not None
    assert validation_.metrics["accuracy"] == 1


def test_unmatched_pattern_preserves_the_original_trainable_layers(tmp_path: Path) -> None:
    """Fail before partially freezing a live model or consuming any samples."""
    model_ = nn.Linear(1, 1)
    model_.bias.requires_grad_(False)
    stage_ = TrainingStage(
        "head",
        1,
        trainable_patterns=("bias", "missing.*"),
        reset_optimizer=True,
        optimizer_factory=lambda model: torch.optim.SGD(model.parameters(), lr=1),
    )
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        plan=TrainingPlan("invalid", (stage_,)),
        device="cpu",
        checkpoint_dir=tmp_path,
        mlflow_logging=False,
    )

    # Neither the valid pattern nor the invalid one should change the parameter flags.
    trainer_ = ModelTrainingManager(model_, nn.MSELoss(), config_)
    with pytest.raises(ValueError, match="missing"):
        trainer_.fit([(torch.ones(1, 1), torch.ones(1, 1))])
    assert model_.weight.requires_grad
    assert not model_.bias.requires_grad


def test_yaml_stages_share_one_optimizer_and_apply_the_requested_transforms(tmp_path: Path) -> None:
    class ShiftTarget(nn.Module):
        """Increase the supervised target only during fine-tuning."""

        def forward(self, inputs: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
            return inputs, targets + 1

    def Mean_loss(
        outputs: Tensor, targets: Tensor, params: Mapping[str, float]
    ) -> dict[str, Tensor]:
        error_ = outputs - targets
        return {"lossValue": error_.square().mean() * params["weight"], "bias": error_.mean()}

    def Batches(progress: StageProgress) -> DataLoader:
        return DataLoader(
            TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=progress.batch_size
        )

    # Ask the public parser to take its entire epoch budget from a YAML file.
    file_ = tmp_path / "training.yaml"
    file_.write_text(
        "tasktype: regression\noptimizer: SGD\nmomentum: 0\n"
        "device: cpu\nmlflow_logging: false\naugmentation_stages: [finetune]\n"
        "stages:\n  - {name: warmup, epochs: 1, batch_size: 1, learning_rate: 0.25}\n"
        "  - {name: finetune, epochs: 1, batch_size: 2, learning_rate: 0.125}\n"
    )
    args_ = PTAF_training_parser.parse_args(["--config_file", str(file_)])
    config_ = ModelTrainingManagerConfig.load_from_yaml(
        args_.config_file, num_epochs=args_.num_epochs
    )
    config_.augmentation = ShiftTarget()
    config_.checkpoint_dir = tmp_path
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.zero_()
    manager_ = ModelTrainingManager(model_, CustomLossFcn(Mean_loss, {"weight": 1.0}), config_)
    manager_.fit(Batches, Batches)

    # Two updates toward 1 give 0.5 and 0.75. One quarter of the distance from
    # 0.75 to the augmented target 2 gives the last weight of 1.0625.
    assert model_.weight.item() == 1.0625
    assert manager_.result is not None
    first_, second_ = manager_.result.history
    assert (first_.train.optimizer_steps, second_.train.optimizer_steps) == (2, 1)
    assert second_.train.step_metrics["bias"] == -1.25
    assert second_.validation is not None
    assert second_.validation.loss == 1 / 256
    assert second_.validation.batches == 1

    # A CLI epoch override has no unambiguous meaning across these two stages.
    with pytest.raises(ValueError, match="single stage"):
        ModelTrainingManagerConfig.load_from_yaml(file_, num_epochs=3)

    # A quoted "false" is a nonempty string and would accidentally turn on tracking.
    file_.write_text('tasktype: regression\nepochs: 2\nmlflow_logging: "false"\n')
    with pytest.raises(TypeError, match="mlflow_logging"):
        ModelTrainingManagerConfig.load_from_yaml(file_)
    with pytest.raises(TypeError, match="minimize"):
        ModelTrainingManagerConfig.load_from_dict(
            {
                "tasktype": "regression",
                "stages": [{"name": "fit", "epochs": 2, "minimize": "false"}],
            }
        )


def test_cli_budget_and_fixed_loader_mismatch_are_checked_before_training(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        PTAF_training_parser.parse_args([])
    options_ = PTAF_training_parser.parse_args(["--num_epochs", "2"])
    settings_ = ModelTrainingManagerConfig.load_from_dict(
        {
            "tasktype": "regression",
            "batch_size": 2,
            "mlflow_logging": False,
            "device": "cpu",
            "checkpoint_dir": tmp_path,
            "stages": [{"name": "fit", "epochs": 4}],
        },
        num_epochs=options_.num_epochs,
    )
    assert settings_.plan is not None
    assert settings_.plan.stages[0].epochs == 2

    # A loader set to individual samples cannot supply the requested pair.
    manager_ = ModelTrainingManager(nn.Linear(1, 1), nn.MSELoss(), settings_)
    fixed_ = DataLoader(TensorDataset(torch.ones(2, 1), torch.ones(2, 1)), batch_size=1)
    with pytest.raises(ValueError, match="loader factory"):
        manager_.fit(fixed_)


def _Make_line_problem(target: float) -> tuple[torch.nn.Linear, DataloaderIndex, torch.Tensor]:
    """Create one batch of two unit inputs for a zero-initialized scalar weight."""
    model_ = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.zero_()
    samples_ = torch.ones(2, 1)
    loader_ = DataLoader(
        TensorDataset(samples_, torch.full_like(samples_, target)),
        batch_size=2,
        shuffle=False,
    )
    return model_, DataloaderIndex(loader_, loader_), samples_


@pytest.mark.parametrize("source", ["dict", "yaml", "loaded_dict", "loaded_yaml"])
def test_training_accepts_dict_and_yaml_configs(tmp_path: Path, source: str) -> None:
    # Use one SGD step on two identical samples whose target is 2.
    model_, loaders_, inputs_ = _Make_line_problem(target=2.0)
    settings_ = {
        "tasktype": "regression",
        "batch_size": 2,
        "epochs": 1,
        "optimizer": "SGD",
        "learning_rate": 0.25,
        "momentum": 0.0,
        "load_best_model_at_end": False,
        "device": "cpu",
        "mlflow_logging": False,
        "checkpoint_dir": str(tmp_path),
    }
    config_: str | dict | ModelTrainingManagerConfig = settings_
    if source.endswith("yaml"):
        config_path_ = tmp_path / "training.yaml"
        config_path_.write_text(
            "\n".join(f"{key_}: {json.dumps(value_)}" for key_, value_ in settings_.items())
        )
        config_ = str(config_path_)
        if source == "loaded_yaml":
            config_ = ModelTrainingManagerConfig.load_from_yaml(str(config_path_))
    elif source == "loaded_dict":
        config_ = ModelTrainingManagerConfig.load_from_dict(settings_)

    trainer_ = ModelTrainingManager(model_, torch.nn.MSELoss(), config_, dataloader_index=loaders_)
    trained_ = trainer_.fit()

    assert trained_ is not None
    torch.testing.assert_close(trained_(inputs_), torch.tensor([[1.0], [1.0]]))


def test_training_scales_targets_once_and_reports_to_caller_trial(tmp_path: Path) -> None:
    import optuna

    # Divide target 2 by scale 2 before the single SGD update from weight zero.
    model_, loaders_, inputs_ = _Make_line_problem(target=2.0)
    study_ = optuna.create_study()
    config_ = {
        "tasktype": "regression",
        "batch_size": 2,
        "epochs": 1,
        "optimizer": "SGD",
        "learning_rate": 0.25,
        "momentum": 0.0,
        "load_best_model_at_end": False,
        "device": "cpu",
        "target_scale": torch.tensor([2.0]),
        "optuna_trial": study_.ask(),
        "mlflow_logging": False,
        "checkpoint_dir": str(tmp_path),
    }
    trainer_ = ModelTrainingManager(model_, torch.nn.MSELoss(), config_, dataloader_index=loaders_)
    trained_ = trainer_.fit()

    assert trained_ is not None
    torch.testing.assert_close(trained_(inputs_), torch.tensor([[0.5], [0.5]]))
    assert study_.trials[0].intermediate_values == {0: pytest.approx(0.625)}


def test_accumulation_averages_short_last_group(tmp_path: Path) -> None:
    # Loss (w - 2)^2 has gradient 2 * (w - 2). Group 1 averages two gradients of -4,
    # so w = 0 + 0.25 * 4 = 1. The short last group has one gradient of -2 and must
    # move w to 1 + 0.25 * 2 = 1.5. Dividing by the factor 2 instead gives 1.25.
    model_ = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.zero_()
    # Record when autograd traverses the output. A later forward should not
    # keep the previous batch's activations alive just to normalize its gradient.
    order_: list[str] = []

    def record(module: nn.Module, args: tuple[Tensor, ...], output: Tensor) -> None:
        if output.requires_grad:
            order_.append("forward")
            output.register_hook(lambda grad: order_.append("backward"))

    model_.register_forward_hook(record)
    samples_ = torch.ones(3, 1)
    loader_ = DataLoader(
        TensorDataset(samples_, torch.full_like(samples_, 2.0)),
        batch_size=1,
        shuffle=False,
    )
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=1,
        epochs=1,
        load_best_model_at_end=False,
        gradient_accumulation_steps=2,
        optimizer=torch.optim.SGD,
        learning_rate=0.25,
        momentum=0.0,
        device="cpu",
        mlflow_logging=False,
        checkpoint_dir=str(tmp_path),
    )
    trainer_ = ModelTrainingManager(
        model_,
        torch.nn.MSELoss(),
        config_,
        dataloader_index=DataloaderIndex(loader_, loader_),
    )
    trained_ = trainer_.fit()

    assert trained_ is not None
    assert order_ == ["forward", "backward"] * 3
    torch.testing.assert_close(trained_(torch.ones(1, 1)), torch.tensor([[1.5]]))


def test_functional_losses_count_elements_and_skip_ignored_labels(tmp_path: Path) -> None:
    """Apply the function's reduction to gradients, history and accuracy."""
    # The first update sees one error of 1 and three errors of 2.
    model_ = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model_.weight)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION, epochs=1, device="cpu", mlflow_logging=False,
        gradient_accumulation_steps=2, checkpoint_dir=tmp_path,
    )
    trainer_ = ModelTrainingManager(
        model_, nn.functional.mse_loss, config_,
        optimizer=torch.optim.SGD(model_.parameters(), lr=0.5),
    )
    trainer_.fit([
        (torch.ones(1, 1, 1), torch.ones(1, 1, 1)),
        (torch.ones(1, 3, 1), torch.full((1, 3, 1), 2.0)),
    ])
    assert trainer_.result is not None
    assert trainer_.result.history[0].train.loss == pytest.approx(3.25)
    torch.testing.assert_close(model_.weight, torch.tensor([[1.75]]))

    # Each class appears once outside the mask. Identical logits have cancelling
    # gradients and break the tie in favour of class zero.
    classifier_ = nn.Linear(1, 2, bias=False)
    nn.init.zeros_(classifier_.weight)
    data_ = [
        (torch.ones(2, 1), torch.tensor([0, -100])),
        (torch.ones(1, 1), torch.tensor([1])),
    ]
    classification_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CLASSIFICATION, epochs=1, device="cpu", mlflow_logging=False,
        gradient_accumulation_steps=2, checkpoint_dir=tmp_path,
    )
    session_ = ModelTrainingManager(
        classifier_, nn.functional.cross_entropy, classification_,
        optimizer=torch.optim.SGD(classifier_.parameters(), lr=0.5),
    )
    session_.fit(data_, data_)
    assert session_.result is not None
    valid_ = session_.result.history[0].validation
    assert valid_ is not None
    assert valid_.metrics["accuracy"] == 0.5
    torch.testing.assert_close(classifier_.weight, torch.tensor([[0.0], [0.0]]))


class _MaskedMean(CustomLossFcn):
    """Reduce elementwise errors over valid targets and report their count."""

    def forward(self, predictions: Tensor, targets: Tensor) -> dict[str, Tensor]:
        valid_ = targets >= 0
        errors_ = self.loss_fn(predictions[valid_], targets[valid_])
        assert isinstance(errors_, Tensor)
        return {"lossValue": errors_.mean(), "lossCount": valid_.sum()}


def _Masked_mse(predictions: Tensor, targets: Tensor) -> Tensor:
    valid_ = targets >= 0
    return (predictions[valid_] - targets[valid_]).square().mean()


def _Masked_batches() -> list[tuple[Tensor, Tensor]]:
    # Use one sample per batch, with one, three and zero valid targets.
    targets_ = torch.tensor([[1.0, -1.0, -1.0], [2.0, 2.0, 2.0], [-1.0, -1.0, -1.0]])
    return [(torch.ones(1, 3, 1), row_.reshape(1, 3, 1)) for row_ in targets_]


@pytest.mark.parametrize(
    ("loss_fn", "strategy"),
    [
        (_MaskedMean(nn.MSELoss(reduction="none")), AccumulationStrategy.RETAIN_GRAPHS),
        (CustomLossFcn(_Masked_mse, count_fn=lambda targets: (targets >= 0).sum()), None),
    ],
    ids=["count-after-forward", "count-from-targets"],
)
def test_masked_loss_uses_the_valid_count_for_training_and_validation(
    tmp_path: Path, loss_fn: CustomLossFcn, strategy: AccumulationStrategy | None
) -> None:
    """Weight accumulated batches by the valid targets, counted before or after the model runs."""
    batches_ = _Masked_batches()
    model_ = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model_.weight)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION, batch_size=1, epochs=1, gradient_accumulation_steps=3,
        accumulation_strategy=strategy, device="cpu", mlflow_logging=False,
        checkpoint_dir=tmp_path,
    )
    trainer_ = ModelTrainingManager(
        model_, loss_fn, config_, optimizer=torch.optim.SGD(model_.parameters(), lr=0.5),
    )
    trainer_.fit(batches_, batches_)

    # At zero the loss is 13/4 and the gradient is -7/2. One step moves the
    # weight to 7/4, leaving errors of 3/4 once and -1/4 three times.
    assert trainer_.result is not None
    record_ = trainer_.result.history[0]
    assert record_.train.optimizer_steps == 1
    assert record_.train.loss == pytest.approx(3.25)
    torch.testing.assert_close(model_.weight, torch.tensor([[1.75]]))
    assert record_.validation is not None
    assert record_.validation.loss == pytest.approx(0.1875)


def test_loss_count_after_forward_names_the_accumulation_setting(tmp_path: Path) -> None:
    """Reject a count reported by the forward pass unless the caller keeps the graphs."""
    model_ = nn.Linear(1, 1, bias=False)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION, batch_size=1, epochs=1, gradient_accumulation_steps=3,
        device="cpu", mlflow_logging=False, checkpoint_dir=tmp_path,
    )
    trainer_ = ModelTrainingManager(
        model_, _MaskedMean(nn.MSELoss(reduction="none")), config_,
        optimizer=torch.optim.SGD(model_.parameters(), lr=0.5),
    )
    with pytest.raises(ValueError, match="RETAIN_GRAPHS"):
        trainer_.fit(_Masked_batches(), _Masked_batches())


def test_stage_configuration_preserves_the_requested_optimizer_update(tmp_path: Path) -> None:
    """Clip the single average of two gradients and reject conflicting manager settings."""
    engine_ = EngineConfig(device="cpu", gradient_accumulation_steps=2, max_grad_norm=1.0)
    plan_ = TrainingPlan("clip", (TrainingStage("fit", 1, engine_config=engine_),))
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        plan=plan_,
        mlflow_logging=False,
        checkpoint_dir=tmp_path,
        optimizer=torch.optim.SGD,
        learning_rate=0.25,
        momentum=0.0,
    )
    model_, _, _ = _Make_line_problem(2.0)
    manager_ = ModelTrainingManager(model_, nn.MSELoss(), config_)
    manager_.fit([(torch.ones(1, 1), torch.full((1, 1), 2.0))] * 2)
    # The mean gradient of -4 clips to -1. Only one update should reach the parameter.
    assert model_.weight.item() == pytest.approx(0.25)

    # Reject competing settings before moving the model or starting any loader.
    for name_, value_ in (
        ("amp", True),
        ("max_grad_norm", 2.0),
        ("gradient_accumulation_steps", 4),
        ("gradient_accumulation_steps", 2.0),
        ("device", "cuda:0"),
    ):
        with pytest.raises(ValueError, match=name_):
            ModelTrainingManagerConfig.load_from_dict(
                {"tasktype": "regression", "plan": plan_, name_: value_}
            )


def test_training_reraises_loss_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fail in the loss function after the training loop has started.
    model_, loaders_, _ = _Make_line_problem(target=2.0)
    error_ = RuntimeError("Training loss failed")
    loss_ = torch.nn.MSELoss()
    monkeypatch.setattr(loss_, "forward", Mock(side_effect=error_))
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=2,
        epochs=1,
        optimizer=torch.optim.SGD,
        device="cpu",
        mlflow_logging=False,
        checkpoint_dir=str(tmp_path),
    )
    trainer_ = ModelTrainingManager(model_, loss_, config_, dataloader_index=loaders_)

    with pytest.raises(RuntimeError, match="Training loss failed") as raised_:
        trainer_.fit()
    assert raised_.value is error_


def test_training_saves_best_checkpoint_before_reraising_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Stop in the second training epoch. Only the first completed selection is safe.
    model_, loaders_, inputs_ = _Make_line_problem(target=2.0)
    sentinel_ = tmp_path / "line_epoch_0.pth"
    sentinel_.write_text("unrelated")
    interrupt_ = KeyboardInterrupt()
    loss_ = torch.nn.MSELoss()

    def Interrupt_after_checkpoint(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and predicted[0].item() == 1:
            raise interrupt_
        return torch.nn.functional.mse_loss(predicted, target, reduction="mean")

    monkeypatch.setattr(loss_, "forward", Interrupt_after_checkpoint)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=2,
        epochs=2,
        load_best_model_at_end=True,
        optimizer=torch.optim.SGD,
        learning_rate=0.25,
        momentum=0.0,
        device="cpu",
        mlflow_logging=False,
        checkpoint_dir=str(tmp_path),
        model_name="line",
    )
    trainer_ = ModelTrainingManager(model_, loss_, config_, dataloader_index=loaders_)

    # Read the checkpoint written by the interrupt handler and evaluate it.
    with pytest.raises(KeyboardInterrupt) as raised_:
        trainer_.fit()
    assert raised_.value is interrupt_
    assert sentinel_.read_text() == "unrelated"
    assert trainer_.result is not None
    restored_ = LoadModel(torch.nn.Linear(1, 1, bias=False), trainer_.result.model_path)
    torch.testing.assert_close(restored_(inputs_), torch.tensor([[1.0], [1.0]]))


@pytest.mark.parametrize("answer", ["n", "y"])
def test_interrupt_asks_whether_to_continue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    import inputimeout

    # Interrupt the second epoch. The best model after one update maps 1 to 1.
    model_, loaders_, inputs_ = _Make_line_problem(target=2.0)
    loss_ = torch.nn.MSELoss()
    calls_ = {"count": 0}

    def Interrupt_second_epoch(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        calls_["count"] += 1
        if calls_["count"] > 2:
            raise KeyboardInterrupt
        return torch.nn.functional.mse_loss(predicted, target, reduction="mean")

    monkeypatch.setattr(loss_, "forward", Interrupt_second_epoch)
    monkeypatch.setattr(inputimeout, "inputimeout", lambda *args, **kwargs: answer)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=2,
        epochs=2,
        load_best_model_at_end=True,
        optimizer=torch.optim.SGD,
        learning_rate=0.25,
        momentum=0.0,
        device="cpu",
        mlflow_logging=False,
        checkpoint_dir=str(tmp_path),
        model_name="line",
        prompt_on_interrupt=True,
    )
    trainer_ = ModelTrainingManager(model_, loss_, config_, dataloader_index=loaders_)

    # N returns the best model, Y passes the interrupt to the caller
    if answer == "n":
        returned_ = trainer_.fit()
        assert returned_ is not None
        torch.testing.assert_close(returned_(inputs_), torch.tensor([[1.0], [1.0]]))
    else:
        with pytest.raises(KeyboardInterrupt):
            trainer_.fit()


def test_linear_scheduler_preserves_optimizer_warmup(tmp_path: Path) -> None:
    # Start with learning rate 0.0625 and advance to 0.15625 after one update.
    model_, loaders_, inputs_ = _Make_line_problem(target=2.0)
    optimizer_ = torch.optim.SGD(model_.parameters(), lr=0.25, momentum=0.0)
    scheduler_ = torch.optim.lr_scheduler.LinearLR(optimizer_, start_factor=0.25, total_iters=2)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=2,
        epochs=1,
        load_best_model_at_end=False,
        optimizer=optimizer_,
        lr_scheduler=scheduler_,
        device="cpu",
        mlflow_logging=False,
        checkpoint_dir=str(tmp_path),
    )
    trainer_ = ModelTrainingManager(model_, torch.nn.MSELoss(), config_, dataloader_index=loaders_)
    trained_ = trainer_.fit()

    assert trained_ is not None
    torch.testing.assert_close(trained_(inputs_), torch.tensor([[0.25], [0.25]]))
    assert optimizer_.param_groups[0]["lr"] == pytest.approx(0.15625)


def test_plateau_reduces_learning_rate_without_epoch_scheduler(tmp_path: Path) -> None:
    # Keep validation loss constant so both subsequent epochs trigger a reduction.
    model_, loaders_, _ = _Make_line_problem(target=0.0)
    config_ = {
        "tasktype": "regression",
        "batch_size": 2,
        "epochs": 3,
        "optimizer": "SGD",
        "learning_rate": 0.25,
        "momentum": 0.0,
        "load_best_model_at_end": False,
        "device": torch.device("cpu"),
        "lr_scheduler": None,
        "enable_lr_reduction_on_plateau": True,
        "lr_reduction_plateau_config": {
            "patience": 0,
            "factor": 0.5,
            "cooldown": 0,
        },
        "mlflow_logging": False,
        "checkpoint_dir": str(tmp_path),
    }
    trainer_ = ModelTrainingManager(model_, torch.nn.MSELoss(), config_, dataloader_index=loaders_)
    trainer_.fit()

    assert trainer_.optimizer is not None
    assert trainer_.optimizer.param_groups[0]["lr"] == pytest.approx(0.0625)


def test_plateau_follows_rising_binary_accuracy(tmp_path: Path) -> None:
    """An improving selection score cannot trigger a plateau reduction."""
    config_ = ModelTrainingManagerConfig.load_from_dict(
        {
            "tasktype": "classification",
            "trial_metric": "accuracy",
            "epochs": 2,
            "enable_lr_reduction_on_plateau": True,
            "lr_reduction_plateau_config": {
                "patience": 0,
                "factor": 0.5,
            },
            "optimizer": "sgd",
            "learning_rate": 1.0,
            "momentum": 0.0,
            "device": "cpu",
            "checkpoint_dir": tmp_path,
            "mlflow_logging": False,
        }
    )
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.fill_(-0.75)
    data_ = [(torch.ones(1, 1), torch.ones(1, 1))]
    trainer_ = ModelTrainingManager(model_, nn.BCEWithLogitsLoss(), config_)
    trainer_.fit(data_, data_)

    # SGD adds 1 - sigmoid(w) twice. The logits move to -0.071 and then 0.447.
    assert trainer_.result is not None
    assert [record_.score for record_ in trainer_.result.history] == [0.0, 1.0]
    assert trainer_.optimizer.param_groups[0]["lr"] == 1.0

    # A caller-supplied scheduler still needs to track improvement in this direction.
    optimizer_ = torch.optim.SGD(model_.parameters(), lr=1.0)
    config_.enable_lr_reduction_on_plateau = False
    config_.lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer_, mode="min")
    trainer_ = ModelTrainingManager(model_, nn.BCEWithLogitsLoss(), config_, optimizer_)
    with pytest.raises(ValueError, match="mode"):
        trainer_.fit(data_, data_)

    with pytest.raises(ValueError, match="accuracy"):
        ModelTrainingManagerConfig(tasktype=TaskType.REGRESSION, trial_metric=TrialMetric.ACCURACY)


def test_training_rejects_scheduler_bound_to_another_optimizer(tmp_path: Path) -> None:
    # A scheduler built on a separate optimizer already applied the warm-up factor there.
    model_, loaders_, _ = _Make_line_problem(target=2.0)
    source_optimizer_ = torch.optim.SGD(model_.parameters(), lr=0.25)
    scheduler_ = torch.optim.lr_scheduler.LinearLR(
        source_optimizer_, start_factor=0.25, total_iters=2
    )
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=2,
        optimizer=torch.optim.SGD,
        lr_scheduler=scheduler_,
        device="cpu",
        mlflow_logging=False,
        checkpoint_dir=str(tmp_path),
    )

    with pytest.raises(
        ValueError, match="pass an optimizer instance and build the scheduler on it"
    ):
        ModelTrainingManager(model_, torch.nn.MSELoss(), config_, dataloader_index=loaders_)


def test_plateau_scheduler_uses_validation_loss(tmp_path: Path) -> None:
    # Keep validation loss constant while the training loss gets smaller.
    model_, train_loaders_, inputs_ = _Make_line_problem(target=2.0)
    validation_loader_ = DataLoader(
        TensorDataset(torch.zeros_like(inputs_), torch.ones_like(inputs_)),
        batch_size=2,
    )
    loaders_ = DataloaderIndex(train_loaders_.getTrainLoader(), validation_loader_)
    optimizer_ = torch.optim.SGD(model_.parameters(), lr=0.25, momentum=0.0)
    scheduler_ = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_,
        mode="min",
        patience=0,
        factor=0.5,
        cooldown=0,
    )
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=2,
        epochs=3,
        load_best_model_at_end=False,
        optimizer=optimizer_,
        lr_scheduler=scheduler_,
        enable_lr_reduction_on_plateau=False,
        device="cpu",
        mlflow_logging=False,
        checkpoint_dir=str(tmp_path),
    )
    trainer_ = ModelTrainingManager(model_, torch.nn.MSELoss(), config_, dataloader_index=loaders_)
    trainer_.fit()

    assert optimizer_.param_groups[0]["lr"] == pytest.approx(0.0625)


def test_training_marks_mlflow_run_failed_after_setup_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlflow
    import optuna

    model_, loaders_, _ = _Make_line_problem(target=2.0)
    trial_ = optuna.create_study().ask()
    monkeypatch.setattr(
        trial_, "set_user_attr", Mock(side_effect=RuntimeError("Trial storage unavailable"))
    )
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=2,
        epochs=1,
        optuna_trial=trial_,
        optimizer=torch.optim.SGD,
        device="cpu",
        mlflow_logging=True,
        checkpoint_dir=str(tmp_path),
    )

    # Fail during run setup and read the status from the file store.
    previous_uri_ = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        client_ = mlflow.MlflowClient()
        experiment_id_ = client_.create_experiment("setup-error")
        config_.mlflow_experiment_name = "setup-error"
        trainer_ = ModelTrainingManager(
            model_, torch.nn.MSELoss(), config_, dataloader_index=loaders_
        )
        with pytest.raises(RuntimeError, match="Trial storage unavailable"):
            trainer_.fit()
        # A failed attempt must not open another run on a second call.
        with pytest.raises(RuntimeError, match="fresh manager"):
            trainer_.fit()
        assert mlflow.active_run() is None
        [run_] = client_.search_runs([experiment_id_])
        assert run_.info.status == "FAILED"
    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(previous_uri_)


def test_fine_tuning_keeps_the_start_when_validation_gets_worse(tmp_path: Path) -> None:
    # The checkpoint predicts zero, the correct answer for validation.
    initial_, loaders_, inputs_ = _Make_line_problem(2.0)
    checkpoint_ = tmp_path / "initial.pth"
    SaveModel(initial_, checkpoint_)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        warm_start=checkpoint_,
        load_best_model_at_end=True,
        checkpoint_dir=tmp_path,
        epochs=2,
        device="cpu",
        mlflow_logging=False,
        optimizer=torch.optim.SGD,
        learning_rate=0.25,
        momentum=0.0,
        swa_start_epoch=0,
    )
    manager_ = ModelTrainingManager(nn.Linear(1, 1, bias=False), nn.MSELoss(), config_)
    selected_ = manager_.fit(
        loaders_.getTrainLoader(), [(inputs_, torch.zeros_like(inputs_))]
    )

    # SGD halves the distance to 2 on each update. Average 1 and 1.5 separately
    # from the starting selection and the live optimizer's most recent model.
    assert manager_.result is not None
    assert manager_.result.best_epoch == 0
    assert selected_ is not None
    torch.testing.assert_close(selected_(inputs_), torch.zeros(2, 1))
    torch.testing.assert_close(manager_.model(inputs_), torch.full((2, 1), 1.5))
    average_ = LoadModel(nn.Linear(1, 1, bias=False), manager_.result.run_dir / "swa.pth")
    torch.testing.assert_close(average_(inputs_), torch.full((2, 1), 1.25))


def test_fine_tuning_compares_validation_accuracy_with_the_checkpoint(tmp_path: Path) -> None:
    """Keep the original positive logit when the training labels reverse its sign."""
    checkpoint_ = tmp_path / "classification.pth"
    model_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model_.weight.fill_(1)
    SaveModel(model_, checkpoint_)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CLASSIFICATION,
        warm_start=checkpoint_,
        trial_metric=TrialMetric.ACCURACY,
        load_best_model_at_end=True,
        checkpoint_dir=tmp_path,
        epochs=1,
        device="cpu",
        mlflow_logging=False,
        optimizer=torch.optim.SGD,
        learning_rate=2.0,
        momentum=0.0,
    )
    trainer_ = ModelTrainingManager(model_, nn.BCEWithLogitsLoss(), config_)

    # SGD subtracts twice sigmoid(1) from 1. The updated logit is about -0.462.
    inputs_ = torch.ones(1, 1)
    selected_ = trainer_.fit([(inputs_, torch.zeros(1, 1))], [(inputs_, inputs_)])
    assert trainer_.result is not None
    assert trainer_.result.best_epoch == 0
    assert trainer_.result.best_score == 1.0
    assert trainer_.result.history[0].score == 0.0
    assert trainer_.result.history[0].score_name == "valid/accuracy"
    assert selected_ is not None
    torch.testing.assert_close(selected_(inputs_), torch.ones(1, 1))


def test_failed_swa_calibration_does_not_report_success(tmp_path: Path) -> None:
    """A failed final average is part of the run and must reach the logger once."""
    model_ = nn.Sequential(nn.BatchNorm1d(1), nn.Linear(1, 1))
    inputs_ = torch.tensor([[1.0], [2.0]])
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        device="cpu",
        epochs=1,
        mlflow_logging=False,
        checkpoint_dir=tmp_path,
        swa_start_epoch=0,
    )
    # The epoch has two rows. Only the calibration batch is too short for BatchNorm.
    logger_ = Mock(spec=RunLogger)
    manager_ = ModelTrainingManager(
        model_,
        nn.MSELoss(),
        config_,
        swa_bn_loader=[torch.zeros(1, 1)],
        run_logger=logger_,
    )
    with pytest.raises(ValueError, match="more than 1 value"):
        manager_.fit([(inputs_, inputs_)])
    logger_.mark_run_failed.assert_called_once_with()
    logger_.mark_run_finished.assert_not_called()


def test_parameter_groups_use_their_own_momentum_and_both_schedules(tmp_path: Path) -> None:
    # Give weight and bias different learning rates and an existing momentum buffer.
    model_ = nn.Linear(1, 1)
    with torch.no_grad():
        model_.weight.zero_()
        model_.bias.zero_()
    optimizer_ = torch.optim.SGD(
        [{"params": [model_.weight], "lr": 0.125}, {"params": [model_.bias], "lr": 0.25}],
        momentum=0.5,
    )
    optimizer_.state[model_.bias]["momentum_buffer"] = torch.tensor([2.0])
    config_ = ModelTrainingManagerConfig.load_from_dict(
        {
            "tasktype": "regression",
            "epochs": 2,
            "optimizer": optimizer_,
            "lr_scheduler": torch.optim.lr_scheduler.StepLR(optimizer_, step_size=1, gamma=0.5),
            "enable_lr_reduction_on_plateau": True,
            "lr_reduction_plateau_config": {
                "patience": 0,
                "factor": 0.5,
            },
            "device": "cpu",
            "mlflow_logging": False,
            "checkpoint_dir": tmp_path,
        }
    )
    manager_ = ModelTrainingManager(model_, nn.MSELoss(), config_)
    inputs_ = torch.ones(1, 1)
    selected_ = manager_.fit([(inputs_, inputs_ * 2)], [(inputs_, inputs_)])

    # Gradient -4 gives w=0.5 and b=0.75. The next update overshoots 1 further.
    # StepLR halves both rates twice, then the plateau halves them once more.
    assert selected_ is not None
    torch.testing.assert_close(
        selected_(torch.tensor([[0.0], [1.0]])), torch.tensor([[0.75], [1.25]])
    )
    assert [group_["lr"] for group_ in optimizer_.param_groups] == [1 / 64, 1 / 32]


def test_optuna_trials_log_separately_and_leave_the_callers_run_active(tmp_path: Path) -> None:
    import mlflow
    import optuna

    # Give two simultaneous trials different targets. Prune only the larger loss.
    uri_ = (tmp_path / "tracking").as_uri()
    client_ = mlflow.MlflowClient(tracking_uri=uri_)
    experiment_ = client_.create_experiment("parallel")
    study_ = optuna.create_study(
        direction="minimize", pruner=optuna.pruners.ThresholdPruner(upper=2)
    )
    study_.enqueue_trial({"target": 1})
    study_.enqueue_trial({"target": 2})

    def Objective(trial: optuna.Trial) -> float:
        model_, loaders_, _ = _Make_line_problem(trial.suggest_int("target", 1, 2))
        config_ = ModelTrainingManagerConfig(
            tasktype=TaskType.REGRESSION,
            epochs=1,
            device="cpu",
            checkpoint_dir=tmp_path,
            optimizer=torch.optim.SGD,
            learning_rate=0.25,
            momentum=0.0,
            optuna_trial=trial,
            mlflow_tracking_uri=uri_,
            mlflow_logging=True,
            mlflow_experiment_name="parallel",
        )
        manager_ = ModelTrainingManager(
            model_,
            nn.MSELoss(),
            config_,
            dataloader_index=loaders_,
            params_to_log={"encoder": {"width": 3}, "head": {"width": 1}},
        )
        manager_.fit()
        assert manager_.result is not None
        assert manager_.result.best_score is not None
        return manager_.result.best_score

    # The fluent run belongs to the caller. Worker threads must write by run ID.
    previous_uri_ = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri_)
    try:
        with mlflow.start_run(experiment_id=experiment_) as parent_:
            study_.optimize(Objective, n_trials=2, n_jobs=2)
            active_ = mlflow.active_run()
            assert active_ is not None
            assert active_.info.run_id == parent_.info.run_id
            assert client_.get_run(parent_.info.run_id).info.status == "RUNNING"
    finally:
        mlflow.set_tracking_uri(previous_uri_)

    # SGD halves each residual, giving mean losses (1 + 1/4)/2 and (4 + 1)/2.
    small_, large_ = study_.trials
    assert small_.intermediate_values == {0: 0.625}
    assert large_.intermediate_values == {0: 2.5}
    assert large_.state is optuna.trial.TrialState.PRUNED
    assert small_.user_attrs["mlflow_ID"] != large_.user_attrs["mlflow_ID"]
    for trial_, status_, target_, loss_ in (
        (small_, "FINISHED", "1", 0.25),
        (large_, "KILLED", "2", 1.0),
    ):
        run_ = client_.get_run(trial_.user_attrs["mlflow_ID"])
        assert run_.info.status == status_
        assert run_.data.params["optuna/target"] == target_
        assert run_.data.params["encoder/width"] == "3"
        assert run_.data.params["head/width"] == "1"
        assert run_.data.metrics["valid/loss"] == loss_


@pytest.mark.parametrize("use_manager", [False, True])
def test_image_augmentation_and_validation_use_the_same_target_scale(
    tmp_path: Path,
    use_manager: bool,
) -> None:
    """Apply the same divisor in either image helper and in validation without transforms."""
    from kornia.constants import DataKey

    from pyTorchAutoForge.datasets import (
        AugmentationConfig,
        AugmentationsManager,
        AugsManagerConfig,
        ImageAugmentationsHelper,
    )

    # Scale both keypoint coordinates by two in the transform during training.
    scale_ = torch.tensor([2.0, 2.0])
    settings_ = AugmentationConfig(
        data_keys=[DataKey.IMAGE, DataKey.KEYPOINTS],
        is_torch_layout=True,
        # A NumPy float64 divisor must preserve float32 labels for MSE backward.
        target_scale=scale_.double().numpy(),
        datakey_to_scale=DataKey.KEYPOINTS,
        device="cpu",
    )
    transform_ = (
        AugmentationsManager(AugsManagerConfig(images_helper_config=settings_))
        if use_manager
        else ImageAugmentationsHelper(settings_)
    )
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        target_scale=scale_,
        augmentation=transform_,
        augment_validation=False,
        eval_example=True,
        checkpoint_dir=tmp_path,
        epochs=1,
        device="cpu",
        mlflow_logging=False,
        optimizer=torch.optim.SGD,
        learning_rate=0.5,
        momentum=0.0,
    )
    projection_ = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        projection_.weight.zero_()
    model_ = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), projection_)
    batches_ = [(torch.ones(2, 1, 4, 4), torch.full((2, 2), 2.0))]
    trainer_ = ModelTrainingManager(model_, nn.MSELoss(), config_)
    trainer_.fit(batches_, batches_)

    # The target in training units is (1, 1). Mean squared loss gives gradient
    # -1 per coordinate, so both predictions are 1/2 and each raw error is -1.
    torch.testing.assert_close(projection_.weight, torch.tensor([[0.5], [0.5]]))
    assert trainer_.result is not None
    validation_ = trainer_.result.history[0].validation
    assert validation_ is not None
    assert validation_.loss == 0.25
    assert validation_.metrics["mean_prediction_err/0"] == -1


def test_autocast_updates_the_model_and_learned_loss_together(tmp_path: Path) -> None:
    class WeightedLoss(nn.Module):
        """Learn the coefficient of a squared error under CPU autocast."""

        def __init__(self) -> None:
            super().__init__()
            self.factor = nn.Parameter(torch.tensor(1.0))

        def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
            assert predictions.dtype == torch.bfloat16
            return self.factor * (predictions - targets).square().mean()

    model_, loaders_, _ = _Make_line_problem(2.0)
    loss_ = WeightedLoss()
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        checkpoint_dir=tmp_path,
        epochs=1,
        amp=True,
        device="cpu",
        mlflow_logging=False,
        optimizer=torch.optim.SGD,
        learning_rate=0.125,
        momentum=0.0,
    )
    # A model-only optimizer would silently leave the loss gradient uncleared.
    incomplete_ = torch.optim.SGD(model_.parameters(), lr=0.125)
    with pytest.raises(ValueError, match=r"loss.*factor"):
        ModelTrainingManager(
            model_, CustomLossFcn(loss_), config_, optimizer=incomplete_
        ).fit(loaders_.train_loader)
    assert model_.weight.item() == 0.0
    assert loss_.factor.grad is None

    # Let the manager build one optimizer for both trainable parameters.
    trainer_ = ModelTrainingManager(
        model_, CustomLossFcn(loss_), config_, dataloader_index=loaders_
    )
    trainer_.fit()

    # With loss factor * (w - 2)^2 the initial gradients are -4 and +4.
    assert model_.weight.item() == 0.5
    assert loss_.factor.item() == 0.5


def test_binary_accuracy_uses_the_units_of_the_loss(tmp_path: Path) -> None:
    """Score one output per example before and after a small SGD update."""
    batches_ = [(torch.tensor([[0.8], [0.9], [0.3]]), torch.tensor([[0.0], [1.0], [1.0]]))]
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CLASSIFICATION,
        checkpoint_dir=tmp_path,
        epochs=1,
        device="cpu",
        mlflow_logging=False,
        optimizer=torch.optim.SGD,
        learning_rate=0.01,
        momentum=0.0,
    )

    # All three logits are positive. As probabilities only the first two
    # exceed one half. Correct predictions are respectively [1, 2] and [1].
    for loss_, expected_ in (
        (nn.BCEWithLogitsLoss(), 2 / 3),
        (CustomLossFcn(nn.BCELoss()), 1 / 3),
        (CustomLossFcn(nn.BCEWithLogitsLoss(), count_fn=torch.numel), 2 / 3),
    ):
        model_ = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model_.weight.fill_(1)

        # Compare probability and logit metrics even with a second, label-free mean.
        if isinstance(loss_, nn.BCEWithLogitsLoss):
            reconstruction_ = MeanLoss("input", nn.MSELoss(), target=lambda batch: batch[0])
            step_ = TrainingStep.paired(loss_, losses=[reconstruction_])
            trainer_ = ModelTrainingManager(model_, None, config_, training_step=step_)
        else:
            trainer_ = ModelTrainingManager(model_, loss_, config_)

        # Read both phase results after the update.
        trainer_.fit(batches_, batches_)
        assert trainer_.result is not None
        record_ = trainer_.result.history[0]
        assert record_.train.metrics["accuracy"] == pytest.approx(expected_)
        assert record_.validation is not None
        assert record_.validation.metrics["accuracy"] == pytest.approx(expected_)


def test_optuna_mean_train_validation_loss_selects_and_reloads_the_epoch_reported_to_the_study(
    tmp_path: Path,
) -> None:
    """Prefer the second epoch by mean loss even though validation alone prefers the first."""
    import optuna

    model_, _, _ = _Make_line_problem(target=1)
    study_ = optuna.create_study(direction="minimize", pruner=optuna.pruners.NopPruner())
    trial_ = study_.ask()
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION, epochs=3, checkpoint_dir=tmp_path, device="cpu",
        mlflow_logging=False, optimizer=torch.optim.SGD, learning_rate=0.25, momentum=0,
        optuna_trial=trial_, trial_metric=TrialMetric.MEAN_TRAIN_VALIDATION_LOSS,
    )
    manager_ = ModelTrainingManager(model_, nn.MSELoss(), config_)
    inputs_ = torch.ones(1, 1)
    manager_.fit([(inputs_, inputs_)], [(inputs_, torch.zeros_like(inputs_))])
    result_ = manager_.result
    assert result_ is not None
    assert result_.best_score is not None
    study_.tell(trial_, result_.best_score)

    # Target 1 gives weights 1/2, 3/4, 7/8. Validation against zero squares those
    # values. Averaging with train losses 1, 1/4, 1/16 gives 5/8, 13/32, 53/128.
    assert study_.best_trial.intermediate_values == {0: 0.625, 1: 0.40625, 2: 0.4140625}
    assert study_.best_value == 0.40625
    assert result_.best_epoch == 2
    restored_ = LoadModel(nn.Linear(1, 1, bias=False), result_.model_path)
    assert restored_(inputs_).item() == 0.75


@pytest.mark.parametrize("logits", [True, False])
def test_staged_trial_reports_each_binary_label_and_selects_accuracy(
    tmp_path: Path, logits: bool
) -> None:
    """Count a false positive even if the largest score has the correct label."""
    import optuna

    model_ = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model_.weight.copy_(torch.tensor([[0.75], [0.6]]))
    study_ = optuna.create_study(direction="maximize")
    config_ = ModelTrainingManagerConfig.load_from_dict({
        "tasktype": "classification", "device": "cpu", "checkpoint_dir": tmp_path,
        "stages": [{"name": "a", "epochs": 1}, {"name": "b", "epochs": 1}],
        "mlflow_logging": False, "learning_rate": 0.0, "optuna_trial": study_.ask(),
        "trial_metric": "accuracy",
    })
    criterion_ = (
        nn.functional.binary_cross_entropy_with_logits if logits
        else nn.functional.binary_cross_entropy
    )
    manager_ = ModelTrainingManager(model_, CustomLossFcn(criterion_), config_)
    data_ = [(torch.ones(1, 1), torch.tensor([[1.0, 0.0]]))]
    manager_.fit(data_, data_)

    # Both predictions are positive in either unit. Only the first is correct.
    assert study_.trials[0].intermediate_values == {0: 0.5, 1: 0.5}
    assert manager_.result is not None
    assert manager_.result.best_score == 0.5
    assert manager_.result.history[-1].score_name == "valid/accuracy"


def test_invalid_study_and_swa_settings_leave_the_starting_weight_untouched(tmp_path: Path) -> None:
    """Reject unsupported trial reporting and an unreachable averaging epoch before a fit."""
    import optuna

    model_, _, _ = _Make_line_problem(target=1)
    for directions_, message_ in [(["maximize"], "must minimize"), (["minimize"] * 2, "single")]:
        config_ = ModelTrainingManagerConfig(
            tasktype=TaskType.REGRESSION, device="cpu", epochs=2,
            optuna_trial=optuna.create_study(directions=directions_).ask(),
            trial_metric=TrialMetric.VALIDATION_LOSS, mlflow_logging=False, checkpoint_dir=tmp_path,
        )
        with pytest.raises(ValueError, match=message_):
            ModelTrainingManager(model_, nn.MSELoss(), config_)
    assert model_.weight.item() == 0
    with pytest.raises(ValueError, match="swa_start_epoch"):
        ModelTrainingManagerConfig(
            tasktype=TaskType.REGRESSION, device="cpu", epochs=2, swa_start_epoch=2
        )
