"""Train a ResNet-101 classifier or fine-tune its ImageNet weights on CIFAR-10.

Run ``python -m examples.example_ClassificationCIFAR10`` from the repository root.
Add ``--pretrained`` to train the head first and then unfreeze the last residual
stage. Both runs download CIFAR-10 and print the selected epoch and model path.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

from pyTorchAutoForge.datasets import DataloaderIndex
from pyTorchAutoForge.optimization import ModelTrainingManager, ModelTrainingManagerConfig, TaskType
from pyTorchAutoForge.optimization.training import (
    FrozenBatchNormModeSetter,
    RunResult,
    TrainingPlan,
    TrainingStage,
)


if TYPE_CHECKING:
    import optuna


def Build_classifier(weights: models.ResNet101_Weights | None = None) -> nn.Module:
    """Replace the ImageNet classifier while preserving the backbone's feature width."""
    model_ = models.resnet101(weights=weights)
    model_.fc = nn.Linear(model_.fc.in_features, 10)
    return cast(nn.Module, model_)


def Cifar10_loaders(
    batch_size: int, weights: models.ResNet101_Weights | None = None
) -> DataloaderIndex:
    """Use one reproducible validation split for training and both Optuna studies."""
    # Use the weights' preprocessing when fine-tuning a pretrained network.
    transform_ = weights.transforms() if weights is not None else transforms.Compose([
        transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)
    ])
    data_ = datasets.CIFAR10("./data", train=True, download=True, transform=transform_)

    # Keep the official test split out of model selection.
    train_, validation_ = random_split(data_, [45000, 5000], generator=torch.Generator().manual_seed(7))
    return DataloaderIndex(
        DataLoader(train_, batch_size=batch_size, shuffle=True),
        DataLoader(validation_, batch_size=batch_size, shuffle=False),
    )


def _Adam_for_trainable(model: nn.Module) -> torch.optim.Optimizer:
    """Optimize only the parameters that the current stage unfroze."""
    return torch.optim.Adam((p_ for p_ in model.parameters() if p_.requires_grad), lr=0.001)


def Train_classifier(
    model: nn.Module,
    config: ModelTrainingManagerConfig,
    weights: models.ResNet101_Weights | None = None,
) -> RunResult:
    """Train and select one classifier with the shared CIFAR-10 split."""
    if config.batch_size is None:
        raise ValueError("Choose a CIFAR-10 batch size.")
    loaders_ = Cifar10_loaders(config.batch_size, weights)
    trainer_ = ModelTrainingManager(model, nn.CrossEntropyLoss(), config, dataloader_index=loaders_)
    trainer_.fit()
    if trainer_.result is None or trainer_.result.best_score is None:
        raise ValueError("The classifier needs a validation score.")
    # Keep one local model pair and point the study at the exact selected weights.
    if config.optuna_trial is not None:
        config.optuna_trial.set_user_attr("model_path", str(trainer_.result.model_path.resolve()))
    return trainer_.result


def Run_study(
    name: str,
    objective: Callable[[optuna.Trial], float],
    direction: Literal["minimize", "maximize"],
    trials: int,
    timeout: int,
    sampler: optuna.samplers.BaseSampler,
) -> optuna.Study:
    """Run a persistent local CIFAR-10 study and prune within its epoch budget.

    Args:
        name: Study and SQLite database name.
        objective: Train one model and return its selected validation score.
        direction: Whether a lower or higher score is better.
        trials: Maximum number of additional trials.
        timeout: Maximum study duration in seconds.
        sampler: Optuna parameter sampler.

    Returns:
        The study with all completed, pruned and failed trials.
    """
    import optuna

    # A single local worker can resume this study across script invocations.
    folder_ = Path("testdata/optuna_db")
    folder_.mkdir(parents=True, exist_ok=True)
    study_ = optuna.create_study(
        study_name=name, storage=f"sqlite:///{folder_}/{name}.db",
        load_if_exists=True, direction=direction, sampler=sampler,
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=1, reduction_factor=2, min_early_stopping_rate=1
        ),
    )
    # A divergent objective fails that trial while other parameter sets remain usable.
    study_.optimize(objective, n_trials=trials, timeout=timeout, catch=(FloatingPointError,))
    return study_


def main() -> None:
    """Run the same trainer for a full fit and a two-stage fine-tune."""
    parser_ = argparse.ArgumentParser(description=__doc__)
    parser_.add_argument("--pretrained", action="store_true", help="Download ImageNet weights.")
    args_ = parser_.parse_args()
    weights_ = models.ResNet101_Weights.DEFAULT if args_.pretrained else None
    model_ = Build_classifier(weights_)

    # Freeze BatchNorm statistics along with the backbone while fitting the new head.
    plan_ = None
    if weights_ is not None:
        plan_ = TrainingPlan("resnet101-cifar10", (
            TrainingStage(
                "head", 2, trainable_patterns=("fc.*",), reset_optimizer=True,
                optimizer_factory=_Adam_for_trainable, mode_setter=FrozenBatchNormModeSetter(),
            ),
            TrainingStage(
                "finetune", 18, trainable_patterns=("layer4.*", "fc.*"), reset_optimizer=True,
                optimizer_factory=_Adam_for_trainable, learning_rate=0.0001,
            ),
        ))
    batch_size_ = 16 if weights_ is not None else 128
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CLASSIFICATION, batch_size=batch_size_, learning_rate=0.001,
        plan=plan_, epochs=20 if plan_ is None else None,
        mlflow_experiment_name="ImageClassificationCIFAR10_Example",
    )
    result_ = Train_classifier(model_, config_, weights_)
    print("Selected epoch", result_.best_epoch, result_.model_path)


if __name__ == "__main__":
    main()
