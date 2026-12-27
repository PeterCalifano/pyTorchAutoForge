"""Choose a CNN architecture by validation accuracy and inspect the trials in MLflow.

Run ``python -m examples.example_mlflow_optuna_cifar10_demo`` with Optuna and
MLflow installed. The script downloads CIFAR-10 and prints the best accuracy
and architecture. It stores the study in a local SQLite database.
"""

import optuna
import torch
from torch import Tensor, nn, optim

from examples.example_ClassificationCIFAR10 import Run_study, Train_classifier
from pyTorchAutoForge.model_building import ConvolutionalBlock2d
from pyTorchAutoForge.model_building.fullyConnectedBlocks import FullyConnectedBlock
from pyTorchAutoForge.optimization import ModelTrainingManagerConfig, TaskType, TrialMetric

_STUDY = "CIFAR10_CNN_OptimizationExample"


class SimpleCNN(nn.Module):
    """Build the convolution and dense layers chosen by one Optuna trial."""

    def __init__(self, trial: optuna.Trial) -> None:
        super().__init__()
        self.layers = nn.Sequential()

        # Keep the original search over one or two convolutional layers.
        channels_ = 3
        for index_ in range(trial.suggest_int("num_conv_layers", 1, 2)):
            filters_ = trial.suggest_int(f"filters_{index_}", 16, 64)
            kernel_ = trial.suggest_int(f"kernel_size_{index_}", 3, 5)
            block_ = ConvolutionalBlock2d(
                channels_, filters_, kernel_, pool_type="MaxPool2d", activ_type="relu",
                inplace=False, init_method=None,
            )
            self.layers.add_module(f"conv{index_}", block_)
            channels_ = filters_

        # Measure the actual feature count for the sampled kernels on a CIFAR-10 image.
        self.layers.add_module("flatten", nn.Flatten())
        with torch.no_grad():
            features_ = self.layers(torch.zeros(1, 3, 32, 32)).size(1)
        for index_ in range(trial.suggest_int("num_dense_layers", 1, 3)):
            units_ = trial.suggest_int(f"units_{index_}", 32, 256)
            dropout_ = trial.suggest_float(f"dropout_rate_{index_}", 0.1, 0.5)
            dense_ = FullyConnectedBlock(
                features_, units_, activ_type="relu", regularizer_type="dropout",
                regularizer_param=dropout_, inplace=False, init_method=None,
            )
            self.layers.add_module(f"fc{index_}", dense_)
            features_ = units_
        self.layers.add_module("output", nn.Linear(features_, 10))

    def forward(self, inputs: Tensor) -> Tensor:
        """Return ten logits for each image."""
        logits_: Tensor = self.layers(inputs)
        return logits_


def Objective(trial: optuna.Trial) -> float:
    """Maximize the validation accuracy reported to Optuna at each epoch."""
    model_ = SimpleCNN(trial)
    optimizer_ = trial.suggest_categorical("optimizer", ["Adam", "RMSprop"])
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CLASSIFICATION, batch_size=64, epochs=10,
        optimizer=optim.Adam if optimizer_ == "Adam" else optim.RMSprop,
        learning_rate=trial.suggest_float("lr", 1e-6, 1e-2, log=True),
        trial_metric=TrialMetric.ACCURACY, optuna_trial=trial,
        mlflow_experiment_name=_STUDY, model_name=f"cnn-{trial.number}",
    )
    result_ = Train_classifier(model_, config_)
    assert result_.best_score is not None
    return result_.best_score


def main() -> None:
    """Persist the study independently of each trial's MLflow run."""
    study_ = Run_study(
        _STUDY, Objective, "maximize", trials=100, timeout=1800,
        sampler=optuna.samplers.TPESampler(),
    )
    print("Best accuracy", study_.best_value, study_.best_params)


if __name__ == "__main__":
    main()
