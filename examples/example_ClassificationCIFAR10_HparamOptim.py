"""Minimize CIFAR-10 validation loss by tuning the ResNet learning rate and batch size.

Run ``python -m examples.example_ClassificationCIFAR10_HparamOptim`` with Optuna
and MLflow. The script downloads CIFAR-10, then prints the best value and parameters.
"""

import optuna

from examples.example_ClassificationCIFAR10 import Build_classifier, Run_study, Train_classifier
from pyTorchAutoForge.optimization import (
    ModelTrainingManagerConfig,
    TaskType,
    TrialMetric,
)

_STUDY = "ImageClassificationCIFAR10_HparamOptim"


def Objective(trial: optuna.Trial) -> float:
    """Return the lowest validation loss from this trial's completed epochs."""
    batch_size_ = trial.suggest_int("batch_size", 32, 512)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CLASSIFICATION, epochs=25, batch_size=batch_size_,
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 1e-1, log=True),
        optuna_trial=trial, trial_metric=TrialMetric.VALIDATION_LOSS,
        mlflow_experiment_name=_STUDY, model_name=f"resnet-{trial.number}",
    )
    result_ = Train_classifier(Build_classifier(), config_)
    assert result_.best_score is not None
    return result_.best_score


def main() -> None:
    """Keep pruning and selection in the same minimization direction."""
    study_ = Run_study(
        _STUDY, Objective, "minimize", trials=10, timeout=7200,
        sampler=optuna.samplers.TPESampler(n_startup_trials=2, seed=10),
    )
    print("Best validation loss", study_.best_value, study_.best_params)


if __name__ == "__main__":
    main()
