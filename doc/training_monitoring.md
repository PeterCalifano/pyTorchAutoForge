# Training and monitoring

{class}`~pyTorchAutoForge.optimization.ModelTrainingManager.ModelTrainingManager` runs the training
and validation loop of a regression or classification model. After each epoch it validates the
model, saves the best model as a checkpoint, and logs to MLflow if MLflow logging is on. The run
loggers in {mod}`pyTorchAutoForge.monitoring` log parameters and metrics to MLflow and TensorBoard
from a training loop that you write yourself.

## Example

Fit a linear model to targets made from known weights, then print the fitted weights.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.datasets import DataloaderIndex
from pyTorchAutoForge.optimization import (
    ModelTrainingManager,
    ModelTrainingManagerConfig,
    TaskType,
)

# Make the targets from weights [1, -2, 0.5] and bias 0.3, so that the result
# can be checked.
torch.manual_seed(0)
features_ = torch.randn(256, 3)
targets_ = features_ @ torch.tensor([[1.0], [-2.0], [0.5]]) + 0.3
train_loader_ = DataLoader(
    TensorDataset(features_[:192], targets_[:192]),
    batch_size=32,
    shuffle=True,
)
valid_loader_ = DataLoader(
    TensorDataset(features_[192:], targets_[192:]),
    batch_size=32,
)

with TemporaryDirectory() as tmp_dir_:
    # Turn MLflow off: it is on by default.
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=32,
        num_of_epochs=20,
        initial_lr=0.05,
        optimizer=torch.optim.Adam,
        mlflow_logging=False,
        device="cpu",
        checkpoint_dir=tmp_dir_,
    )
    trainer_ = ModelTrainingManager(
        model=torch.nn.Linear(3, 1),
        lossFcn=torch.nn.MSELoss(),
        config=config_,
        dataLoaderIndex=DataloaderIndex(train_loader_, valid_loader_),
    )
    best_model_ = trainer_.trainAndValidate()

    print(
        [round(value_, 2) for value_ in best_model_.weight.flatten().tolist()],
        round(best_model_.bias.item(), 2),
    )
    print([path_.name for path_ in Path(tmp_dir_).iterdir()])
```

Output, after the training logs. The epoch number in the file name can differ.

```text
[1.0, -2.0, 0.5] 0.3
['trained_model_epoch_16.pth']
```

## How a run works

`trainAndValidate()` needs a training and a validation loader. Pass them in a
{class}`~pyTorchAutoForge.datasets.DataloaderIndex.DataloaderIndex` to the constructor or to
`setDataloaders`. The method then:

1. Starts an MLflow run if `mlflow_logging` is true.
2. Trains for one epoch. The optimizer steps every `batch_accumulation_factor` batches.
3. Validates on the whole validation set, with twice the loader batch size and no shuffling.
4. If the validation loss is equal to or lower than the best so far, copies the model to the CPU
   and saves it as `<checkpoint_dir>/<modelName>_epoch_<N>.pth`, where `N` is the zero-based
   epoch. The previous best checkpoint is deleted.
5. Steps `lr_scheduler`, then repeats from step 2 until `num_of_epochs` or early stopping.

At the end it saves the best model again, ends the MLflow run, and returns the best model on the
CPU. With `keep_best=False` it returns the model of the last epoch instead. A checkpoint holds the
whole module: load it with `LoadModel(None, path)` from {mod}`pyTorchAutoForge.api.torch`.

The loss function receives the model output and the targets. It returns a scalar tensor or a
dictionary with the scalar in the `"lossValue"` key.

If the loop raises an error, for example for a NaN or infinite loss, `trainAndValidate` prints the
traceback, marks the MLflow run as failed and stops the Python process with exit code 0. After
Ctrl+C, it saves the best model so far and, with `EXIT_ON_PRUNING=True` (the default), stops the
process.

## Configuration

{class}`~pyTorchAutoForge.optimization.ModelTrainingManager.ModelTrainingManagerConfig` is a
dataclass. Create it in Python and pass it as `config`. The constructor also accepts a dictionary
or a YAML file path, but in this version both fail with an `AttributeError`. The main fields are:

| Field | Default | Effect |
|---|---|---|
| `tasktype` | required | `TaskType.REGRESSION` or `TaskType.CLASSIFICATION`. Classification needs `nn.CrossEntropyLoss` and also reports accuracy. `SEGMENTATION` and `CUSTOM` are not implemented. |
| `batch_size` | required | Printed and logged only. The loaders set the batch size. |
| `num_of_epochs` | `100` | Maximum number of epochs. |
| `optimizer` | `torch.optim.Adam` | An optimizer class (`SGD`, `Adam`, `AdamW`), an `enumOptimizerType` member, or an optimizer instance. |
| `initial_lr` | `1e-4` | Learning rate for an optimizer given as a class or enum. |
| `optim_momentum` | `0.75` | Momentum for `SGD` given as a class or enum. |
| `lr_scheduler` | `None` | Scheduler stepped once per epoch. |
| `keep_best` | `True` | Return the best model instead of the last one. |
| `enable_early_pruning`, `pruning_patience` | `False`, `50` | Stop after this many epochs without a new best validation loss. |
| `batch_accumulation_factor` | `1` | Number of batches per optimizer step. |
| `checkpoint_dir`, `modelName` | `"./checkpoints"`, `"trained_model"` | Folder and name prefix of the checkpoints. |
| `checkpoint_to_load`, `load_strict` | `None`, `False` | Checkpoint to load before training. The trainer validates it once to set the first best loss. |
| `device` | `None` | Device to train on. `None` lets PTAF select a device, which can be a GPU. |
| `use_torch_amp` | `False` | Mixed precision. It is turned off on the CPU. |
| `label_scaling_factors` | `None` | Tensor. Targets are divided by it before the loss. |
| `data_augmentation_module` | `None` | Module applied to `(inputs, targets)` of each training batch. |
| `mlflow_logging` | `True` | Log to MLflow. |
| `mlflow_experiment_name` | `None` | Subfolder of `checkpoint_dir` for the checkpoints. It does not select the MLflow experiment. |
| `eval_example` | `False` | Print error statistics on `example_eval_size` validation samples (default 256) after each epoch. |
| `optuna_trial` | `None` | Optuna trial to report to. |

To use `lr_scheduler`, pass an optimizer instance as `optimizer` and build the scheduler on that
instance. The trainer then moves the scheduler to the optimizer it builds for the model. With an
optimizer class, the scheduler changes a different optimizer and has no effect.
`enable_lr_reduction_on_plateau` adds a `ReduceLROnPlateau` step with the settings in
`lr_reduction_plateau_config`. It runs only when `lr_scheduler` is also set.

With `optuna_trial`, the trainer reports the mean of the training and validation loss to the trial
after each epoch. It raises `optuna.TrialPruned` when the pruner stops the trial or a loss reaches
1e8.

## MLflow logging

`mlflow_logging` is true by default. MLflow then writes to the tracking URI of the session: the
`MLFLOW_TRACKING_URI` variable, or `./mlruns` if it is not set. Set the URI and the experiment
before training. {func}`~pyTorchAutoForge.api.mlflow.mlflow_api.SetupMlflowTrackingSession` does
both with a local SQLite database:

```python
from pyTorchAutoForge.api.mlflow import SetupMlflowTrackingSession

# Use ./mlflow-storage/mlflow-logs/mlflow_database.db and the experiment
# "line-fit".
experiment_, tracking_uri_ = SetupMlflowTrackingSession(
    "line-fit",
    database_root_dir=".",
)
```

Without `database_root_dir`, the database goes under the `SCRATCH` environment variable, or under
the current folder if `SCRATCH` is not set. `DEBUG_MODE=True` uses the experiment `debug_session`.
`use_mlflow_remote_server=True` sets the URI to `http://127.0.0.1:<local_port>` instead. To browse
the runs, run `mlflow ui --backend-store-uri <tracking URI>` in a terminal.
`StartMLflowUI(port=8080)`, imported from `pyTorchAutoForge.api`, returns the child process
immediately. Set `MLFLOW_BACKEND_STORE_URI` to the store URI before calling it.

During `trainAndValidate`, the trainer starts a new run. If a run was active when the trainer was
created, the trainer ends that run first. The trainer logs:

- every config field as a parameter, plus the number of parameters and the size of the model;
- the metrics `lr`, `train_loss`, `validation_loss`, `best_validation_loss` and `num_of_updates`,
  with the epoch as step;
- the parameter `checkpoint_best_epoch` at the end.

The checkpoints are named after the MLflow run name instead of `modelName`.

## Run loggers for your own loop

{class}`~pyTorchAutoForge.monitoring.run_loggers.MlflowRunLogger` and
{class}`~pyTorchAutoForge.monitoring.run_loggers.TensorBoardRunLogger` have the same methods:
`log_run_params`, `log_epoch_data`, and `mark_run_finished`, `mark_run_failed` or
`mark_run_killed`. {class}`~pyTorchAutoForge.monitoring.run_loggers.CompositeRunLogger` calls each
method on several loggers. `ModelTrainingManager` does not use these loggers.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from pyTorchAutoForge.monitoring import (
    CompositeRunLogger,
    MlflowRunLogger,
    TensorBoardRunLogger,
)

with TemporaryDirectory() as tmp_dir_:
    # Keep the MLflow files in the temporary folder.
    mlflow.set_tracking_uri(Path(tmp_dir_, "mlruns").as_uri())

    with mlflow.start_run() as run_:
        logger_ = CompositeRunLogger(
            MlflowRunLogger(),
            TensorBoardRunLogger(
                run_context=run_,
                root_dir=str(Path(tmp_dir_, "tensorboard")),
            ),
        )
        logger_.log_run_params({"initial_lr": 1e-3, "batch_size": 32})
        for epoch_ in range(3):
            logger_.log_epoch_data(epoch_num=epoch_,
                                   train_metrics={"loss": 1.0 / (epoch_ + 1)},
                                   valid_metrics={"loss": 1.5 / (epoch_ + 1)},
                                   current_lr=1e-3)
        logger_.close()

    # Read back the validation loss that MLflow stored for each epoch.
    history_ = mlflow.MlflowClient().get_metric_history(
        run_.info.run_id,
        "valid/loss",
    )
    print([(metric_.step, metric_.value) for metric_ in history_])
```

Output:

```text
[(0, 1.5), (1, 0.75), (2, 0.5)]
```

`log_epoch_data` adds the prefix `train/` or `valid/` to each metric name, and logs `current_lr` as
`train/lr` and `best_valid_loss` as `valid/best_loss`. It accepts a mapping or an object with an
`as_dict()` method. Only numbers are logged; a pair of numbers becomes two metrics with the
suffixes `_x` and `_y`. Keys that start with `sample_` are skipped.

`MlflowRunLogger` logs to the active MLflow run unless you pass `run_id`. Without either, it prints
a warning and logs nothing. `TensorBoardRunLogger`
needs a run ID, given as `run_id` or through `run_context`, which is any object with an `info`
attribute such as an MLflow run. It writes event files to
`<root_dir>/<experiment_id>/<run_id>`. The default `root_dir` is `runs/tensorboard`.

## API reference

- {mod}`pyTorchAutoForge.optimization`: `ModelTrainingManager`, `ModelTrainingManagerConfig`,
  `TaskType`, `enumOptimizerType`, `FreezeModel`.
- {mod}`pyTorchAutoForge.monitoring`: `MlflowRunLogger`, `TensorBoardRunLogger`,
  `CompositeRunLogger`, `MetricSplit`.
- {mod}`pyTorchAutoForge.api.mlflow`: `SetupMlflowTrackingSession`, `RecursiveLogParamsInDict`.
- {mod}`pyTorchAutoForge.hparams_optim`: Optuna study helpers.
