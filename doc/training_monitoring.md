# Training and monitoring

Use `ModelTrainingManager` to connect a model, a loss, data and run settings.
It calls `TrainingPlanRunner` once. The runner schedules each stage and uses
`TrainingEngine` for training and evaluation. The same operations work with
[custom steps, sequences, online data and recovery](training_engine.md).

## Example

Fit a linear model to targets made from known weights, then print the fitted weights.

```python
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
    # Keep this example local to the temporary directory.
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        batch_size=32,
        epochs=20,
        learning_rate=0.05,
        optimizer=torch.optim.Adam,
        mlflow_logging=False,
        device="cpu",
        checkpoint_dir=tmp_dir_,
    )
    trainer_ = ModelTrainingManager(
        model=torch.nn.Linear(3, 1),
        loss_fn=torch.nn.MSELoss(),
        config=config_,
        dataloader_index=DataloaderIndex(train_loader_, valid_loader_),
    )
    best_model_ = trainer_.fit()

    print(
        [round(value_, 2) for value_ in best_model_.weight.flatten().tolist()],
        round(best_model_.bias.item(), 2),
    )
    print(trainer_.result.model_path.name)
```

After the per-epoch summaries the example prints the fitted parameters and file name.

```text
[1.0, -2.0, 0.5] 0.3
model.pth
```

## Use several training signals

For one paired criterion, pass it as `loss_fn`. To add other terms, build
a [training step](training_engine.md#combine-losses-on-one-forward-pass) and
pass `loss_fn=None`. Configure any paired transforms and target scale on that
step. When you use `TrainingStep.paired`, the manager still takes the accuracy
threshold and ignored class from its paired criterion, even with other losses. The following example uses the same prediction to learn from a target and
to reconstruct an input.

```python
from tempfile import TemporaryDirectory

import torch
from torch import nn
from pyTorchAutoForge.optimization import ModelTrainingManager, ModelTrainingManagerConfig, TaskType
from pyTorchAutoForge.optimization.training import MeanLoss, TrainingStep

# Give the extra signal half the weight of the labels.
extra_ = MeanLoss("reconstruction", nn.MSELoss(), target=lambda batch: batch[0], coefficient=0.5)
step_ = TrainingStep.paired(nn.MSELoss(), losses=[extra_])
model_ = nn.Linear(1, 1, bias=False)
nn.init.zeros_(model_.weight)

# Train on one batch. The prediction is zero before the first update.
with TemporaryDirectory() as folder_:
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION, epochs=1, device="cpu",
        checkpoint_dir=folder_, mlflow_logging=False,
    )
    manager_ = ModelTrainingManager(model_, None, config_, training_step=step_)
    manager_.fit([(torch.ones(1, 1), torch.tensor([[3.0]]))])
    assert manager_.result.history[0].train.loss == 9.5
```

(how-a-run-works)=
## How a run works

Pass a `DataloaderIndex` to the constructor or `set_dataloaders`, or call
`trainer_.fit(train_loader_, valid_loader_)` directly. A supplied
loader keeps its sampler, batching and collation. Omit the validation loader for
a training-only run. If the training loader has no length, as with an
`IterableDataset`, set `TrainingStage.max_batches`.

For paired data, `TrainingStep.paired` moves both tensors to the model's device, applies
the requested transforms and divides the targets by their scale once. The loss
receives predictions and targets. Return a scalar mean or a mapping with the
scalar under `lossValue` and extra scalar metrics under their own names. A mean
over a varying number of elements, such as the valid pixels of a mask, needs that
number to weight accumulated batches and the reported loss. Give it with
`CustomLossFcn(function, count_fn=...)`, a function of the targets, or under
`lossCount` in the mapping. A count of zero excludes only that term. Other
terms, such as a reconstruction loss on an unlabelled example, still contribute. Use
`CustomLossFcn(function, loss_params)` for a function with a third argument.
The manager moves module losses and transforms to the model's device. The
engine switches them to evaluation mode during validation and restores their
state afterwards. When passing an optimizer or a stage factory, include every
trainable loss parameter. Use `loss_.requires_grad_(False)` for a fixed loss
network. A teacher updated with a moving average can stay out of the optimizer.

- The optimizer steps after each group of `gradient_accumulation_steps` batches.
  A short last group uses its own size. The reported loss keeps its original
  units. For paired data without augmentation, the manager runs backward after
  each batch, with counts taken from the targets. With a transform, sequence
  chunks or terms that require predictions to count, it keeps the graphs until
  the update, which uses more memory. A loss that
  returns `lossCount` needs `accumulation_strategy=AccumulationStrategy.RETAIN_GRAPHS`.
  The [training engine guide](training_engine.md#training-loss-terms)
  explains how each loss counts its elements and how to choose the strategy.
- Validation uses the same forward pass for loss and metrics. The scheduler steps
  after a successful update or epoch according to its policy. For
  `ReduceLROnPlateau` this includes the selection score. A missing score cannot
  drive a plateau scheduler. The manager sets `mode="min"` for loss and
  `"max"` for accuracy. A caller-supplied scheduler must agree with the
  direction of the stage's selection score, including after a stage change.
- `trainer_.result.history` holds one `EpochRecord` per completed epoch of this
  attempt. Each record contains `train`, optional `validation`, the learning rates
  after scheduling, the score and progress. Epoch numbers count completed epochs.
  An earlier score wins a tie. Patience counts eligible epochs without improvement.
- `fit()` returns the selected model on the training device. The
  same object is in `trainer_.result.model`. Select the final stage's best
  validation score or custom score with `load_best_model_at_end=True`. Without an eligible
  validation or custom score, or with `load_best_model_at_end=False`, the last epoch wins.
  `trainer_.model` and `trainer_.optimizer` stay together at the latest update.
  Call `eval()` on the selected model for inference.

Each attempt gets a separate folder under `checkpoint_dir`. Read
`trainer_.result.model_path` for the weights. Keep `model.pth.json` with
`model.pth`. The pair describes the model for another application that can
construct it. Training state requires explicit [recovery settings](training_engine.md#recovery-files).

On Ctrl+C the runner publishes an available completed selection and marks the
run interrupted. Set `prompt_on_interrupt=True` to ask whether to stop. Answer
**N** to return the selected model (`None` before any selection) or to prune
the current Optuna trial. **Y**, EOF or a 60-second timeout propagates
`KeyboardInterrupt`. With `prompt_on_interrupt=False` the interrupt propagates
immediately after cleanup. Other errors mark the run failed and propagate.

(console-output)=
## Console output

The `console` setting chooses what a run prints. Pass a
{class}`~pyTorchAutoForge.optimization.training_console.ConsoleMode` member, or its value,
such as `plain`, in a mapping or a YAML file.

| Mode | Output |
|---|---|
| `ConsoleMode.AUTO` | The default. `LIVE` when standard output is a terminal and the run is on the main thread, `PLAIN` otherwise, as in a log file, a notebook or a parallel Optuna trial. |
| `ConsoleMode.LIVE` | A progress bar for the batches of each training and validation phase, with the running loss, and colored summary lines. Each bar disappears when its phase ends. |
| `ConsoleMode.PLAIN` | The same summary lines without bars or ANSI escape codes. `log_every_n_steps` adds a line every N successful optimizer updates. |
| `ConsoleMode.QUIET` | No output. |

Set the `NO_COLOR` environment variable to a nonempty value to keep the bars and drop the
colors, as described at <https://no-color.org>. On Windows the console calls
`colorama.just_fix_windows_console()` once before it writes colors.

The header gives the model name, the device, the trainable parameters of the first stage,
the number of stages and the epoch budget, then the run folder. Each stage adds a line with
its loss, optimizer and learning rate. Each epoch adds a line with the training and
validation losses, the validation metrics, the learning rate of the first parameter group
and the epoch time. Losses and metrics have four significant digits. Epoch numbers count
the epochs of the whole plan. `★ best` follows the score that selects the model when the
epoch improves it, and `best kept` means that an earlier epoch is still the best. With
several loss terms a second line splits the training loss, for example
`└ train = target 9 + 0.5 × reconstruction 1`. The last line gives the run time, the best
score and the saved model, or `✘ failed: <error type>` or `✘ interrupted`. The error still
propagates.

This classifier prints the following lines in `PLAIN` mode.

```python
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.optimization import (
    ConsoleMode,
    ModelTrainingManager,
    ModelTrainingManagerConfig,
    TaskType,
)

# Label each point by the sign of x0 + x1.
torch.manual_seed(0)
features_ = torch.randn(256, 4)
labels_ = (features_[:, 0] + features_[:, 1] > 0).long()
train_loader_ = DataLoader(TensorDataset(features_[:192], labels_[:192]), batch_size=32, shuffle=True)
valid_loader_ = DataLoader(TensorDataset(features_[192:], labels_[192:]), batch_size=32)

with TemporaryDirectory() as tmp_dir_:
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CLASSIFICATION,
        epochs=3,
        learning_rate=0.02,
        mlflow_logging=False,
        device="cpu",
        checkpoint_dir=tmp_dir_,
        console=ConsoleMode.PLAIN,
    )
    model_ = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 2))
    ModelTrainingManager(model_, nn.CrossEntropyLoss(), config_).fit(train_loader_, valid_loader_)
```

The folder, its run ID and the times change from run to run.

```text
PTAF training  trained_model  │  cpu  │  114 trainable parameters  │  1 stage, 3 epochs
run folder <checkpoint_dir>/trained_model-<run ID>
stage train  CrossEntropyLoss, Adam, lr 2.0e-02
epoch 1/3 │ train 0.6326 │ valid 0.5117 ★ best │ accuracy 0.875 │ lr 2.0e-02 │ 0.16 s
epoch 2/3 │ train 0.4297 │ valid 0.3449 ★ best │ accuracy 0.9375 │ lr 2.0e-02 │ 0.07 s
epoch 3/3 │ train 0.2734 │ valid 0.1962 ★ best │ accuracy 1 │ lr 2.0e-02 │ 0.08 s
✔ done in 0.5 s  │  best valid 0.1962 at epoch 3  │  saved <checkpoint_dir>/trained_model-<run ID>/model.pth
```

To report a run of your own `TrainingPlanRunner`, call the methods of
{class}`~pyTorchAutoForge.optimization.training_console.TrainingConsole` in the order its
API page gives.

## Configuration

{class}`~pyTorchAutoForge.optimization.ModelTrainingManager.ModelTrainingManagerConfig` is a
dataclass. Pass an instance, a dictionary of field values, or a YAML file path as `config`.
`ModelTrainingManagerConfig.load_from_dict` and `load_from_yaml` also return a configuration for
use in Python. YAML uses task values such as `regression`, optimizer names such as `SGD`,
and a mapping of fields for `lr_reduction_plateau_config`. Dictionaries accept the same values
and their Python equivalents. Use keyword arguments in Python. Use YAML booleans
`true` and `false` without quotes and write `augmentation_stages` as a list of
stage names. The main fields are listed below.

| Setting | How to use it |
|---|---|
| `tasktype` | Select `TaskType.REGRESSION`, `CLASSIFICATION` or `SEGMENTATION` for paired data. For classification and segmentation the manager computes top-1 accuracy for class scores or per-label accuracy for binary cross entropy. For a custom prediction problem pass `TaskType.CUSTOM`, `loss_fn=None` and `training_step=...`. |
| `batch_size` | Set the training size requested from a loader factory. Fixed loaders must match it. A validation loader can choose its own size. |
| `epochs` or `plan` | Use one epoch budget or a `TrainingPlan` with several stages. YAML declares these under `stages`. |
| `optimizer`, `learning_rate`, `momentum` | Use an optimizer class, an `OptimizerType` member or an optimizer instance. New SGD instances use the supplied momentum. Existing instances keep their rates, groups and moments. |
| `lr_scheduler` | Pass the same optimizer instance on which you built the scheduler. `enable_lr_reduction_on_plateau` adds a plateau step on its own or after the ordinary schedule. Supply its options in `lr_reduction_plateau_config`. |
| `load_best_model_at_end`, `enable_early_pruning`, `pruning_patience` | Select the best epoch and optionally stop after the requested patience. Each stage has its own comparison. |
| `checkpoint_dir`, `model_name` | Choose the parent folder and a file-name prefix for a unique run directory. |
| `warm_start`, `warm_start_strict` | Load a new run's starting weights into your constructed model. Key matching is strict unless explicitly relaxed. With validation loss or a named validation metric, the initial model competes as epoch zero. Callbacks that use training results start after the first epoch. |
| `device`, `amp`, `max_grad_norm` | Set the device explicitly for reproducibility. The manager uses bfloat16 autocast on the CPU and float16 on CUDA. It unscales before clipping. |
| `augmentation`, `augmentation_stages` | Apply a paired transform in the listed stages or in all stages. Use `augment_validation` for validation and `augmentation_grad_enabled` for training through differentiable transforms. |
| `target_scale` | Divide raw targets by these values. If `ImageAugmentationsHelper` already divides them, the declared factors must match. Report residuals in original units. |
| `eval_example`, `example_eval_size` | Collect regression errors over at most this many examples. The loss still includes the whole phase. |
| `swa_start_epoch` | Start stochastic weight averaging at this zero-based epoch index. Choose an index within the plan. The average goes to `swa.pth`. |
| `log_every_n_steps` | In `PLAIN` console output, print a line every N successful optimizer updates. Zero leaves just the epoch summaries. |
| `console` | Choose progress bars, plain lines or no output with a `ConsoleMode` member. See {ref}`console output <console-output>`. |

The manager averages the weights after each epoch from `swa_start_epoch` on that
made an optimizer update. It writes `swa.pth` only if it averaged at least once. For
a model with BatchNorm layers that track running statistics, also pass
`swa_bn_loader` to the manager. The manager recalibrates those statistics on the
averaged model, also in layers frozen for training.

For `nn.BCEWithLogitsLoss` or `binary_cross_entropy_with_logits` a score of zero or greater predicts the positive class.
For `nn.BCELoss` a probability of 0.5 or greater does so. Each binary label counts
once, including each pixel in a binary mask. Pass
`metrics=ClassificationAccuracy(threshold=...)` from `pyTorchAutoForge.evaluation`
for a custom binary loss. Use class scores along dimension 1 for multiclass targets.
A two-argument `CustomLossFcn` around a PyTorch loss preserves its reduction,
ignored index and class weights.

### Stages and fine-tuning

The sample `pyTorchAutoForge/optimization/sessionConfig.yaml` requests one
warmup epoch at batch size 16, then two fine-tuning epochs at 32. Load it with
`ModelTrainingManagerConfig.load_from_yaml(path_)`, supply the transform in
Python and pass a function that returns your train loader for
`progress_.batch_size`. The validation factory sees the same size and can use
a different one. The training parser accepts `--config_file` on its own.
Pass its optional `--num_epochs` as `num_epochs=` to the configuration reader
to override a single stage. A multi-stage run needs an explicit budget per stage.

An explicit `TrainingStage.config` is a complete `EngineConfig`. If the first
stage supplies one, put AMP, clipping and accumulation there. Duplicated manager
settings must agree. Each stage must use the same device as the manager. A stage
without its own configuration inherits the current settings. To change AMP
between stages also set `reset_scaler=True`.

For an existing model, use `TrainingStage.trainable_patterns=("fc.*",)` to
train only the classifier named `fc`. This also works when `Freeze_model(model_)`
froze every layer before the first stage. Each pattern must match at least one
parameter. Supply `reset_optimizer=True` and an `optimizer_factory` that builds
an optimizer after the runner has set `requires_grad` on the selected parameters.
Use `FrozenBatchNormModeSetter()` to preserve running
statistics in frozen BatchNorm layers. The example
`python -m examples.example_ClassificationCIFAR10 --pretrained` downloads
ImageNet weights, fits a new head, then fine-tunes the last residual stage.
For an offline fit run `python -m examples.example_RegressionSupervised`.

### Optuna

Pass a live single-objective trial as `optuna_trial`. Each completed epoch
reports the stage's selection score once at a zero-based global step.
The same score drives the plateau schedule, early stopping and model selection.

- Minimize `TrialMetric.MEAN_TRAIN_VALIDATION_LOSS` to average the training and validation
  epoch means equally. A trial without an explicit metric or stage score uses
  this objective. It needs a training epoch, so it skips the initial comparison.
- Minimize `TrialMetric.VALIDATION_LOSS` for validation loss alone.
- Maximize `TrialMetric.ACCURACY` for validation accuracy. A flat configuration
  can also select by accuracy without a trial.
- For a custom metric, omit `trial_metric` and specify the same
  `monitor` and `minimize` in every stage. For example, use
  `monitor="accuracy"` and `minimize=False`. Named metrics work in YAML.
  Supply validation data and a metric that reports the selected name.

Return `result.best_score` for a best-model study. With `load_best_model_at_end=False`
return `result.history[-1].score` to report the selected last epoch.
A trial that spans several stages reports each epoch but selects within the
final stage. For several objectives, omit `optuna_trial` and return the values
directly to Optuna. Its intermediate reports support one objective.

The pruner determines when to raise `optuna.TrialPruned`. Use a threshold
pruner for a maximum finite loss. To continue after a nonfinite objective,
pass `catch=(FloatingPointError,)` to `study.optimize`. Optuna records that
trial as failed.

The examples `example_ClassificationCIFAR10_HparamOptim.py` and
`example_mlflow_optuna_cifar10_demo.py` use one local SQLite file per study
in `testdata/optuna_db`. Each invocation adds trials. Successive halving
can prune at step 2. A completed trial records the absolute `model_path` in
its user attributes. Keep its JSON sidecar beside it. With MLflow enabled
the trial also records `mlflow_ID` and `mlflow_name`.

(mlflow-logging)=
## MLflow logging

Use `mlflow_logging=False` to run without MLflow. Otherwise set
`mlflow_tracking_uri` and `mlflow_experiment_name` on the configuration.
Omit the URI to use the current tracking store. Omitting the experiment name
uses `Default` even if the caller set another active experiment. For a local
SQLite database, you can obtain both values with
{func}`~pyTorchAutoForge.api.mlflow.mlflow_api.SetupMlflowTrackingSession`.

```python
from pyTorchAutoForge.api.mlflow import SetupMlflowTrackingSession

# Use ./mlflow-storage/mlflow-logs/mlflow_database.db and the experiment
# "line-fit".
experiment_, tracking_uri_ = SetupMlflowTrackingSession(
    "line-fit",
    database_root_dir=".",
)
# Pass mlflow_experiment_name=experiment_.name and mlflow_tracking_uri=tracking_uri_
# to ModelTrainingManagerConfig.
```

Without `database_root_dir`, the database goes under the `SCRATCH` environment variable, or under
the current folder if `SCRATCH` is not set. `debug=True` uses the experiment `debug_session`.
`use_tracking_server=True` sets the URI to `http://127.0.0.1:<server_port>` instead (default port 7500). To browse
the runs, run `mlflow ui --backend-store-uri <tracking URI>` in a terminal.
`StartMLflowUI(port=8080)`, imported from `pyTorchAutoForge.api`, returns the child process
immediately. Set `MLFLOW_BACKEND_STORE_URI` to the store URI before calling it.

The manager uses `MlflowRunLogger.create_run`. It leaves the caller's active
run alone. Nested parameters such as `{"head": {"width": 10}}` are logged as
`head/width`. At each epoch the logger writes these metrics, with the global
epoch as the step:

- `train/loss`, `valid/loss` and the mean of each loss term as
  `train/loss_term/<name>` and `valid/loss_term/<name>`.
- `train/lr` for the first parameter group and `train/learning_rate/<index>`
  for the others.
- `train/optimizer_steps`, `train/stage_index` (from zero) and
  `train/stage_epoch` (from one).
- `train/best_epoch`, `train/best_score`, and `valid/best_loss` when the stage
  selects by validation loss.
- Progress and phase metrics, with the `train/` or `valid/` prefix. A loss term
  such as `target` has an unweighted mean under `train/loss_term/target` or
  `valid/loss_term/target`. The combined loss uses `train/loss` or `valid/loss`.
  Choose unique metric names so each key has one value.

Pass an additional `run_logger=` to the manager for TensorBoard or another
backend. The model files stay in the local run directory.

For each manager stage, read `stage/0/optimizer`, `stage/0/param_groups/0/lr`,
`stage/0/num_trainable_parameters` and `stage/0/num_total_parameters` in MLflow.
Use `stage/1/` for the next stage. The manager reads these values after the
stage freezes layers, builds the optimizer and restores any checkpoint. The
first rate is the rate at entry to this attempt. Additional parameter groups use
`param_groups/1/lr` and higher indices. SGD momentum is recorded when the group
exposes it. TensorBoard uses the same keys under `params/` with a separate
text summary for each stage. The epoch series `train/lr` reports the rate
after the scheduler step. Settings for disabled plateau scheduling, early
stopping, evaluation samples, augmentation and weight loading are omitted.

## Run loggers for your own loop

{class}`~pyTorchAutoForge.monitoring.run_loggers.MlflowRunLogger` and
{class}`~pyTorchAutoForge.monitoring.run_loggers.TensorBoardRunLogger` have the same methods:
`log_run_params`, `log_epoch_data`, and `mark_run_finished`, `mark_run_failed` or
`mark_run_killed`. {class}`~pyTorchAutoForge.monitoring.run_loggers.CompositeRunLogger` calls each
method on every logger. If a backend raises an exception, the other backends still
receive the event. The composite then raises the first exception. The manager
accepts these same loggers.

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
    # Bind both loggers to the same run without changing the active store.
    uri_ = Path(tmp_dir_, "mlruns").as_uri()
    tracking_ = MlflowRunLogger.create_run(uri_, "line-fit")
    logger_ = CompositeRunLogger(
        tracking_,
        TensorBoardRunLogger(
            run_id=tracking_.run_id,
            experiment_id=tracking_.experiment_id,
            root_dir=str(Path(tmp_dir_, "tensorboard")),
        ),
    )
    logger_.log_run_params({"initial_lr": 1e-3, "batch_size": 32})
    for epoch_ in range(3):
        logger_.log_epoch_data(
            epoch_num=epoch_,
            train_metrics={"loss": 1.0 / (epoch_ + 1)},
            valid_metrics={"loss": 1.5 / (epoch_ + 1)},
            current_lr=1e-3,
        )
    logger_.mark_run_finished()

    # Read back the validation loss from this run's store.
    client_ = mlflow.MlflowClient(tracking_uri=uri_)
    history_ = client_.get_metric_history(tracking_.run_id, "valid/loss")
    print([(metric_.step, metric_.value) for metric_ in history_])
```

Output:

```text
[(0, 1.5), (1, 0.75), (2, 0.5)]
```

`log_epoch_data` adds the prefix `train/` or `valid/` to each metric name, and logs `current_lr` as
`train/lr` and `best_valid_loss` as `valid/best_loss`. It accepts a mapping or an object with an
`as_dict()` method. It logs numbers and scalar tensors. A pair of numbers becomes two metrics with the
suffixes `_x` and `_y`. Keys that start with `sample_` are skipped.

For MLflow, choose distinct names that the store accepts, including the split prefix.
Use `acc_1` for top-one accuracy. If a batch also contains a name such as `acc@1`,
PTAF sends the valid metrics and raises `ValueError` with the rejected names.
It never rewrites the keys. A critical logger error still fails the run.

`MlflowRunLogger` logs to the active MLflow run unless you pass `run_id`. Without either, it prints
a warning and logs nothing. `TensorBoardRunLogger`
needs a run ID, given as `run_id` or through `run_context`, which is any object with an `info`
attribute such as an MLflow run. It writes event files to
`<root_dir>/<experiment_id>/<run_id>`. The default `root_dir` is `runs/tensorboard`.

## API reference

- {mod}`pyTorchAutoForge.optimization`: `ModelTrainingManager`, `ModelTrainingManagerConfig`,
  `TaskType`, `TrialMetric`, `OptimizerType`, `Freeze_model`, `CustomLossFcn`, `TrainingEngine`,
  `EngineConfig`, `TrainingStep`, `ConsoleMode`, `TrainingConsole`.
- {mod}`pyTorchAutoForge.monitoring`: `RunLogger`, `MlflowRunLogger`, `TensorBoardRunLogger`,
  `CompositeRunLogger`, `MetricSplit`.
- {mod}`pyTorchAutoForge.api.mlflow`: `SetupMlflowTrackingSession`, `StartMLflowUI`.
- {mod}`pyTorchAutoForge.hparams_optim`: Optuna study helpers.
