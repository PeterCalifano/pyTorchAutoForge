# Training steps, stages and recovery

[Training and monitoring](training_monitoring.md) starts with
`ModelTrainingManager`. It configures the same `TrainingPlanRunner` and
`TrainingEngine` described here. You can also call `train_epoch` and `evaluate`
in your own loop. Importing `pyTorchAutoForge.optimization.training` leaves
MLflow, TensorBoard, Optuna and ONNX unloaded.

A **task** is a prediction problem such as classification or depth estimation.
A training method determines how you learn from the data. A single model can
solve several tasks, and one prediction can contribute to several losses.
`TrainingStep` makes the prediction once per batch or sequence chunk. Every
loss and progress metric reads that output. The engine handles backward and
optimizer updates. Put the model and any loss modules on the same device before
building the optimizer.

(combine-losses-on-one-forward-pass)=
## Combine losses on one forward pass

The examples below run in order on CPU. The first uses a labelled pair.
`TrainingStep.paired` calls `model(batch[0])`, compares the prediction with
`batch[1]`, and adds a reconstruction term that uses only the input. The
paired loss is called `target` unless you give it a `name`.

```python
import math
from dataclasses import dataclass

import torch
from torch import nn
from pyTorchAutoForge.optimization.training import (
    BpttMode, DistillationLoss, EngineConfig, LossTerm, MeanLoss, NTXentLoss,
    SequenceConfig, TrainingEngine, TrainingPlan, TrainingPlanRunner,
    TrainingStage, TrainingStep,
)

# Read the input as a second target, independently of the annotation.
reconstruction_ = MeanLoss(
    "reconstruction", nn.MSELoss(), target=lambda batch: batch[0], coefficient=0.5
)
step_ = TrainingStep.paired(
    nn.MSELoss(), name="labels", losses=[reconstruction_],
    metrics=lambda prediction, batch: {"mean_output": prediction.mean()},
)

# Start from zero so the two squared errors are 9 and 1.
model_ = nn.Linear(1, 1, bias=False)
nn.init.zeros_(model_.weight)
optimizer_ = torch.optim.SGD(model_.parameters(), lr=0.1)
engine_ = TrainingEngine(model_, optimizer_, training_step=step_)
batch_ = (torch.tensor([[1.0]]), torch.tensor([[3.0]]))
epoch_ = engine_.train_epoch([batch_])
assert epoch_.loss == 9.5
assert epoch_.step_metrics == {"mean_output": 0.0}
assert epoch_.optimizer_steps == 1
```

Start from an unlabelled tensor instead. `MeanLoss` uses the whole batch as
its reference unless you pass `target=`. Adding labels later uses the same
two functions with the order reversed. No special mode chooses which signal wins.

```python
# Reconstruct two unlabelled inputs with an identity model.
autoencoder_ = TrainingStep(losses=[MeanLoss("reconstruction", nn.L1Loss())])
plain_ = TrainingEngine(nn.Identity(), None, autoencoder_)
assert plain_.evaluate([torch.tensor([[1.0], [3.0]])]).loss == 0

# Add labels to reconstruction on paired data. The label error alone is 4.
labels_ = MeanLoss("labels", nn.MSELoss(), target=lambda batch: batch[1])
mixed_ = TrainingStep(
    forward=lambda model, batch: model(batch[0]),
    losses=[reconstruction_, labels_],
)
assert TrainingEngine(nn.Identity(), None, mixed_).evaluate([batch_]).loss == 4
```

To evaluate a pair without a loss, pass `TrainingStep.paired()` and a metric
accumulator. It receives `PairedOutput(inputs, predictions, targets)` in
`StepResult.outputs`. With an explicit `forward=` the accumulator receives
the native predictions. Evaluation accepts an optimizer of `None`. Training
and training recovery require an optimizer.

### Distil a fixed teacher

`DistillationLoss` compares the class distributions of a student and a frozen
teacher. It computes the teacher-to-student KL divergence and multiplies by
the squared temperature. The teacher runs once under `torch.no_grad()`.
These are class logits of shape `[batch, classes, ...]`. Use two or more
classes. Represent a binary score `z` by the logits `[0, z]`.

```python
# Use a teacher with probabilities 3/4 and 1/4 at temperature 2.
teacher_ = nn.Identity().eval().requires_grad_(False)
distill_ = DistillationLoss(
    teacher_, temperature=2, coefficient=0.5,
    forward=lambda teacher, batch: teacher(batch[2]),
)
student_ = nn.Identity()
signals_ = TrainingStep.paired(nn.CrossEntropyLoss(), losses=[distill_])
scores_ = (torch.zeros(1, 2), torch.tensor([1]), torch.tensor([[2.19722458, 0.0]]))
result_ = TrainingEngine(student_, None, signals_).evaluate([scores_])
assert math.isclose(result_.loss, 0.95477125, abs_tol=1e-6)
```

The paired step moves the first two tensors and leaves additional fields in
place. For example, put the teacher inputs above on its device. Use a native
batch and `forward=` to transfer all fields together. For a moving teacher,
use a `StepListener` to apply updates after successful optimizer steps.

### Combine masked predictions and two views

A native batch can be a tuple, mapping, dataclass or ragged list. The forward
function can use positional or keyword arguments and return several tensors.
A loss callback takes `(predictions, batch)` and returns one `LossTerm`.
`MeanLoss`, `DistillationLoss` and `NTXentLoss` follow this same rule.

```python
@dataclass
class Views:
    first: torch.Tensor
    second: torch.Tensor
    labels: torch.Tensor


def Project(model, batch):
    # Preserve the sample order across the two views for NT-Xent.
    features_ = model(torch.cat((batch.first, batch.second)))
    return {"embedding": features_, "score": features_[:2, 0]}


def Masked_error(output, batch):
    # Count the labelled positions only.
    valid_ = batch.labels >= 0
    errors_ = output["score"][valid_] - batch.labels[valid_]
    return LossTerm("pixels", errors_.square().sum(), valid_.sum(), coefficient=0.25)


# Give each anchor an identical partner and two orthogonal negatives.
views_ = Views(torch.eye(2), torch.eye(2), torch.tensor([3.0, -1.0]))
contrast_ = NTXentLoss(1.44269504, prediction=lambda output: output["embedding"])
dense_ = TrainingStep(forward=Project, losses=[Masked_error, contrast_])
result_ = TrainingEngine(nn.Identity(), None, dense_).evaluate([views_])
assert result_.term_totals["pixels"] == (4, 1, 0.25)
assert math.isclose(result_.loss, 1.69314718, abs_tol=1e-6)
```

NT-Xent takes `[2N, features]` embeddings ordered by view, with `N >= 2`.
Each anchor competes against its partner and the other `2N - 2` examples in
the forward pass. Accumulating gradients across batches keeps the negatives
in separate sets. For a comparison over multiple forwards use `reduce_window`.

For a complete script, run `python -m examples.example_TrainingStepMixedLosses`
from the repository root. It prints the calls of one update and the mean of
each term during training.

Give each term a unique name. Duplicate terms in a step and duplicate scalar
metrics raise `ValueError`. The phase averages the progress measurements.
For a statistic such as accuracy over unequal batch sizes, use a
`MetricAccumulator` that keeps the numerator and denominator.

## Public imports

Import these names from `pyTorchAutoForge.optimization.training`.
`TrainingEngine`, `EngineConfig` and `TrainingStep` are also available
from `pyTorchAutoForge.optimization` and `pyTorchAutoForge`. The API page of
{mod}`pyTorchAutoForge.optimization.training` lists every name.

| Purpose | Names |
| --- | --- |
| Train and evaluate | `TrainingEngine`, `EngineConfig`, `TrainingStep`, `StepResult`, `PairedOutput`, `TrainingStage`, `TrainingPlan`, `TrainingPlanRunner` |
| Configure stages | `StartCheckpoint`, `SchedulerInterval`, `LinearSchedule`, `FrozenBatchNormModeSetter`, `StageProgress`, `EpochRecord`, `EpochResult`, `RunResult` |
| Describe saved models | `ModelMetadata`, `ModelFactory`, `TensorSpec`, `read_model_metadata`, `to_json_dict`. `SaveModel` and `LoadModel` come from `pyTorchAutoForge.api.torch`. |
| Observe runs | `RunStatus`, `ObserverBinding`, `Observer`, `RunJournal`, `RunLoggerObserver`, `read_run_status`, `BatchProgress` |
| Save and restore training state | `LoaderState`, `BestCheckpointAction`, `ResumeMode`, `CheckpointLoadResult`, `RecoveryComponent`, `PhaseRecord`, `RecoverySelection`, `find_resume_checkpoint`, `load_recovery_checkpoint`, `save_recovery_checkpoint` |
| Combine losses | `MeanLoss`, `LossTerm`, `DistillationLoss`, `NTXentLoss`, `MetricAccumulator` |
| Split sequences | `SequenceConfig`, `BpttMode`, `BpttModeValidator`, `SupportsSequenceChunks` |
| Control reduction | `SupportsStep`, `SupportsLossCounts`, `AccumulationStrategy`, `ScalarAccumulation`, `IncompleteWindowPolicy`, `WindowReducer` |
| Change updates and modes | `AutomaticOptimization`, `UpdatePolicy`, `StepListener`, `StepOutcome`, `StepContext`, `SupportsStepContext`, `TrainingPhase`, `ModeSetter` |
| Build sources and loaders | `RequestSource`, `SampleRequest`, `Stateful`, `ExactReplaySource`, `EpochInfo`, `EpochInfoDelivery`, `EpochInfoListener`, `LoaderConfig`, `WorkerStartMethod`, `build_loader`, `move_data_to_device` |
| Check frozen layers | `FrozenParameterCheck`, `FrozenNormRule`, `EpochParameterChanges`, `summarize_changes`, `count_changes_by_group` |

(training-loss-terms)=
## Loss terms, gradient accumulation and truncated BPTT

Use `LossTerm(name, total, count, coefficient)` for an additive loss. Supply
the sum of the losses and the number of elements that count. For a weighted
mean, `count` is the sum of the weights. If the loss already returns a mean, use
`LossTerm.from_mean(name, mean, count, coefficient)`. For example, a batch of
one with mean 1 and a batch of three with mean 4 give a pooled mean of 3.25.

`MeanLoss` supplies additive terms. `ScalarAccumulation.SUM` only applies to
scalar objectives. Choose a criterion whose mean matches its count.

- PyTorch elementwise means, including the Poisson, soft-margin and hinge
  embedding losses, count elements.
- Class-index cross-entropy counts the class weights of the targets that are
  not ignored. Without class weights it counts those targets. For soft
  labels the count is the number of examples or spatial positions.
- `KLDivLoss` with `reduction="batchmean"` counts examples. With `"mean"` it
  counts all elements.
- Other losses that return a mean count examples.
  `CustomLossFcn(loss_fn, count_fn=...)` counts the elements of the mean from the
  targets, such as the valid pixels of a mask. A loss that returns a mapping can
  instead give its count under `lossCount`. That count is known only after the
  forward pass, so it needs `AccumulationStrategy.RETAIN_GRAPHS`.

With class-index cross-entropy, label smoothing can give a class of weight zero
a nonzero loss. A batch whose targets all have weight zero then has no mean, and
`MeanLoss` raises an error. Use `ignore_index` to leave labels out, or compute
the loss over the whole update in a window reducer. A batch whose targets are all
ignored adds nothing and can still be skipped.

The engine pools each loss name separately over an update and multiplies its
mean by the coefficient. A term with count zero adds nothing. A zero loss with
a positive count still counts and can trigger weight decay. Put a denominator
that needs its own gradient in `TrainingStep(objective=...)`. The callback
receives the same output and batch and returns a scalar tensor. A low-level
step can return `StepResult(objective=scalar)` directly.

PTAF never divides a scalar objective by a count. To accumulate scalar
objectives, select `ScalarAccumulation.SUM`. When one objective needs several
forward passes, set `EngineConfig(window_batches=N)` and pass a function
`reduce_window(results)` to `TrainingStep`. `outputs` can hold the model's own outputs
until the window is reduced. The engine buffers the batches of a complete
window before it runs any forward pass. If the epoch ends before a window is
complete, `IncompleteWindowPolicy` decides what happens:

- `DROP` (the default) prints one notice and commits those batches to the source
  without a forward pass. They change no BatchNorm or step state and add no
  count or gradient.
- `ERROR` raises. With a known finite budget it raises before the phase starts.
- `REDUCE` calls the same `reduce_window(results)` with the available
  results. Count only the contributions that are present.

Gradient accumulation is separate. A short last group of batches still updates
with its own counts, also when an incomplete window was dropped.

The default `AccumulationStrategy.RETAIN_GRAPHS` keeps every forward graph until
the update, when the counts of all terms are known. This allows masks that
depend on the outputs and a separate denominator for each term, but it does not
save activation memory the way ordinary gradient accumulation does.
`max_retained_batches` and `max_chunks_per_window` limit how much it keeps. The
tensor sizes decide the actual memory use.

`TrainingStep.loss_counts` counts the targets, including the weights of the
classes that are not ignored, before the forward pass. It calls the loss's
`count_fn` when there is one. Use it only when the output and label sizes match.
A transform that changes these counts, or a loss that reports its count under
`lossCount`, needs retained graphs. The manager can run backward after each
microbatch when all terms are target-counted means and there are no paired
transforms, sequence chunks or window reducers. Otherwise it retains graphs. `ModelTrainingManagerConfig.accumulation_strategy`
selects the strategy explicitly. The `max_retained_batches` limit applies to the
graphs that are kept together.

For a custom step whose counts are known before the model runs, implement
`loss_counts(batch) -> Mapping[str, float]` and select
`AccumulationStrategy.BACKWARD_PER_MICROBATCH`. The engine buffers the inputs of
one update, runs backward before the next forward pass, and checks that the
counts from `step` agree with `loss_counts`. This strategy needs additive losses,
`BpttMode.NONE`, one batch per objective window and a source that can
hold the batches of one update before it commits them. BatchNorm and random
operations can still give different predictions when a batch is split.

### Carry state through a sequence

Set `sequence=SequenceConfig(iter_chunks=...)` to yield the chunks of a batch.
Each chunk uses the same losses, with as many or as few labels as the data
provides. A sequence forward receives the current state and returns
`(predictions, next_state)`. Only that forward advances the state.
`initial_state(batch)` can allocate state once per batch. The engine moves its
tensors to the model's device. Without an initializer the first state is `None`.

```python
def Accumulate(model, chunk, state):
    # Carry the running sum through both chunks.
    total_ = model(chunk[0])
    if state is not None:
        total_ = total_ + state

    return total_, total_


sequence_ = TrainingStep(
    sequence=SequenceConfig(iter_chunks=iter), forward=Accumulate,
    losses=[labels_, reconstruction_],
)
chunks_ = [
    (torch.tensor([[1.0]]), torch.zeros(1, 1)),
    (torch.tensor([[2.0]]), torch.zeros(1, 1)),
]

# Compare identical predictions with two different gradient horizons.
for mode_, expected_ in [(BpttMode.FULL, -0.4375), (BpttMode.TRUNCATED, 0.0)]:
    network_ = nn.Linear(1, 1, bias=False)
    nn.init.ones_(network_.weight)
    sgd_ = torch.optim.SGD(network_.parameters(), lr=0.125)
    config_ = EngineConfig(bptt=mode_, tbptt_chunks=1, gradient_accumulation_steps=2)
    recurrent_ = TrainingEngine(network_, sgd_, sequence_, config_)
    phase_ = recurrent_.train_epoch([chunks_])
    assert phase_.loss == 5.25
    assert network_.weight.item() == expected_
```

Both runs predict 1 and 3. Full backpropagation through time (BPTT) keeps
the graph for the whole sequence. With `BpttMode.TRUNCATED`, truncated BPTT
(TBPTT) cuts the graph every `tbptt_chunks` chunks. The second prediction's
derivative in the example changes from 3 to 2. Accumulation lets both runs
update the weight only once.

The standard `detach_state` detaches tensors in mappings, tuples, lists and
dataclasses. You can provide your own function. The engine checks the returned
state for live graphs before the next chunk and rejects opaque objects.
A full-context transformer can change its predictions when split. Use
`BpttMode.NONE` with a single forward when it needs all the data at once.

(train-a-spiking-network)=
### Train a spiking network

For a leaky integrate-and-fire cell, pass the membrane voltage and any synaptic
current as sequence state. Start each clip at rest in `initial_state`. Yield
pulses in order from `iter_chunks`. Have the forward function call the cell
and return the spike and new state. Return a loss with a zero count for each
unlabelled pulse. `SequenceConfig` detaches the state tensors together. Use a surrogate derivative
for the spike during backpropagation. [Neftci, Mostafa and Zenke](https://arxiv.org/abs/1901.09948)
explain this approach. The [Norse LIF equations](https://norse.github.io/norse/generated/norse.torch.functional.lif_feed_forward_step.html)
and the [snnTorch BPTT tutorial](https://snntorch.readthedocs.io/en/stable/tutorials/tutorial_5.html)
show the cell dynamics and reset behavior.

`tests/optimization/test_spiking_training.py` uses a single projection of
weight 0.5 and two unit pulses. Pass `training_step=` to `ModelTrainingManager` with
`TaskType.CUSTOM` and a stage whose `EngineConfig` selects `BpttMode.FULL` or
`BpttMode.TRUNCATED`. Only the second pulse has a target. Before training, the two
voltages are 0.5 and 0.75. With one pulse per truncated window the first
pulse contributes no gradient to the second. Both libraries give a weight
of 0.66 after the step. Full BPTT also differentiates the first pulse,
giving 13/18 for the Norse reset and 0.74 for the snnTorch delayed reset
with the test's explicit neuron settings. Register the cell as a model
submodule so that its persistent buffers follow the projection when saving
and loading. The test restores a fresh model and verifies that the second
pulse spikes only after full BPTT. It checks the update and the state reset
between clips. It does not measure task accuracy.

## Metrics, modes and update extensions

`StepResult.metrics` are detached progress values, averaged over the forward
passes of the epoch. They are not metrics over the whole dataset. For those,
supply a `MetricAccumulator` with `reset`, `update` and `compute`. It can compute
sufficient statistics, residuals, coverage and undefined values (`None`).
`EpochResult.metrics` holds these task metrics, and `step_metrics` holds the
progress means.

`EpochResult.term_totals` records the total, count and coefficient of each loss.
If the coefficient changes during the epoch, the reported coefficient is `None`
and `weighted_term_totals` keeps the sum of the weighted losses. Divide each
weighted total by its own count and add the resulting means to get the phase
loss. For scalar objectives the phase loss is the mean over updates.

Pass `on_batch_end` to `TrainingEngine` to follow a phase batch by batch. After each
training or validation batch it receives a `BatchProgress` with the phase, the batches
done, the expected number of batches and the loss sums of the updates applied so far.
`running_loss()` combines the sums as `EpochResult.loss` does. The engine already reads
each update's loss on the host, so the hook adds no device synchronization. The runner
keeps the hook when a stage builds a new engine. `on_step_end` instead runs after each
applied optimizer update.

A step can keep state across batches, separately from the sequence state.
A step with `state_dict` and `load_state_dict` participates in recovery and
validation restores its state. `TrainingStep` registers directly supplied
loss, teacher, projection and transform modules. If a callback closes over a
module, register it in `auxiliary_modules`. Explicitly registered modules keep
your names. Put them on the model's device before building the engine.
The optimizer must include each trainable parameter used by a loss. Every parameter in
the optimizer must belong to the model or to a registered module.

A step with `set_context` (the `SupportsStepContext` protocol) receives a read-only
`StepContext` with the phase, stage, epoch, update count, gradient scale, device
and the epoch ID. A `StepListener` commits queues or teachers only
after a successful update. After a skipped or aborted update it discards the
pending contributions. `UpdatePolicy` has `backward`, `optimizer_step` and `discard`. The
built-in `AutomaticOptimization` updates one optimizer.

Autocast covers the forward pass and the loss and ends before backward.
Unscaling and clipping run once per update. A nonfinite objective raises and
clears the gradients. Without AMP, nonfinite gradients raise before the step.
With AMP, an overflow skips the step. The engine counts skipped steps separately.
A skipped step never advances a scheduler that steps per update and never
commits auxiliary state.

A `ModeSetter` can replace the plain `train()` and `eval()` calls, for captured
graphs or frozen normalization. Pass `FrozenBatchNormModeSetter()` to keep BatchNorm
layers with frozen affine parameters in evaluation mode during training.
BatchNorm layers without affine parameters follow the model mode. If
`trainable_patterns` freezes a BatchNorm layer that tracks running statistics
and the stage uses the plain mode calls, the runner warns once when the stage
starts and lists the layers. A callback's `.eval()` lasts only until the next
phase. To keep the statistics fixed across phases, choose a mode setter such as
`FrozenBatchNormModeSetter`.

The supervised loss and transform keep the modes you set for training. Set a
frozen feature network inside a loss to `eval()` before training. Validation
puts these modules in evaluation mode while it runs. Set
`evaluation_grad_enabled=True` for objectives that need derivatives, also inside
`torch.no_grad()`.

After validation the engine restores the registered buffers, the auxiliary and
step state, the mode flags of the model and the auxiliary modules, the generators
shared by loaders and samplers, and the Python, NumPy and Torch random state of
training. Pass `evaluate(..., components=...)` for other state. The runner passes
its registry itself. The engine cannot undo side effects outside these objects.
A failed validation or restore blocks checkpoint saving. After a failed restore,
rebuild the engine or reload a checkpoint.

## Stages, schedules and persistence

```python
from pathlib import Path
from pyTorchAutoForge.optimization.training import LinearSchedule

strength_ = LinearSchedule(0.0, 1.0, 0, 4)
observed_ = []

def Record_strength(progress):
    observed_.append(strength_.value_at(progress.stage_epoch))

plan_ = TrainingPlan("paired-example-v1", (
    TrainingStage("ordinary", epochs=1),
    TrainingStage("progressive", epochs=2, on_train_epoch_start=Record_strength,
        version="paired-progressive-v1", reset_optimizer=True,
        optimizer_factory=lambda current: torch.optim.Adam(current.parameters(), lr=0.001)),
))
# The runner refuses a folder that already holds an attempt, so choose a new one.
runner_ = TrainingPlanRunner(engine_, plan_, run_dir=Path("runs/paired-example"))
result_ = runner_.run(lambda progress: [batch_])
assert len(result_.history) == 3
assert runner_.engine.epoch == 4
```

`result.history` holds one `EpochRecord` per epoch of this attempt. Read
`record.train` and `record.validation` for losses and metrics. The
`record.progress` counters include the completed epoch. `result.best_stage`
and `result.best_epoch` identify the best score of the final stage. The
selected model and its file are `result.model` and `result.model_path`. To keep
optimizing, use `runner.engine.model` and `runner.engine.optimizer` together.
A transform or a stage change can replace the original engine.

A stage can request `batch_size` from its loader factory through
`progress.batch_size`. Use `learning_rate` to change the rate of a single
parameter group. This also sets the starting rate of the next scheduler. To
choose a new rate, set `carry_scheduler=False` and supply a new scheduler
factory if needed. Put several rates in an optimizer factory. Transforms run
before the optimizer is built. A changed set of trainable parameters or a
different graph needs `reset_optimizer=True` and a factory. A scheduler
steps per epoch or per successful update. A factory can return an ordinary
scheduler and a plateau scheduler, in that order. Both must use the actual
optimizer. [Training and monitoring](training_monitoring.md#how-a-run-works)
describes the plateau scheduler and its direction.

Use `stop_when(record)` to stop on a condition, such as the learning rate
falling below a limit. If the function keeps its own history, register that
state. The `stage_finished` event records whether the stage reached its budget,
ran out of patience, met the condition or had already finished at the resumed
checkpoint.

The runner writes a local manifest and a JSONL journal. Observer failures follow
the criticality set in `ObserverBinding`. Each `epoch_finished` event records the
losses, metrics, learning rates and scores of the epoch, the `score_name` and, under
`train_loss_terms`, the mean, coefficient and contribution of each training loss term.

A stage compares validation loss when a validation loader is present, and
training loss otherwise. The epoch record and the selected model name these
scores `valid/loss` and `train/loss`. To maximize a metric, set `monitor="accuracy"` and `minimize=False` on
`TrainingStage`. The name must occur in `validation.metrics`. The epoch record
and the selected model then name the score `valid/accuracy`. With
`eval_on_start=True` the runner scores the starting weights on the same
validation score before the first update. The journal stores this as
`initial_evaluation`. A callback such as
`monitor=lambda train, valid: train.loss` needs training results, so
leave `eval_on_start` off with a callback.

Use `on_epoch_end(model, record)` to update a separate weight average. Do not
change the scored model. The runner checks for changes to its structure and for
in-place edits of its parameters and buffers. With `load_best_model_at_end=False` the saved
file and the returned model hold the last completed weights. `best_epoch` and
`best_score` still give the best values seen. Use the final record's `score` to
describe the last epoch. A following stage with `start_from=StartCheckpoint.BEST` still starts
from the best weights seen.

A missing score (`None`) or a nonfinite score emits `selection_unavailable` and
does not use up early-stopping patience. A plateau scheduler needs a finite
score. Epoch and update budgets advance even when no score is available.

The journal stores missing task metrics as JSON `null`. A value that JSON cannot
represent, such as a nonfinite number, is stored as `null` with an
`event_values_replaced` diagnostic. Invalid manifest settings fail before
training. If the run cannot create its folder or manifest, there may be no
local record of the attempt.

`runner.run` closes each observer once, even if initialization fails. A
`RunJournal` that you build yourself does the same. The journal writes
`run_finished` after cleanup. A late failure in a critical observer can change
`FINISHED` to `FAILED` or `KILLED` through `RunLoggerObserver.set_terminal_status`.
Use the final local event to check the outcome if a remote logger could not be
updated. On `KeyboardInterrupt` or `SystemExit` the runner saves the most recent
completed selection before it raises the exception again. Read `runner.result`
after you catch it. A resumed run can publish the selection it restored even if
it stops before another epoch finishes. It is `None` without a selection. If cleanup
fails after publication, `runner.result` still points to the saved weights and
its `status` records the failure or interruption. When another exception already
failed the run, the runner raises that first error.

### Log to MLflow and TensorBoard

Wrap a `MlflowRunLogger`, `TensorBoardRunLogger` or `CompositeRunLogger` in
`RunLoggerObserver` and pass it in an `ObserverBinding`.

```python
from pyTorchAutoForge.monitoring import MlflowRunLogger
from pyTorchAutoForge.optimization.training import ObserverBinding, RunLoggerObserver

store_ = Path("runs/mlruns").resolve().as_uri()
logger_ = MlflowRunLogger.create_run(store_, "training")
runner_ = TrainingPlanRunner(
    engine_, plan_, run_dir=Path("runs/logged-example"),
    observers=[ObserverBinding(RunLoggerObserver(logger_, params={"seed": 17}))],
)
runner_.run(lambda progress: [batch_])
```

The callback logs the stage names, the engine settings, the manifest parameters
and your parameters when the run starts. Metrics use the global epoch as the
step. [Training and monitoring](training_monitoring.md#mlflow-logging) lists the
metric names. The callback marks the run finished, failed or killed. Backend
errors warn once by default. To fail the run on a logging error, pass
`raise_errors=True` and make the observer binding critical.

(model-weights)=
### Save and load models

The runner writes `model.pth` and `model.pth.json` in the run folder. The
weights are the best model of the final stage if selection was configured and
produced a score. Otherwise the runner saves the last model of the final stage.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from torch import nn
from pyTorchAutoForge.api.torch import LoadModel, SaveModel
from pyTorchAutoForge.optimization.training import (
    ModelFactory, ModelMetadata, TensorSpec, read_model_metadata,
)

metadata_ = ModelMetadata(
    factory=ModelFactory("torch.nn:Linear", {"in_features": 3, "out_features": 2}),
    inputs=(TensorSpec("features", "float32", ("batch", 3)),),
    outputs=("prediction",),
)
with TemporaryDirectory() as tmp_dir_:
    weights_ = SaveModel(nn.Linear(3, 2), Path(tmp_dir_) / "model.pth", metadata=metadata_)
    restored_ = LoadModel(nn.Linear(3, 2), weights_)
    assert read_model_metadata(weights_) == metadata_
```

| Sidecar fields | Content |
| --- | --- |
| `format`, `format_version`, `weights_file`, `weights_sha256` | Schema version, file name and weights digest |
| `factory` | Optional target string and JSON constructor arguments |
| `inputs`, `outputs` | Input tensor names, dtypes and shapes, and output names |
| `preprocessing`, `extra` | JSON settings from the caller such as preprocessing or class labels |
| `training` | Runner stage, selected epoch, score, score name and selection details |
| `modules`, `torch_version`, `ptaf_version` | Informational module names and package versions |

[Runtime and export](runtime_export.md#torch-model-files) gives the rules for
writing, reading and converting these files.

To export the model, pass the same description to
`TrainingPlanRunner(model_metadata=metadata, ...)`. The
{ref}`export command <export-from-the-command-line>` can then rebuild the model
with `--factory torch.nn:Linear`.

`SaveModel` can save the current weights after an epoch fails. To continue
training from the same model and optimizer, build a new `TrainingEngine`.
For a stage warm start, set `warm_start` to a saved weights path and provide an
optimizer reset and factory. `warm_start_metadata` can declare the expected
metadata of that file when it differs from the runner's model metadata.

(recovery-files)=
### Recovery files

Save a recovery file with `save_recovery_checkpoint(path, engine)`. Supply
`components=` for state such as a data loader or teacher. Restore with
`load_recovery_checkpoint(path, engine, components=...)` after rebuilding the
model, optimizer and matching components.

- `RecoverySelection.full()` includes the model, optimizer, scaler, auxiliary
  modules, counters, random generators and all registered state.
  `selection.is_full` is true only with all built-ins and no restriction on
  registered names. Listing the names explicitly selects a subset even if it
  includes every component in the current run.
- `RecoverySelection.selected(...)` chooses built-in components and registered
  names. The model is always included. Restoring the scaler or the progress
  needs the optimizer state. Restoring the stage scheduler needs both the
  optimizer and the progress. For a model alone, use new optimizer settings and
  no moments.
- A partial restore reports `result.resume_mode == ResumeMode.SELECTED_STATE`.
  Without `RecoveryComponent.RNG` it leaves the current random streams in place.

After a training epoch, `engine.last_phase` is a `PhaseRecord`. For a loader of
three batches and a limit of four, `max_batches` is 4 and `consumed_batches` is 3.
It is `None` before training. Evaluation leaves the record unchanged. At a stage
boundary, even when starting from an earlier best model, the record follows the
last completed training epoch.

Write tensors and plain Python values in component state dictionaries. If an
object would need a custom pickle class, the writer names the component and the
field. Schema 6 stores the NumPy MT19937 keys as a tensor, so
`torch.load(path, map_location="cpu", weights_only=True)` can read the whole
file. Use trusted files. Resume older files in the environment that wrote them,
or export the weights there and start a new run.

The reader checks the saved graphs, parameter groups, counters and random
generator states before it applies any state. CUDA generators need initialized
devices with the same visible device count. The check uses temporary copies of
the selected modules and the optimizer on the training device, so allow memory
for those copies. A component that cannot be copied must supply a
`validate_state_dict` without side effects. If a live restore fails, rebuild the
engine or restore the full state before you continue.

To resume a plan, save the full training state. To start a new run, load
selected components into a new stage.

The runner keeps temporary snapshots only when it needs them to select the
best model or to start a later stage from `BEST`. Pass `scratch_dir=Path(...)`
to choose the parent of its temporary folder. When the run ends or fails,
the runner deletes that folder. It leaves your files and the recovery files
in place.

With full recovery enabled, the runner reuses files under `run_dir/recovery/`.
It saves the best epoch and the input of each stage start before it writes the
checkpoint that depends on them. A checkpoint records the digest of any separate
best file and whether selection used training or validation scores. Resume
checks those files and the selection rule before it changes the model or the
optimizer. If you choose a best file directly, that file supplies the state.
`find_resume_checkpoint(run_dir)` searches only full recovery checkpoints. A
model file or a temporary snapshot cannot resume a plan.

A new stage starts from a complete snapshot that is never changed afterwards.
The snapshot's key is a hash of the stage digests up to that stage and of the
bytes of the source checkpoint. The checkpoint that starts the stage stores this
key, so after a crash it takes precedence over a journal entry that was never
written. On resume the runner rebuilds any transformed graph from a new model
and then loads the selected checkpoint. `find_resume_checkpoint` and a resume
from a folder choose the newest stage-start or epoch checkpoint. A corrupt file
stops the resume.

The stage digest covers the declared fields, such as the stage name, epochs,
batch budgets, trainable patterns, engine configuration and enum values. It
includes the optional `TrainingStage.version`. Change this version when a factory,
callback or other code changes what the stage does. Resume compares the digests
of the completed stages and of the current stage. A warm-start path can name a
file that an earlier stage wrote. The runner records that file's digest when the
stage starts and checks it again on resume when the file exists. To resume after
you changed later stages, pass `allow_changed_future_stages=True` to
`TrainingPlanRunner.run`. A changed `version` of the plan is always rejected.

A full recovery file holds the model parameters and buffers, the auxiliary
modules, the optimizer state with its parameter names and group order, the
gradient scaler, the random generators, the registered components, the stage and
scheduler state, and the data needed to rebuild the sources and loaders. If the
optimizer groups keep their sizes but change their order, the reader rejects the
file before it restores the optimizer by position. The reader loads to the CPU
first, so the loader generators stay usable with CUDA models. Load only trusted
files.

`LoaderState` supports PyTorch's default samplers and batching over map-style
datasets, with an explicit shared generator and workers that are not persistent.
It records the worker count, sampler, batch size, `drop_last`, dataset length
and callback identifiers. It also records bound partial arguments, callable
settings and the values of `identity_payload()`. Change the `data_version` of the
`LoaderState` when a callback changes its behavior in a way these records do not
show. Custom samplers, separate generators, state inside the dataset and
external randomness need registered state for exact replay. CPU tests in a new
process cover random Python, NumPy and Torch transforms with zero and two spawn
workers, a teacher, a queue, a scheduler, and Adam with dropout. These tests do
not cover CUDA, persistent workers or external data sources. A finite
`max_batches` phase can serve as a shorter epoch, but recovery cannot restart an
interrupted phase in the middle. See {ref}`training-exact-epoch` for what exact
recovery needs beyond a full training-state checkpoint.

Model metadata uses schema 1, recovery files and stage snapshots use schema 6,
and request sources use schema 3. Recovery needs the same code that built the
run. A failure after a phase has started invalidates the engine until you reload
a checkpoint or rebuild the engine. Evaluation cannot repair an epoch that failed
partway. Errors found before an evaluation starts, such as an invalid budget or a
loader known to be empty, keep the last valid checkpoint. Empty phases fail
unless `allow_empty_phase` is set.

### Epoch start callbacks

`on_train_epoch_start` and `on_validation_epoch_start` each run once at the start
of their epoch, before the loader is built or read. They set augmentation, BatchNorm flags
and similar settings, which then stay fixed for the epoch. `StageProgress` holds
the `TrainingPhase` and the `epoch_id` of the whole epoch. A callback in the
trainer does not change worker copies that are already running. Set
`epoch_info_delivery`, and `validation_epoch_info_delivery` for validation,
to say how the workers get the settings:

- `EpochInfoDelivery.NONE` leaves the worker settings fixed. Callbacks that only
  change the model or the trainer need nothing more.
- `DATASET` delivers the `EpochInfo` to a loader, dataset or collate function
  that implements `set_epoch_info(EpochInfo)`. The delivery happens before
  workers that are not persistent start and prefetch. The receiver keeps its own
  settings and epoch IDs.
- `LOADER_FACTORY` means that the loader factory reads
  `StageProgress.epoch_info` and builds fixed worker settings before it returns
  the loader.

Limits:

- A callback cannot change the module structure, which parameters train, or the
  parameters of the optimizer. A check rejects such a change before any input is
  read. Use the stage's `model_transform`, `trainable_patterns` and an optimizer
  factory instead, with one-epoch stages if the change is needed every epoch.
- A callback must give the same settings when it runs again for the same progress,
  or keep its state in a registered component. Recovery does not replay other
  one-time side effects.
- Schedulers can still step after each successful update.
- Persistent `DataLoader` workers fail before iteration when the epoch settings change.
  Build loaders with workers that are not persistent, or write a loader that
  delivers the settings across processes itself. Two tests with spawn workers and
  prefetch cover the two delivery modes.
- A dataset wrapper such as `Subset` must pass the settings on to the dataset it
  wraps. The engine does not look inside wrappers.
- A collate receiver used with `LoaderState` implements `identity_payload()`. It
  returns the fixed configuration and leaves out the delivered settings, so the
  identity stays the same across validation, `BEST` stages and recovery.
  `LoaderState` also records the prefetch factor and the multiprocessing start
  method.
- `RequestSource.set_epoch_info` stamps new epoch IDs only when no
  request is pending. Transforms in the trainer use the same epoch ID, and their
  random draws continue within the fixed settings.

(training-exact-epoch)=
### Exact epoch recovery

Use `ResumeMode.TRAINING_STATE` to save training state without naming data sources.
For exact replay at an epoch boundary, set `resume_mode=ResumeMode.EXACT_EPOCH`.
This requires full CPU state and at least one source with repeatable inputs.

1. Register the training and validation sources, including wrappers. Pass their
   names as `data_sources=frozenset({"train", "validation"})`, for example.
2. List all remaining registered names once in `training_state`. For a step with
   state and a queue, use `training_state=frozenset({"_training_step", "queue"})`.
   Use the step's own name if you registered it yourself. Pass both sets on
   `TrainingPlanRunner`, or on `save_recovery_checkpoint` and
   `load_recovery_checkpoint`. The runner adds its own `_scheduler` when present.
   In a manual loop, include any scheduler you registered in `training_state`.
3. Implement `ExactReplaySource` on every source, including wrappers. Supply a
   stable, versioned `replay_version()` and a
   `validate_exact_replay_state(saved_state)` without side effects. `LoaderState`
   implements both. A `RequestSource` needs `deterministic=True` and no pending
   requests. Set it only when `generate` returns the same sample for the same
   request. With the default `False` the samples may differ, so the reader
   rejects exact replay.

The reader checks the two sets and replay versions before changing live state.
It also compares the built-in step, term names, coefficients, temperatures,
criterion options, target scale, sequence settings and callback names.
Keep the same custom code and captured arguments when resuming. Use a new
stage or data version when these change. PTAF does not inspect function bodies.
A replay declaration cannot make an external data generator or a random
transform repeatable. It gives no guarantee of bitwise equality on CUDA.

### Resume a plan or start a fresh stage

`runner.run(..., resume=full_checkpoint)` continues the saved plan. The new
runner can load that state even when saving further recovery files is disabled.

To start a different stage, build a new plan and call
`runner.run(..., init_checkpoint=path, init_selection=selection)`.
The first stage builds the model, optimizer and scheduler once and then loads
the requested state. Stage epochs start at zero. Only `RecoveryComponent.PROGRESS`
restores the global epoch and update counters. Restoring scheduler state needs
the optimizer, the progress and a scheduler in every stage. The result reports
`SELECTED_STATE` even when the previous run supported exact replay.

## Online sources and loaders

On Linux, use a short writable `TMPDIR` for worker queues. Long paths can
exceed the Unix socket path limit. To set a timeout, pass a PyTorch
`DataLoader` directly. Use a finite positive `timeout` with workers and zero
without workers. PTAF leaves the process's temporary folder and sharing
strategy unchanged.

`build_loader` keeps the sampler or batch sampler, collate function, worker
initialization and generator that you pass, and checks the worker and prefetch
limits. It never splits a dataset or loads it into memory by itself. Custom steps can
use `move_data_to_device(batch, context.device)` to move the tensors in mappings,
plain lists and tuples, named tuples and dataclasses. The helper keeps named
tuple and dataclass types and rebuilds mappings of a compatible type. Other
mappings come back as dictionaries. A low-level step can choose which fields to move.

`RequestSource` is a finite source that calls your generator function in order.
A `SampleRequest` holds the source name, split, index, seed and epoch ID.
Put any other generation settings in your own provider. By default the source
holds one pending batch. `max_uncommitted_batches` allows more, for gradient
accumulation or for objectives that span several batches. A byte limit needs an
estimate of the sample size. Providers return separate buffers for every sample
that is pending at the same time. The source commits consumed batches in FIFO
order, only after the update that used them finishes. It counts attempts,
accepted samples, consumed samples and successful optimizer updates separately.
A valid sample without a loss still counts as consumed, so it is not retried
forever.

For TBPTT, accumulation counts sequence windows and the FIFO capacity counts
input batches. A clip can span two updates. Once an update finishes, the engine
commits earlier clips whose last window was in that update. It holds the
current clip until its final window also contributes. For example, take three
clips with 1, 2 and 1 windows and update every two windows. The first update
commits clip 1 before clip 3 is requested. The second update commits clips 2
and 3. This needs two slots. A failure during the second update leaves clips
2 and 3 pending.

Set `max_uncommitted_batches` to at least `gradient_accumulation_steps` for clips with one
or more windows. Count the byte limit and any clips that yield no windows
separately, because they wait behind earlier clips in FIFO order. For objectives
without sequence chunks that span several batches, allow
`gradient_accumulation_steps * window_batches` slots. Running out of slots
invalidates the phase. Use positive integer budgets and integer byte counts.
Finish pending requests before you change the epoch settings.

Checkpoints hold request descriptors and counters, never prefetched images.
Uncommitted descriptors keep their seeds and epoch IDs, so the source can
generate them again. Budget extensions and active epoch IDs are restored
as source state. Stable IDs and seeds reproduce the requests. Measure for each
provider whether it also reproduces the pixels. A provider call runs in the
training process and can block it. Run the provider in a separate process if you
need a timeout.

A stage that starts from the best checkpoint (`StartCheckpoint.BEST`) keeps
the data and source progress, the loader generators, the global random streams
and the global epoch and update counters moving forward. The model, auxiliary
modules, optimizer, scaler, scheduler and the step state marked for restoration
all restore together from the same best checkpoint, before the stage's own
resets. So the optimizer's own history can have fewer steps than the global
update counter.

For `StartCheckpoint.BEST` pass `best_checkpoint_actions` for every registered
component. Include `_training_step` when the runner registers the step under that name.
The model, optimizer, scheduler, scaler and auxiliary modules already restore
together. A loader and a teacher model need different actions.

| Component | Action | Result |
|---|---|---|
| Loader | `BestCheckpointAction.KEEP_CURRENT` | Continue from the most recent position. |
| Teacher | `BestCheckpointAction.RESTORE` | Load the teacher from the same epoch as the best model. |

Split a component that mixes data progress with state tied to the model.
A plan using only `LAST` needs no actions. The runner records the actions and
checks them again on resume, also when later stages may change. It copies
data state before loading earlier weights and restores random generators last.
If loading fails after a component has changed, rebuild the engine or restore
a full checkpoint before you continue.

A new stage that loads a selected model can build a new StepLR or warmup
scheduler. The runner checks for a new optimizer after the scheduler is built,
because building it can add `initial_lr` or change the starting rate. The
requested optimizer and scheduler state is then restored once. If an optimizer
already has moments or the engine has made updates, include the matching
optimizer and progress state.

## Verification

### Frozen-state audits

Pass `FrozenParameterCheck` in a critical `ObserverBinding`. Supply the current model
through a provider such as `lambda: runner.engine.model`. The audit takes a
snapshot after each stage transform. At the end of each epoch it requires
frozen parameters and selected normalization buffers to stay fixed. An epoch
with new optimizer updates must change a trainable tensor. Pass an
`optimizer_steps` provider for an exact update count at the start of each stage.

`FrozenNormRule` chooses which buffers to check. Use `FROZEN_BATCHNORM` for
BatchNorm with frozen affine parameters, `ALL_RUNNING_STATISTICS` for all
normalization running statistics, or `NONE` for parameter-only checks. Use the
`record` callback with `EpochParameterChanges` and optionally `count_changes_by_group` to report
task-specific groups. When given a path, the audit writes a JSON report on close
with the final run status and the records of each epoch.

### Compare fine-tuning and recovery runs

`pyTorchAutoForge.optimization.training.training_checks` checks two ways of
continuing training.

- For fine-tuning, record `state_digest(model.state_dict())` before training.
  Call `check_fine_tuning(result, initial_fingerprint, epochs)` afterwards. It
  checks that the run used new epoch counts, made an optimizer update and
  changed the selected weights. It returns `None` and raises `RuntimeError`
  when a check fails.
- For a restart, `training_state_digests(runner)` reports separate hashes for
  model weights, optimizer state, progress, registered components and random
  generators. Compare them on the same hardware and software after the same
  number of epochs. The selected model can come from an earlier epoch.
- `compare_recovery(root, run_attempt, device="cpu")` runs the uninterrupted,
  interrupted and resumed cases in new folders. `device` is a required keyword
  and must be `"cpu"`. `interrupt_after_epoch` (default 1) sets how many epochs
  the interrupted case finishes. Each call to `run_attempt(path, options)` must
  build new objects and return a mapping with `global_epoch`, `optimizer_steps`
  and `final_training_state_hashes`. Type the options as
  `training.training_checks.RecoveryOptions`. Pass the `recovery` and `resume`
  options to the runner. In the training loader factory, call
  `interrupt_at_epoch(progress, options.get("interrupt_after_epoch"))`. It stops
  the interrupted case at that epoch and does nothing for `None`. The comparison
  checks both counters, records the recovery mode stored in the checkpoint and
  writes `recovery_comparison.json`. It checks a full-state CPU restart on the
  supplied data. Use `ResumeMode.EXACT_EPOCH` to require exact replay.

The [testing guide](testing.md#training-checks) lists the CPU and optional
device checks.

## Write custom steps and data sources

Use `TrainingStep` to combine loss functions. For persistent custom state or
an unusual step lifecycle, implement `SupportsStep` with
`step(model, batch, state=None)`. Keep sample IDs, targets, masks and geometry in your own batch and
prediction types. Return the sum and count as a `LossTerm` for each independent
additive term, or one scalar `objective` for a ratio that is not additive or
needs its own derivative. Metrics read the same `StepResult.outputs` without
another forward pass. The engine never adds labels or imposes a common layout
for images or sequences.

| Task | How to write it | Test that shows it |
| --- | --- | --- |
| Matching | Keep the ragged features and match-index lists of each pair. Sum the losses of valid correspondences and count them. | `tests/optimization/test_training_native_steps.py::test_ragged_matching_native_output_and_masked_correspondences` |
| Tracking | Carry the identity, time and missing-label masks in order, and say whether the state keeps the whole graph or is detached. | `tests/optimization/test_training_slow_recovery.py`, with synthetic motion, noisy paired views, masked readouts and positives across views |
| Optical flow without labels | Pass the image pair, warp it with a differentiable warp and return reconstruction and smoothness terms with their own counts. | `tests/optimization/test_training_native_steps.py::test_label_free_optical_flow_uses_differentiable_warp_and_reconstruction` |
| Transformers | Keep integer token IDs, attention and padding masks and dictionary outputs. Run a noncausal clip in one forward pass unless the model supports chunks. | `tests/optimization/test_training_native_steps.py::test_integer_tokens_attention_masks_and_native_transformer_dictionary` |
| Volumes and point clouds | Pass `[B, C, D, H, W]` tensors or lists of point sets. Do not reshape them into images. | `tests/optimization/test_training_engine.py`, cases `volume`, `space_time` and `points` |

For recurrence, implement the state and chunk methods only when the model needs
them. `initial_state` creates the state, `iter_chunks` yields the steps in order,
and `detach_state` cuts the gradient at a truncation boundary. Use
`BpttModeValidator.validate_bptt_mode` to reject unsupported settings before the first forward
pass. A full-context transformer or a whole event clip can run in one forward
pass without chunks. Check the expected gradient at early time steps separately
for full BPTT and TBPTT.

For a new source, finite or without a length, open and release resources outside
the engine and set explicit batch budgets. Fix the augmentation and source
settings at epoch boundaries. Deliver the settings to worker receivers before
workers that are not persistent start and prefetch, or let the loader factory
read them. Use consistent geometry for paired data and consecutive frames,
timing and calibration. Epoch IDs do not check camera intrinsics,
extrinsics or the timing of consecutive captures.

Register the consumed counters, generators and other requested state through
`Stateful`. For source identity and state checks, follow the
{ref}`exact epoch recovery requirements <training-exact-epoch>`. Check the saved
state before you change a live provider.
