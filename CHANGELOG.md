# Changelog

## 1.0.0

### Training and evaluation in 1.0.0 (breaking)

`ModelTrainingManager` now configures `TrainingPlanRunner`. The runner schedules
stages and uses the same training and evaluation code as direct `TrainingEngine` calls.
[Training and monitoring](doc/training_monitoring.md) shows the complete setup.

| Previous use | Migration |
|---|---|
| `TrainModel`, `ValidateModel`, `EvaluateModel`, `validateInternalModel_` or `validateModel_` | Use `engine.train_epoch(loader)` and `engine.evaluate(loader)`. Read `EpochResult.loss`, `metrics` and `step_metrics`. For evaluation alone pass `optimizer=None`. Use `ModelEvaluator.evaluate()` for plots and sample statistics. |
| `TrainAndValidateModel` | Use `ModelTrainingManager(model, loss, config).fit(train, valid)` or `TrainingPlanRunner.run`. For stochastic weight averaging set `swa_start_epoch` and choose a starting index within the plan. Supply `swa_bn_loader` for BatchNorm layers that track running statistics. Load the separate `swa.pth` for that model. |
| `TrainAndValidateModelForOptunaOptim`, `HyperParamOptimManager`, `HyperParamOptimManagerConfig`, `ModelHparamsOptimizer` | The two placeholder managers and `hparams_optim.optuna_auxiliary` are removed. Pass `optuna_trial` and `trial_metric` to the manager config in a study objective. Minimize `TrialMetric.MEAN_TRAIN_VALIDATION_LOSS` or `VALIDATION_LOSS`, or maximize `ACCURACY`. Return the final stage's `best_score` or, for last-model selection, `history[-1].score`. Trials report once per completed epoch at zero-based steps. |
| Using a trial metric independent of the selected model | A live trial reports the stage's selection score. Mean loss now selects by the mean of training and validation loss. Accuracy applies across stages. For a common custom stage score omit `trial_metric`. The study direction must agree. Omit `optuna_trial` for multiple objectives. |
| Automatic pruning at a loss of 100 million | Set a threshold with the Optuna pruner. Only the pruner requests early removal of a finite trial. The CIFAR studies share a persistent SQLite setup and record the selected `model_path`. |
| Settings inherited by `trainer`, `getConfigParamsNames()` and `config.__copy__(other)` | Access `trainer.config`. Use `dataclasses.fields` or `dataclasses.replace`. `get_config_dict()` returns log parameters and excludes live objects and the tracking URI. Use the config itself for another fit. |
| `current_epoch`, `best_epoch`, `best_model`, `bestValidationLoss`, `num_of_updates` and manager histories | Use `trainer.result.history`, `.best_epoch`, `.model`, `.best_score` and `record.progress.optimizer_steps`. Read `trainer.runner.engine` for live counters. Set `log_every_n_steps` to print every N successful updates in plain console output. The selected model stays on the training device. A separate earlier selection leaves the optimizer paired with the latest model. Create a fresh manager for a new run. |
| Manager attributes `trainingDataloader`, `validationDataloader`, `testingDataloader`, `trainingDataloaderSize`, `validationDataloaderSize`, `currentTrainingLoss`, `currentValidationLoss`, `current_lr`, `currentMlflowRun`, `grad_scaler`, `lr_reduct_plateau`, `OPTUNA_MODE`, `optuna_custom_score` and `loss_fcn` | Read the loaders from the `DataloaderIndex` you passed. Read the losses and learning rates from `trainer.result.history[-1]` (`train.loss`, `validation.loss` and `learning_rates`). Read the gradient scaler from `trainer.runner.engine.scaler` and the scheduler from `trainer.runner.scheduler`. For the MLflow run ID, pass your own `MlflowRunLogger` as `run_logger=` and read its `run_id`. `optuna_trial`, `trial_metric` and `enable_lr_reduction_on_plateau` in the config replace `OPTUNA_MODE`, `optuna_custom_score` and `lr_reduct_plateau`. Keep your own reference to the loss function. |
| Unknown config keys or positional config fields | Pass named fields. Use `epochs` for one stage, or a typed `plan` or a YAML `stages` list for several. Unknown fields and conflicting budgets raise. `PTAF_training_parser` accepts a file alone. Pass its optional `num_epochs` override to the reader for a single stage. `StopParsingAction` was removed. |
| Quoted flags such as `mlflow_logging: "false"`, or Booleans for rates, clipping or patience | Set these flags to `true` or `false` without quotes in YAML. Supply numeric rates and clipping limits and positive integer patience. Use a list for `augmentation_stages` and a `TrainingPlan` instance for `plan`. |
| Accumulating with custom losses, transforms or steps | For paired data without augmentation the manager runs backward after each batch, with counts taken from the targets before the forward pass. It buffers one group's inputs. `CustomLossFcn(count_fn=...)` gives such a count for a masked mean. A loss that returns `lossCount` needs `accumulation_strategy=AccumulationStrategy.RETAIN_GRAPHS`, which keeps up to `max_retained_batches` graphs. With a transform or a loss that needs predictions for its count the manager keeps the graphs unless `accumulation_strategy` selects `BACKWARD_PER_MICROBATCH`. |
| `batch_size` as a display value or a rebuilt validation loader | Supply the matching training loader or a factory that reads `progress.batch_size`. Validation preserves its sampler, batching and collation. Model selection and accuracy count samples actually processed. |
| `CustomLossFcn_old(EvalLossFcn, lossParams)` or empty `CustomLossFcn()` | Use `CustomLossFcn(loss_fn, loss_params=None)`. Call it positionally or replace `predictedVector=` and `labelVector=` with `predictions=` and `targets=`. Return a scalar mean or a mapping with `loss`, which replaces `lossValue` in the trainer and both `lossValue` and `loss_value` in the evaluator. `count_fn` counts the elements of the mean from the targets, such as the valid pixels of a mask. The mapping can instead give that count under `lossCount`, which needs retained graphs. Use a `LossTerm` callback for sums or masked losses and `TrainingStep(objective=...)` for a nonadditive objective. |
| Passing a module as a supervised loss or paired transform | Validation temporarily switches these modules to evaluation mode. Training preserves the modes set by the caller. The engine includes them in recovery. A supplied optimizer or stage factory must include the trainable loss parameters. Freeze them explicitly to keep them fixed. |
| `augment_data_batch`, `evalExample` or manually scaled targets | Set `TrainingStep.paired(target_scale=...)` or the manager's `target_scale`. The paired transform can report its own `target_scale`. Both scales must agree. Targets and reported errors convert units once. Read the regression metrics for the requested sample from the epoch record. |
| Top-1 on a single score or independent binary labels | Binary cross entropy now gives per-label accuracy. The threshold is zero for logits and 0.5 for probabilities. For custom losses with a single score pass `ClassificationAccuracy(threshold=...)`. A wrapped PyTorch mean keeps its class weights and ignored index. Functional losses such as `mse_loss` and `cross_entropy` now use the same counts as their module forms. A `CustomLossFcn` subclass that overrides `forward` determines its own reduction. For sums and unreduced losses return a `LossTerm` with the desired count. |
| Mean of batch means or loss divided for accumulation | Elementwise means pool elements, class-index cross entropy pools non-ignored weights and custom means pool examples unless they supply `count_fn` or `lossCount`. A short final update uses its actual denominator. An entirely ignored batch contributes no gradient. |
| `updateLearningRate_` and `checkForEarlyStop` | Pass the optimizer and scheduler bound to each other. The runner preserves groups and warmup, steps ordinary schedules before plateau, skips both after an epoch without an update and counts only eligible non-improvements toward patience. AMP uses bfloat16 on CPU and float16 on CUDA in the manager. |
| `lr_reduction_plateau_config.score_mode` | Remove this setting. The manager derives the plateau direction from the selection score. A supplied `ReduceLROnPlateau` must have `mode="min"` for minimization or `"max"` for maximization. `TrialMetric.ACCURACY` selects by validation accuracy even without a trial in the single-stage setup. Use a loss for regression. |
| Nonfinite loss, Optuna early stopping or automatic fused Adam and AdamW | Catch `FloatingPointError` for a nonfinite objective. Early stopping also applies during a trial when enabled. The manager leaves CUDA fusion to PyTorch. Pass an optimizer instance constructed with `fused=True` to request it. |
| `model=None`, `load_traced`, `export_best_to_onnx`, `get_traced_model` or `exportModel` | Construct the model before loading. `warm_start` starts from weights with strict keys unless `warm_start_strict=False`. Use `resume=` for recovery. Use the Torch or ONNX API for explicit export. |
| `<modelName>_epoch_<N>.pth` or an MLflow-named whole module | Use `result.model_path` in the unique run folder and keep `model.pth.json` beside it. Ties keep the earlier epoch. Epoch zero can win a warm start on validation loss or a named validation metric. Single-stage accuracy selection records `valid/accuracy` and compares the initial checkpoint too. With no validation or custom selection, or `load_best_model_at_end=False`, use the last completed epoch. |
| `EXIT_ON_PRUNING` | Replace `EXIT_ON_PRUNING=False` with `prompt_on_interrupt=True` for the Ctrl+C prompt. Set `prompt_on_interrupt=False` to propagate the interrupt. N returns a completed selection or prunes the trial. A stop before selection can return `None`. Y, timeout, EOF and unattended runs propagate `KeyboardInterrupt`. |
| `startMlflowRun`, `RecursiveLogParamsInDict`, `mlflow_unwrap_params_depth` | Configure `mlflow_tracking_uri` and `mlflow_experiment_name` or use `MlflowRunLogger.create_run`. Omitting the name selects `Default` even after `mlflow.set_experiment`. Each trial has a distinct client run. The caller's active run stays open. Replace `MlflowRunLogger.flatten_dataclass_fields` with `logger.log_run_params({"config": config})`. Both loggers expand dataclasses and mappings into slash-separated keys. |
| Flat MLflow keys `train_loss`, `validation_loss`, `lr`, `best_validation_loss`, `num_of_updates` and `checkpoint_best_epoch` | Use `train/loss`, `valid/loss`, `train/lr`, `valid/best_loss`, `train/optimizer_steps` and `train/best_epoch`. Epoch metrics start at step 1. For a custom score use `train/best_score`. Additional group rates use `train/learning_rate/<index>`. |
| Manager run parameters `optimizer`, `initial_lr`, `optim_momentum`, `num_total_parameters`, `num_trainable_parameters` and `model_storage_MB` | Read `stage/0/<key>` for the first stage, then `stage/1/<key>` and so on. The manager records the active optimizer and trainable weights on entry to each stage. Within each stage, use `param_groups/0/lr` and `param_groups/0/momentum` for the first group. Groups without momentum omit the key. Inactive plateau, stopping, sample, augmentation and weight-loading options are omitted. TensorBoard adds `params/`. |
| `TensorBoardRunLogger.Set_run_context_from_object` and logger `VALID_TERMINAL_STATUS` constants | Call `set_run_context_from_object`. Use `mark_run_finished`, `mark_run_failed` or `mark_run_killed` on the logger. Both backends now also accept scalar tensor metrics. |

A stage change retains `last_phase` with the global epoch and update counters.
An interrupted resume can return a model selected before the interruption even
when this attempt has no completed epochs.

If a critical observer or temporary file cleanup fails after model publication,
`runner.result.status` now reports `FAILED` or `INTERRUPTED`. The runner still
raises the first error and preserves the saved weights.

When MLflow rejects a metric name, `MlflowRunLogger.log_epoch_data` records the valid
series and raises `ValueError` listing the invalid names. Choose valid names such as
`acc_1`. TensorBoard releases a failed writer and closes other runs even if one close fails.

`CompositeRunLogger` now attempts parameter and epoch logging and optional
`close` on every backend before raising the first backend exception. A retry
may duplicate data at a logger that already succeeded.

### Training steps and losses

A prediction task can use several training methods. `TrainingStep(losses=...,
forward=..., metrics=..., sequence=...)` runs one forward pass and evaluates every
loss term on its output. `MeanLoss` covers labels and reconstruction,
`DistillationLoss` a frozen teacher and `NTXentLoss` two views of the same samples.
Any function of `(predictions, batch)` that returns a `LossTerm` is a term too.
`TrainingStep.paired(loss_fn, ...)` handles batches that start with inputs and
targets, and names its term `target`. The run loggers write each term under
`train/loss_term/<name>` or `valid/loss_term/<name>`. See
[training steps and losses](doc/training_engine.md).

### Training console

`ModelTrainingManagerConfig.console` takes a `ConsoleMode`. The default `AUTO`
shows a progress bar with the running loss for each training and validation phase
and colored epoch lines on an interactive terminal. In a log file, a notebook or a
parallel Optuna trial it prints the same lines without bars or ANSI codes. `LIVE`
and `PLAIN` select one of the two, `QUIET` prints nothing and `NO_COLOR` removes
the colors. A header names the model, device, trainable parameters and epoch
budget. Each epoch line shows the losses and validation metrics to four significant
digits, marks a new best score, and gives the learning rate and the epoch time. A
second line splits a training loss made of several terms. The last line reports the
best score and the saved model, or the failure. These lines replace the former
epoch line of raw floats. `log_every_n_steps` now prints only in plain output.
`TrainingEngine(on_batch_end=...)` receives a `BatchProgress` after every training
and validation batch. The `epoch_finished` journal event adds `score_name` and
`train_loss_terms`. See [console output](doc/training_monitoring.md#console-output).

### Regression reports (breaking)

- `ModelEvaluator` and the trainer use the same `RegressionMetrics`.
  The evaluator preserves sampler order, batch size and the loader's
  collation. Read the statistics from `report.statistics`. With `loss_fn=None`,
  `report.mean_loss` is `None`. `error_fn` must return one error row per sample.
  The table and plots use the same errors. Set `plot_predictions_vs_targets=True` or request
  a sample plot to retain predictions and targets. Pass `device=` directly
  instead of constructing the unused `ModelEvaluatorConfig`. Read
  `predicted_values` after evaluation in place of the empty `makeSamplePredictions`.
- `ResultsPlotterConfig.unit_scalings` maps `entriesNames` to factors in
  output order. Supply one finite, nonzero factor or one per column. A plot
  override replaces the scale without modifying stored values. Supply one
  unit per output if using units. `histPredictionErrors` now honors the
  configured bin count when called without an override. Test functions and
  `setup_plotter` were removed from `ResultsPlotter.py`. Their tests are in
  `tests/evaluation`.

### PyTorch model files (breaking)

Use `SaveModel` and `LoadModel` from `pyTorchAutoForge.api.torch`. Pass the
model first, then the exact filename. `SaveModel` returns that path. The default
file format is now `AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA`.
Keep the `.pth` weights and `.pth.json` sidecar together.

| Previous use | Migration |
|---|---|
| `MODEL_ARCH_STATE`, whole-module pickle, implicit `state_dict` or `model_state_dict` lookup | Build the architecture yourself. Supply the actual state dictionary. Use `MODEL_STATE_DICT` on both calls for bare weights. Use a new path for bare weights or a graph. Neither may replace one member of a weights and metadata pair. |
| Nested entries added by state dictionary hooks | Use PyTorch's `get_extra_state()` and `set_extra_state()` for non-tensor module data. The writer now checks the same format as the reader before replacing the old weights. |
| `model_base_name`, implicit `_statedict.pth`, device suffix or extension | Remove `model_base_name`. Supply the full destination, including any suffix you want. |
| `load_as_traced=True`, `SCRIPTED_TORCHSCRIPT` or `TRACED_DINAMO` | Pass `model=None` on graph load. Set `save_mode` to `TORCHSCRIPT` for `torch.jit.trace` or `EXPORTED_PROGRAM` for `torch.export`. Their string values are `torchscript` and `exported_program`. Both save and load require an enum member. Parse configuration text with `AutoForgeModuleSaveMode(value)`. Both graph formats require a trusted source. |
| Mixed dtypes on a selected recovery load | Build the model and auxiliary modules with the saved dtypes. As with weight loading, recovery checks them before copying values. |
| Public weight files read by another account | The atomic writer creates private files on POSIX. Set permissions explicitly on both weights and metadata at deployment. |
| Loading saved datasets with unrestricted pickle | `LoadDataset` uses `weights_only=True` and accepts `TensorDataset`. For trusted custom classes, use PyTorch's `torch.serialization.safe_globals` around the call. `SaveDataset` now propagates errors and preserves the previous file on write failure. |
| `load_strict`, a terminal prompt, automatic `eval()` | Use `strict=True` for exact keys or `strict=False` for partial loading. Matching tensor shapes and dtypes are always checked. Weight loading preserves the supplied module's mode. Call `eval()` for inference. Graph export uses a copy on `target_device`. |
| `ValidateDictLoading(model, model_name, filepath)` | Call `CompareStateDict(model, path)` with the full path and the same `save_mode` as the writer. It compares parameters, buffers and nested `get_extra_state()` values. |
| Profile program `--import_module` or `--traced_export` | For `.pth` use `--loader module:function` or `--factory module:callable`, as in the ONNX export command. Use `--export_program` on the reconstructed module to write `.pt2`. A TorchScript `.pt` input cannot be converted to `.pt2`. The profile command preserves version suffixes such as `epoch.v2` and reads `--input_name`, `--output_name` and the loader's dynamic axes. Request CPU explicitly if CUDA is unavailable. |
| MATLAB `loading_mode="traced"` or `"state_dict"`, `ValidateModelPath` | Supply a full path and the corresponding enum or its value. Pass `model_architecture` for weights or supply an instance with `trained_model_path` in the config. Leave `save_mode` unset for a live module. `forward` checks declared shapes and batch size, converts NumPy inputs to float32 and raises on failure. |

The metadata reader checks schema 1. Describe a model with
`ModelMetadata(factory=ModelFactory(target, kwargs), inputs=(TensorSpec(name, dtype, shape),), extra=...)`.
A factory describes the architecture. Only the caller can construct it. For a
known bare file digest, pass `expected_sha256=` to `LoadModel` in
`MODEL_STATE_DICT` mode. The metadata format already checks the weights against
its sidecar.

To convert a checkpoint, use `ReadStateDict`, `CheckStateDict` and
`CompareStateDict` from `api.torch`.
[Runtime and export](doc/runtime_export.md#save-and-load-torch-models) describes them.

For a historical tensor dictionary, load it in a separate conversion step with
`torch.load(path, map_location="cpu", weights_only=True)`. Select the key you
know the original training code wrote, for example `"model"`. Load those tensors
strictly into the original architecture, verify a known prediction and save to a
new `.pth` path. For a trusted old whole-module file use the original project to
export a plain state dictionary first. Leave the original files unchanged.

### Recovery files and replay

- `recovery=RecoverySelection.full()` or `.selected(...)` saves recovery files
  under `run_dir/recovery/`. Omit it to keep just the model and run records.
  `resume=` continues a full checkpoint even if the new run will save none.
  `selection.is_full` tells a full selection from a subset. Import
  `RecoverySelection`, `CheckpointLoadResult` and `SupportsRecoveryDependencies`
  from `optimization.training`.
- To start a new stage from a subset, pass `init_checkpoint=` and
  `init_selection=` to `run`. Only `RecoveryComponent.PROGRESS` carries global
  counters across. Local stage epochs start at zero. Fresh optimizer groups
  include changes made by StepLR and warmup during scheduler construction.
- Use `TRAINING_STATE` for full state or `EXACT_EPOCH` for exact CPU epoch
  replay with registered sources. A selected file starts a fresh stage and
  reports `SELECTED_STATE` even when every built-in component was selected.
- For exact replay, pass a `frozenset` of registered training and validation
  source names in `data_sources`. Each must implement `ExactReplaySource`. Put
  every other registered name in `training_state`. The stage runner adds its
  scheduler automatically. Loader state includes the worker start method and
  prefetch settings. A `RequestSource` needs `deterministic=True` and no pending
  requests.
- `engine.last_phase` holds a `PhaseRecord` with `max_batches` and
  `consumed_batches`. It is `None` before the first training epoch.
- Recovery stores NumPy generator keys in a tensor. All recovery and stage
  snapshot reads use `weights_only=True`. Return tensors and plain values from
  `state_dict`. A custom class in the saved state causes a named error before
  the file is replaced.
- The selection scores are named `valid/loss` and `train/loss`, like the run
  logger metrics.
- Full recovery retains the selected model and the states needed for stage
  transitions. The runner checks file digests, selection criteria, progress,
  random generators and registered components before restoring a run. Put temporary
  stage snapshots under `scratch_dir` to control placement. Cleanup runs
  before the runner records success. It leaves saved recovery files intact.
- Use `TrainingStage.warm_start_metadata` when the source model has different
  metadata from the target run. The runner checks it on a copy before training.
- `check_fine_tuning` raises `RuntimeError` when a check fails. Import
  `to_json_dict` from `pyTorchAutoForge.optimization.training`.

### ONNX export (breaking)

- Replace `handler.torch_export(...)` and `handler.torch_dynamo_export(...)`
  with `handler.export_onnx(backend="torchscript", ...)` or `backend="dynamo"`.
  Use `model_inputs=` for the handler sample. A tuple is one argument. For
  several positional inputs, use the checkpoint loader's `ModelExportBundle`.
- The handler and checkpoint exporter stage a single graph with
  embedded weights and check the serialized default-domain opset. Mismatches
  raise `OnnxOpsetMismatchError` even if the optional checker is disabled.
  The handler raises on failed simplifier validation. Failed exports no longer
  replace an earlier file or change the handler's last successful path.
- Handler validation and the checkpoint exporter's runtime check now compare
  every result with PyTorch on the sample. A mismatch blocks publication.
  Pass a complete reference to `onnx_validate` for a multi-output graph.
  Float32 comparison uses `rtol=1e-4` and `atol=1e-5`. Other dtypes follow
  `torch.testing.assert_close`. To skip the comparison explicitly use
  `run_export_validation=False` or `--skip-runtime-smoke` respectively.
- Automatic batch axes are resolved at export time. `handler.dynamic_axes`
  is `None` until explicitly set. Renaming inputs and outputs keeps their dynamic batch axis.
  Pass `dynamic_axes={}` for a fixed shape. The shared writer rejects missing,
  specialized or renamed dynamic axes before publication. With Dynamo, trace
  a sample larger than one along every requested dynamic dimension.
- To export a runner file with metadata, use `--factory module:callable` or
  `ModelExportRequest(factory=...)`. The named constructor must match the
  metadata. PTAF verifies the saved input and output declarations and traces
  symbolic input dimensions as dynamic axes. For project-specific reconstruction
  and samples continue using `--loader`. Neither output may overwrite the
  weights or the metadata, even with `--overwrite`.
  `pyTorchAutoForge.api.export.Load_model_export_bundle(request)` returns the
  model, samples and dynamic axes that the export traces, without writing a file.
- Read `handler.saved_opset` after export. The checkpoint exporter now
  rejects changed input dtypes as well as mismatched shapes and names.
- Opset mismatches bypass `fallback_to_torchscript`. That option still handles
  ordinary dynamo export failures. With PyTorch 2.7.1 use `backend="torchscript"`
  for opsets below 18. The dynamo exporter writes opset 18 for those requests.
  Import `OnnxOpsetMismatchError` from `pyTorchAutoForge.api.export` or
  `pyTorchAutoForge.api.onnx`.
  The profiling program accepts `--onnx_backend` and `--onnx_opset` and
  exports explicitly without fallback. Only an ONNX input needs `onnx2pytorch`.
  `--onnx_export` with an ONNX input is now a usage error with exit status 2.
  Before, the program ignored the flag for that input.

### Runtime inputs (breaking)

Use `model_inputs=` on `OnnxModelHandler.export_onnx` and `onnx_forward`,
`OnnxRuntimeApi.forward`, `TensorrtRuntimeApi.forward` and both backend calls
on `ModelRuntimeApi`. The `input_tensor` alias is removed. Use keywords for
provider, device, session and exporter options that followed the removed
argument. For inference supply a tensor or array, positional values, or
a mapping containing exactly the declared input names. The type alias
`ModelInputs` in `pyTorchAutoForge.api.runtime` covers these forms.

A custom ONNX Runtime `session_options` object creates a fresh session on
each call. Omit it for cache reuse. Only cached sessions appear in the
provider list. TensorRT selects the GPU before loading each engine and
caches sessions per device. The unindexed `cuda` follows the current GPU.
Text and byte strings are rejected as inputs with `TypeError`.

`OnnxRuntimeApi.session_providers()` returns immutable `SessionProviderInfo`
records for cached sessions. `requested_providers` lists the requested providers
that the installed ONNX Runtime offers. `providers` lists the providers
the session uses, from `session.get_providers()`. Reading the records does not
create or evict sessions.

### Dataset partitions and image loading (breaking)

- `DataloaderIndex` rounds the training and test counts down. Validation gets
  the remainder. For ten samples at `0.8` the training and validation counts change from 9 and 1 to 8 and 2. Keep the
  previous explicit loaders if reproducing an older split.
- Splitting preserves the source loader's collation, shuffling policy, worker
  setup and pinning. Validation follows the random split order and keeps its
  last partial batch. An iterable dataset or custom sampler requires an
  explicit validation loader. A three-way split conflicts with `test_loader`.
- Pillow now reads RGB images without first converting to grayscale. Tensor
  loading returns channel-first images including any alpha channel.
- Pillow expands palette entries to RGB or RGBA, maps bilevel images to 0 and 255
  and preserves grayscale precision. Read palette indices directly from Pillow if
  the pixel values are class IDs. Binarized channels can be edited independently.
- PTAF now requires Pillow 10.3 or newer. Older versions open 16-bit grayscale
  PNG files as int32.
- Splits now use decimal fractions for whole-sample counts. Reuse an explicit
  split for exact reproduction if floating-point rounding changed the old partitions.
- Use `pyTorchAutoForge.datasets.Fit_scaler` to fit training statistics and
  `pyTorchAutoForge.utils.Rgb_to_grayscale` for tensor luminance. Replace the
  local `ndArrayOrTensor` and `NdArrayOrTensor` aliases with `pyTorchAutoForge.utils.conversion_utils.ArrayOrTensor`.
- Use `ImageNormalization(torch.uint8)`, `torch.uint16` or `torch.uint32`
  in place of `ImageNormalizationCoeff.UINT8`, `UINT16` and `UINT32`.
  `ImageNormalizationCoeff.SOURCE` reads the current image dtype.
- `AugmentationConfig.on_invalid_image` rejects unknown actions at construction.
  With `"discard"` extra labels must have one row per input image.
  `GeometricTransformMetadata` now takes `input_batch_size` before selection.
  Broadcastable divisors keep floating targets in their original dtype and must
  preserve their shape during training and validation.

### Backbone input adapters and feature maps (breaking)

- Pass the adapter to `BackboneConfig(adapter_cfg=...)`. The unused
  `FeatureExtractorConfig.adapter_config` argument was removed. Import
  `FeatureExtractorFactory` from `pyTorchAutoForge.model_building`.
  A tabular scaler cannot supply image dimensions to a backbone.
- `EfficientNetConfig(remove_classifier=False)` now retains the original classifier.
  Use `remove_classifier=True` to replace it or to remove global average pooling.
  Both heads require pooling. Supply three input channels and use the named settings
  `resolution`, `channels` and, for vector outputs, `linear_output_size` in each projection.
  The extractor now reads widths from torchvision. For an existing model inspect
  `feature_spill_preprocessor[key][0].in_channels` instead of the removed
  `feature_tapping_channel_input_size` table.
- EfficientNet projections keep the spatial extent of the input to each pointwise
  convolution. For rectangular maps x now scales with width and y with height.
  Recheck projected outputs. Rebuild saved `downsampling_res_factor` buffers with
  the correct width and height ratios before reusing a rectangular checkpoint.
  Spatial maps must match the configured channel count and shape, with positive
  finite coordinate factors. Pooling requires positive output dimensions.
- Quantile masks ignore zero and nonfinite pixels even for a negative cutoff.
  Recheck signed inputs. A fixed absolute threshold still includes values at the cutoff.
- `BackboneFactory` places the input adapter on the extractor's explicit
  device. `EfficientNetBackbone` also places intermediate projections there.
  Supply input batches on the same device as the model.
- `OnnxAdaptiveMaxPool2d.resizer`, formerly `CustomAdaptiveMaxPool2d.resizer`, is now a PyTorch `Upsample` layer. It
  keeps bilinear interpolation on the input device. Code that used the
  Kornia visualization cache should detach and copy the result explicitly.
- In `Conv2dResolutionChannelsAdapter` change the checkpoint key
  `channel_expander.weight` to `conv.weight`. The adapter now uses the same
  pointwise projection and `pool` as `ConvolutionalBlock2d`. It casts images
  to the layer dtype. Give every image adapter `output_size=(height, width)`
  and `channel_sizes=(input_channels, output_channels)` as positive integer
  pairs. `ResizeCopyChannelsAdapter` requires a whole number of copies. Choose `nearest`, `bilinear` or `bicubic` for spatial interpolation.
- In `ImageMaskFilterAdapterConfig` replace `binary_mask_thr_method`,
  `binary_mask_thrOrQuantile` and `filter_feature_methods` with
  `threshold_method`, `threshold` and `filters`. Use a matching output width.
  The first channel now contains luminance for RGB input. Absolute masks are
  applied. Without a mask the first filter occupies the second channel.
  A quantile is computed separately for each image, ignoring zero pixels.
  An empty foreground now gives an empty mask.
- `Compute_distance_transform_map` uses all color channels for luminance
  and returns HWC with one channel for HWC input. Treat positive mask values
  as foreground. Nonfloating images now use floating-point luminance.
- `SobelGradient` and `LaplacianOfGaussian` use one PyTorch implementation
  per filter. The Sobel kernels are normalized by eight. The Gaussian now
  uses `sigma` before a four-neighbor Laplacian. Both replicate borders.
  Use odd positive filter widths and positive finite `sigma`. Rebuild
  fixed filter kernels from the configuration. Drop any old `kx`, `ky`,
  `gauss_kernel`, `lap_kernel` or `kornia_laplacian` kernel entries when
  migrating a model. The `USE_KORNIA` switch has been removed.
- `LocalVarianceMap` no longer saves `mean_kernel` in its state dictionary.
  A strict load of an old state dictionary with that entry fails. Drop any
  `mean_kernel` entries before loading. `Compute_local_variance_map` now
  defaults to a 7 by 7 window, as `LocalVarianceMap` does. Pass
  `kernel_size=5` for the former window.

### Feature scaling (breaking)

- `ScalerAdapter` and `NormalizeDataMatrix` now share the same scikit-learn
  fit. Store observations in rows even when the matrix is wider than it is
  tall. Fit only on training examples. Z-scores divide by the standard
  deviation. Constant columns use a scale of one. Keep the `scale` and `bias`
  buffers with the model.
- `ScalerAdapterConfig` accepts a single positive integer `input_size` for
  `batchnorm`. The adapter registers the layer only as `batchnorm_layer`.
  Remove any duplicate `_forward_impl.*` keys.
- `ScalerAdapter(cfg)` takes only the configuration. Set `scale`, `bias`,
  `input_size` and `data_matrix` in `ScalerAdapterConfig` in place of the
  constructor arguments.
- `NormalizeDataMatrix` preserves tensor devices and returns tensors for
  `RESOLUTION` and `NONE` on tensor input. Use `.cpu().numpy()` on detached
  results if you need arrays. Supply two coordinate indices and two positive
  image sizes to `RESOLUTION`.

### Network templates (breaking)

- Use `regularizer_type` on blocks and templates. Replace
  `regularization_layer_type` and pass configuration fields by name.
  Both convolution templates now apply padding, dilation and regularization.
  Use `conv_padding=0`, `conv_dilation=1` and the old effective regularizer
  to reproduce existing runs. Adaptive pools use `pool_kernel_sizes` as
  their output sizes.
- With `init_method="default"`, the templates select Kaiming normal only for
  `"relu"`, `"relu6"`, `"leakyrelu"`, `"prelu"`, `"elu"` and `"selu"`. Before,
  any activation name that contained `"elu"` selected it, including `"gelu"`.
  Set `init_method="kaiming_normal"` to keep the former initialization with
  `"gelu"`.
- Remove `size_skip_to_linear_output` and `input_skip_index` from template
  configs. Both were checked but never used in a forward pass. To concatenate
  features, call a `TemplateFullyConnectedNet` with `(x, skip)` and set
  `in_features` to their combined width. For residual addition, use
  `FullyConnectedResidualStack` with `input_skip_indices` and
  `output_skip_indices`.
- Replace `DropoutEnsemblingNetworkWrapper` and its `enable_ensembling_` flag with
  `MonteCarloDropout` and `enabled`. Disabling it now takes effect. Evaluation activates registered
  dropout modules only. Training respects frozen layers. Cached statistics
  are detached and a single prediction gives zero variance. Use the forward
  result for backpropagation. Use a positive integer for `num_samples`
  and a boolean for `enabled`.
- A projection from 8 to 16 channels now requires 16 inputs at the last
  linear layer. Rebuild that weight or remove the projection when reusing an
  8-input head. `head`, formerly `regressor_sequential`, is an `nn.Sequential`.
  Its numbered keys move from `regressor_sequential.N` to `head.N`. For fusion,
  use distinct, in-range integer `fusion_block_indices`
  entries and supply one skip map per block.
- Replace `TemplateFullyConnectedDeepNet` with `TemplateFullyConnectedNet`.
  Move the last size from `out_channels_sizes` into `out_features`.
  Use `nn.Flatten()` on batched images, `activ_type="prelu"`,
  `prelu_params="all"` and `init_method="kaiming_uniform"`. Map each
  numbered `layers.N` to `blocks.I.linear`, `blocks.I.activ` or
  `blocks.I.regularizer` by layer type and hidden block number. For example,
  `layers.1.weight` becomes `blocks.0.linear.weight` and `layers.2.weight`
  becomes `blocks.0.activ.weight`. The last linear layer follows the hidden blocks.
- A tuple `(x, skip)` or the list produced by PyTorch collation now joins
  feature columns within a sample. Set
  `in_features` to the combined width. To stack separate observations
  along the batch axis, call `torch.cat((x, skip), dim=0)` before the model.
- `AutoForgeModule.save`, `load` and its unused `enable_tracing` argument
  are removed. Use `SaveModel` and `LoadModel`, with `TORCHSCRIPT` and an
  example input to save a trace.
- Use equally long lists of nonnegative input and output indices for
  `FullyConnectedResidualStack`. Use each destination once. Index
  bounds refer to the first input and final output, even for narrow hidden layers.
- `FullyConnectedResidualStack.add_block` no longer checks the skip indices
  after each block. The stack checks them when it is built from a block list and
  at every forward call, so hidden layers can be narrower than the skip indices.
- Convolutional `"layernorm"` now normalizes channels at each location.
  The `regularizer.weight` and `regularizer.bias` keys are unchanged. To normalize
  the last spatial axis directly, use `nn.LayerNorm(width)`. For a linear
  output use `"layernorm"` instead of `"instancenorm"`, which needs a spatial axis.

### Composed models (breaking)

- `ModelAssembler(device, *modules)` now runs the registered modules sequentially
  and moves them to the requested device. Omitting the device leaves placements
  unchanged. Inspect the parameters and buffers for their current device in
  place of the old construction-time `device` field. Supply executable modules.
  Wrap a sequence of layers in `nn.Sequential` when passing a collection.
- Replace `getModelAsModule()` with `get_submodule("Linear_0")` for a single
  layer, a slice for a subnetwork, or `dict(model.named_children())` to list
  modules. Save any of them with `SaveModel`. Existing class and index names
  are unchanged for construction and slicing. Finish insertions, replacements
  and deletions before selecting layers by name. These edits update class and
  position names. Pass `None` before the modules to keep their devices.
  Replace `MultiHeadAdapter(n, heads)` with
  `MultiHeadRegressor(heads, output_mode=EnumMultiHeadOutMode.Append)`.
  Import the enum from `model_building.ModelAutoBuilder`.

### Image and vector augmentation (breaking)

- Use `AugmentationsManager.plug_image_augs_helper` in place of
  `plug_augs_helper`. A wrapped image transform reports the target scale to
  the trainer directly. Remove a second manual division from the loss.
- Replace `build_kornia_augs(..., augs_cfg=cfg)` with
  `ImageAugmentationsHelper(cfg).kornia_augs_module` for a raw Kornia
  pipeline. For the image-only camera settings use `ImagesAugsModule`.
  The separate `use_cfg_factory=False` sequence is removed. Set up a
  fixed-sigma transform in Kornia directly if that variation is needed.
- In `AugmentationConfig`, remove the ignored `keepdim` and `affine_fill_value`
  arguments. Outputs are batches. Affine warps use zero padding. The explicit
  `is_torch_layout` flag now applies to tensors too. `True` means BCHW and
  `False` means BHWC. Use `[DataKey.IMAGE]` for images without keypoints.
  Include the channel axis in a batch of grayscale images. A different number
  of image and target rows now raises before any transformation, including when
  augmentations are disabled. Put the reference image first. Paired images
  and masks must have matching spatial sizes. NumPy images keep channels
  last. Masks keep their own layout, including `[B, H, W]` for class indices.
  Use `torch.no_grad()` when needed.
- Replace `ImageAugmentationsHelper.Shift_image_point_batch` with a call to
  the helper using `[DataKey.IMAGE, DataKey.KEYPOINTS]`, `translate_prob=1`
  and `rotation_aug_prob=0`. Set `max_translate_fraction` in fractions of
  width and height. The old method truncated fractions to pixel offsets.
  Remove `translate_distribution_type`. Kornia samples uniform translations.
  Supply a custom transform for normally distributed displacements.
- `random_apply_minmax` counts active intensity, optics and sensor groups
  with inclusive bounds. `-1` as the maximum means all groups are eligible.
  `random_apply_photometric` preserves their order and never samples geometry.
  `same_on_batch` takes effect. Shifts and rotation have independent probabilities.
  `num_aug_ops` counts real operations. `PlaceholderAugmentation`,
  `torchvision_augs_module` and the unused `has_kornia` flags in the image
  and intensity modules are gone. The texture and shading classes in
  `datasets.noise_models.IntensityAugs` are unfinished prototypes.
- `Rgb_to_grayscale`, formerly `ConvertToLuminance`, applies the same RGB coefficients (0.299, 0.587,
  0.114) to single images and batches. Check thresholds tuned on the former
  channel average. `RandomSoftBinarizeImage` uses these coefficients and
  returns the monochrome image on every input channel. Each row has its
  own threshold. Empty foregrounds stay black. Invalid blending ranges now
  raise `ValueError`. `RandomGaussianNoiseVariableSigma` preserves float16.
- Normalized images now use thresholds expressed as fractions of 255 for
  border and foreground checks. Previously a full-scale pixel in [0, 1]
  could fail the brightness check. A bright RGB location counts once and
  negative values count as black. `min_num_bright_pixels` also replaces the
  fixed 50-pixel limit before Gaussian noise. A dim image uses its own peak
  to adjust the noise threshold. `same_on_batch` shares the sampled deviation,
  with independent noise per pixel. Use a finite nonnegative deviation
  or two nondecreasing finite nonnegative limits.
- A scalar `std` of `RandomGaussianNoiseVariableSigma` is now a fixed
  deviation, as in Kornia's `RandomGaussianNoise(std=)`. A pair `(low, high)`
  draws one deviation per image. Before, a scalar `s` drew from [0, s] unless
  `keep_scalar_sigma_fixed=True`. Pass `(0.0, s)` for the former range and
  remove `keep_scalar_sigma_fixed`. A scalar `AugmentationConfig.sigma_gaussian_noise_dn`
  follows the same rule. Its default is now `(0.0, 1.0)`, the former range.
  `ImagesAugsModule(sigma_noise=s)` keeps the range [0, s].
- The default `intensity_threshold` of `BorderAwareRandomAffine` and
  `Detect_border_crossing` is now 2/255, for Kornia images in [0, 1]. The
  former `intensity_threshold_uint8` default was 7.0, an 8-bit value. For
  images in [0, 255] pass `intensity_threshold=7.0` or another 8-bit value.
  `min_run_length` must be an integer.
- `BorderAwareRandomAffine` applies edge constraints itself. Replace
  `Make_constrained_random_affines` with one such module. Read Kornia's
  `transform_matrix` in place of `last_transform_matrix_3x3`. Validation
  now restores, resamples or drops paired rows with matching transforms.
  `GeometricTransformMetadata.kept_indices` records rows after a discard.
- `ImageNormalizationCoeff.SOURCE` uses each image's own dtype. Shot noise now
  replaces the signal with sampled counts at a nonnegative rate. Remove any
  compensation for doubled brightness. Use `noise_models.NoiseErrorsAugs.PoissonShotNoise`
  for images or `torch.poisson` for explicit rates in place of
  `FrameCameraErrorModels.ShotNoiseModel.realizeError` and `SamplePoissonRV`.
  `PoissonShotNoise` now uses Kornia’s `generate_parameters` and
  `compute_transformation`. It no longer returns an empty transform tensor.
  Import Kornia symbols directly from Kornia.

### Losses and accumulation (breaking)

| Previous use | Migration |
|---|---|
| Trainable or frozen supervised losses and transforms | The engine includes these modules in auxiliary state. Supply matching modules for recovery. Keep frozen submodules in evaluation mode when constructing the loss. Pass `augmentation_stages` as a sequence of names. |
| Class weights and label smoothing | An all-zero target-weight batch with smoothing raises before pooling because its local mean is undefined. Use `ignore_index` to omit labels or a window reducer over the complete update. |

### Skip connections (breaking)

- For `feature_add`, use matching batch sizes and the same number of channels
  on both maps. Explicitly expand a shared skip before calling the block if
  you intend to broadcast it. Vector lengths can still differ.
- `FeatureMapFuser` now uses `skip_channels` for attention keys and values.
  If provided, `kdim` and `vdim` must agree with this width. Existing `proj` and
  `_attention_fusion_multihead` tensors retain their keys. Unknown keyword
  arguments now raise `TypeError`. Missing channel counts for concatenation or
  head counts for attention raise `ValueError` in place of `AssertionError`.
- Replace the private `_feature_map_fuser_factory(config, mode=...)` with
  `config.build()`. Set the resize mode in the `FeatureMapFuserConfig.mode`
  field. Pass explicit attention options to `FeatureMapFuser`.
  Vector addition, image and volume fusion now accept nearest-neighbor resizing.

### Convolutions, inverted residuals and bilinear sampling (breaking)

- `model_building.sampling2d` adds `BilinearPointSampler2d`. Call
  `BilinearPointSampler2d()(image, points_xy, mask)` or
  `BilinearPointSampler2d().forward_chunked(image, points_xy, mask, chunk_size=...)`.
  Every neighbor with nonzero weight must be finite and valid. Invalid samples
  return zero and a false mask.
- `BilinearResize2d` uses half-pixel coordinates and replicates borders.
  Use `PixelTransform2d` to map coordinates across a crop or resize and
  `Sample_in_chunks` for ordered calls to a separate sampler or runtime.
- `ConvolutionalBlock1d`, `ConvolutionalBlock2d` and `ConvolutionalBlock3d` now
  accept `groups`, `conv_padding="same"` for odd kernels, `bias`, `inplace` and
  `norm_before_activation`. They keep the original `conv`, `activ`, `regularizer`
  and `pool` names. The original order still loads the original bias. The new
  order omits the bias immediately before BatchNorm unless explicitly requested.
  ReLU6 and Hardswish are available to convolutional and fully connected blocks.
- Import `InvertedResidual2d`, `ActivationType` and `NormalizationLayerType` from
  `pyTorchAutoForge.model_building`. Remove uses of the unfinished
  `ConvolutionalBlockNd`. Select layers through the block settings.
- Specify positive integer group counts, integer sizes and a pool matching the
  block dimension. A sequence must supply one integer per spatial axis.
  PReLU accepts `"unique"` or `"all"`.
  Unknown block keywords now raise an error. For adaptive pooling pass `output_size`.
  A `None` axis in a 2D or 3D target preserves its size. Use `"valid"` for
  zero padding. Text and byte strings cannot supply numeric kernel sizes.
- Replace `ModelMutator` and `EnumMutations` with
  `model = Convert_batchnorm_to_groupnorm(model, num_groups=...)` from
  `pyTorchAutoForge.model_building`. Remove `in_place` and replace
  `numOfGroups`, `mutation_methods`, `replace_batchnorm_with_groupnorm_`
  and `find_divisible_groups_`. The group count is the greatest common divisor
  of the requested count and the layer width. This can change old fallback
  groups. Converted layers keep the scale, bias, epsilon and training mode.
  A non-affine layer stays non-affine. Load the BatchNorm weights before
  conversion and use the returned module, including when converting a single layer.
- Template networks now initialize each block once. Repeating an earlier random
  seed can yield different initial weights. `FullyConnectedStack` applies
  each block's `init_method`. `example_mlflow_optuna_cifar10_demo.py` now groups
  layers into blocks. Its weight keys use `convN.conv` and `fcN.linear` instead of `convN` and `fcN`.
- See `doc/runtime_export.md` for the CPU ONNX Runtime checks at opset 17.

### Renamed names (breaking)

These names existed in v0.8.0. Version 1.0.0 removes them without aliases. Use the
new names below. Settings files and YAML keys follow the dataclass fields.

| Previous name | New name |
|---|---|
| `ModelTrainingManager.trainAndValidate` | `ModelTrainingManager.fit` |
| `ModelTrainingManager.setDataloaders(dataloaderIndex)` | `ModelTrainingManager.set_dataloaders(dataloader_index)` |
| `ModelTrainingManager` arguments `lossFcn`, `dataLoaderIndex` and `paramsToLogDict` | `loss_fn`, `dataloader_index` and `params_to_log` |
| `ModelTrainingManagerConfig.load_from_yaml(yamlFile)` and `load_from_dict(configDict)` | `load_from_yaml(yaml_file)` and `load_from_dict(config_dict)` |
| `ModelTrainingManagerConfig` fields `num_of_epochs`, `initial_lr`, `optim_momentum`, `batch_accumulation_factor`, `use_torch_amp` and `modelName` | `epochs`, `learning_rate`, `momentum`, `gradient_accumulation_steps`, `amp` and `model_name` |
| `ModelTrainingManagerConfig` fields `data_augmentation_module`, `augment_validation_data`, `enable_augs_autograd` and `label_scaling_factors` | `augmentation`, `augment_validation`, `augmentation_grad_enabled` and `target_scale` |
| `ModelTrainingManagerConfig` fields `checkpoint_to_load` and `load_strict` | `warm_start` and `warm_start_strict` |
| YAML key `keep_best` | `load_best_model_at_end` |
| `LearnRateReductOnPlateauConfig` with `lr_reduction_plateau_patience`, `lr_reduct_factor`, `score_eval_thr`, `score_eval_thr_mode` and `num_cooldown_epochs` | `ReduceLROnPlateauConfig` with `patience`, `factor`, `threshold`, `threshold_mode` and `cooldown` |
| `enumOptimizerType` | `OptimizerType` |
| `FreezeModel` | `Freeze_model` |
| `ModelEvaluator` arguments `lossFcn`, `dataLoader` and `custom_eval_fcn` | `loss_fn`, `dataloader` and `error_fn` |
| `ModelEvaluator` attributes `validationDataloader` and `custom_eval_function` | `dataloader` and `error_fn` |
| `ModelEvaluator` options `make_plot_predict_vs_target`, `indep_variable_boxplot`, `indep_variable_boxplot_label`, `indep_variable_dependenceplot` and `indep_variable_dependenceplot_label` | `plot_predictions_vs_targets`, `boxplot_variable`, `boxplot_variable_label`, `dependence_variable` and `dependence_variable_label` |
| `ModelEvaluator.evaluateRegressor`, `printAndSaveStats` and `makeOutputPlots` | `evaluate`, `save_stats` and `plot_results` |
| Evaluator result dictionary and `ModelEvaluator.stats` | `RegressionReport` with `errors`, `error_labels`, `num_samples`, `mean_loss` and `statistics`. Pass the report to `save_stats`. Before evaluation `stats` is `None`. |
| `avg_loss` and `average_abs_prediction_err` | `report.mean_loss` (None without a loss) and `report.statistics["mean_abs_prediction_err"]`. Only vectors are written to `eval_stats.json`. |
| Missing `prediction_err` returned −1 from `histPredictionErrors`. Mismatched plot variables printed a warning. | Both raise `ValueError` before drawing. Plot labels now use `Output 0`, `Output 1` and so on when no names are supplied. |
| `backend_module` enum of the results plotter | `PlotBackend`, with values `"matplotlib"` and `"seaborn"` |
| `DataloaderIndex` arguments `trainLoader`, `validLoader` and `testLoader` | `train_loader`, `val_loader` and `test_loader` |
| `DataloaderIndex` attributes `TrainingDataLoader`, `ValidationDataLoader` and `testingDataLoader` | `train_loader`, `val_loader` and `test_loader` |
| `AugmentationConfig` fields `input_data_keys`, `shift_aug_prob`, `max_shift_img_fraction`, `enable_batch_validation_check`, `invalid_sample_remedy_action` and `label_scaling_factors` | `data_keys`, `translate_prob`, `max_translate_fraction`, `check_bright_pixels`, `on_invalid_image` and `target_scale` |
| `RandomGaussianNoiseVariableSigma` arguments `sigma_noise`, `gaussian_noise_aug_prob`, `enable_img_validation_mode`, `validation_min_num_bright_pixels` and `validation_pixel_threshold` | `std`, `p`, `skip_dark_images`, `min_num_bright_pixels` and `bright_pixel_threshold` |
| `PoissonShotNoise(probability=)` | `PoissonShotNoise(p=)` |
| `BorderAwareRandomAffine` arguments `intensity_threshold_uint8`, `num_pix_crossing_detect`, `num_pix_detect` and `window_length` | `intensity_threshold` and `min_run_length` |
| `BorderAwareRandomAffine.ConvCount_intensity_line1d(line_bool_mask, window_length)` | `BorderAwareRandomAffine.Has_true_run(mask, min_run_length)` |
| Pool types `"Adapt_MaxPool1d"`, `"Adapt_MaxPool2d"`, `"Adapt_MaxPool3d"`, `"Adapt_AvgPool1d"`, `"Adapt_AvgPool2d"` and `"Adapt_AvgPool3d"` | `"AdaptiveMaxPool1d"` and so on, the PyTorch class names |
| `CustomAdaptiveMaxPool2d` and `CustomAdaptiveAvgPool2d` | `OnnxAdaptiveMaxPool2d` and `OnnxAdaptiveAvgPool2d` |
| Convolution block argument `target_res` | `output_size` |
| `init_method_type` of the blocks and template configurations | `init_method` |
| `FullyConnectedBlock` arguments and fields `in_channels` and `out_channels` | `in_features` and `out_features` |
| `FullyConnectedBlocksStack`, `FullyConnectedResidualBlockStack` and their `block_cfg_list` argument | `FullyConnectedStack`, `FullyConnectedResidualStack` and `block_configs` |
| `TemplateFullyConnectedNetConfig` fields `input_layer_size` and `output_layer_size` | `in_features` and `out_features` |
| `TemplateConvNet2dConfig` fields `num_input_channels`, `linear_input_layer_size` and `linear_output_layer_size` | `in_channels`, `head_channels` and `head_out_features` |
| Convolutional template attributes `regressor_sequential` and `num_of_conv_blocks` | `head` and `num_blocks`. Checkpoint keys `regressor_sequential.*` become `head.*`. |
| Feature fuser fields `num_skip_channels`, `num_attention_heads`, `merge_module_index`, `merge_module_type` and `num_dims` | `skip_channels`, `num_heads`, `fusion_block_indices`, `fuser_types` and `tensor_ndim` |
| `DropoutEnsemblingNetworkWrapper(ensemble_size=, enable_ensembling=)` | `MonteCarloDropout(num_samples=, enabled=)` |
| `dropout_ensemble_size` and `build_dropout_ensemble` | `mc_dropout_samples` and `build_mc_dropout` |
| `AutoForgeModule(moduleName=)` | `AutoForgeModule(module_name=)` |
| `forward(X=)` of `TemplateConvNet2d` and `TemplateConvNetFeatureFuser2d` | `forward(x=)` |
| `ModelMutator(in_place=)`, `EnumMutations` and `EnumMutations.BNtoGN` | `model = Convert_batchnorm_to_groupnorm(model, num_groups=...)` |
| `ScalerAdapter` arguments `scale_coefficient`, `bias_coefficient`, `input_size`, `data_matrix` and `adapter_cfg` | `ScalerAdapterConfig` fields `scale`, `bias`, `input_size` and `data_matrix`, passed as `ScalerAdapter(cfg)` |
| `ResizeAdapterConfig.interp_method` and the resize adapter attributes `in_ch`, `out_ch` and `interp` | `mode`, `in_channels`, `out_channels` and `mode` |
| `ImageMaskFilterAdapter` attributes `binary_mask_operator` and `filter_operator` | `threshold_mask` and `filters`. Checkpoint keys `filter_operator.*` become `filters.*`. |
| `ConvertToLuminance` | `Rgb_to_grayscale` |
| `QuantileThresholdMask(abs_thr=)` and `Compute_threshold_mask(thr=)` | `ThresholdMask(threshold=)` and `Compute_threshold_mask(threshold=)` |
| `LaplacianOfGaussian` buffers `gauss_kernel` and `lap_kernel` | `gaussian_kernel` and `laplacian_kernel` |
| `SpatialKptFeatureSoftmaxLocator` | `SpatialSoftArgmax2d` |
| `ModelHandlerONNx` and its module `api.onnx.ModelHandlerONNx` | `OnnxModelHandler` in `api.onnx.OnnxModelHandler` |
| ONNX backend `"legacy"` and `export_onnx(fallback_to_legacy=)` | `"torchscript"` and `export_onnx(fallback_to_torchscript=)` |
| `ValidateDictLoading` | `CompareStateDict` |
| `run_onnxruntime_smoke` | `run_onnxruntime_check` |
| `pyTorchAutoForge.monitoring.types` | `pyTorchAutoForge.monitoring.run_logger_protocol` |
| `SetupMlflowTrackingSession` arguments `use_mlflow_remote_server`, `local_port` and `DEBUG_MODE` | `use_tracking_server`, `server_port` and `debug` |
| `TorchModelMATLABwrapper` arguments `trainedModel`, `wrapperConfig` and `modelArch` | `model`, `config` and `model_architecture` |
| `TorchModelMATLABwrapper.forward` arguments `inputSample`, `numBatches` and `inputShape` | `input_sample`, `batch_size` and `input_shape` |
| `MatlabWrapperConfig` fields `DEBUG_MODE`, `input_shape_validation` and `loading_mode` | `verbose`, `input_shape` and `save_mode` |

### Examples, distributions and checks

- `example_TrainingStepMixedLosses.py` learns from labels, input reconstruction
  and a latent penalty in one `TrainingStep`, with `TrainingEngine` and with
  `ModelTrainingManager`.
- In `example_RegressionSupervised.py` and `example_mlflow_optuna_cifar10_demo.py`,
  pass the input to `SimpleNN` and `SimpleCNN` positionally or use `inputs=` in
  place of `x=`.
  Embedded MATLAB and MLflow demonstration tests and the MLflow example
  `DummyDataClass` have left the runtime modules. Run the corresponding
  tests under `tests/api` and `tests/monitoring`.
- Wheels and source distributions include `py.typed` and exclude local private
  configuration, `*.wip` files, `.deprecated` folders and `.experimental.py` files.
  The source distribution includes the examples. The wheel excludes example
  dependencies and the source Ruff config.
  `scripts/check_distribution_contents.py` checks the archives before installation.
- Use `--run-slow` for long CPU integration tests.
