# Rework plan: generic training engine of pyTorchAutoForge

Status, 2026-12-10:

- State: on hold until the owner restarts the work.
- Done: this plan, with the owner decisions of 2026-12-10 listed under "Inputs". Stage 1 is done: the AGENTS.md
  naming section is in commit 0d1726d on the explainer branch. None of the fixes of stages 2 to 7 is in the code
  yet.
- Depends on: the owner's restart and answers to the decisions table (section 7); export commits A and B on the
  branch before the engine stages (N6); the training-engine worktree as the source of the engine code.
- Added on 2026-12-10: open training items from the July 2026 reviews and the old `TODO` file, in stages 2, 8 and 11
  and in "Later". Each item names its source.

Inputs:

- The first draft plan (inventory, baseline, batches 0 to 15, decisions D1 to D13) and a design review (findings
  F1 to F26, questions Q1 to Q13, probe scripts). Both are local working notes and are not published.
- Owner decisions of 2026-12-10 (not reopened here): rework before the first commit; `.pth` state dict plus JSON
  sidecar; QAT in its own subpackage, after the engine core; the engine keeps PEP 8, and an AGENTS.md commit that
  documents every naming pattern opens the stage.

Facts checked for this plan (in a copy of the training-engine worktree, called the trial tree below, on the CPU):

- `model.pt` written by today's runner loads with `torch.load(weights_only=True)`. Every recovery file fails. One
  cause is the NumPy RNG state: its key array is an `ndarray`. Stored as a tensor, it loads. A 2-epoch run with
  `RecoverySelection.full()` wrote 5 recovery files.
- Consumers construct `LossTerm` positionally in every case found (frame, event, three examples). Renaming its fields
  breaks no call.
- No consumer or example passes `auxiliary_modules`, and no task defines `state_dict`.
- Both examples that start a stage from BEST mark every registered component `ComponentRole.DATA_PROGRESS`.
- MLGears calls `TemplateFullyConnectedNet` with a tensor only. Nobody uses its tuple (skip input) path.
- The export CLI requires `--input` with concrete shapes and checks that the loader's samples match them
  (`api/export/model_export.py:332-366` on the export branch). Its report goes to `<output>.json`, for example
  `model.onnx.json`.
- The only local Python 3.10 environment has no torch. A 3.10 check can only compile the files.

## 1. Stage list

| Stage | Commit | Content | Depends on |
| --- | --- | --- | --- |
| 0 | no | Owner answers the decisions table (section 7); setup | |
| 1 | yes | AGENTS.md documents every naming pattern in the repository, with examples | 0 |
| 2 | yes | Legacy trainer fixes (saved patch) | 1 |
| 3 | yes | Training CLI accepts a config file without `--num_epochs` (D12) | 2 |
| 4 | yes | Dataset fixes: DataloaderIndex split, PIL backend, message text (D11) | 1 |
| 5 | yes | ONNX: requested opset kept, reused handler, provider records, profile program | 1 |
| 6 | yes | 2D blocks, strict-support sampling, FiLM conditioning (closes #9) | 5 |
| 7 | yes | Template network fixes: TemplateConvNet2d, TemplateFullyConnectedNet (D7) | 1 |
| 8 | no | Engine API specification and full prototype of the reworked engine | 0, decisions |
| 9 | yes | Engine core: engine, tasks, losses, accumulation, modes, data, sources (closes #5, #30) | 8 |
| 10 | yes | Model files: `save_model`, `load_model`, JSON sidecar | 9 |
| 11 | yes | Stages and runner: `RunResult`, best files, callbacks, console progress, journal | 10 |
| 12 | yes | Resume: `CheckpointConfig` resume state, `resume.pt`, registered components | 11 |
| 13 | yes | Run-logger callback over `pyTorchAutoForge.monitoring`, frozen-state audit | 11 |
| 14 | yes | Generic export loader for `ptaf model export-onnx --loader` | 10, export commits A and B |
| 15 | yes | QAT part 1 in `pyTorchAutoForge.quantization`: quantizers, residuals, range monitor | 9 |
| 16 | yes | QAT part 2: preparation, schedule, Q/DQ export, cache sync | 11, 15 |
| 17 | 0 to 3 | Large examples, per D2 | 12 |
| 18 | yes | Packaging and CI: `py.typed`, Ruff section, markers, hatch excludes | all code stages |
| 19 | yes | Documentation closure, README, issue comment drafts, consumer notes | all |

Stages 2 to 7 do not touch the engine. They can be committed before the rework, in this order. Stage 3 may be
merged into stage 2 if the owner wants one trainer commit. Stage 7 does not depend on 5 or 6 and can move.

Mapping to the batches of the first draft plan: batch 1 is stage 2, 2 is 3, 3 is 4, 4 is 5, 5 is 6, 6 is 7, 7 is 9,
8 is 10 to 12, 9 is 13, 10 is 15 and 16, 11 is 18, 12 to 14 are 17, 15 is 19. Stage 1 is new. D8 (split
`stages.py` and `qat.py`) is resolved by stages 11, 12, 15 and 16. D9 is moot.

## 2. Rules for every stage

### 2.1 Workspace

- Each stage is built and tested in a separate local repository, not in the main checkout. Commits reach the
  branch one at a time.

### 2.2 Review and commits per stage

- Each stage gets a review. Engine stages 8 to 16 get two passes: an API and design pass against the
  specification, then a code and test pass with the probe scripts.
- Readability pass on every file, tests included: Google docstrings with `Args`, `Returns`, `Raises`; a module
  header that explains the idea; a comment above each logical step that says why; plain words.
- The owner approves each commit, one at a time. Commit messages follow the repository style, with `[MAJOR]` for
  stages 9, 11, 12 and 16 and the linked issue as the last bullet.

### 2.3 Checks per stage

- [ ] Full default suite. The pass and fail sets equal the expected sets. List added and removed tests with counts.
- [ ] `--run-slow` on the slow tests the stage touches.
- [ ] `tests/test_light_imports.py` passes. A single failure of the concurrent import test counts only after a rerun
  (kornia import race).
- [ ] flake8 `--select=E9,F63,F7,F82` on `pyTorchAutoForge`: 0.
- [ ] mypy (project config) on changed files: no new errors. Engine and quantization packages:
  `--disallow-untyped-defs` clean, no stale `type: ignore`.
- [ ] Ruff check and format on the engine and quantization packages (D10 config). Record the ruff version.
- [ ] Python 3.10: `py_compile` on changed files, and a grep for 3.11+ APIs (`add_note` without fallback,
  `ExceptionGroup`, `StrEnum`, `typing.Self`, `typing.override`, `tomllib`).
- [ ] Every Python block of the changed guide sections runs and prints the text of its "Output" block.
- [ ] Strict docs build when docs change: 0 warnings.
- [ ] New tests follow the rules: known answers through the public interface; no asserted defaults; no copy of
  the production formula; no private attributes; expensive tests marked `slow`, `gpu` or `export`.

### 2.4 Consistency gate before the next stage

- [ ] Re-read the API sketches of all remaining stages against the committed code. List every gap. If a gap needs a
  change to a committed stage, stop and ask the owner: follow-up commit, or rework before the push.
- [ ] Re-check the decisions this stage touched. Note any that the code showed to be wrong.
- [ ] Update the consumer table (section 6) with the names this stage changed.
- [ ] Compare library and test line counts with the estimates. More than 30 % over: stop and reassess the scope.
- [ ] If the branch tip moved, replay the stage commits on it and rerun the checks of 2.3.

## 3. Target design of the engine

### 3.1 Modules after the rework

"Now" counts file lines today. Targets are rough (about 20 %) and exclude the docstrings and comments that the
readability pass adds.

| Module | Content | Now | Target | Stage |
| --- | --- | ---: | ---: | --- |
| `contracts.py` | `Task`, `StepResult`, `LossTerm`, `EpochResult`, protocols, enums | 214 | 230 | 9 |
| `engine.py` | `EngineConfig`, `TrainingEngine` | 535 | 560 | 9 |
| `objectives.py`, `updates.py`, `phase.py`, `state.py`, `errors.py`, `input_known.py` | loss reduction, update policy hook, phase scope, detach check, notes, precount path | 465 | 500 | 9 |
| `modes.py` | `ModePolicy`, `ModuleModePolicy`, `FrozenNormModePolicy`, `isolated_evaluation` | 133 | 170 | 9 |
| `tasks.py` (new) | `SupervisedTask` | 0 | 45 | 9 |
| `data.py`, `policies.py`, `sources.py` | loaders, epoch settings, `RequestSource` | 648 | 610 | 9 |
| `model_files.py` (replaces `artifacts.py`) | `save_model`, `load_model`, `read_model_metadata`, sidecar | 431 | 250 | 10 |
| `stages.py` | `TrainingStage`, `TrainingPlan`, `StageProgress`, `StartFrom`, stage digest | 1,317 | 260 | 11 |
| `runner.py` (new) | `TrainingPlanRunner`, `RunResult`, `EpochRecord` | (in `stages.py`) | 380 | 11 |
| `callbacks.py` (replaces `monitoring.py`) | callback protocol, `RunStatus`, journal, console, run-logger callback | 460 | 290 | 11, 13 |
| `checkpoints.py` (absorbs `recovery.py`) | `CheckpointConfig` resume part, `resume.pt`, `LoaderState`, `load_training_state` | 974 | 320 | 12 |
| `identity.py`, `transitions.py` | removed; file digest moves to `model_files.py`, stage digest to `stages.py` | 322 | 0 | 10, 11 |
| `verification.py`, `state_fingerprints.py` | `FrozenStateAudit` callback, one `state_fingerprint` | 748 | 230 | 13 |
| `__init__.py` | public names | 214 | 100 | 9 to 14 |
| Engine without QAT | | 6,461 | about 3,950 | |
| QAT, moved to `pyTorchAutoForge/quantization/` | same code, split into modules | 2,106 | 2,100 | 15, 16 |

### 3.2 Public names in three levels

- Basic, exported from `pyTorchAutoForge.optimization` and therefore at the top level (N5): `TrainingEngine`,
  `EngineConfig`, `StepResult`, `LossTerm`, `SupervisedTask`, `TrainingStage`, `TrainingPlan`, `TrainingPlanRunner`,
  `RunResult`, `CheckpointConfig`.
- Stages and files, from `pyTorchAutoForge.optimization.training`: `save_model`, `load_model`,
  `read_model_metadata`, `ModelMetadata`, `ModelFactory`, `TensorSpec`, `StartFrom`, `RunDirPolicy`,
  `SchedulerCadence`, `StageProgress`, `StopContext`, `EpochRecord`, `EpochResult`, `RunStatus`, `ConsoleProgress`,
  `RunLoggerCallback`, `FrozenNormModePolicy`, `LoaderState`, `load_training_state`.
- Advanced, same subpackage: temporal protocols, window reducers, `MetricAccumulator`, `UpdatePolicy`, `StepContext`,
  `RequestSource`, `SampleRequest`, epoch policies, `build_loader`, `move_tensor_tree`, `FrozenStateAudit`.

The guide presents them in this order.

### 3.3 Files in a run directory

| File | Written | Content | Loads with |
| --- | --- | --- | --- |
| `manifest.json` | run start | plan, stage digests, engine config, versions, user `manifest` mapping | `json` |
| `events.jsonl` | each event; fsync at epoch end and at close | one JSON line per event | `json` |
| `best_<stage>.pth` + `.pth.json` | when the stage score improves (default on) | model state dict; sidecar with metadata, stage, epoch, score | `load_model` |
| `model.pth` + `.pth.json` | run end | selected weights of the last stage (best if it has a score, else last) | `load_model` |
| `resume.pt` | every `resume_every_epochs` (opt-in) | full training state; older copies `resume_e<epoch>.pt` up to `keep_resume_history` | `run(resume=...)` |

No temporary snapshot folder. No per-epoch private files.

### 3.4 Renames and removals

| Today | After | Reason |
| --- | --- | --- |
| `TaskAdapter`, argument `adapter` | `Task`, argument `task` | decision 1 |
| `TrainingStage.source`, `CheckpointSelection` | `start_from`, `StartFrom` | decision 1 |
| `ComponentRole`, `RecoveryParticipantRole` | removed (Q3, Q2); one merged enum only if the owner keeps roles | decision 1 |
| `optimizer_factory`, `scheduler_factory` | `optimizer`, `scheduler` | N4 |
| `policy`, `validation_policy` | `on_epoch_start`, `on_validation_start` | N4 |
| `worker_policy_delivery`, `validation_worker_policy_delivery` | one `worker_policy_delivery` | N4, F26 |
| `LossTerm(name, numerator, mass, coefficient)` | `LossTerm(name, total, count, coefficient)` + `from_mean` | Q6 |
| `TrainingEngine(model, optimizer, adapter, config)` | `TrainingEngine(model, task, *, optimizer=None, config=None)` | N3 |
| `TrainingPlan(contract_id, stages)` | `TrainingPlan(stages, contract_id=None)` | decision 1 |
| `TrainingPlanRunner(engine, plan, run_dir=...)` | `TrainingPlanRunner(model, task, plan, run_dir=...)` | decision 1 |
| `run(train_factory, validation_loader=...) -> list[EpochResult]` | `run(train, validation=None, *, resume=None) -> RunResult` | decision 1 |
| `save_checkpoint`, `load_checkpoint` (need an engine) | `save_model`, `load_model` (need a module) | decision 1 |
| `ModelFileFormat`, `ArtifactKind`, `CheckpointFidelity`, `ReconstructionMode`, `ReconstructionRecipe`, `CheckpointLoadResult` | `ModelMetadata`, `ModelFactory`, `TensorSpec` | decision 2 |
| `RecoverySelection`, `RecoveryProfile`, `RecoveryComponent`, `RecoveryDependencyProvider`, `save/load_recovery_checkpoint`, `find_resume_checkpoint` | `CheckpointConfig`, `run(resume=...)`, `load_training_state` | decision 1, Q2 |
| `Observer`, `ObserverBinding`, `MLflowObserver`, `TensorBoardObserver`, `read_terminal_status` | `TrainingCallback`, `RunLoggerCallback`, `ConsoleProgress` | decision 1 |
| `ScalarAccumulation.REQUIRE_SINGLE` (default) | `ScalarAccumulation.MEAN` (default) | Q7 |
| `ReplayCapability`, `ExactReplaySource`, `RequestSource(replay=...)` | removed with EXACT_EPOCH | Q2 |
| `TrainingStage.reset_optimizer`, `reset_scaler`, `carry_scheduler`, `warm_start*`, `state_policy` | removed; a transform can load start weights | F4, F23 |
| `compare_recovery`, `RecoveryAttempt*`, `TrainingInterruption`, `interrupt_at_epoch` | `tests/optimization/training_helpers.py` | Q12 |
| `StateFingerprintFormat` (two historical formats) | one format | F25 |

## 4. Stages

### Stage 0: setup (no commit)

- [ ] Owner answers the decisions table (section 7) in one pass. D7, D11, D12 and N1 gate stages 1 to 7. The rest gate
  stage 8.
- [ ] Confirm the base: the explainer branch tip after the README commit, the develop merge and export commits A and
  B (N6). Record its commit id.
- [ ] Set up the local repository (2.1).
- [ ] Rewrite the probe scripts p01, p02, p04 and p06 for the target API. They are the acceptance checks of the
  stage 8 prototype and of stages 9 to 12.

### Stage 1: AGENTS.md naming patterns

Done, 2026-12-10: the naming section of AGENTS.md is in commit 0d1726d on the explainer branch.

- Files: `AGENTS.md` (Python Naming section; N1 decides whether the owner's uncommitted rewrite goes in too).
- Content: one table of every pattern in the repository, with one or two real examples each, where it is used, and
  whether new code may use it:
  - Functions: Capital_snake (repository default: `Install_lazy_exports`, `Run_batched`, `Parse_ptaf_datakeys`,
    `Export_model_to_onnx`); PascalCase (older code: `GetDevice`, `FreezeModel`, `SaveModel`); camelCase (older:
    `getNumOfTrainParams`); snake_case (PEP 8 packages: engine, quantization; older utilities: `torch_to_numpy`).
  - Classes: PascalCase (`ModelTrainingManager`); acronym spellings (`ModelHandlerONNx`, `TRTengineExporter`,
    `OnnxRuntimeApi`); lowercase-prefixed enums (`enumOptimizerType`) and `Enum` prefixes (`EnumComputeBackend`).
  - Methods: lowercase start, snake_case (`export_onnx`, `log_epoch_data`) and camelCase (older).
  - Private names: leading `_`. Locals: trailing `_` outside PEP 8 packages.
  - Modules: PascalCase files (`ModelTrainingManager.py`), camelCase files (`modelBuildingBlocks.py`), snake_case
    files (`run_loggers.py`, `convolutional_blocks2d.py`).
  - Type-prefixed field names of the MATLAB lineage in label files and containers (`ui32ImageSize`,
    `dCentreOfFigure`).
  - Constants in UPPER_CASE; config fields in snake_case, a few older ones in UPPER_CASE (`EXIT_ON_PRUNING`).
- Rules to state: new code follows the pattern of the module it edits; new modules use Capital_snake functions,
  except the PEP 8 packages `optimization/training` and `quantization`; guides use the names of the package they
  document; never rename public names only for style.
- Tests: none. Check that every example name exists (grep in the trial tree).
- Review focus: the table is complete (survey of `def` and `class` names in the trial tree); the rules do not
  contradict CLAUDE.md. Report any CLAUDE.md conflict to the owner.
- [ ] Gate: checks 2.3 and consistency gate 2.4.
- [ ] Confirm that stages 6 and 9 to 16 follow the PEP 8 rule as written.

### Stage 2: legacy trainer fixes

- Files: `optimization/ModelTrainingManager.py`, `tests/optimization/test_model_training_manager_fixes.py` (new, 260
  lines), `doc/training_monitoring.md`.
- Content: the trainer patch kept with the local working notes (it applies cleanly to d8325ea).
- Tests: the 14 new tests; `tests/optimization`; full suite. Readability pass on the test file.
- Review focus: errors now propagate instead of `sys.exit(0)` (MLGears and neuralcob callers checked: compatible,
  apart from the already broken `saveAsTraced=`); the Ctrl+C prompt with `EXIT_ON_PRUNING`; the scheduler
  rebinding `ValueError`.
- Open legacy trainer issues from the July 2026 reviews and the old `TODO` file, checked against the code on
  2026-12-10. Check each one against the saved patch. Fix the rest in a follow-up commit, or leave them to the
  deprecation of the legacy trainer (Q13). Line numbers refer to `optimization/ModelTrainingManager.py`.
  - Validation rebuilds the caller's loader (`:832-838`) and averages batch means without weighting them by batch
    size (`:895`, `:942`).
  - `_define_optimizer` fails for a `torch.device` (`:495`). Rebuilding the optimizer keeps only the first parameter
    group and drops the optimizer state (`:523-533`).
  - `ReduceLROnPlateau` is built even when `enable_lr_reduction_on_plateau` is False (`:472`), is not rebound when the
    optimizer is replaced (`:536-541`), and never steps when no other scheduler is set (`:1489`).
  - The constructor discards the config that `load_from_yaml` and `load_from_dict` return (`:341`, `:346`).
    `load_from_dict` fails for fields with a `default_factory` (`:297`). `__copy__` takes an extra argument (`:215`).
  - `label_scaling_factors` is inverted twice, because `__post_init__` runs again (`:205-207`, `:352`).
  - A shorter last accumulation group is divided by the full accumulation factor (`:740-741`, `:754`).
  - `get_traced_model` always returns the untraced model (`:583-597`), the `export_best_to_onnx` option does nothing
    (`:1201-1206`) and `exportModel` is empty (`:1619`).
  - A checkpoint whose keys do not match makes the trainer prompt on stdin (`:370-386`).
  - `FreezeModel` lives in this module, which imports MLflow, Optuna and colorama at load time (`:49-54`, `:1626`).
    Move it to a light module.
  - The procedural `TrainModel`, `ValidateModel`, `TrainAndValidateModel` and `EvaluateModel` functions repeat the
    trainer loop (`:1639-2103`). Deprecate them with the legacy trainer.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 3: training CLI accepts a config file alone

- Files: `utils/argument_parsers.py` (lines 113 and 147), a parser test in `tests/utils/`, the parser paragraph in
  `doc/training_monitoring.md` or `doc/utilities.md`.
- Content (D12): `--num_epochs` defaults to `None`. `parse_args` raises a clear error when neither `--num_epochs`
  nor `--config_file` is given. The caller reads `num_of_epochs` from the file with
  `ModelTrainingManagerConfig.load_from_yaml` (fixed in stage 2). A CLI value overrides the file.
- Tests: `parse_args` on three hand-written argument lists: config only, epochs only, neither (error text).
- Review focus: the help text; the override order is documented.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 4: dataset fixes

- Files: `datasets/DataloaderIndex.py`, `datasets/DatasetClasses.py` (PIL path at lines 917 and 1008, the worktree's
  print text), `tests/datasets/` (one DataloaderIndex test, one PIL test), `doc/datasets.md:97` (remove the note).
- Content: validation size is the remainder after the training size (D11): 10 samples at 0.8 give 8/2; same for the
  three-way split. PIL backend works without `convert_rgb_to_grayscale=True`.
- Tests: split sizes for 10 samples (8/2) and for a three-way split with hand-computed sizes; same `split_seed`
  gives the same indices twice. PIL: a 4x4 PNG in `tmp_path` loads with the expected pixel values. Write the
  failing test first.
- Review focus: split sizes change for some dataset sizes (state it in the message); seed reproducibility.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 5: ONNX fixes

- Files: `api/onnx/ModelHandlerONNx.py`, `api/onnx/OnnxRuntimeApi.py`, `api/onnx/__init__.py`, `api/__init__.py`
  (lazy map for `OnnxOpsetMismatchError`, `SessionProviderInfo`), `programs/profile_and_export_model.py`,
  `tests/api/onnx/test_ModelHandlerONNx.py` (+7), `test_OnnxRuntimeApi.py` (+1), `doc/runtime_export.md` (sections
  "Requested opset" and "ONNX Runtime providers"; remove the note at lines 165-166).
- Content: port the worktree changes. A reused handler validates the new file. Fix (c): skip `.eval()` for modules
  from `torch.export.load(...).module()`; add a test on a tiny exported program.
- Test fixes (line numbers of the worktree test files): remove the default assertion at
  `test_ModelHandlerONNx.py:388`; replace the comprehension copy at
  `test_OnnxRuntimeApi.py:260-269` with literal expected providers for a CPU session; make the CUDA provider test
  at `:224` CPU-only or mark it `gpu`.
- Merge with export commit B: both edit `doc/runtime_export.md`. Rebuild the edit on the base that holds B.
- Review focus: the profile program now uses the legacy exporter at opset 11 by default; an opset mismatch raises
  and never falls back; no new mypy errors in the two files (14 existed before).
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 6: 2D blocks, strict-support sampling, FiLM

- Files: `model_building/convolutional_blocks2d.py` (580), `sampling2d.py` (707), `conditioning.py` (100),
  `model_building/__init__.py` (HEAD pattern plus 11 names, as in the trial tree), `tests/model_building/
  test_convolutional_blocks2d.py`, `test_sampling2d.py`, a FiLM test (moved from `test_training_engine.py:248`),
  `doc/model_building.md` (new section), `doc/runtime_export.md` ("Qualified ONNX profiles").
- Fixes: remove 3 stale `type: ignore` in `conditioning.py:32-34`; drop the copied eligibility expression at
  `test_convolutional_blocks2d.py:611`; review `:134, :173, :371, :662, :729`; move module-level `onnxruntime`
  imports behind `importorskip`; split the 857-line test file per block if it stays over 600 lines. In the FiLM
  test, drop the identity-init and state-dict-key assertions; keep the gradient and broadcast checks.
- Review focus: validity masks and coordinate conventions (`align_corners=False`, half-pixel); all-output ONNX
  parity at the requested opset; PEP 8 names per stage 1.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 7: template network fixes

- Files: `model_building/modelBuildingBlocks.py`, tests in `tests/model_building/`, `doc/model_building.md`
  ("Limitations": remove the two TemplateConvNet2d lines).
- Content: TemplateConvNet2d passes padding and dilation, honors `regularizer_type`, and sizes the Linear layer from
  the real flattened features. TemplateFullyConnectedNet concatenates the skip input on the feature dimension (D7),
  with a clear error when the input layer size does not match.
- Tests: output shape for a hand-computed padding/dilation case; the case `linear_input_layer_size=16`, last
  channels 8 now builds and runs; the skip input changes the feature count, not the batch size.
- Review focus: saved models of these classes change shape when the options were set. MLGears uses
  TemplateConvNet2d in `centroid_range_experiments.py` and its tests; list that in the message.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 8: engine specification and prototype (no commit)

Goal: freeze the target API and file formats before any engine commit, and prove them with working code.

- [ ] 8a. Specification: every public name with its signature; the module layout of
  3.1; the sidecar JSON schema; the `resume.pt` keys; the event kinds of `events.jsonl`; the stage digest fields;
  the exact text of the common error messages; the renames and removals of 3.4; the guide skeleton with each example
  program written against the specification.
- [ ] The specification also covers these points of the July 2026 training manager review:
  - The event kinds of `events.jsonl` tell apart a finished plan, an early stop, a `stop_when` stop, an interrupt and
    an error (review section 5.9).
  - The manifest and the journal record no environment values, secrets or sample values (sections 5.15 and 14).
- [ ] Design review of the specification (API, generality across tasks, user errors). Owner approves.
- [ ] 8b. Prototype in a separate branch: stages 9 to 14 implemented in one pass, starting
  from the trial engine code, with the new topic test files of section 5. Style is not reviewed yet.
- [ ] The prototype passes: the plain-loop oracle tests kept from today; the new known-answer tests of stages 9 to
  12; the rewritten probe scripts (p01 shortest program; p02 every F5 row gives a clear message or works; p06 MEAN
  accumulation update ratio 1.00 and reload after a class move).
- [ ] Overhead probe (rewritten p04): per-epoch runner overhead against a plain loop. Today 48 ms (tiny model) and
  720 ms (21 M parameters). Target: under 10 ms for the tiny model without improvement, and no per-epoch state copy.
- [ ] QAT check: the QAT code of stage 16 can be wired with the prototype (`transform`, `on_epoch_start`,
  `ModelMetadata.extra`). Fix the specification if not.
- [ ] Line counts against 3.1. Over by more than 30 %: reassess with the owner.
- Stages 9 to 14 then cut the prototype into commits. Each cut gets the readability pass and both review passes.
- Review focus: the specification covers the decisions of section 7; the formats carry a `format_version`; nothing
  in the formats depends on module paths or class names.
- [ ] Gate: checks 2.3 and consistency gate 2.4, with the API of every later stage re-checked against the prototype.

### Stage 9: engine core

Goal: the plain engine with the simpler interface, built-in task and mode policy, and correct accumulation for
scalar losses.

API sketch:

```python
class Task(Protocol[BatchContraT, StateT]):
    def step(self, model: nn.Module, batch: BatchContraT, state: StateT | None = None) -> StepResult[StateT]: ...


@dataclass(frozen=True)
class LossTerm:
    """Sum of a loss over `count` elements. The engine divides pooled totals by pooled counts."""

    name: str
    total: Tensor
    count: float | Tensor  # not differentiated
    coefficient: float = 1.0

    @classmethod
    def from_mean(cls, name: str, mean: Tensor, count: float, coefficient: float = 1.0) -> "LossTerm":
        return cls(name, mean * count, count, coefficient)


class ScalarAccumulation(Enum):
    MEAN = "mean"  # default: each microbatch objective divided by its group size, backward right away
    SUM = "sum"


@dataclass(frozen=True)
class EngineConfig:
    device: str | torch.device | None = None  # None: the device of the model parameters
    move_batch: bool = True                   # Q4: move tensors of the batch to the device
    accumulation_steps: int = 1
    scalar_accumulation: ScalarAccumulation = ScalarAccumulation.MEAN
    temporal_mode: TemporalMode = TemporalMode.ORDINARY
    tbptt_chunks: int = 1
    amp: bool = False
    amp_dtype: torch.dtype = torch.float16
    max_grad_norm: float | None = None
    # objective_window_batches, incomplete_window_policy, accumulation_strategy,
    # evaluation_grad_enabled, allow_empty_phase, max_pending_windows, max_chunks_per_window: unchanged


class TrainingEngine(Generic[BatchT, StateT]):
    def __init__(
        self,
        model: nn.Module,
        task: Task[BatchT, StateT],
        *,
        optimizer: torch.optim.Optimizer | None = None,  # None: evaluate only
        config: EngineConfig | None = None,
        metrics: MetricAccumulator[StateT] | None = None,
        validation_metrics: MetricAccumulator[StateT] | None = None,
        mode_policy: ModePolicy | None = None,
        update_policy: UpdatePolicy | None = None,
        auxiliary_modules: Mapping[str, nn.Module] | None = None,
        after_update: Callable[[int], None] | None = None,
    ) -> None: ...

    def train_epoch(self, loader: Iterable[BatchT], *, max_batches: int | None = None) -> EpochResult: ...
    def evaluate(self, loader: Iterable[BatchT], *, max_batches: int | None = None) -> EpochResult: ...


class SupervisedTask:
    """Call model(batch[0]) and compare with batch[1] using a loss that returns a mean."""

    def __init__(self, loss_fn: Callable[[Tensor, Tensor], Tensor]) -> None: ...
    def step(self, model: nn.Module, batch: Sequence[Tensor], state: None = None) -> StepResult[None]: ...


class FrozenNormModePolicy:
    """Keep BatchNorm layers whose parameters are all frozen in eval mode while training."""

    def __init__(self, patterns: tuple[str, ...] = ()) -> None: ...  # extra layer names, e.g. affine=False layers
    def set_mode(self, model: nn.Module, training: bool) -> None: ...


def move_tensor_tree(value: T, device: torch.device | str, *, non_blocking: bool = False) -> T:
    """Move tensors inside Mapping, list, tuple, NamedTuple and dataclass values; keep other objects."""
```

Shortest program after this stage:

```python
model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
engine = TrainingEngine(model, SupervisedTask(nn.functional.cross_entropy),
                        optimizer=torch.optim.Adam(model.parameters(), lr=1e-2))
for _ in range(3):
    print(engine.train_epoch(train).loss, engine.evaluate(valid).loss)
```

- Files: `contracts.py`, `engine.py`, `objectives.py` (plus `LinearSchedule`, moved from `stages.py`), `updates.py`,
  `phase.py`, `state.py`, `errors.py`, `input_known.py`, `modes.py`, `tasks.py` (new), `data.py`, `policies.py`,
  `sources.py`, `training/__init__.py` (names of this stage only), `optimization/__init__.py` (HEAD lazy pattern
  plus the basic names of this stage), `examples/example_TrainingEngine.py`.
- Clear errors (F5): `step` returns a tensor or a dict: `TypeError` that says to return `StepResult(objective=loss)`;
  a task without a callable `step`: `TypeError` at construction; an optimizer passed where the task goes: `TypeError`
  that names the argument order; `train_epoch` without an optimizer: `RuntimeError` that says how to pass one; after
  a failed phase, the message says that a new `TrainingEngine` on the same model and optimizer continues (F9: the
  strict rule stays for resume state).
- Keep `errors.py`'s fallback for Python 3.10 (no `add_note`). Fix the guide claim (F26).
- Removed (about 110 lines): `REQUIRE_SINGLE` and its error path; `ReplayCapability`, `ExactReplaySource` and the
  exact-replay checks in `sources.py` (Q2); the device-three-times checks. Added (about 230): MEAN with per-microbatch
  backward in ordinary mode (the group size is known from the loader length or `max_batches`), optional optimizer,
  device from the model, batch moves, `FrozenNormModePolicy`, `SupervisedTask`, `from_mean`, return-type checks,
  `validation_metrics`.
- Tests, topic files `test_training_engine.py` and `test_training_sources.py` (dispositions in section 5).
  - Kept: the plain-loop oracle tests (masked accumulation and tail, independent masses, prediction-dependent ratio,
    temporal graph lifetime, BPTT against TBPTT, native task families, precount path, AMP clip per group,
    poisoned gradient group, scheduled coefficients, TBPTT scalar sum, cross-time objective before detach).
  - Merged: validation isolation (five tests into one parametrized test); incomplete-window handling (five into
    one); common construction errors (four into one); FIFO and request-source cursor tests.
  - Added, with known answers:
    - 4 batches of 2 with `accumulation_steps=4` and MEAN give the same SGD update as one batch of 8 (weights
      `allclose`; update ratio 1.00, where SUM gives 4.00).
    - One epoch of `SupervisedTask(mse_loss)` equals a plain PyTorch loop (weights `allclose`).
    - `LossTerm.from_mean` with means 1.0 (count 1) and 4.0 (count 3) gives an epoch loss of 3.25.
    - `FrozenNormModePolicy`: the frozen BatchNorm keeps its running mean; the trainable one changes.
    - `move_tensor_tree` to the `meta` device moves every tensor in a dict, `OrderedDict`, `NamedTuple`, dataclass,
      list and tuple, and returns strings and integers unchanged.
    - `evaluate` without an optimizer returns the same loss as with one.
  - One subprocess test: importing `pyTorchAutoForge.optimization.training` loads no mlflow, tensorboard, onnx or
    legacy trainer module.
- Docs: `doc/training_engine.md` rewritten in the style of `doc/runtime_export.md`: intro; "Example" (the program
  above, with its output); "Tasks and step results"; "Losses and accumulation"; "The training engine"
  (`EngineConfig` table); "Temporal training"; "Metrics and train/eval modes"; "Limits" (one optimizer, no repeated
  forward, `LossTerm` accumulation keeps graphs, Python 3.10). Row and toctree entry in `doc/user_guide.md`.
- Review focus (two passes): pooled reduction `coefficient * sum(total) / sum(count)`; MEAN divisor for the
  tail group; per-microbatch backward with AMP and `UpdatePolicy.contribute`; dropped incomplete windows; TBPTT detach
  points; batch moves leave non-tensor objects alone; the error messages name the fix; no PTAF import at module
  level.
- [ ] Gate: checks 2.3 and consistency gate 2.4.
- [ ] Stages 10 to 16 need nothing else from the engine (diff against the prototype).

### Stage 10: model files

Goal: save and load trained weights with only a module, and write the sidecar that the export loader reads.

API sketch:

```python
@dataclass(frozen=True)
class ModelFactory:
    target: str  # "package.module:function", returns an nn.Module
    kwargs: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str                    # torch dtype name, e.g. "float32"
    shape: tuple[int | str, ...]  # a string marks a dynamic axis, e.g. ("batch", 3, 64, 64)


@dataclass(frozen=True)
class ModelMetadata:
    factory: ModelFactory | None = None
    inputs: tuple[TensorSpec, ...] = ()
    outputs: tuple[str, ...] = ()
    preprocessing: Mapping[str, JsonValue] = field(default_factory=dict)
    extra: Mapping[str, JsonValue] = field(default_factory=dict)     # e.g. {"qat": backend.metadata()}
    training: Mapping[str, JsonValue] = field(default_factory=dict)  # written by the runner: stage, epoch, score


def save_model(path: str | Path, model: nn.Module, *, metadata: ModelMetadata | None = None) -> Path:
    """Write model.state_dict() to `path` (.pth) and the sidecar to `path + ".json"`, both atomically."""


def load_model(path: str | Path, model: nn.Module, *, strict: bool = True,
               map_location: str | torch.device = "cpu") -> nn.Module:
    """Load with torch.load(weights_only=True). Compare names, shapes and dtypes, not class paths."""


def read_model_metadata(path: str | Path) -> ModelMetadata: ...
```

Sidecar `model.pth.json`:

```json
{
  "format": "ptaf-model", "format_version": 1,
  "weights_file": "model.pth", "weights_sha256": "…",
  "factory": {"target": "my_project.models:build_net", "kwargs": {"width": 32}},
  "inputs": [{"name": "image", "dtype": "float32", "shape": ["batch", 3, 64, 64]}],
  "outputs": ["logits"],
  "preprocessing": {}, "extra": {},
  "training": {"stage": "finetune", "epoch": 17, "score": 0.123, "score_name": "validation_loss"},
  "modules": [["", "my_project.models.Net"]],
  "torch_version": "2.7.1", "ptaf_version": "0.7.0"
}
```

- Files: `model_files.py` (new, replaces `artifacts.py` and the file parts of `identity.py`), `__init__.py`,
  `examples/example_TrainingEngine.py` (adds save and reload).
- `load_model` never imports the factory named in the sidecar. Only the export loader of stage 14 does, when the
  user names it on the command line (N2).
- `save_model` works at any time, also after an interrupted epoch (F9). The module class list is stored as
  information only (F18).
- Removed (about 230 lines): `ArtifactKind`, `ReconstructionMode`, `CheckpointFidelity`, `ModelFileFormat`,
  `ReconstructionRecipe`, `CheckpointLoadResult`, `save_checkpoint` and `load_checkpoint` on an engine, the
  `module_graph` comparison, `weights_only=False` reads.
- Tests, `test_model_files.py`:
  - Kept and rewritten: "parameters and buffers restored into a fresh model" (from `model_artifacts`).
  - Dropped: every engine-state and recipe-mismatch test of `model_artifacts` (section 5).
  - Added: round trip gives equal outputs on a fixed input; `torch.load(path, weights_only=True)` returns the state
    dict; the same class defined in another module loads; a shape mismatch error names the key and both shapes; a
    sidecar whose `weights_sha256` differs is refused with both file names; metadata round trip returns an equal
    `ModelMetadata`.
- Docs: guide section "Save and load models" (sidecar fields table, trust note). One row in the table of
  `doc/runtime_export.md` that points to `save_model` and says how it differs from `SaveModel`.
- Review focus: atomic writes of both files and their order (weights first); sha256 check; JSON values only
  (enums written as strings); error texts; no code import from file metadata.
- [ ] Gate: checks 2.3 and consistency gate 2.4.
- [ ] Check the sidecar against `ModelExportRequest` and `ModelExportBundle` (stage 14) and against
  the QAT metadata (stage 16).

### Stage 11: stages and runner

Goal: one call that runs a plan, returns the result, writes the best model during the run, and reports progress.

API sketch:

```python
class StartFrom(Enum):
    LAST = "last"  # continue with the weights at the end of the previous stage
    BEST = "best"  # load the best weights of the previous stage (Q3)


class RunDirPolicy(Enum):
    ERROR = "error"            # the message names NEW_SUBDIR and resume
    NEW_SUBDIR = "new_subdir"  # create run_dir/<YYYYmmdd-HHMMSS>


@dataclass(frozen=True)
class TrainingStage:
    name: str  # also used in file names: letters, digits, "_", "-", "."
    epochs: int
    optimizer: Callable[[nn.Module], torch.optim.Optimizer] | None = None  # required in the first stage
    scheduler: Callable[[torch.optim.Optimizer], Scheduler] | None = None
    scheduler_cadence: SchedulerCadence = SchedulerCadence.EPOCH
    trainable_patterns: tuple[str, ...] | None = None  # a change needs a new optimizer
    start_from: StartFrom = StartFrom.LAST
    transform: Callable[[nn.Module], nn.Module] | None = None  # no deep copy
    config: EngineConfig | None = None
    max_batches: int | None = None
    validation_max_batches: int | None = None
    selection_score: Callable[[EpochResult, EpochResult | None], float | None] | None = None
    minimize: bool = True
    early_stopping_patience: int | None = None
    stop_when: Callable[[StopContext], bool] | None = None
    mode_policy: ModePolicy | None = None
    on_epoch_start: Callable[[StageProgress], None] | None = None
    on_validation_start: Callable[[StageProgress], None] | None = None
    worker_policy_delivery: EpochPolicyDelivery = EpochPolicyDelivery.NONE
    contract_id: str | None = None


@dataclass(frozen=True)
class TrainingPlan:
    stages: tuple[TrainingStage, ...]
    contract_id: str | None = None


@dataclass(frozen=True)
class CheckpointConfig:
    save_best_model: bool = True  # best_<stage>.pth, replaced when the score improves
    # stage 12 adds: save_resume_state, resume_every_epochs, keep_resume_history


@dataclass(frozen=True)
class EpochRecord:
    stage_name: str
    stage_epoch: int
    global_epoch: int
    train: EpochResult
    validation: EpochResult | None
    learning_rates: tuple[float, ...]
    score: float | None
    improved: bool
    seconds: float


@dataclass(frozen=True)
class RunResult:
    history: tuple[EpochRecord, ...]
    status: RunStatus
    best_score: float | None
    best_epoch: int | None  # global epoch
    best_stage: str | None
    model_path: Path        # run_dir / "model.pth"
    run_dir: Path
    model: nn.Module        # holds the selected weights after run()


class TrainingCallback(Protocol):  # a callback implements any subset of these
    def on_run_start(self, runner: TrainingPlanRunner) -> None: ...
    def on_stage_start(self, runner: TrainingPlanRunner, stage: TrainingStage) -> None: ...
    def on_epoch_end(self, runner: TrainingPlanRunner, record: EpochRecord) -> None: ...
    def on_run_end(self, runner: TrainingPlanRunner, status: RunStatus, error: BaseException | None) -> None: ...


class TrainingPlanRunner(Generic[BatchT, StateT]):
    def __init__(
        self,
        model: nn.Module,
        task: Task[BatchT, StateT],
        plan: TrainingPlan | Sequence[TrainingStage],
        *,
        run_dir: str | Path,
        config: EngineConfig | None = None,
        checkpoints: CheckpointConfig = CheckpointConfig(),
        callbacks: Sequence[TrainingCallback] = (),
        progress: bool = True,  # ConsoleProgress
        model_metadata: ModelMetadata | None = None,
        manifest: Mapping[str, JsonValue] | None = None,
        on_existing: RunDirPolicy = RunDirPolicy.ERROR,
        # passed to the engine unchanged:
        metrics: MetricAccumulator[StateT] | None = None,
        validation_metrics: MetricAccumulator[StateT] | None = None,
        update_policy: UpdatePolicy | None = None,
        auxiliary_modules: Mapping[str, nn.Module] | None = None,
    ) -> None: ...

    @property
    def engine(self) -> TrainingEngine[BatchT, StateT]: ...

    def run(self, train: Loader[BatchT], validation: Loader[BatchT] | None = None) -> RunResult: ...
    # Loader = Iterable[BatchT] | Callable[[StageProgress], Iterable[BatchT]]
```

Two-stage program after this stage:

```python
plan = TrainingPlan((
    TrainingStage("decoder", epochs=10, trainable_patterns=("decode_head.*",),
                  optimizer=lambda m: torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], 1e-3),
                  mode_policy=FrozenNormModePolicy()),
    TrainingStage("finetune", epochs=20, trainable_patterns=("*",), start_from=StartFrom.BEST,
                  optimizer=lambda m: torch.optim.AdamW(m.parameters(), 1e-5)),
))
result = TrainingPlanRunner(model, SupervisedTask(loss_fn), plan, run_dir="runs/seg").run(train, valid)
print(result.best_stage, result.best_epoch, result.best_score)
restored = load_model(result.model_path, build_net())
```

- Files: `stages.py`, `runner.py` (new), `callbacks.py` (new: protocol, `RunStatus`, journal, `ConsoleProgress`),
  `__init__.py`, `optimization/__init__.py`, `examples/example_TrainingPlan.py`.
- Behavior:
  - The runner builds the engine. A new engine is built only when a stage changes the optimizer or the config.
  - The runner keeps a CPU copy of the best weights of the model and of the auxiliary modules. `best_<stage>.pth` is
    written from it. `StartFrom.BEST` loads it; data order, RNG, task state and registered components continue
    (Q3).
  - At the end, `run()` loads the selected weights into the current model and returns it in `RunResult.model`.
    Without a transform, that is the object the caller passed.
  - A transform receives the live model, not a deep copy. A transform can also load start weights
    (`transform=lambda m: load_model(path, m)`), which replaces `warm_start`.
  - Default score: validation loss when a validation loader is given, else training loss, unless `selection_score`
    is set.
  - The epoch loop is split into methods: prepare stage, one epoch, select, finish. One `isolated_evaluation` level.
  - The epoch-callback check that callbacks do not change the graph, trainability or optimizer membership stays.
  - Callbacks: exceptions propagate. During error handling, a failing `on_run_end` is attached as a note to the
    primary error. The runner rejects public methods named `on_*` that are not hooks, so a misspelled hook name fails.
  - The journal is always on (Q10). The console prints one line per epoch: stage, epoch, losses, score, a `*` on
    improvement, learning rate, seconds.
  - Stage digest from the declared plain fields plus `contract_id`; callables count only as set or not set (F13).
    Used in `manifest.json` here, checked on resume in stage 12.
  - When `trainable_patterns` freezes every parameter of a BatchNorm layer and no mode policy is set, warn once with
    the layer names and the fix (Q8).
  - At each stage start, the console prints one line and the journal records one event with the stage name,
    `start_from`, the trainable patterns and whether the optimizer was rebuilt (July 2026 training manager review,
    sections 5.3 and 10.2).
- Removed (about 1,190 lines): the private snapshot folder and pruning (~150); save-then-load at stage start (~60);
  transition keys and digests (~120); selected loading and the plan fork in `run` (~120); `warm_start*`,
  `state_policy`, `reset_*`, `carry_scheduler` (~90); the double isolation (~20); `ObserverGroup` status
  reconciliation, `MLflowObserver`, `TensorBoardObserver` (~260); `ComponentRole` and the forward-progress capture
  (~90); source hashing of callables (~150); the recovery parts of `stages.py` move to stage 12 (~130).
- Tests, `test_training_runner.py`:
  - Kept: plateau scheduler and patience against an independent LR and parameter oracle; per-update scheduler and LR
    stop; two-stage freeze (its resume part moves to stage 12); final file is best or last; selection without a
    score; unavailable selection keeps patience; epoch policies delivered to workers (camera fixture, two-worker
    prefetch as `slow`); `Subset` must forward the receiver; callbacks that change trainability fail before the loader.
  - Rewritten: BEST transition. Oracle: a plain loop that loads the best weights at the stage boundary and keeps the
    same loader and RNG. Weights after stage 2 are `allclose`.
  - Added, with known answers:
    - Scripted scores `[3.0, 1.0, 2.0]` give `best_epoch == 2`, `best_score == 1.0`. `RunResult.model` and
      `model.pth` equal the weights a callback recorded at epoch 2.
    - A callback raises `KeyboardInterrupt` at epoch 3 of 5: the stage's `best_<stage>.pth` holds the best weights so far,
      `events.jsonl` ends with status interrupted, `on_run_end` gets `INTERRUPTED` once.
    - Console output of a run with a task that returns the constant loss 1.5 equals the expected lines.
    - An existing run directory raises with a message that names `NEW_SUBDIR` and resume; `NEW_SUBDIR` runs in a new
      sub-directory.
    - A loader and a loader factory give the same weights.
    - A misspelled hook (`on_epoch_ned`) raises `TypeError` that lists the hooks.
- Docs: guide sections "Stages and the runner" (stage fields table, run directory files table), "Results and the best
  model", "Callbacks and progress", "Legacy trainer and the engine" (Q13: the legacy call next to
  `SupervisedTask` and the runner).
- Review focus (two passes): BEST semantics and the in-memory copy; scheduler cadence and plateau metric;
  early stopping; selection when validation is absent; file writes only on improvement and at the end; behavior
  on `KeyboardInterrupt` and on exceptions; the hook typo check; overhead probe numbers; the stage digest fields.
- [ ] Gate: checks 2.3 and consistency gate 2.4.
- [ ] Resume (stage 12) can restore everything the runner holds: progress counters, best
  copy, scheduler, scaler.

### Stage 12: resume

Goal: opt-in resume of an interrupted run, with one bounded set of files, loadable with `weights_only=True`.

API sketch:

```python
@dataclass(frozen=True)
class CheckpointConfig:
    save_best_model: bool = True
    save_resume_state: bool = False  # resume.pt, replaced atomically
    resume_every_epochs: int = 1
    keep_resume_history: int = 1     # older files kept as resume_e<epoch>.pt


class LoaderState:  # registered component for DataLoader sampler and generator state
    def __init__(self, loader: DataLoader[object], *, contract_id: str | None = None) -> None: ...


def load_training_state(path: str | Path, *, model: nn.Module | None = None,
                        optimizer: torch.optim.Optimizer | None = None,
                        scaler: torch.amp.GradScaler | None = None,
                        components: Mapping[str, Stateful] | None = None) -> None:
    """Load only the parts that are passed (Q2)."""


runner = TrainingPlanRunner(model, task, plan, run_dir="runs/seg",
                            checkpoints=CheckpointConfig(save_resume_state=True),
                            components={"train_loader": LoaderState(train)})
result = runner.run(train, valid, resume="runs/seg")  # a run directory or a resume.pt file
```

- `resume.pt` keys: `format`, `format_version`, `plan_digest`, `stage_digests`, `progress` (stage index, stage
  epoch, global epoch, optimizer steps, best score and epoch, bad epochs), `model`, `auxiliary_modules`,
  `optimizer`, `scaler`, `scheduler` (class name and state), `task` (if the task has `state_dict`), `components`,
  `rng` (Python, NumPy with the key array as a tensor, torch, CUDA), `best_state` (model and auxiliary modules).
  A registered component must return tensors and plain Python values; the error names the component otherwise.
- Resume into the same run directory continues it (journal appended). Resume into another directory records
  `resumed_from` in the manifest.
- Refusals name the field that differs: a changed declared stage field, plan or stage `contract_id`, validation
  present or absent, optimizer parameter groups. A changed optimizer factory with the same declared fields resumes;
  the guide says so and points to `contract_id`.
- Files: `checkpoints.py` (absorbs `recovery.py`), `runner.py` (`components`, `resume`), `stages.py` (digest check),
  `__init__.py`, `examples/example_TrainingPlan.py` (adds an interrupted and resumed run).
- Removed (about 780 lines in total, rough): `RecoverySelection`, `RecoveryProfile`, `RecoveryComponent`,
  `RecoveryParticipantRole`, `RecoveryDependencyProvider` (~260); EXACT_EPOCH checks (~80); prevalidation on deep
  copies (~50); duplicate validation paths (~120); fidelity reporting (~40); ordering of transition files in
  `find_resume_checkpoint` (~40); plan fork (~60); snapshot code that only served the private folder (~130).
- Tests, `test_training_resume.py` and `test_training_resume_slow.py`:
  - Kept: train, validate, resume with RNG, loader and optimizer (from `boundaries`); source budget, policy and
    scheduler restored on resume; resume after a failed phase is refused and gradients are cleared; a model file
    passed as `resume` gives a clear error; resume works when the resumed run does not save resume state.
  - Slow, kept: fresh-process resume (two tests); multi-worker multi-stage recovery; CUDA AMP (`gpu`, `slow`).
  - Rewritten: the stage-fault matrix becomes one parametrized test over interruption points.
  - Added, with known answers:
    - Interrupt at epoch 2 of stage 1, at the stage boundary, and in stage 2 during validation; resume. Final
      weights, optimizer state and `RunResult.history` losses equal the uninterrupted run (shuffled `DataLoader`,
      `LoaderState`, Adam, StepLR, one registered counter).
    - `torch.load("resume.pt", weights_only=True)` succeeds.
    - `keep_resume_history=2` leaves exactly `resume.pt` and one `resume_e<n>.pt`.
    - Changed `epochs` is refused with a message that names `epochs`; changed `contract_id` is refused.
    - `load_training_state(path, optimizer=opt)` restores Adam moments equal to the saved ones and leaves the model
      unchanged.
- Docs: guide section "Resume a run" (what must stay the same, `contract_id`, file sizes: model plus best copy plus
  optimizer state).
- Review focus (two passes): bitwise or `allclose` equality of resumed runs; RNG order (restore streams last);
  atomic replace and history rotation; `weights_only=True` for every file; the refusal messages; what happens when
  the process dies during rotation.
- [ ] Gate: checks 2.3 and consistency gate 2.4.
- [ ] The four rewritten probe scripts pass, and keep passing in every later stage.

### Stage 13: run-logger callback and frozen-state audit

Goal: log runs through PTAF's existing run loggers, and keep the frozen-state audit as a callback.

API sketch:

```python
class RunLogger(Protocol):  # matches MlflowRunLogger, TensorBoardRunLogger, CompositeRunLogger
    def log_run_params(self, params_dict: Mapping[str, Any]) -> None: ...
    def log_epoch_data(self, epoch_num: int, train_metrics: Mapping[str, float],
                       valid_metrics: Mapping[str, float] | None = None,
                       current_lr: float | None = None, best_valid_loss: float | None = None) -> None: ...
    def mark_run_finished(self) -> None: ...
    def mark_run_failed(self) -> None: ...
    def mark_run_killed(self) -> None: ...


class RunLoggerCallback:
    def __init__(self, run_logger: RunLogger, *, params: Mapping[str, object] | None = None,
                 raise_errors: bool = False) -> None: ...  # backend errors warn once unless raise_errors


class FrozenStateAudit:  # callback; same checks as today, one fingerprint format
    ...


def state_fingerprint(value: object) -> str: ...
```

- Files: `callbacks.py` (adds `RunLoggerCallback`), `verification.py` (audit only), `state_fingerprints.py` merged
  into it, `tests/optimization/training_helpers.py` (the recovery comparison helpers, Q12), `__init__.py`.
- `RunLoggerCallback` does not import `pyTorchAutoForge.monitoring`; it calls the logger it is given. Types come
  from `TYPE_CHECKING` only.
- Removed (about 400 lines from the library): `compare_recovery`, `RecoveryAttempt*`, `TrainingInterruption`,
  `interrupt_at_epoch` (to test helpers, about 120 lines there); the second fingerprint format; the "receipt"
  records.
- Tests, `test_training_logging.py`:
  - Kept and rewritten: frozen-state audit on a staged run with BatchNorm and baseline controls; real MLflow and
    TensorBoard logging (`importorskip`; MLflow file store in `tmp_path`); failed and interrupted runs are marked
    failed and killed.
  - Kept: functional optimizer RNG state detects real updates.
  - Dropped: frozen goldens and historical wrappers; observer failure isolation; terminal-state correction.
  - Added: a recording fake logger gets `log_run_params` once, `log_epoch_data` per epoch with the learning rate and
    best validation loss of `RunResult.history`, then `mark_run_finished`. A failing run calls `mark_run_failed`;
    `KeyboardInterrupt` calls `mark_run_killed`.
- Docs: guide section "Log to MLflow and TensorBoard" and a short "Frozen-state audit"; a link from
  `doc/training_monitoring.md`.
- Review focus: mapping of `EpochRecord` to the logger arguments; status mapping; warn-once behavior; no heavy import.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 14: generic export loader

Goal: `ptaf model export-onnx` exports a model file written by the engine, through the factory in its sidecar.

API sketch and command:

```python
def load_export_bundle(request: ModelExportRequest) -> ModelExportBundle:
    """Build the model from the sidecar factory, load the weights, and make zero samples from request.input_specs."""
```

```bash
ptaf model export-onnx --checkpoint runs/seg/model.pth --output seg.onnx \
    --input image:float32:1,3,64,64 --output-name logits \
    --loader pyTorchAutoForge.optimization.training.model_files:load_export_bundle
```

- Behavior: input and output names must equal the sidecar's when the sidecar lists them; string dimensions in the
  sidecar shapes become `dynamic_axes`; a sidecar without `factory` gives an error that says to save with
  `ModelMetadata(factory=...)` or to write a loader. The export API types are imported inside the function.
- Files: `model_files.py` (about 80 lines), `test_training_export.py`, guide section "Export to ONNX", a paragraph in
  `doc/runtime_export.md` next to the CLI section.
- Depends on export commits A and B being on the base (N6). If they are not, this stage waits; stages 15 to 19 do
  not depend on it.
- Tests (`export` marker): train a tiny model with the runner and `ModelMetadata(factory=<test module function>,
  inputs=..., outputs=...)`, export with `Export_model_to_onnx`, compare ONNX Runtime output with the torch output;
  a sidecar without factory gives the error text.
- Review focus: the trust note (the sidecar names code that is imported); agreement with `_Validate_bundle`;
  dynamic axes.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 15: QAT part 1 (quantizers, residuals, range monitor)

- Files: `pyTorchAutoForge/quantization/__init__.py` (lazy, `Install_lazy_exports`), `quantizers.py` (from
  `qat_quantizers.py`, 329), `residuals.py` (from `qat_residuals.py`, 208), `range_monitor.py` (from
  `quantization_diagnostics.py`, 481); top-level subpackage list; tests in `tests/quantization/`.
- Content: move with PEP 8 names unchanged; remove the 3 stale `type: ignore` in the quantizers; plain wording. The
  `pickle.dumps` RNG comparison (`quantization_diagnostics.py:391`) is replaced by a direct comparison of the state
  tuples; list it in the message as a behavior-neutral change, proven by the existing tests.
- Tests: `test_qat_quantizers.py` (from `qat_scales`, `qat_epsilon`), `test_quantization_range_monitor.py` (from
  `quantization_diagnostics`). Replace the formula copies (`qat_scales:94-139, 302-307`) with
  `torch._fake_quantize_learnable_per_tensor_affine` and per-channel as the independent LSQ gradient oracle and
  hand-derived literals for the floor. Collapse the malformed-state tests (6 into 1 parametrized). Drop the
  default-value checks (`qat_epsilon:416`).
- Proof: unchanged functions are shown equal by the syntax-tree script with the rename map of the import paths.
- Review focus: signed symmetric constraints; learned step gradients against the torch oracle; tie handling and
  channel axes in the monitor; the monitor stays read-only.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 16: QAT part 2 (preparation, schedule, export, cache sync)

- Files: `quantization/config.py`, `preparation.py`, `export.py`, `schedule.py` (split of `qat.py`, 1,026),
  `diagnostics.py` (from `qat_diagnostics.py`, 62), `__init__.py`, `doc/qat.md` (rewrite), a row in
  `doc/user_guide.md`, `examples/example_QAT.py`.
- Wiring with the new engine: `TrainingStage(transform=backend.prepare_for_training, on_epoch_start=schedule.apply,
  mode_policy=QATModePolicy(...))`; `save_model(..., metadata=ModelMetadata(extra={"qat": backend.metadata()}))`.
- Unchanged on purpose: the ONNX metadata key `pyTorchAutoForge.qat`, the backend id `torch_ao_eager_qdq_v7` and the
  schema versions. The deploy worktree reads them.
- Remove the 7 stale `type: ignore` in `qat.py`.
- Tests: `test_qat_preparation.py` (from `qat`, `qat_preparation`, `qat_affine`, `qat_residuals`),
  `test_qat_cache_sync.py` (from `qat_diagnostics`). Replace the folded-bias formula copy
  (`qat_diagnostics:160-174`) with literals derived by hand for a 1x1 conv. Collapse about 10 strict-reload tests and
  6 ONNX Runtime parity tests. `importorskip("torchvision")` at `qat_residuals:94, 125`. Mark ORT tests `export`.
- Docs: `doc/qat.md` in the guide style: intro, CPU example that prepares, trains one epoch, exports Q/DQ and
  compares ONNX Runtime with torch; sections on bias policy, learned steps, range monitor; "Open items": strict
  reference parity and task quality are not accepted yet.
- Review focus: signed INT8 Q/DQ export; INT32 bias limits; calibration guard before first use; folding at export;
  strict reload; the metadata keys are unchanged.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 17: large examples (per D2)

- Default (D2 = C): no commit of the three large examples. They stay in the worktree as the source for a port in
  their own repository. The tests that import them stay out: `tests/examples/*`, the fingerprint test that imports
  the examples, `scripts/check_monocular_depth.py`.
- PTAF ships the small scripts added in stages 9 to 16 (`examples/example_TrainingEngine.py`,
  `example_TrainingPlan.py`, `example_QAT.py`). One parametrized smoke test runs each in a subprocess on the CPU and
  checks one printed line. Budget: under 20 s together.
- If the owner chooses B: port `space_segmentation` (1,819 lines) and `motion_field` (2,343) to the new API, one
  commit each, per batches 12 and 13 of the first draft plan. Estimate: about half of each example's training and workflow
  code changes.
- [ ] Gate: checks 2.3 and consistency gate 2.4.
- [ ] Every example path is committed, or kept out with the reason.

### Stage 18: packaging and CI

- Files: `pyTorchAutoForge/py.typed` (N7); `pyproject.toml`: wheel force-include of `py.typed`, one `[tool.ruff]`
  section scoped to `optimization/training` and `quantization` (D10), the existing hatch excludes, markers only if
  a kept test needs one (D5); `doc/testing.md`.
- Dropped: the four `scripts/check_*.py`, `tests/typing/test_installed_training_api.py`,
  `test_training_distribution_contents.py`, the CI steps of the worktree (D4), all `ruff.toml` files.
- Tests: full default suite; the wheel content check by hand if `python -m build` is available (do not install it).
- Review focus: no ruff file in the wheel; `py.typed` effect on consumers' mypy.
- [ ] Gate: checks 2.3 and consistency gate 2.4.

### Stage 19: documentation closure

- Files: `README.md` (pointers in plain style), `doc/roadmap.md` (engine done; QAT open items), `doc/getting_started.md`
  (link), final pass on `doc/training_engine.md` and `doc/qat.md`.
- [ ] Strict docs build, 0 warnings. Every new page is under User guide in the navbar.
- [ ] A reviewer who did not write the engine runs the guide programs and the rewritten p02 mistakes probe
  as a new user, and reports any unclear message or step.
- [ ] Issue comment drafts for #5, #30 (stage 9), #9 (stage 6) and #7 (partly: local best and resume files, no MLflow
  artifact) for the owner to post after the push.
- [ ] Consumer migration note for the owners of the consumer branches: the table of section 6 with exact
  replacements.
- [ ] Final tree check: committed files equal the reviewed trees; full default and slow suites on the branch
  tip.

### Later (not in this stage)

`fit()` one-call function and `ptaf train --config` with `OptimizerConfig` and `from_dict` (Q11); a per-step callback
hook; accept a 0-dim tensor and a plain function as the task; automatic precount selection when the task has
`normalization_masses`; a protocol for custom checkpoint policies; an optimizer group helper; an Optuna pruning
callback; `DataloaderIndex` accepted by `run`; a `seed` argument; review of `max_pending_windows` and
`max_chunks_per_window`; a second engine mode for several optimizers or a repeated forward (F12); deprecation of the
legacy trainer (Q13).

From the July 2026 reviews and the old `TODO` file: metrics that declare a label, a unit and a display precision for
the console and the run loggers; a validate-only mode of `ptaf train` that checks the config and the run directory
before any data, device or logger setup; optional resource figures (GPU memory, time spent waiting for data); an
optional validation pass before the first epoch, to record a baseline score; stochastic weight averaging; K-fold
cross-validation runs.

## 5. Test disposition

Today: 22 engine test files, about 6,800 lines; 8 QAT test files, 2,162 lines. Target: 8 engine topic files of about
2,500 to 3,000 lines, and 4 QAT files of about 1,500 lines. "Merge" means the test becomes a case of a parametrized
test in the target file.

| Today (lines) | Target file (stage) | Disposition |
| --- | --- | --- |
| `test_training_engine.py` (277) | engine (9) | keep 6 oracle tests; source test to sources; FiLM test to stage 6 (drop key and init asserts); import test to one subprocess check |
| `test_training_native_tasks.py` (268) | engine (9), runner (11) | 4 task tests merge into "native task families"; loader-factory test to runner |
| `test_training_failure_policies.py` (293) | engine (9), sources (9) | keep 5; failed-restore test dropped (API removed); source-cursor test to sources |
| `test_training_revised_contracts.py` (370) | engine (9), runner (11) | incomplete-window tests merge (5 to 1); string-selector test dropped; worker policy tests to runner (spawn test `slow`) |
| `test_training_review_regressions.py` (540) | engine, sources (9), resume (12) | 3 identity-hashing tests dropped; FIFO tests to sources; metric-reset test dropped (duplicate); resume tests to stage 12 |
| `test_training_followup_review.py` (331) | engine (9), runner (11) | 2 source-hashing tests and the callback-identity test dropped; evaluation generator merge; selection test to runner |
| `test_training_stages.py` (341) | engine (9), runner (11), resume (12) | precount and AMP tests to engine; transition-file test and immutable-best test dropped; freeze test split runner/resume |
| `test_training_plan_policies.py` (204) | runner (11) | plateau oracle kept; warm-start and plan-fork tests dropped |
| `test_training_best_transitions.py` (394) | runner (11) | one test rewritten (plain-loop BEST oracle); 2 role tests dropped |
| `test_training_model_artifacts.py` (630) | model files (10), runner (11), resume (12) | 2 kept as model-file tests, 2 to runner, 1 to resume, 1 to `load_training_state`; 12 dropped (engine state, recipes, selected recovery, warm start, temporary snapshots) |
| `test_training_review_recovery.py` (183) | resume (12) | scheduler-on-resume merged into the main resume test; 2 dropped |
| `test_training_recovery_participants.py` (346) | resume (12) | one kept (resume without saving); EXACT_EPOCH, roles and replay protocol tests dropped |
| `test_training_review_completion.py` (586) | engine, sources (9), runner (11), resume (12) | 8 kept or merged; 10 dropped (private best storage, exact restore, selected scheduler, best authority); 1 `slow` |
| `test_training_boundaries.py` (425) | engine (9), resume (12), logging (13) | objective-window and resume tests kept; observer tests dropped; real logger and status tests rewritten |
| `test_training_camera_policy_integration.py` (230) | runner (11) | integration kept; fixture self-test dropped |
| `test_training_stage_faults.py` (183) | resume (12) | fault matrix rewritten as interruption points |
| `test_training_process_resume.py`, `test_training_slow_recovery.py`, `test_training_cuda_amp_slow.py` (709) | resume slow (12) | kept, adapted to the new API |
| `test_training_workflow_validation.py` (241) | logging (13) | audit kept; `compare_recovery` test dropped (helper moves to tests) |
| `test_training_state_fingerprints.py` (193) | logging (13) | RNG-detection test kept; golden and historical-wrapper test dropped |
| `test_training_distribution_contents.py` (49) | none | dropped with the scripts (D4) |
| QAT: `qat_scales`, `qat_epsilon` (690) | `tests/quantization/test_qat_quantizers.py` (15) | formula copies replaced by torch oracles; malformed-state tests collapsed |
| QAT: `quantization_diagnostics` (307) | `test_quantization_range_monitor.py` (15) | exception microtests collapsed |
| QAT: `qat`, `qat_preparation`, `qat_affine`, `qat_residuals` (921) | `test_qat_preparation.py` (16) | reload and ORT parity tests collapsed |
| QAT: `qat_diagnostics` (244) | `test_qat_cache_sync.py` (16) | folded-bias formula copy replaced by hand literals |

The new topic files are `test_training_engine.py`, `test_training_sources.py`, `test_model_files.py`,
`test_training_runner.py`, `test_training_resume.py`, `test_training_resume_slow.py`, `test_training_logging.py`,
`test_training_export.py`, plus the example smoke test.

## 6. Consumers outside the worktree

Three consumers use the engine, each on a branch of its own repository. No other repository (MLGears, the main
checkouts of `ml-based-centroiding` and `torchAutoForge-deploy`, neuralcob) imports the engine.

| Consumer | Files using the engine | Names used | Change after the rework | Guide note enough? |
| --- | --- | --- | --- | --- |
| Frame: training-engine worktree of `ml-based-centroiding` (`feature/ptaf-training-engine`, 51 dirty entries) | 16 source files: `training/{adapter, metrics, online_rendering, online_stages, supervised, quantization, quantization_diagnostics}.py`, `utils/{training_config, training_config_cli, recovery_config}.py`, `models/factory.py`, `experiments/a08_r3_runner.py`, 4 scripts; 8 test files | `TrainingEngine`, `EngineConfig`, `TrainingPlanRunner`, `TrainingPlan`, `TrainingStage`, `StopContext`, `StageProgress`, `LossTerm`, `StepResult`, `ModelMetadata`, `ReconstructionRecipe`, `ModelFileFormat`, `RecoverySelection`, `RecoveryProfile`, `RecoveryComponent`, `load_checkpoint`, `save_checkpoint`, `save/load_recovery_checkpoint`, `LoaderState`, `Stateful`, `RequestSource`, `SampleRequest`, `ReplayCapability`, `EpochPolicy`, `EpochPolicyDelivery`, observers, `modes.isolated_evaluation`, all QAT names | Engine and runner construction (N3, new runner arguments, `TrainingPlan(stages, contract_id=...)`); `run(train, valid, resume=...)`; observers to `RunLoggerCallback`; `load_checkpoint` to `load_model`, and the post-training evaluation uses `RunResult.model` with an engine without optimizer; YAML keys `model_format`, `recovery_save`, `recovery_load` replaced by `checkpoints`, `resume` and an optional optimizer state path read with `load_training_state` inside the optimizer factory; `recovery_config.py` removed; `ModelMetadata(factory=ModelFactory(...), inputs=...)` in `factory.py`; `policy=` to `on_epoch_start=`; drop `replay=`; QAT imports to `pyTorchAutoForge.quantization`; `save_checkpoint` in `migrate_centroid_checkpoint.py` to `save_model`; old `model.pt` files convert with `torch.load(p, weights_only=True)["model"]`; old recovery files cannot be resumed | No. Real code changes in about 16 files and 8 test files, and a YAML schema change. Give the owner of the frame branch the mapping table (stage 19 note). |
| Event: PTAF-training worktree of `event-based-centroiding` (`feature/ptaf-training-consumer`) | `python/event_based_centroiding/training/ptaf_adapter.py`; tests `test_42_ptaf_adapter.py`, `test_43_ptaf_integration_slow.py`; `doc/developments/ptaf_fullclip_consumer.md` | Source: `LossTerm`, `StepResult`, `TemporalMode`, the `validate_temporal_mode` hook. Tests: also `TrainingEngine`, `EngineConfig`, `save/load_checkpoint`, `save/load_recovery_checkpoint`, `CheckpointFidelity`, `ModelMetadata`, `ReconstructionRecipe`, `RecoverySelection`, `RecoveryComponent`, `TrainingPlanRunner`, `TrainingPlan`, `TrainingStage`, `LoaderState` | Source: none needed (positional `LossTerm` still works); `LossTerm.from_mean` can replace the multiply by count. Tests: rewrite engine construction, model file and resume calls | Yes for the source. The two test files need a rewrite. |
| Deploy: training-engine worktree of `torchAutoForge-deploy` (`feature/qat-training-integration`) | `tests/python/test_qat_metadata_native.py`; docs `doc/qat_native_integration.md`, `doc/qat_deployment.md`, two plans | `importorskip("pyTorchAutoForge.optimization.training.qat")`, `EagerQDQBackend`; reads the ONNX metadata key `pyTorchAutoForge.qat` | Import path to `pyTorchAutoForge.quantization`. Metadata key, backend id and schema stay the same (stage 16) | Yes. |
| The three large examples in the worktree | `examples/*` | most of the package | Per D2 | n/a |

The guide carries no migration section (D6). The mapping goes to the consumer migration note (stage 19) and to the commit messages.

## 7. Decisions for the owner

Defaults are the recommendations of this plan. Q1 and Q5 are settled by owner decisions 1 and 4; Q9 by decision 2, with one detail
left.

| ID | Question | Default | Why |
| --- | --- | --- | --- |
| Q2 | Keep selected recovery, EXACT_EPOCH roles and the plan fork? | Drop all three from the runner. Keep full resume. Add `load_training_state(path, *, model=None, optimizer=None, scaler=None, components=None)` that loads only what it is given. | Only the frame YAML uses selected loading, and it can call the function in its optimizer factory. EXACT_EPOCH and the fork have no user outside tests. Removes about 400 lines and five enums or protocols. |
| Q3 | Keep the BEST rule with per-component roles (D19)? | Drop the roles. `start_from=BEST` loads the best weights of the model and auxiliary modules from the runner's CPU copy; data, RNG, task state and registered components continue. If the owner keeps roles: one enum `StateRole {RESTORE_WITH_MODEL, KEEP_FORWARD}`. | Both examples mark every component as data progress, which is what the default does. No role mapping to write. |
| Q4 | Who moves the batch to the device? | The engine, by default, with the wider tree move. `EngineConfig(move_batch=False)` for tasks that stream chunks. `StepContext.device` for tasks. | Removes the most common first error and the device given three times. Tasks that move batches themselves still work (a move to the same device does nothing). |
| Q6 | `LossTerm` field names? | `LossTerm(name, total, count, coefficient=1.0)` plus `LossTerm.from_mean(name, mean, count, coefficient=1.0)`. | Plain words. Every caller found passes arguments positionally, so nothing breaks. |
| Q7 | Scalar losses with accumulation: error or average? | `ScalarAccumulation.MEAN` as default, with backward after each microbatch in ordinary mode. Keep `SUM`. Remove `REQUIRE_SINGLE`. | Same update as one large batch of equal-size batches, with the memory of one microbatch, as in other trainers. The current default fails on the most common setup. |
| Q8 | Keep frozen BatchNorm layers in eval mode by default? | No. `FrozenNormModePolicy` is opt-in. The runner warns once when a stage freezes all parameters of a BatchNorm layer and sets no mode policy. | A hidden mode change surprises users who compare with plain PyTorch. The warning catches the silent case. |
| Q9 | Sidecar file name (format settled by decision 2)? | `name.pth` plus `name.pth.json`. | Same rule as the export report (`model.onnx.json`): the metadata of file X is X.json. No clash with the ONNX report. |
| Q10 | Keep the run journal required? | Keep `events.jsonl` always on as an internal callback. Flush per event, fsync only at epoch end and at close. No option. | `RunResult` now holds the history, and the journal stays as the record of a crashed run. One fewer setting. |
| Q11 | Should PTAF own a training CLI? | Yes, later: `ptaf train --config file.yaml` in the existing `ptaf` script, with a `module:function` builder. Nothing in this stage. Stage fields stay plain values, enums or callables, so `from_dict` and `OptimizerConfig` can be added. | The CLI shape depends on the reworked API. The frame keeps its YAML layer until then. |
| Q12 | Do the recovery comparison helpers stay public? (QAT location settled) | No. Move them to `tests/optimization/training_helpers.py`. Keep `FrozenStateAudit` as a callback with one fingerprint format. | No consumer uses them. They exist to test recovery. |
| Q13 | Legacy `ModelTrainingManager`? | Coexist, no adapter. The guide shows the legacy call next to `SupervisedTask` and the runner. Deprecate when the CLI, the run-logger callback and a pruning callback exist and MLGears and neuralcob have moved. | Its config holds task-specific fields that an adapter would carry into the engine. |
| D2 | Which large examples go into PTAF? | Option C: none in this stage. They stay in the worktree as the source for a port in their own repository. PTAF ships the small CPU scripts of stages 9 to 16 and a smoke test. If one real example is wanted, port `space_segmentation` in stage 17. | Porting 18,000 lines that cannot run in CI to a reworked API is the largest single cost. `monocular_depth` holds machine paths, a private renderer and research protocols. |
| D3 | Merge the tests into topic files? | Yes, per section 5, stage by stage. Plain-loop oracle tests stay. Tests of removed features go. | The rework removes most recovery and identity tests anyway. |
| D4 | Add the four CI lint steps? | No. Drop the four `scripts/check_*.py`. Engine tests run in the existing test job. | They repeat pytest and mypy, and install a pinned ruff with pip inside CI. |
| D5 | Slow tests: skip or deselect? | Keep HEAD's skip unless `--run-slow`. No new markers unless a kept test needs one. | Matches HEAD and AGENTS.md. |
| D6 | Keep `CHANGELOG.md` and the guide's migration section? | Drop both. The consumer mapping goes to the consumer migration note and the commit messages. | They describe versions that were never published. |
| D7 | TemplateFullyConnectedNet skip input on dim 0? | Fix to the feature dimension, with a clear error on a size mismatch. Update the tests. | Dim 0 changes the batch size. No caller uses the tuple path. |
| D10 | `ruff.toml` inside the package and examples? | One `[tool.ruff]` section in `pyproject.toml`, scoped to `optimization/training` and `quantization`. No ruff file in the wheel. | One config. The legacy code would fail the PEP 8 rules. |
| D11 | DataloaderIndex split rounding? | Validation is the remainder after the training size (10 gives 8/2), also for three-way splits. | Matches the requested ratio. Note in the message that some split sizes change. |
| D12 | Config-only training CLI: where do the epochs come from? | `--num_epochs` optional. The caller reads `num_of_epochs` from the config file; a CLI value overrides it. Error when neither is given. | Minimal fix. The parser keeps returning the path. |
| N1 | Stage 1: commit only the naming section on HEAD's AGENTS.md, or include the owner's uncommitted 151-line rewrite? | Naming section on HEAD's version. The rewrite stays with the owner. | Keeps the commit about naming. |
| N2 | Where do the model-file functions and the export loader live? | `pyTorchAutoForge/optimization/training/model_files.py`; loader `...model_files:load_export_bundle`. `load_model` never imports code named in the sidecar; only the export loader does. | The engine package imports only torch and NumPy, so inference code can use it. Code import stays behind an explicit user choice. |
| N3 | Engine signature? | `TrainingEngine(model, task, *, optimizer=None, config=None, ...)`. `evaluate` works without an optimizer. | Evaluation needs no dummy optimizer (the frame builds SGD with lr 1 for this). Keyword-only arguments turn old positional calls into a clear `TypeError`. |
| N4 | Renames beyond decision 1? | `TaskAdapter` to `Task`; `optimizer_factory`, `scheduler_factory` to `optimizer`, `scheduler`; `policy`, `validation_policy` to `on_epoch_start`, `on_validation_start`; `CheckpointSelection` to `StartFrom`; one `worker_policy_delivery` field. | Plain names at no extra cost: the consumers change these calls anyway. |
| N5 | Which names go to `pyTorchAutoForge.optimization` and the top level? | The basic list of 3.2. `save_model` and `load_model` stay in the subpackage. | Two save functions at the top level next to `SaveModel` would confuse. |
| N6 | When does the engine stage start? | After export commits A and B are on the branch. | Stage 14 needs `ModelExportBundle`. Stage 5 and B both edit `doc/runtime_export.md`. |
| N7 | Ship `py.typed`? | Yes, in stage 18. | Consumers' mypy checks calls into the engine only with it. The legacy code stays gradually typed. |

## 8. Risks and the gates that catch them

| Risk | Where it enters | Gate |
| --- | --- | --- |
| The rework grows past the estimates, or a later stage needs a change to a committed one | stages 9 to 14 | Stage 8 builds the whole prototype before any engine commit; every consistency gate compares the remaining stages with the prototype and the line budget (stop at more than 30 % over) |
| Accumulation, TBPTT or AMP math changes during the rework | stage 9 | The plain-loop oracle tests are kept from today and run at every stage; MEAN has its own one-large-batch test |
| A resumed run differs from the uninterrupted run | stage 12 | Parametrized interruption test (three points, shuffled loader, scheduler, registered state), fresh-process and multi-worker slow tests |
| File formats become contracts once committed (sidecar, `resume.pt`, stage digest) | stages 10 to 12 | Frozen in the stage 8 specification with `format_version`; review checks that nothing depends on module paths or class names |
| The export path does not fit the sidecar | stages 10, 14 | Stage 10 gate checks the sidecar against `ModelExportRequest`; stage 14 waits for export commits A and B (N6) |
| The sidecar names code that the export loader imports | stage 14 | `load_model` never imports from the sidecar; the loader runs only when the user names it; trust note in the guide; review item |
| The best-weights CPU copy doubles memory for large models | stage 11 | Overhead probe reports memory and time per epoch at the stage 11 gate; the owner sees the numbers |
| Heavy packages load at import | stages 9, 13, 16 | `tests/test_light_imports.py` and the subprocess import test at every stage; `RunLoggerCallback` does not import monitoring |
| Consumers break silently | every engine stage | Consumer table updated at every gate; the mapping note in stage 19; consumer code is not changed here |
| QAT move breaks deployed models | stages 15, 16 | Metadata key, backend id and schema versions unchanged; loads compare tensors, not class paths; syntax-tree proof for moved functions |
| Guide prose drifts from the code | every docs change | Every guide block runs and its output is compared at each gate; the stage 19 new-user check |
| Tests grow back into many weak tests | every stage | Rules check at each gate; target sizes in section 5; test review |
| Python 3.10 breakage | every stage | `py_compile` under Python 3.10 and the 3.11+ API grep; no 3.10 environment with torch exists, so runtime checks on 3.10 stay open |
| The live branch moves during the work | every stage | Branch tip check in each consistency gate (2.4) |
| Known flaky test (kornia import race) | every suite run | Count a single failure only after a rerun |
