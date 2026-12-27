# AGENTS.md

Guidance for coding agents working in `pyTorchAutoForge`.

## Session Continuity

- Write active task context to `CONTEXT.md` before compaction when doing so prevents
  material loss of state.
- After compaction, read `AGENTS.md` and `CONTEXT.md` before resuming work.
- Treat `CONTEXT.md` as a local restart ledger, not as a replacement for authoritative
  product documentation or implementation plans.
- Preserve unrelated dirty work. This repository is often used through multiple
  branches and worktrees with user-owned modifications.

## Superpowers Usage

Use Superpowers selectively. Prefer the lightest workflow appropriate for the task.
Simple, unitary, direct tasks can be carried out without loading a skill.

- For simple local changes, inspect, edit, test, and verify directly.
- For normal features and refactors, use only the skills that add value, especially
  testing, debugging, and verification.
- For complex, ambiguous, architectural, or high-risk work, use the full relevant
  workflow, including design and planning before implementation when appropriate.
- Use systematic debugging before proposing fixes for bugs with an unknown cause.
- Use test-driven development when tests provide a meaningful specification; do not
  force it for trivial or mechanical changes.
- Always verify implementation work when technically possible. Run relevant tests,
  builds, and static checks, then inspect the final diff.
- Use subagents only for meaningfully independent or parallelizable work. Avoid
  unnecessary context duplication.
- Use worktrees only when isolation or parallel work provides a concrete benefit.
- Escalate to a heavier workflow if inspection reveals unexpected complexity, and
  simplify if the task proves straightforward.
- Do not create commits, push, open pull requests, or create releases unless the user
  explicitly requests the corresponding action.

Optional user overrides are:

- `SP:off`: do not use Superpowers
- `SP:auto`: choose automatically; this is the default
- `SP:focused`: use only directly relevant skills
- `SP:full`: use the complete relevant workflow
- `SP:debug`: use systematic debugging
- `SP:plan`: investigate and plan only; do not implement

Superpowers should improve engineering quality rather than add process for its own
sake. Avoid redundant skill calls, repeated exploration, unnecessary planning, and
unnecessary subagents.

## Repository Overview

`pyTorchAutoForge` is a Python ML automation library built around PyTorch. Its main
workflows include:

- model construction, training, optimization, evaluation, and monitoring;
- dataset and augmentation utilities;
- MLflow and Optuna integration;
- Torch and ONNX serialization and export;
- optional TensorRT conversion and runtime support;
- optional classical-ML and explainability backends.

The main package is under `pyTorchAutoForge/`, tests are under `tests/`, and user
documentation is under `doc/`. Vendored or external material is under `lib/` and is
excluded from ordinary pytest discovery.

Jetson Orin Nano and JetPack compatibility are product requirements. Do not introduce
unguarded x86-only assumptions. Keep heavyweight and platform-specific dependencies
optional or platform-qualified where practical.

## Engineering Standards

- Follow the owning component's established conventions and keep each change in the
  smallest coherent scope that satisfies the requested behavior.
- Prefer small, cohesive functions and classes with explicit contracts. Add an
  abstraction only when it clarifies ownership, reuse, or a stable interface.
- Use descriptive names and keep one authoritative source for each policy or piece of
  state. Avoid hidden coupling and duplicated decision logic.
- Validate external input at system boundaries and report actionable failures. Do not
  silently change an advertised device, datatype, shape, artifact, or backend contract.
- Test observable behavior, invariants, and failure modes rather than implementation
  details or tunable defaults.
- During review and optimization, seek behavior-preserving reductions in complexity.
  Simplify unnecessary loops, helpers, conditionals, indirection, and abstractions.
- Keep performance work evidence-driven through profiling, measurement, or algorithmic
  analysis. Do not complicate non-hot paths for speculative optimization.
- Use 100 columns as a soft limit. Keep assignments and function calls on one line when
  readable; otherwise wrap at semantic boundaries and align continuation lines.
- Treat newlines as logical separators. Keep statements implementing the same small
  step together and put a blank line between distinct steps.
- Introduce non-obvious logical blocks with concise purpose-, rationale-, or
  invariant-oriented comments. Do not translate individual statements into prose.
- Preserve useful existing documentation and comments unless the change makes them
  inaccurate. Avoid unrelated legacy cleanup during focused work.

## Python Standards

- Write new code for Python 3.12 or newer, and keep it working on Python 3.10, the
  minimum in `pyproject.toml`.
- Follow PEP 8 formatting and PEP 257 Google-style docstrings for modules and public
  classes, methods, and functions.
- Add precise type annotations to every function and method signature, class attribute,
  and dataclass field. Isolate or justify unavoidable `Any` boundaries.
- Prefer dataclasses for stable records and enums for choices with more than two values.
- Prefer functions for stateless transformations and classes for state, ownership, or a
  durable behavioral interface.
- Use PyTorch for ML implementations and scikit-learn for supporting workflows where
  appropriate. Preserve ONNX export compatibility unless explicitly excluded.
- Keep optional backends lazy where possible so base imports and CLI help remain usable
  without GPU, TensorRT, explainability, or other optional dependencies.
- Use Matplotlib for general plots, seaborn for statistical plots, and Pillow or OpenCV
  for image-specific work as appropriate.
- Provide runnable examples or demos with expected output for new library-scale public
  functionality.

## Python Naming

New code follows the rules below. The last column lists older patterns that still exist in the package.
Keep a file in one style, and do not rename a public name without a deprecation step.

| Kind | Rule | Examples | Older patterns still present |
| --- | --- | --- | --- |
| Public function, static method | Capital first letter, then snake_case | `Export_model_to_onnx`, `Parse_model_input_spec`, `Compute_grad_cam` | CamelCase: `GetDevice`, `LoadModel`, `SaveModel`; lowercase: `build_kornia_augs` |
| Private function | `_` followed by the public rule | `_Check_gradients`, `_Load_bundle` | `_warn_missing_dependency_once` |
| Class, dataclass | PascalCase | `ModelExplainer`, `DataloaderIndex` | |
| Configuration dataclass | PascalCase ending in `Config` | `ExplainerConfig`, `AugmentationConfig`, `ModelTrainingManagerConfig` | |
| Enum | PascalCase, members in UPPER_SNAKE | `AutoForgeModuleSaveMode.MODEL_STATE_DICT`, `MetricSplit` | `Enum` prefix: `EnumComputeBackend`; lowercase: `enumOptimizerType` |
| Instance method | small first letter, snake_case | `export_onnx`, `run_prof`, `add_block` | camelCase: `trainAndValidate`, `makeOutputPlots` |
| Internal method | `_` followed by the method rule | `_validate_configuration` | |
| Local variable | descriptive, ends with `_` | `model_`, `onnx_path_`, `report_path_` | |
| Argument, attribute, dataclass field | descriptive snake_case, no trailing `_` | `checkpoint_path`, `output_names` | |
| Module constant | UPPER_SNAKE, with `_` in front when private | `_SYMBOL_TO_MODULE`, `_SUPPORTED_DTYPE_NAMES` | |
| Module file | snake_case | `model_export.py`, `run_loggers.py` | CamelCase: `ModelTrainingManager.py`, `DeviceManager.py` |
| Test function | `test_` followed by the checked behaviour | `test_state_dict_matches_torch` | |

Use explicit, descriptive names. Short names are fine only in a very small scope, such as a comprehension.
Framework entry points and discovery names, such as CLI `main` functions and pytest fixtures, follow the
framework's conventions.

Exception: the planned training engine in `pyTorchAutoForge/optimization/training/` follows PEP 8 (see
`doc/developments/ptaf_training_engine_rework_plan.md`). Its functions are snake_case (`save_model`,
`load_model`) and its locals have no trailing `_`. Its API sits next to PyTorch calls, and projects outside PTAF already use it. Keep the engine in PEP 8 and the rest of the
package in the rules above.

The rules together, in one runnable file:

```python
from dataclasses import dataclass
from enum import Enum

import torch

_DEFAULT_SIZE = (64, 64)


class ResizeMode(Enum):
    NEAREST = "nearest"
    BILINEAR = "bilinear"


@dataclass
class ResizeConfig:
    """Configure Resize_images."""

    target_size: tuple[int, int] = _DEFAULT_SIZE
    mode: ResizeMode = ResizeMode.BILINEAR


class ImageResizer:
    """Resize image batches with a fixed configuration."""

    def __init__(self, config: ResizeConfig) -> None:
        self.config = config

    def resize(self, images: torch.Tensor) -> torch.Tensor:
        return Resize_images(images, self.config)


def Resize_images(images: torch.Tensor, config: ResizeConfig) -> torch.Tensor:
    """Resize a batch of images to the configured size."""
    size_ = _Check_size(config.target_size)
    resized_ = torch.nn.functional.interpolate(images, size=size_, mode=config.mode.value)
    return resized_


def _Check_size(size: tuple[int, int]) -> tuple[int, int]:
    if min(size) <= 0:
        raise ValueError(f"Target size must be positive, got {size}.")
    return size


resizer_ = ImageResizer(ResizeConfig(target_size=(8, 8)))
print(resizer_.resize(torch.rand(2, 3, 16, 16)).shape)  # torch.Size([2, 3, 8, 8])
```

## Tests And Validation

The main test runner is pytest. Preferred commands are:

```bash
./run_tests.sh -e autoforge -- -q
python3 -m pytest -q
python3 -m pytest -q tests/path/to/test_file.py
```

Registered markers include `unit`, `integration`, `slow`, `gpu`, `visual`, and
`export`. Tests marked `slow`, `gpu`, or `visual` are skipped by default unless the
matching option is supplied:

```bash
python3 -m pytest -q --run-slow
python3 -m pytest -q --run-gpu
python3 -m pytest -q --run-visual
```

- Use `tmp_path` or another isolated pytest temporary directory for generated output.
  Do not write new tests that depend on hardcoded `test_output` folders.
- Default tests must not require a developer-specific dataset path, environment
  variable, external service, interactive prompt, display, or usable GPU.
- Use the shared `CudaIsUsable()` and `RequireCudaUsable()` helpers from
  `tests/helpers.py` for CUDA-sensitive tests.
- Plotting is headless by default: `tests/conftest.py` forces the matplotlib `Agg` backend
  and patches `plt.show()` unless `PTAF_ENABLE_TEST_PLOTS=1`. Do not introduce blocking
  `plt.show()` calls into automated tests.
- Mark real export behavior with `export` when appropriate. Prefer small real ONNX
  exports and runtime checks over tests that inspect production source text.
- Exercise optional backends through focused behavior tests and clear skip conditions.
- Do not weaken a repository-wide check merely because unrelated legacy violations
  exist. Classify active defects, archived exclusions, and changed-path checks
  explicitly.

## Model Export And TensorRT

- Generic ONNX export code lives in `pyTorchAutoForge/api/export/`. Model-specific reconstruction belongs to
  the repository that owns the model, and export calls it only through a loader that the user names.
- Never infer an architecture from checkpoint parameter names, and never run code stored in a checkpoint.
- The `ptaf` parser imports no PyTorch, ONNX, ONNX Runtime or TensorRT. Import them inside the command that
  needs them.
- Keep graph names, shapes, dtypes, dynamic axes, device and opset as the caller declared them.
- Validate exports in a temporary folder, and never publish a failed export.
- TensorRT is optional. Keep both the Python API and the `trtexec` path working, without TensorRT in the base
  import or the default tests.
- TensorRT engines depend on the GPU and toolchain that built them. Treat them as generated files, not
  source.

## Packaging And Dependencies

- Project metadata and dependencies are defined in `pyproject.toml` using Hatch and
  Hatch VCS.
- Respect existing platform markers for PyTorch, torchvision, norse, tonic,
  expelliarmus, and other platform-sensitive packages.
- Keep test and documentation dependencies in their owning optional extras.
- Do not make an optional runtime dependency mandatory merely to simplify imports or
  tests.
- Verify new console entry points from an installed wheel or isolated environment, not
  only from the repository checkout.
- Keep generated checkpoints, ONNX models, TensorRT engines, reports, plots, caches,
  and build output out of source batches unless a small fixture is explicitly approved.

## Documentation

- Keep the README's package description, installation, documentation links and quick
  usage current.
- Update user documentation or examples whenever a public API or command changes.
- Document public APIs with their arguments, returns, exceptions, invariants, and
  ownership boundaries where applicable.
- Runnable examples must show expected output and identify optional prerequisites.
- Keep implementation plans and future design documents distinct from implemented
  behavior. Do not present planned formats or backends as available functionality.

Documentation can be built with:

```bash
python -m pip install -e ".[docs]"
doc/makedoc.sh -a   # build and serve
doc/makedoc.sh -s   # strict build, as in the CI
```

## C++ / CUDA Standards

- C++17 and C++20 are the core standards.
- CUDA is mainly > 12.6.
- Prefer concepts over SFINAE.
- Unit tests use Catch2.
- Check nearby files for naming and style conventions before editing.
- Prefer classes over structs.
- Answers should be on point, technical for intermediate and advanced users, and simple enough to explain the concepts.

## MATLAB Standards

- Use classes in MATLAB when stateful implementation makes sense; otherwise prefer functions.
- Use `self` instead of `obj`.
- All MATLAB variable names must specify datatype because MATLAB does not.
- Prefix conventions:
  - `d` for double
  - `f` for float
  - `b` for bool
  - `str` for struct, not strings
  - `char` for strings and chars
  - `ui8` for uint8
  - `i8` for int8
  - other integer prefixes follow the same pattern
  - `obj` prefix for objects
  - `cell` prefix for cells
  - `table` prefix for tables
  - `bus_` prefix for Simulink buses
- MATLAB names are always PascalCase including the prefix, for example `ui8MyVariable`.
- Function names and static methods of classes start with a capital letter.
- Local function names end with `_` to mean private.
- Never nest function definitions inside other functions. Put local functions after the main function implementation only when not reused elsewhere; otherwise prefer a single shared implementation.
- Variable names must be explicit and describe what the variable does. Short names are not allowed unless very local in scope.
- For algorithmic code, especially with codegen directives, keep implementations MATLAB codegen-safe. In that case names should be limited to 31 chars.
- Add the following documentation template to MATLAB functions and always specify `arguments` / `end` blocks for inputs and outputs:

```matlab
%% SIGNATURE
%
% -------------------------------------------------------------------------------------------------------------
%% DESCRIPTION
% -------------------------------------------------------------------------------------------------------------
%% INPUT
% -------------------------------------------------------------------------------------------------------------
%% OUTPUT
% -------------------------------------------------------------------------------------------------------------
%% CHANGELOG
% Nov-Dec 2024  Pietro Califano     First prototype.
% -------------------------------------------------------------------------------------------------------------
%% DEPENDENCIES
%
% -------------------------------------------------------------------------------------------------------------

%% Function code
```

## Working Rules For Agents

- Read existing code before editing. Follow local conventions over generic preferences when they conflict.
- Keep changes scoped to the user request.
- Preserve public API compatibility unless the user explicitly asks for a breaking cleanup.
- For new public Python code, include type hints, a focused test, and a runnable example when appropriate.
- For plotting changes, verify non-interactive test behavior and avoid blocking `plt.show()` in automated tests.
- For ML model changes, consider training behavior, evaluation behavior, serialization/export behavior, and device compatibility.
- For explainability, optional classical ML, or TensorRT functionality, keep imports lazy unless eager imports are already part of the local pattern.
- Before finalizing, report what was changed and what validation was run. If validation could not be run, say why.

## Commit And Staged-review Workflow

### Commit-message Style

- Do not use Conventional Commits prefixes such as `feat:`, `fix:`, or `docs:`.
- Write an imperative, sentence-case subject with no trailing period, normally
  40-60 characters, at most 72. Add a short parenthetical scope only when useful.
- Use `[MAJOR]` only for a significant capability or broad contract change,
  `[BUGFIX]` for a correctness defect or regression, and `[HOTFIX]` for an urgent
  narrow correction. Use no tag for routine work.
- When a body is useful, use imperative `-` bullets, one blank line between bullets,
  no terminal periods, and aligned continuation lines.
- Explain intent, design decisions, and behavioral consequences rather than listing
  files.

### Authorization And Review Sequence

1. Never create or amend a commit unless the user explicitly instructs the agent to
   commit. Treat commit, tag, push, pull-request, and release authorization separately.
   implement, finish, or stage does not grant commit permission. Approving a
   staged batch does, for that batch.
2. Inspect the complete worktree and index before preparing a batch. Preserve and
   report unrelated user-owned staged and unstaged work.
3. Partition completed work into coherent functional batches with directly dependent
   tests and necessary documentation. Avoid micro-batches.
4. Before staging, review the complete candidate diff for correctness, scope,
   formatting, comments, documentation, and unnecessary complexity. Run proportionate
   tests and static checks.
5. Stage only the reviewed batch through an explicit path or hunk allowlist. Inspect
   the complete index with `git diff --cached`, run `git diff --cached --check`, and
   repeat validation affected by the staged representation.
6. Report staged paths, functional purpose, evidence, caveats, exclusions, and the
   exact proposed commit subject and body. Stop for user review without preparing
   another batch.
7. When the user approves a batch, commit it with the reviewed message, verify
   that the index is clear, then prepare and stage the following batch without
   waiting for another instruction. Before advancing,
   confirm the previous batch is no longer staged. If it remains staged, stop for an explicit commit or
   index-clear instruction.

### Staged-code Quality Gate

For every new or substantially modified Python source file in a staged batch, review
the staged result as a reader will receive it:

- Confirm module and public-API Google-style documentation is present and accurate.
- Confirm every callable and stable field has a precise type annotation.
- Group related statements into clear logical blocks and comment only non-obvious
  purpose, rationale, and invariants.
- Preserve useful existing documentation and avoid broad formatting churn.
- Check lazy optional imports, error messages, platform guards, and generated-output
  ownership where applicable.
- Seek behavior-preserving simplification and inspect likely hot paths for avoidable
  work, but do not introduce speculative optimizations.
- Run focused tests, configured static checks, and any relevant installed-package or
  documentation smoke test.

Limit cleanup to the intended batch. Do not report staged work ready until this pass is
complete.
