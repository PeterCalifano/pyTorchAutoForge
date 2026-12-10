# AGENTS.md

## Session Continuity

- Write the active task context to `CONTEXT.md` before compaction to prevent data loss.
- After auto-compaction, read `AGENTS.md` and `CONTEXT.md` before restarting work.
- Treat `CONTEXT.md` as the local restart ledger. Update it only when preserving task state is useful or requested.
- Do not revert unrelated dirty work. This repository often has broad user-owned modifications.
- Do not commit unless explicitly asked.

## Repository Overview

- `pyTorchAutoForge` is a Python ML automation library built around PyTorch.
- Core workflows include model building, dataset utilities, training/optimization, evaluation, monitoring, MLflow/Optuna integration, ONNX export, TensorRT deployment support, and optional classical/explainability backends.
- Jetson Orin Nano / JetPack compatibility matters. Avoid adding x86-only assumptions unless guarded by platform markers or optional extras.
- Main package: `pyTorchAutoForge/`.
- Tests: `tests/`.
- Documentation: `doc/` plus README-level usage notes.

## Python Standards

- Write new code for Python 3.12, and keep it working on Python 3.10, the minimum in `pyproject.toml`.
- Use PyTorch for machine learning applications, supported by sklearn where appropriate.
- ONNX export compatibility is generally required. Avoid model/control-flow changes that break export unless the task explicitly excludes ONNX.
- Use matplotlib as the backend for most plots.
- Use PIL and OpenCV for image work when appropriate.
- For statistics-like plots, prefer seaborn by default.
- Use dataclasses instead of dicts for structured data.
- Use enums instead of `Literal` when there are more than two entries.
- Type hints must always be present.
- When writing new classes or functions, provide a runnable example with output showing results.
- Keep optional backends lazy where possible so base imports stay lightweight.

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

## Testing And Validation

- Main test runner is pytest.
- Default useful commands:

```bash
python3 -m pytest -q
python3 -m pytest -q tests/path/to/test_file.py
./run_tests.sh -e autoforge -- -q
```

- Registered pytest markers include:
  - `unit`
  - `integration`
  - `slow`
  - `gpu`
  - `visual`
  - `export`
- Tests marked `slow`, `gpu`, or `visual` are skipped by default unless the matching flag is passed:

```bash
python3 -m pytest -q --run-slow
python3 -m pytest -q --run-gpu
python3 -m pytest -q --run-visual
```

- CUDA-sensitive tests should use the shared helpers in `tests/helpers.py`:
  - `CudaIsUsable()`
  - `RequireCudaUsable()`
- Test plotting is headless by default. `tests/conftest.py` forces matplotlib `Agg` and patches `plt.show()` unless `PTAF_ENABLE_TEST_PLOTS=1`.
- Use `tmp_path` or another isolated pytest temporary directory for generated test artifacts. Do not write new tests that depend on hardcoded `test_output` folders.
- For export behavior, prefer focused ONNX/TensorRT tests and mark them with `export` when appropriate.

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

- Project metadata is in `pyproject.toml` using Hatch/Hatch VCS.
- Keep heavyweight or platform-specific dependencies optional when practical.
- Current optional extras include CUDA support, xgboost, PySR, SHAP/Captum explainability, tests, and docs.
- Respect existing platform markers for PyTorch, torchvision, norse, tonic, expelliarmus, and similar x86-only dependencies.
- Documentation dependencies are under the `docs` extra.

## Documentation

- README describes the package, installation, documentation, and quick usage.
- Documentation can be built locally with:

```bash
python -m pip install -e ".[docs]"
doc/makedoc.sh -a
```

- Strict documentation build, as in the CI:

```bash
doc/makedoc.sh -s
```

- When adding or changing public APIs, update docs or examples if the behavior is user-facing.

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
