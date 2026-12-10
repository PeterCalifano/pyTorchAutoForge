# CLAUDE.md

Read `AGENTS.md` first. It holds the project conventions: Python style, the naming rules with a runnable
example, tests, packaging, documentation, and the C++, CUDA and MATLAB rules. This file adds the commands
and the package layout. When the two disagree, `AGENTS.md` wins: report the conflict so that this file can
be fixed.

## Commands

Use a conda environment with PTAF installed in editable mode. The scripts use the `autoforge` environment
unless `CONDA_ENV` or `-e` names another one. The system Python has no PyTorch.

```bash
./conda_install.sh --create-env --editable --with-test --with-docs   # create the environment
./run_tests.sh -e autoforge -- -q                                     # whole suite
./run_tests.sh -e autoforge -- tests/datasets/test_VectorErrorsBaseClasses.py
./run_tests.sh -e autoforge -- --run-slow --run-gpu --run-visual      # include marker-gated tests
conda run -n autoforge flake8 . --extend-exclude=.deprecated,.experimental.py --select=E9,F63,F7,F82
conda run -n autoforge mypy                                           # settings in pyproject.toml
bash doc/makedoc.sh -a                                                # build and serve the docs
bash doc/makedoc.sh -s                                                # strict build, as in the CI
```

The test markers `slow`, `gpu` and `visual` are skipped unless their flag is passed. Folders and files
matching `*deprecated*` are not collected. The test session deletes the old `test_output` folders listed in
`tests/conftest.py`, so keep nothing there.

## Package layout

`import pyTorchAutoForge` loads no subpackage. The top-level `__init__.py` reads the `__all__` list of each
subpackage and imports a subpackage the first time one of its names is used. Inside most subpackages,
`Install_lazy_exports` (in `_lazy_exports.py`) maps each public name to the module that defines it, so
using one name loads only that module. `api` and `monitoring` keep their own maps.
`tests/test_light_imports.py` checks that the base import stays light.

- To export a new public name, add it to `__all__` of its subpackage and to the name map of that
  subpackage.
- Keep optional packages (xgboost, pysr, shap, captum, shapiq, tensorrt, norse) out of import-time code. A
  missing one raises `ImportError` when its name is used and warns once with
  `OptionalDependencyImportWarning`.

Subpackages:

- `model_building`: blocks, template networks, `ModelAutoBuilder`, `ModelAssembler`, backbones with input
  adapters. Models derive from `AutoForgeModule`.
- `datasets`: image datasets, label files, `DataloaderIndex`, augmentations, vector error models.
- `optimization`: `ModelTrainingManager` and `ModelTrainingManagerConfig`, losses, `FreezeModel`.
- `monitoring`: MLflow, TensorBoard and composite run loggers.
- `hparams_optim`: Optuna study helpers.
- `evaluation`: `ModelEvaluator`, `ModelProfilerHelper`, result plots, and `explainability/` (`ModelExplainer`
  over SHAP, Captum and shapiq).
- `api`: model saving and loading, ONNX and TensorRT export and runtimes, MLflow UI, MATLAB, TCP and
  Telegram interfaces.
- `classical_ml`: XGBoost regressors and PySR symbolic regression.
- `utils`: devices, tensor conversion, timing, argument parsers.
- `setup`: `BaseConfigClass` and PyTorch initialization.
- `extra`: PCA data analysis helpers.

Most tools pair a class with a `...Config` dataclass. The optional extras are `xgboost`, `pysr`,
`classical-ml`, `explain-shap`, `explain-captum`, `explain-interactions`, `explain`, `cuda_all`, `test` and
`docs`. On Jetson and other ARM boards, pip skips PyTorch and the x86-only packages through
`platform_machine` markers.

The version comes from git tags through `hatch-vcs`. Do not edit `_version.py`.
