# Testing

This page is for contributors. It shows how to run the tests, which tests are skipped by default, and how to measure
coverage.

## Run the tests

Install PTAF in editable mode with the `test` extra (see [Getting started](getting_started.md)), then run pytest
from the root of the repository:

```bash
python -m pytest -q
```

pytest reads its settings from `pyproject.toml`. It collects the tests under `tests/`, skips folders whose name
contains `deprecated`, and stops after 10 failures.

Run one file or one test:

```bash
python -m pytest tests/model_building/test_poolingBlocks.py -q
python -m pytest "tests/model_building/test_poolingBlocks.py::test_adaptive_max_resizes_when_windows_do_not_divide_input"
```

`run_tests.sh` runs pytest with the Python of a conda environment, without activating it. Pass pytest arguments
after `--`:

```bash
./run_tests.sh -e my_env -c ~/miniconda3 -- -q
```

- `-e` sets the environment. The default is `$CONDA_ENV`, or `autoforge` if that is not set.
- `-c` sets the conda installation folder. Without it, the script uses `$CONDA_HOME` if set.
  Otherwise it runs `info --base` through `$CONDA_EXE` or the `conda` command on `PATH`.

## Tests skipped by default

`tests/conftest.py` skips slow, GPU and visual cases unless you pass the matching flags. A `-m`
expression does not change this: `-m slow` still needs `--run-slow`.

| Marker | Flag | Tests |
| --- | --- | --- |
| `slow` | `--run-slow` | long tests |
| `gpu` | `--run-gpu` | tests that need a CUDA device |
| `visual` | `--run-visual` | tests that make plots for visual checks |

The flags can be combined:

```bash
python -m pytest --run-slow --run-gpu --run-visual -q
```

Some GPU tests also skip when CUDA cannot run a kernel, even if PyTorch finds a device. `tests/helpers.py` makes
this check.

The markers `integration` (tests that span several subpackages) and `export` (model export) only label tests. Select
them with `-m`, for example `python -m pytest -m export`. The marker `unit` is defined, but no test uses it yet.

(training-checks)=
## Training checks

The manager tests fine-tune a ResNet-18 head without downloading weights.
The [spiking example](training_engine.md#train-a-spiking-network) checks full
and truncated BPTT with Norse and snnTorch. These tests skip when their
libraries are missing. The test extra includes snnTorch on x86-64.
The CUDA AMP overflow check needs `--run-slow --run-gpu` and
`PTAF_RUN_CUDA_INTEGRATION=1`. A CPU result covers neither GPU kernels nor
the target deployment runtime.

The wheel and the source distribution include `py.typed`. Older modules still
have partial annotations. For a typed batch, pass a typed `collate_fn` to
`build_loader`. PyTorch's default collation can change the container type.

After a build, check the archives before you install them:

```bash
python scripts/check_distribution_contents.py dist/*.whl dist/*.tar.gz
```

The script reads only the member names. It fails if an archive holds the private
Telegram configuration or a `*.wip` file, or does not hold exactly one `py.typed`.

## Tests that need data or network access

- `tests/datasets/test_DatasetClasses.py` reads local datasets from the folder in the environment variable
  `DATASETS`. Its tests skip if `DATASETS` is not set. `tests/datasets/test_auxiliary_functions.py`, marked slow and
  visual, fails without it.
- `tests/model_building/test_backbones.py` and `tests/model_building/test_models_export.py` build EfficientNet-B0
  with pretrained weights. torchvision downloads the weights on the first run.

## Plots

`tests/conftest.py` selects the matplotlib backend `Agg` and disables `plt.show()`, so the tests open no windows.
Set `PTAF_ENABLE_TEST_PLOTS=1` to show the plots.

## Coverage

The `test` extra installs `pytest-cov`:

```bash
python -m pytest --cov=pyTorchAutoForge --cov-report=term-missing:skip-covered
```

`pyproject.toml` enables branch coverage. `--cov-report=html` writes an HTML report to `coverage_html_report/`.

## Public names and imports

`tests/test_light_imports.py` checks that the subpackages import without heavy packages such as PyTorch, and that
label files can be read with only NumPy and PyYAML. When you add a public name to a subpackage, add it to the
`__all__` list of its `__init__.py`, and to the map in the same file that names the module of each public name.
Most subpackages pass this map to `Install_lazy_exports`; `api` and `monitoring` keep their own map.

## Continuous integration

`.github/workflows/build_test_wheel.yml` runs for pull requests to `main`, `develop` and `dev_main`, and for pushes
to these branches that change the package, the tests or the examples. It fails if ruff finds syntax errors or
undefined names, then runs `python -m pytest` without flags. The slow, GPU and visual tests do not run in CI.

`.github/workflows/docs_pages.yml` builds this documentation for pull requests to `main` and `develop`, and fails on
any Sphinx warning. After pushes to these branches and to `v*` tags, it publishes the site on GitHub Pages. The site
has `stable/` from `main`, `dev/` from `develop`, and one folder per tagged release whose docs have the version
switcher. `doc/build_versioned_docs.sh <folder>` builds the same site locally. It reads the `origin/main` and
`origin/develop` branches; set `PTAF_DOC_STABLE_REF` and `PTAF_DOC_DEV_REF` to build other refs.
Set `PTAF_DOC_SWITCHER_JSON_URL` to read the version list from another URL.
