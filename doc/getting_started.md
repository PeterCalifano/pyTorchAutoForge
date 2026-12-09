# Getting started

This page shows how to install pyTorchAutoForge (PTAF), check the installation, and set up a development
environment.

## Requirements

- Python 3.10 or newer. `conda_install.sh` creates environments with Python 3.12.
- Linux. The package metadata and the CI target Linux only.
- PyTorch. On x86_64, pip installs `torch>=2.7,<2.12` and `torchvision` together with PTAF. On ARM boards such as
  the Jetson Orin, pip skips them: install the PyTorch wheels for your board first.

## Install from PyPI

```bash
python -m pip install pyTorchAutoForge
```

This installs the core package. Add optional packages with extras:

```bash
python -m pip install "pyTorchAutoForge[explain,classical-ml]"
```

| Extra | Installs | Needed for |
| --- | --- | --- |
| `explain` | `shap`, `captum` | model explainers in `pyTorchAutoForge.evaluation` |
| `explain-shap` | `shap` | SHAP explainers only |
| `explain-captum` | `captum` | Captum explainers only |
| `explain-interactions` | `shapiq` | interaction values in `ModelExplainer` |
| `xgboost` | `xgboost` | `XGBoostTabularDataRegressor` |
| `pysr` | `pysr` | PySR symbolic regression |
| `classical-ml` | `xgboost`, `pysr` | both classical-ML backends |
| `cuda_all` | `pynvml` (x86_64 only) | GPU memory checks in `GetDeviceMulti` |
| `test` | `coverage`, `pytest-cov` | coverage reports |
| `docs` | Sphinx and its extensions | building this documentation |

`import pyTorchAutoForge` loads neither the optional packages nor PyTorch. Each subpackage is imported the first
time you use one of its names. Code that needs a missing optional package raises `ImportError` when it runs, and
the message names the extra to install.

## Install from source

Use an editable install to work on PTAF or to test unreleased changes:

```bash
git clone https://github.com/PeterCalifano/pyTorchAutoForge.git
cd pyTorchAutoForge
python -m pip install -e ".[test,docs]"
```

### Conda environment

`conda_install.sh` creates or reuses a conda environment and installs PTAF in it. This command creates the
environment `autoforge` with Python 3.12 and installs PTAF in editable mode with the test and docs extras:

```bash
./conda_install.sh --create-env --editable --with-test --with-docs
```

Main options:

- `-n NAME` selects the environment. The default is `$CONDA_ENV`, or `autoforge` if that is not set.
- `--create-env` creates the environment if it does not exist. Without it, the script stops if the environment is
  missing.
- `--python-version VERSION` sets the Python version of a new environment.
- `--extras test,docs,explain` adds extras by name. Each `--with-*` flag adds one extra.
- `--build-docs` builds the documentation after the install. `--check` runs `tests/.configuration/test_env.py`.

On a Jetson, pass the wheels for the board:

```bash
./conda_install.sh --jetson \
    --pytorch-url <torch-wheel-or-url> \
    --torchvision-url <torchvision-wheel-or-url>
```

Run `./conda_install.sh --help` for all options.

## Check the installation

```python
import pyTorchAutoForge
from pyTorchAutoForge import GetDevice

print(pyTorchAutoForge.__version__)
print(GetDevice())
```

The first line is the installed version. The second is the device PTAF would use: `cuda:0`, `mps` or `cpu`.

## Run the tests

`run_tests.sh` runs pytest with the Python of a conda environment. Pass pytest arguments after `--`:

```bash
./run_tests.sh -e autoforge -- -q
```

See [Testing](testing.md) for the script options, the opt-in markers and coverage.

## Build the documentation

`doc/makedoc.sh` builds the HTML pages into `site/`:

```bash
bash doc/makedoc.sh       # build
bash doc/makedoc.sh -s    # build and treat warnings as errors
bash doc/makedoc.sh -a    # build, then serve at http://127.0.0.1:8000
```

`-h HOST` and `-p PORT` change the address of the server. The script uses the conda environment named in
`$CONDA_ENV`, else the active environment, else `autoforge`. If a docs package is missing, it installs
`doc/requirements.txt` into that environment.

## Next steps

- [Model building](model_building.md): blocks, template networks, backbones and adapters.
- [Datasets](datasets.md): image datasets, labels and augmentations.
- [Runtime and export](runtime_export.md): saving models, ONNX and TensorRT.
- `examples/`: complete scripts, such as training a regression model in `example_RegressionSupervised.py`.
