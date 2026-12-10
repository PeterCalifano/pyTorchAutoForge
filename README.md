# pyTorchAutoForge

pyTorchAutoForge (PTAF) is a Python library to build, train, evaluate and deploy neural networks with
[PyTorch](https://pytorch.org/). It logs runs to [MLflow](https://mlflow.org/) or TensorBoard, searches
hyperparameters with [Optuna](https://optuna.org/), explains predictions with SHAP and Captum, and exports
models to ONNX and TensorRT. PTAF aims to run on the Jetson Orin Nano with JetPack 6.1.

> **Work in progress.** The public API of PTAF still changes between releases. Pin the version for
> production work, and open an issue for problems or ideas.

## Documentation

The documentation is at <https://petercalifano.github.io/pyTorchAutoForge/>. It has four sections:

- [Getting started](https://petercalifano.github.io/pyTorchAutoForge/dev/getting_started.html): install
  PTAF and its optional packages, and check the installation.
- [User guide](https://petercalifano.github.io/pyTorchAutoForge/dev/user_guide.html): one guide per
  subpackage. Each example runs on a CPU and shows the output it prints.
- [API reference](https://petercalifano.github.io/pyTorchAutoForge/dev/api/index.html): every public class
  and function, generated from the docstrings.
- [Development](https://petercalifano.github.io/pyTorchAutoForge/dev/development.html): how to run the
  tests, and the roadmap with the known limits.

The site keeps a `stable` version built from `main`, a `dev` version built from `develop`, and one version
per release tag. The switcher at the top of each page changes the version.

The pages are Markdown files in [`doc/`](https://github.com/PeterCalifano/pyTorchAutoForge/tree/HEAD/doc). To build them locally, install the `docs` extra and run
`doc/makedoc.sh`:

```bash
python -m pip install -e ".[docs]"
bash doc/makedoc.sh -a    # build into site/ and serve at http://127.0.0.1:8000
bash doc/makedoc.sh -s    # build and treat every warning as an error, as the CI does
```

Each page has an "Edit on GitHub" link to its source file.

## Install

PTAF needs Python 3.10 or newer on Linux. On x86_64, pip installs PyTorch together with PTAF:

```bash
python -m pip install pyTorchAutoForge
```

Optional features have extras, for example `explain` for the SHAP and Captum explainers and `classical-ml`
for XGBoost and PySR:

```bash
python -m pip install "pyTorchAutoForge[explain,classical-ml]"
```

On a Jetson or another ARM board, pip skips PyTorch: install the wheels for the board first. To work on PTAF
itself, install it from source in editable mode, or let `conda_install.sh` create a conda environment:

```bash
git clone https://github.com/PeterCalifano/pyTorchAutoForge.git
cd pyTorchAutoForge
./conda_install.sh --create-env --editable --with-test --with-docs
```

[Getting started](https://petercalifano.github.io/pyTorchAutoForge/dev/getting_started.html) lists every
extra and the options of `conda_install.sh`, including `--jetson`.

## Quick start

Check the installation. The first line prints the installed version, the second the device PTAF would use
(`cuda:0`, `mps` or `cpu`):

```python
import pyTorchAutoForge
from pyTorchAutoForge import GetDevice

print(pyTorchAutoForge.__version__)
print(GetDevice())
```

`import pyTorchAutoForge` is fast: each subpackage loads the first time you use one of its names.

Export a small network to ONNX and run it with ONNX Runtime. Both packages come with the base install:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pyTorchAutoForge.api.onnx import ModelHandlerONNx, OnnxRuntimeApi

# Build a network with 3 inputs and 2 outputs.
torch.manual_seed(0)
model_ = torch.nn.Sequential(
    torch.nn.Linear(3, 8),
    torch.nn.ReLU(),
    torch.nn.Linear(8, 2),
).eval()
inputs_ = torch.randn(4, 3)

with TemporaryDirectory() as tmp_dir_:
    # Export with one sample. The batch dimension stays dynamic.
    handler_ = ModelHandlerONNx(
        model_,
        dummy_input_sample=inputs_[:1],
        onnx_export_path=str(Path(tmp_dir_) / "mlp.onnx"),
    )
    onnx_path_ = handler_.export_onnx(backend="legacy")

    # Run 4 samples with ONNX Runtime and compare with PyTorch.
    outputs_ = OnnxRuntimeApi(onnx_filepath=onnx_path_).forward(inputs_)
    expected_ = model_(inputs_).detach().numpy()
    print(outputs_["output"].shape)
    print(np.allclose(outputs_["output"], expected_, atol=1e-6))
```

The script prints these lines after the export and validation logs:

```text
(4, 2)
True
```

Continue with the guide for the part you need:

| Task | Guide |
| --- | --- |
| Build networks from blocks, templates and pretrained backbones | [Model building](https://petercalifano.github.io/pyTorchAutoForge/dev/model_building.html) |
| Load image datasets and labels, and augment them | [Datasets](https://petercalifano.github.io/pyTorchAutoForge/dev/datasets.html) |
| Train a model and log the runs to MLflow or TensorBoard | [Training and monitoring](https://petercalifano.github.io/pyTorchAutoForge/dev/training_monitoring.html) |
| Evaluate, plot and profile a model | [Evaluation](https://petercalifano.github.io/pyTorchAutoForge/dev/evaluation.html) |
| Explain predictions with SHAP, Captum and pair interactions | [Model explainability](https://petercalifano.github.io/pyTorchAutoForge/dev/model_explainer.html) |
| Save and load models, export to ONNX and TensorRT | [Runtime and export](https://petercalifano.github.io/pyTorchAutoForge/dev/runtime_export.html) |
| Fit XGBoost regressors and PySR formulas | [Classical machine learning](https://petercalifano.github.io/pyTorchAutoForge/dev/classical_ml.html) |
| Select a device, convert tensors, time code | [Utilities](https://petercalifano.github.io/pyTorchAutoForge/dev/utilities.html) |

The [`examples/`](https://github.com/PeterCalifano/pyTorchAutoForge/tree/HEAD/examples) folder has complete scripts, such as training a regression model in
`example_RegressionSupervised.py`.

## Run the tests

`run_tests.sh` runs pytest with the Python of a conda environment. Pass pytest arguments after `--`:

```bash
./run_tests.sh -e autoforge -- -q
```

GPU, slow and visual tests run only with `--run-gpu`, `--run-slow` and `--run-visual`. The
[testing guide](https://petercalifano.github.io/pyTorchAutoForge/dev/testing.html) describes the options and
the tests that need local datasets.

## Get help

Open an [issue](https://github.com/PeterCalifano/pyTorchAutoForge/issues) for a bug or a feature request.
For a bug, include the PTAF version, the Python and PyTorch versions, and a short script that shows the
problem. The [roadmap](https://petercalifano.github.io/pyTorchAutoForge/dev/roadmap.html) lists the known
limits and the planned work.

## License

PTAF is released under the [MIT License](https://github.com/PeterCalifano/pyTorchAutoForge/blob/HEAD/LICENSE).
