# pyTorchAutoForge

pyTorchAutoForge (PTAF) is a Python library for developing neural networks with
[PyTorch](https://pytorch.org/), from building the model to deploying it. It collects the parts that
most projects rewrite: configurable network blocks, dataset and label readers, a trainer with
[MLflow](https://mlflow.org/) logging, [Optuna](https://optuna.org/) studies, evaluation and
explanation tools, and export to ONNX and TensorRT. PTAF aims to run on the Jetson Orin Nano with
JetPack 6.1, so deployment paths stay compatible with ONNX and embedded targets.

Version numbers follow [semantic versioning](https://semver.org/). The
[feature status](https://petercalifano.github.io/pyTorchAutoForge/dev/user_guide.html#feature-status)
lists the stable and experimental features and the supported platforms.

## Overview

PTAF is split into subpackages. Each one has a guide in the documentation.

| Subpackage | What it provides |
| --- | --- |
| `model_building` | convolutional and fully connected blocks, template networks, regression heads, pretrained backbones with input adapters, pooling layers that export to ONNX |
| `datasets` | image datasets read from disk, YAML and JSON label files, image augmentations, error models for label vectors |
| `optimization` | `ModelTrainingManager`, `TrainingStep` to combine supervised, self-supervised and distillation losses on one forward pass, training stages, recovery checkpoints, the `TrainingEngine` methods `train_epoch` and `evaluate`, and custom losses |
| `monitoring` | run loggers for MLflow and TensorBoard |
| `hparams_optim` | helpers to load and plot Optuna studies |
| `evaluation` | evaluation statistics, result plots, profiling, explanations with SHAP, Captum and shapiq |
| `api` | saving and loading models, ONNX and TensorRT export and inference, MATLAB and TCP interfaces |
| `classical_ml` | XGBoost regressors for tabular data, PySR symbolic regression |
| `utils` | device selection, tensor and array conversion, timing |
| `setup` | the base class of configuration dataclasses, PyTorch initialization options |

Three choices run through the library:

- **Configuration as dataclasses.** Most tools pair a class with a `...Config` dataclass, so a setup can
  be stored, compared and passed around as one object.
- **Light imports.** `import pyTorchAutoForge` loads neither PyTorch nor the optional packages. Each
  subpackage loads the first time you use one of its names, and every public name can be imported from
  the top-level package.
- **Optional extras.** Heavy or platform-specific packages (SHAP, Captum, XGBoost, PySR) install only
  with their extra, and a missing one raises an `ImportError` that names the extra.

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

The pages are Markdown files in [`doc/`](https://github.com/PeterCalifano/pyTorchAutoForge/tree/HEAD/doc).
To build them locally, install the `docs` extra and run `doc/makedoc.sh`:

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

Optional features have extras. The quick start below uses `explain` (SHAP and Captum) and `xgboost`:

```bash
python -m pip install "pyTorchAutoForge[explain,xgboost]"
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

Each section below is a complete script that runs on a CPU. The output follows each script, and the
guide link at the end of a section covers that part in depth.

### Check the installation

```python
import pyTorchAutoForge
from pyTorchAutoForge import GetDevice

print(pyTorchAutoForge.__version__)
print(GetDevice())
```

The first line is the installed version. The second is the device PTAF would use: `cuda:0`, `mps` or
`cpu`.

### Build a network

Stack two convolutional blocks from a configuration, and put two regression heads on the features.

```python
import torch

from pyTorchAutoForge.model_building import (
    MultiHeadRegressor,
    TemplateConvNet2d,
    TemplateConvNet2dConfig,
)

# Each block: 3x3 convolution, ReLU, 2x2 max pooling. A linear layer gives
# 8 features.
backbone_ = TemplateConvNet2d(
    TemplateConvNet2dConfig(
        in_channels=1,
        kernel_sizes=[3, 3],
        out_channels_sizes=[8, 16],
        pool_kernel_sizes=2,
        activ_type="relu",
        head_out_features=8,
    )
)
heads_ = MultiHeadRegressor(
    torch.nn.ModuleList([torch.nn.Linear(8, 2), torch.nn.Linear(8, 1)])
)

features_, _ = backbone_(torch.rand(4, 1, 32, 32))
print(tuple(features_.shape), tuple(heads_(features_).shape))
```

```text
(4, 8) (4, 3)
```

More in [Model building](https://petercalifano.github.io/pyTorchAutoForge/dev/model_building.html):
backbones such as EfficientNet, input adapters, and pooling for ONNX export.

### Read labels

Read a YAML label file and select label entries by name.

```python
import tempfile
from pathlib import Path

from pyTorchAutoForge.datasets import LabelsContainer, Parse_ptaf_datakeys

label_file_ = Path(tempfile.mkdtemp()) / "000001.yml"
label_file_.write_text("""
geometric:
  dCentreOfFigure: [510.25, 380.5]
  dDistanceToObjCentre: 1250000
auxiliary:
  dPhaseAngleInDeg: 73.5
""")

labels_ = LabelsContainer.load_from_yaml(label_file_)
keys_ = Parse_ptaf_datakeys(["centre_of_figure", "range_to_com", "phase_angle"])
print(labels_.get_labels(keys_).tolist())
```

```text
[510.25, 380.5, 1250000.0, 73.5]
```

More in [Datasets](https://petercalifano.github.io/pyTorchAutoForge/dev/datasets.html): image datasets on
disk, augmentations, and error models for label vectors.

### Train a model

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

After the per-epoch summaries the script prints the fitted parameters and the file name.

```text
[1.0, -2.0, 0.5] 0.3
model.pth
```

To learn from several signals at once, such as labels and an input reconstruction, build a
`TrainingStep` with one loss term per signal. Pass it as `training_step=` and set `loss_fn=None`.
[`example_TrainingStepMixedLosses.py`](https://github.com/PeterCalifano/pyTorchAutoForge/tree/HEAD/examples/example_TrainingStepMixedLosses.py)
shows a complete run.

More in [Training and monitoring](https://petercalifano.github.io/pyTorchAutoForge/dev/training_monitoring.html):
training stages, fine-tuning, Optuna and run logging.

### Evaluate a model

Compute error statistics and plots for a model whose error is known: it adds `[0.1, -0.2]` to its
input, and the targets equal the inputs.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")  # Save the figures without a display.
import torch
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.evaluation import (
    ModelEvaluator,
    ResultsPlotterConfig,
    ResultsPlotterHelper,
)


class Offset(torch.nn.Module):
    """Return the input shifted by a fixed offset."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + torch.tensor([0.1, -0.2])


samples_ = torch.randn(100, 2)
loader_ = DataLoader(TensorDataset(samples_, samples_), batch_size=25)

with TemporaryDirectory() as tmp_dir_:
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(
        save_figs=True, entriesNames=["x", "y"], units=["m", "m"],
        output_folder=str(Path(tmp_dir_, "eval"))))
    evaluator_ = ModelEvaluator(
        Offset(), torch.nn.MSELoss(), loader_, plotter_, device="cpu"
    )
    stats_ = evaluator_.evaluate()
    evaluator_.plot_results()

    print(stats_.statistics["mean_prediction_err"].round(3), stats_.num_samples)
    print(sorted(path_.name for path_ in Path(plotter_.output_folder).iterdir()))
```

```text
[ 0.1 -0.2] 100
['eval_stats.json', 'prediction_errors_all_components.png']
```

`evaluate()` returns a `RegressionReport`. Before these lines it prints the output folder and a table
of the statistics.
More in [Evaluation](https://petercalifano.github.io/pyTorchAutoForge/dev/evaluation.html): result plots
and profiling.

### Explain predictions

Explain a model that multiplies two features. This example needs the `explain` extra.

```python
import pandas as pd

from pyTorchAutoForge.evaluation import ModelExplainer


def Product(table: pd.DataFrame) -> pd.Series:
    """Predict the product of the two features."""
    return table["a"] * table["b"]


inputs_ = pd.DataFrame({"a": [3.0], "b": [5.0]})
background_ = pd.DataFrame({"a": [0.0, 2.0], "b": [0.0, 4.0]})
result_ = ModelExplainer(Product).shap(inputs_, background=background_)
print(result_.to_frame().round(6).to_dict(orient="records"))
```

```text
[{'a': 6.0, 'b': 5.0}]
```

The two SHAP values add up to the prediction, 15, minus the mean prediction over the background, 4.
More in [Model explainability](https://petercalifano.github.io/pyTorchAutoForge/dev/model_explainer.html):
image patches, time intervals, gradient methods, and pair interactions.

### Export and run a model

Export a small network to ONNX and run it with ONNX Runtime. Both packages come with the base install.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pyTorchAutoForge.api.onnx import OnnxModelHandler, OnnxRuntimeApi

torch.manual_seed(0)
model_ = torch.nn.Sequential(
    torch.nn.Linear(3, 8),
    torch.nn.ReLU(),
    torch.nn.Linear(8, 2),
).eval()
inputs_ = torch.randn(4, 3)

with TemporaryDirectory() as tmp_dir_:
    # Export with one sample. The batch dimension stays dynamic.
    handler_ = OnnxModelHandler(
        model_,
        dummy_input_sample=inputs_[:1],
        onnx_export_path=str(Path(tmp_dir_) / "mlp.onnx"),
    )
    onnx_path_ = handler_.export_onnx(backend="torchscript")

    # Run 4 samples with ONNX Runtime and compare with PyTorch.
    outputs_ = OnnxRuntimeApi(onnx_filepath=onnx_path_).forward(inputs_)
    expected_ = model_(inputs_).detach().numpy()
    print(outputs_["output"].shape)
    print(np.allclose(outputs_["output"], expected_, atol=1e-6))
```

```text
(4, 2)
True
```

The export prints validation messages before these lines. More in
[Runtime and export](https://petercalifano.github.io/pyTorchAutoForge/dev/runtime_export.html): save
modes, TorchScript, and TensorRT engines.

### Fit a classical model

Fit an XGBoost regressor to `y = 3 x0 - 2 x1` plus noise, with early stopping on a validation set. This
example needs the `xgboost` extra.

```python
import numpy as np

from pyTorchAutoForge.classical_ml import (
    TabularRegressorConfig,
    XGBoostTabularDataRegressor,
)

rng_ = np.random.default_rng(42)
features_ = rng_.normal(size=(800, 2))
targets_ = 3.0 * features_[:, 0] - 2.0 * features_[:, 1]
targets_ += rng_.normal(0.0, 0.2, size=800)

config_ = TabularRegressorConfig(
    n_estimators=200, max_depth=3, early_stopping_rounds=8, n_jobs=4, verbosity=0
)
regressor_ = XGBoostTabularDataRegressor(config_)
result_ = regressor_.fit(
    features_[:600], targets_[:600], features_[600:], targets_[600:]
)
print(result_.best_iteration, round(result_.validation_metrics.r2, 3))
```

```text
175 0.994
```

More in [Classical machine learning](https://petercalifano.github.io/pyTorchAutoForge/dev/classical_ml.html):
saving and loading, MLflow logging, and PySR formula searches.

### Use the utilities

Pick a device, convert between NumPy and PyTorch, and count the trainable parameters of a model.

```python
import numpy as np
import torch

from pyTorchAutoForge.utils import (
    GetDeviceMulti,
    getNumOfTrainParams,
    numpy_to_torch,
    torch_to_numpy,
)

device_ = GetDeviceMulti()
model_ = torch.nn.Linear(256, 128).to(device_)
inputs_ = numpy_to_torch(np.ones((8, 256), dtype=np.float32)).to(device_)
outputs_ = torch_to_numpy(model_(inputs_))

print(type(outputs_).__name__, outputs_.shape, getNumOfTrainParams(model_))
```

```text
ndarray (8, 128) 32896
```

More in [Utilities](https://petercalifano.github.io/pyTorchAutoForge/dev/utilities.html): device
selection rules and timing helpers.

The [`examples/`](https://github.com/PeterCalifano/pyTorchAutoForge/tree/HEAD/examples) folder has
longer scripts, such as training a regression model in `example_RegressionSupervised.py` and
combining three losses in one training step in `example_TrainingStepMixedLosses.py`.
[Getting started](https://petercalifano.github.io/pyTorchAutoForge/dev/getting_started.html#example-scripts)
lists them.

The [training guide](https://petercalifano.github.io/pyTorchAutoForge/dev/training_engine.html) covers
training steps that combine loss terms, training stages, model files and recovery checkpoints. The
[model building guide](https://petercalifano.github.io/pyTorchAutoForge/dev/model_building.html) covers
2D convolution blocks and bilinear sampling with valid masks.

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
