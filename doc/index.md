# pyTorchAutoForge

```{image} assets/ptaf_logo_small.jpg
:alt: pyTorchAutoForge logo
:width: 180px
```

pyTorchAutoForge (PTAF) is a Python library to build, train, evaluate and deploy neural networks with PyTorch. It
logs runs to MLflow or TensorBoard, searches hyperparameters with Optuna, and exports models to ONNX and TensorRT.
PTAF aims to run on the Jetson Orin Nano with JetPack 6.1.

```{warning}
The public API still changes between releases. Pin the version for production work.
```

## Subpackages

| Subpackage | Contents | Guide |
| --- | --- | --- |
| `model_building` | convolutional and fully connected blocks, template networks, backbones with input adapters, pooling layers for ONNX export | [Model building](model_building.md) |
| `datasets` | image datasets read from disk, label containers, image augmentations, error models for label vectors | [Datasets](datasets.md) |
| `optimization` | the training loop `ModelTrainingManager`, its configuration and custom losses | [Training and monitoring](training_monitoring.md) |
| `monitoring` | run loggers for MLflow and TensorBoard | [Training and monitoring](training_monitoring.md) |
| `hparams_optim` | helpers to create and plot Optuna studies | |
| `evaluation` | model evaluation, result plots, profiling and explainers | [Evaluation](evaluation.md), [Model explainability](model_explainer.md) |
| `api` | saving and loading models, ONNX and TensorRT export and inference, MATLAB and TCP interfaces | [Runtime and export](runtime_export.md) |
| `classical_ml` | XGBoost regressors for tabular data and PySR symbolic regression | [Classical machine learning](classical_ml.md) |
| `utils` | device selection, tensor and array conversion, timing | [Utilities](utilities.md) |
| `setup` | `BaseConfigClass`, the base of configuration dataclasses, and `AutoForgeInit`, which sets the TF32 options of PyTorch | |

Every public name can be imported from the top-level package, for example
`from pyTorchAutoForge import DataloaderIndex`. A subpackage is imported the first time one of its names is used, so
`import pyTorchAutoForge` is fast and does not need the optional packages. [Getting started](getting_started.md)
lists the install extras.

```{toctree}
:caption: User guide
:maxdepth: 2

getting_started
model_building
datasets
runtime_export
training_monitoring
evaluation
model_explainer
classical_ml
utilities
```

```{toctree}
:caption: Reference
:maxdepth: 2

api/index
```

```{toctree}
:caption: Development
:maxdepth: 2

testing
roadmap
```
