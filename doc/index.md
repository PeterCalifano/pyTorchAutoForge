# pyTorchAutoForge

pyTorchAutoForge (PTAF) is a Python library to build, train, evaluate and deploy neural networks with PyTorch. It
logs runs to MLflow or TensorBoard, searches hyperparameters with Optuna, and exports models to ONNX and TensorRT.
PTAF aims to run on the Jetson Orin Nano with JetPack 6.1.

Version numbers follow [semantic versioning](https://semver.org/). The
[feature status](user_guide.md#feature-status) lists the stable and experimental features and the supported
platforms.

```bash
python -m pip install pyTorchAutoForge
```

## Where to start

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: getting_started
:link-type: doc

Install PTAF and its optional packages, and check the installation.
:::

:::{grid-item-card} User guide
:link: user_guide
:link-type: doc

One guide per subpackage, with examples that run on a CPU.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc

Every public class and function, generated from the docstrings.
:::

:::{grid-item-card} Development
:link: development
:link-type: doc

How to run the tests, and the roadmap.
:::
::::

## Subpackages

| Subpackage | Contents | Guide |
| --- | --- | --- |
| `model_building` | convolutional and fully connected blocks, template networks, backbones with input adapters, pooling layers for ONNX export | [Model building](model_building.md) |
| `datasets` | image datasets read from disk, label containers, image augmentations, error models for label vectors | [Datasets](datasets.md) |
| `optimization` | `ModelTrainingManager`, training stages, the `TrainingEngine` methods `train_epoch` and `evaluate`, and custom losses | [Training and monitoring](training_monitoring.md), [Training steps, stages and recovery](training_engine.md) |
| `monitoring` | run loggers for MLflow and TensorBoard | [Training and monitoring](training_monitoring.md) |
| `hparams_optim` | helpers to load and plot Optuna studies | |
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
:hidden:
:maxdepth: 2

user_guide
api/index
development
```
