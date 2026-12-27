# User guide

Each guide covers one part of PTAF. The examples run on a CPU and print their results, so you can copy them and
compare the output. New users should start with [Getting started](getting_started.md).

| Guide | What it covers |
| --- | --- |
| [Getting started](getting_started.md) | install, extras, a development environment, a first check |
| [Model building](model_building.md) | blocks, template networks, heads, backbones and input adapters |
| [Datasets](datasets.md) | image datasets on disk, labels, augmentations, error models for label vectors |
| [Runtime and export](runtime_export.md) | saving and loading models, ONNX and TensorRT export, inference |
| [Training and monitoring](training_monitoring.md) | the training loop, its configuration, MLflow and TensorBoard logging |
| [Training steps, stages and recovery](training_engine.md) | custom steps, sequences, online data and checkpoints |
| [Evaluation](evaluation.md) | model evaluation, result plots, profiling |
| [Model explainability](model_explainer.md) | SHAP and Captum explainers and their results |
| [Classical machine learning](classical_ml.md) | XGBoost regression and PySR symbolic regression |
| [Utilities](utilities.md) | device selection, tensor and array conversion, timing |

(feature-status)=
## Feature status

CI tests the stable features on every pull request. They keep their public names and behavior until the next major
version. Experimental features can change in any release.

| Feature | Status | Limits |
| --- | --- | --- |
| Network blocks, template networks, backbones and input adapters | stable | `EfficientNetConfig` builds only b0, and `ModelAutoBuilder.build()` is not implemented |
| Image datasets, labels, augmentations and error models for label vectors | stable | |
| Trainer, training steps, stages and recovery files | stable | |
| MLflow and TensorBoard run loggers | stable | |
| Model files, ONNX export and ONNX Runtime inference | stable | |
| Evaluation, result plots and profiling | stable | |
| Device selection, conversion and timing | stable | |
| TensorRT export and inference | experimental | the tests replace the TensorRT engine with a stand-in |
| SHAP, Captum and shapiq explanations | experimental | CI does not install these packages |
| XGBoost and PySR | experimental | CI does not install these packages |
| Optuna study plots | experimental | only the loading of a study has a test |
| Camera detector models in `FrameCameraErrorModels` | experimental | incomplete and without tests |
| TCP server, MATLAB and Telegram interfaces | experimental | few tests, and the TCP server has no authentication |

## Supported platforms

| Platform | Support |
| --- | --- |
| Linux x86_64, CPU | CI runs the tests with Python 3.12. The package also accepts Python 3.10 and 3.11, which CI does not test |
| Linux x86_64, CUDA | the GPU tests run by hand with `--run-gpu`, not in CI |
| Jetson Orin, JetPack 6.1 | `conda_install.sh --jetson` installs PTAF with the PyTorch wheels of the board. No automatic tests |
| macOS, Windows | not tested |

```{toctree}
:hidden:
:maxdepth: 2

getting_started
model_building
datasets
runtime_export
training_monitoring
training_engine
evaluation
model_explainer
classical_ml
utilities
```
