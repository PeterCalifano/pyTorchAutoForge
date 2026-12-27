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
