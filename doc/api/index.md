# API reference

Sphinx AutoAPI generates these pages from the source code. Docstrings follow the Google style.

## Main entry points

- {mod}`pyTorchAutoForge.model_building`: network blocks, backbones, model assembly and model mutation.
- {mod}`pyTorchAutoForge.datasets`: datasets, labels, image augmentations and error models for label vectors.
- {mod}`pyTorchAutoForge.optimization`: the training loop and loss functions.
- {mod}`pyTorchAutoForge.evaluation`: model evaluation, plots, profiling and explainability.
- {mod}`pyTorchAutoForge.api`: saving and loading models, ONNX and TensorRT export and inference, MATLAB, TCP and MLflow interfaces.
- {mod}`pyTorchAutoForge.classical_ml`: XGBoost regressors for tabular data and PySR symbolic regression.
- {mod}`pyTorchAutoForge.monitoring`: run loggers for MLflow and TensorBoard.
- {mod}`pyTorchAutoForge.hparams_optim`: Optuna study helpers.
- {mod}`pyTorchAutoForge.utils`: device selection, tensor and array conversion, timing.
- {mod}`pyTorchAutoForge.setup`: the base class of configuration dataclasses and PyTorch setup.

## Explainability shortcuts

Import these names from `pyTorchAutoForge.evaluation`.

- {class}`~pyTorchAutoForge.evaluation.explainability.explainer.ModelExplainer`
- {class}`~pyTorchAutoForge.evaluation.explainability.result.ExplainerResult`
- {class}`~pyTorchAutoForge.evaluation.explainability.result.DeletionTestResult`
- {func}`~pyTorchAutoForge.evaluation.explainability.groups.Patch_groups`
- {func}`~pyTorchAutoForge.evaluation.explainability.groups.Time_groups`

See the [model explainability guide](../model_explainer.md) for runnable examples.

## Generated API tree

```{toctree}
:maxdepth: 2

module_index
generated/pyTorchAutoForge/index
```
