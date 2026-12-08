# API Reference

Public API pages are generated from source with `sphinx-autoapi`.
Google-style docstrings are parsed through `sphinx.ext.napoleon`.

## Main Entry Points

- {mod}`pyTorchAutoForge.model_building`: neural-network blocks, backbones, model assembly, and model mutation utilities.
- {mod}`pyTorchAutoForge.datasets`: dataset containers, labels, image augmentations, and vector error models.
- {mod}`pyTorchAutoForge.optimization`: training-manager utilities and loss functions.
- {mod}`pyTorchAutoForge.evaluation`: model evaluation, plotting, profiling, and explainability.
- {mod}`pyTorchAutoForge.api`: ONNX, TensorRT, Torch, MATLAB, TCP, runtime, and MLflow integration surfaces.
- {mod}`pyTorchAutoForge.monitoring`: run logging helpers.
- {mod}`pyTorchAutoForge.utils`: device, conversion, timing, and general utility helpers.

## Explainability Shortcuts

Import these names from `pyTorchAutoForge.evaluation`.

- {class}`~pyTorchAutoForge.evaluation.explainability.explainer.ModelExplainer`
- {class}`~pyTorchAutoForge.evaluation.explainability.result.ExplainerResult`
- {class}`~pyTorchAutoForge.evaluation.explainability.result.DeletionTestResult`
- {func}`~pyTorchAutoForge.evaluation.explainability.groups.Patch_groups`
- {func}`~pyTorchAutoForge.evaluation.explainability.groups.Time_groups`

See the [model explainability guide](../model_explainer.md) for runnable examples.

## Generated API Tree

```{toctree}
:maxdepth: 2

module_index
generated/pyTorchAutoForge/index
```
