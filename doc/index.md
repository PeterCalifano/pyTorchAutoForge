# pyTorchAutoForge

```{image} assets/ptaf_logo_small.jpg
:alt: pyTorchAutoForge logo
:width: 180px
```

`pyTorchAutoForge` is a PyTorch-oriented toolbox for model construction, training support, experiment monitoring, and deployment through ONNX and TensorRT workflows.

```{warning}
Public APIs are still evolving. Prefer pinned releases for production work.
```

## Core Areas

- Model-building blocks, backbones, adapters, and export-oriented pooling layers.
- Dataset containers, label containers, image augmentation utilities, and vector error models.
- Training-manager utilities, MLflow/Optuna integration, and monitoring helpers.
- Runtime and export APIs for PyTorch, ONNX, and TensorRT deployment paths.

```{toctree}
:caption: User Guide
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
