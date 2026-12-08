"""Explain which inputs drive the output of a model, with SHAP and Captum.

Create a ModelExplainer for the model, call one of its methods on a batch, and use the ExplainerResult
for statistics and plots. The other modules are internal:

- ``_model_call`` calls every kind of model in the same way.
- ``_group_masking`` hides parts of the input, for SHAP and for the deletion test.
- ``_shap_backend``, ``_shapiq_backend`` and ``_captum_backend`` connect the SHAP, shapiq and Captum libraries.
"""

from pyTorchAutoForge.evaluation.explainability.explainer import ModelExplainer
from pyTorchAutoForge.evaluation.explainability.groups import Patch_groups, Time_groups
from pyTorchAutoForge.evaluation.explainability.result import DeletionTestResult, ExplainerResult

__all__ = [
    "DeletionTestResult",
    "ExplainerResult",
    "ModelExplainer",
    "Patch_groups",
    "Time_groups",
]
