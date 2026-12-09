"""Compute SHAP values with the SHAP library: exact, permutation and tree explainers.

The SHAP value of a group is the average change of the output when the group becomes visible, over the
orders in which the groups can appear. The values of a sample add up to its prediction minus the mean
output over the background.
"""

import sys
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import torch

from pyTorchAutoForge.evaluation.explainability._group_masking import GroupMasking
from pyTorchAutoForge.evaluation.explainability._model_call import ModelCall


@dataclass(frozen=True, eq=False)
class ShapValues:
    """SHAP values of a batch.

    Attributes:
        values: SHAP value of each group, shape ``[B, G]``.
        base_values: Mean output over the background, shape ``[B]``.
        standard_errors: Standard error of each value due to the random orders, shape ``[B, G]``. None
            for exact values and for a single permutation.
        algorithm: ``"exact"``, ``"permutation"`` or ``"tree"``.
    """

    values: np.ndarray
    base_values: np.ndarray
    standard_errors: np.ndarray | None
    algorithm: str


def Compute_shap(masking: GroupMasking, *, permutations: int, seed: int) -> ShapValues:
    """Compute SHAP values by calling the model with hidden groups.

    SHAP chooses the groups to hide and computes the values. The masking object builds the inputs and
    calls the model. All ``2**G`` combinations of groups are used if that is not more expensive than
    the permutations.

    Each permutation is a separate call of the SHAP explainer, which shows the groups in a random order
    and hides them again in the same order. The spread of these independent estimates gives the standard
    error. The ``error_std`` of SHAP is the spread of the single passes. It does not give the standard error,
    because the two passes of a permutation are correlated.

    Args:
        masking: Model, batch, background and groups.
        permutations: Number of random orders per sample.
        seed: Seed of the random orders.

    Returns:
        Values, base values and standard errors.

    Raises:
        ValueError: If ``permutations`` is not positive or the job needs too many model rows.
    """
    if permutations < 1:
        raise ValueError(f"permutations must be at least 1, got {permutations}.")

    # A permutation evaluates the empty input, then one more input for each group shown and each group hidden.
    evaluations_ = 2 * masking.num_groups + 1

    # Use all combinations if there are not more of them. The values then have no sampling error.
    is_exact_ = 2**masking.num_groups <= permutations * evaluations_
    if is_exact_:
        permutations, evaluations_ = 1, 2**masking.num_groups
    masking.check_cost(permutations * evaluations_)

    # Let SHAP choose the masks and compute the values. The masking object is the model that SHAP calls.
    explainers_ = _Import_shap().explainers
    masker_ = _MaskForwarder(masking.num_groups)
    names_ = list(masking.group_names)
    if is_exact_:
        explainer_ = explainers_.Exact(masking, masker_, feature_names=names_)
    else:
        explainer_ = explainers_.Permutation(masking, masker_, feature_names=names_, seed=seed)

    # Explain one sample per call. In a call with several samples, SHAP also computes main effects that nobody
    # asked for, from the second sample on.
    num_samples_ = masking.num_samples
    estimates_ = np.empty((permutations, num_samples_, masking.num_groups))
    base_values_ = np.empty(num_samples_)
    for estimate_ in estimates_:
        for sample_ in range(num_samples_):
            explanation_ = explainer_(np.array([sample_]), max_evals=evaluations_, batch_size=evaluations_, silent=True)
            estimate_[sample_] = explanation_.values[0]
            base_values_[sample_] = explanation_.base_values[0]

    # Estimate the error of the mean from the spread of the independent permutations.
    standard_errors_ = estimates_.std(axis=0, ddof=1) / np.sqrt(permutations) if permutations > 1 else None
    return ShapValues(estimates_.mean(axis=0), base_values_, standard_errors_, "exact" if is_exact_ else "permutation")


def Compute_tree_shap(call: ModelCall, background: tuple[torch.Tensor, ...]) -> ShapValues | None:
    """Compute exact SHAP values from the trees of a regressor, without hiding groups.

    Hidden features take their values from the background, as in ``Compute_shap``, so both functions
    give the same values.

    Args:
        call: Model bound to the batch to explain.
        background: Background samples from ``call.match``.

    Returns:
        Exact values, or None if the model is not a tree regressor with one output.

    Raises:
        ValueError: If an XGBoost model has a ``missing`` value other than NaN, or a scikit-learn model has categorical
            columns.
    """
    regressor_ = _Find_tree_regressor(call.model)
    if regressor_ is None:
        return None

    # Stop here, because SHAP treats only NaN as missing. The sum of its values can still be right, so a later
    # check would not find the error.
    if not np.isnan(getattr(regressor_, "missing", np.nan)):
        raise ValueError(f"SHAP gives wrong values for XGBoost models with missing={regressor_.missing}. "
                         "Pass model.predict to ModelExplainer instead of the model.")

    # SHAP treats the categories of scikit-learn models as ordered numbers. The attribute is None without categorical columns.
    if getattr(regressor_, "is_categorical_", None) is not None:
        raise ValueError("SHAP gives wrong values for scikit-learn models with categorical columns. "
                         "Pass model.predict to ModelExplainer instead of the model.")

    shap_ = _Import_shap()
    inputs_ = call.inputs[0].numpy()

    # Keep the whole background. SHAP takes 100 random samples of an array.
    masker_ = shap_.maskers.Independent(background[0].numpy(), max_samples=len(background[0]))
    explainer_ = shap_.TreeExplainer(regressor_, masker_, feature_perturbation="interventional")
    values_ = np.asarray(explainer_.shap_values(inputs_, check_additivity=False), dtype=np.float64)

    # Models with several outputs have one more dimension. Explain them through predict and the target.
    if values_.shape != inputs_.shape:
        return None
    return ShapValues(values_, np.full(len(inputs_), float(explainer_.expected_value)), None, "tree")


class _MaskForwarder:
    """SHAP masker that passes the mask on to the model function.

    The maskers of SHAP build the masked inputs on the CPU and treat nearly equal values as equal. This
    one returns the mask and the sample number, which are the arguments of ``GroupMasking``. The attributes
    are those that SHAP reads from a masker.
    """

    # No hierarchy of groups. SHAP may keep the masked arguments without copying them.
    clustering: None = None
    immutable_outputs = True

    def __init__(self, num_groups: int) -> None:
        # One row per mask, because GroupMasking averages over the background.
        self.shape = (1, num_groups)

    def __call__(self, mask: np.ndarray, sample_index: int) -> tuple[np.ndarray, np.ndarray]:
        return mask[np.newaxis], np.array([sample_index])

    def mask_shapes(self, sample_index: int) -> list[tuple[int]]:
        return [(self.shape[1],)]


def _Find_tree_regressor(model: Any) -> Any | None:
    """Return the XGBoost or scikit-learn tree regressor to read, or None for other models."""
    from sklearn import ensemble, tree

    # Compare the name of the PTAF wrapper, because importing it also imports XGBoost and MLflow.
    regressor_ = model.model if type(model).__name__ == "XGBoostTabularDataRegressor" else model

    # Compare exact types, because a subclass can change predict.
    if type(regressor_) in (tree.DecisionTreeRegressor, ensemble.RandomForestRegressor, ensemble.ExtraTreesRegressor,
                            ensemble.GradientBoostingRegressor, ensemble.HistGradientBoostingRegressor):
        return regressor_

    # XGBoost is optional. If the model is an XGBoost model, the package is already imported.
    xgboost_ = sys.modules.get("xgboost")
    return regressor_ if xgboost_ is not None and type(regressor_) is xgboost_.XGBRegressor else None


def _Import_shap() -> ModuleType:
    """Import SHAP, which is an optional dependency."""
    try:
        return import_module("shap")
    except ImportError as error_:
        raise ImportError('SHAP values need the shap package: pip install "pyTorchAutoForge[explain]"') from error_
