"""Compute pair interactions with the shapiq library.

Two groups interact if their joint effect is not the sum of their single effects, as in a product. SHAP
values split such an effect between the two groups. Interactions show it as a value of the pair.
"""

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType

import numpy as np

from pyTorchAutoForge.evaluation.explainability._group_masking import GroupMasking


@dataclass(frozen=True, eq=False)
class Interactions:
    """Own effects and pair interactions of a batch.

    Attributes:
        values: Symmetric matrices of shape ``[B, G, G]``, in the layout of SHAP: own effects on the diagonal, and
            half of the interaction of a pair in each of its two entries. The sum of a row is the SHAP value of
            the group, or an estimate of it.
        base_values: Mean output over the background, shape ``[B]``.
        standard_errors: Standard error of each value due to the random combinations, shape ``[B, G, G]``. It is the
            spread of two estimates, so it does not show an effect that both of them miss. None for exact values.
        algorithm: ``"exact"`` or ``"regression"``.
    """

    values: np.ndarray
    base_values: np.ndarray
    standard_errors: np.ndarray | None
    algorithm: str


def Compute_interactions(masking: GroupMasking, *, max_evaluations: int, seed: int) -> Interactions:
    """Compute the own effect of each group and the interaction of each pair of groups.

    shapiq chooses the groups to hide and computes the values, the k-SII index of order 2. The masking
    object builds the inputs and calls the model. All ``2**G`` combinations of groups are used if
    ``max_evaluations`` allows it.

    Otherwise shapiq fits the values to random combinations. The values always add up to the prediction, so
    their sum does not show how good the fit is. For this reason two independent fits share the evaluations.
    Their mean is the result, and their difference gives the standard error.

    Args:
        masking: Model, batch, background and groups.
        max_evaluations: Maximum number of combinations of visible groups for each sample.
        seed: Seed of the random combinations.

    Returns:
        Values, base values and standard errors.

    Raises:
        ValueError: If there is only one group, two groups have the same name, ``max_evaluations`` is too small for
            the number of pairs, or the job needs too many model rows.
    """
    num_groups_ = masking.num_groups
    if num_groups_ < 2:
        raise ValueError("Interactions need at least two groups.")

    # Tables and plots identify a pair by its names. Columns such as 1 and "1" have the same name.
    if len(set(masking.group_names)) < num_groups_:
        raise ValueError("Several groups have the same name. Pass different feature_names to ModelExplainer.")

    # Use all combinations if possible. Otherwise ask for twice as many evaluations as unknown values in each of the
    # two fits. With fewer, the two fits differ so much that their mean is useless.
    is_exact_ = 2**num_groups_ <= max_evaluations
    min_evaluations_ = min(2**num_groups_, 2 * num_groups_ * (num_groups_ + 1))
    if max_evaluations < min_evaluations_:
        raise ValueError(f"The pairs of {num_groups_} groups need max_evaluations of at least {min_evaluations_}, "
                         f"got {max_evaluations}. Increase it, or use fewer and larger groups.")
    masking.check_cost(2**num_groups_ if is_exact_ else max_evaluations)

    # Derive the seeds of the two fits from the seed of the caller, so that the next seed gives two new fits.
    shapiq_ = _Import_shapiq()
    fit_seeds_ = [0] if is_exact_ else np.random.SeedSequence(seed).generate_state(2).tolist()
    estimates_ = np.empty((len(fit_seeds_), masking.num_samples, num_groups_, num_groups_))
    base_values_ = np.empty(masking.num_samples)
    for sample_ in range(masking.num_samples):

        # Give shapiq the output of one sample as a function of the visible groups.
        def evaluate_(visible: np.ndarray, sample: int = sample_) -> np.ndarray:
            return masking(visible, np.full(len(visible), sample))

        for estimate_, fit_seed_ in zip(estimates_, fit_seeds_):
            if is_exact_:
                effects_ = shapiq_.ExactComputer(evaluate_, n_players=num_groups_)("k-SII", order=2)
            else:
                approximator_ = shapiq_.KernelSHAPIQ(n=num_groups_, max_order=2, index="k-SII", random_state=fit_seed_)
                effects_ = approximator_.approximate(max_evaluations // 2, evaluate_)

            # Write half of each pair to both sides of the diagonal, and the own effects to the diagonal.
            estimate_[sample_] = effects_.get_n_order_values(2) / 2
            np.fill_diagonal(estimate_[sample_], effects_.get_n_order_values(1))
            base_values_[sample_] = effects_.baseline_value

    # The standard error of the mean of two estimates is half of their difference.
    standard_errors_ = None if is_exact_ else np.abs(estimates_[0] - estimates_[1]) / 2
    return Interactions(estimates_.mean(axis=0), base_values_, standard_errors_, "exact" if is_exact_ else "regression")


def _Import_shapiq() -> ModuleType:
    """Import shapiq, which is an optional dependency."""
    try:
        return import_module("shapiq")
    except ImportError as error_:
        raise ImportError('Interactions need shapiq: pip install "pyTorchAutoForge[explain-interactions]"') from error_
