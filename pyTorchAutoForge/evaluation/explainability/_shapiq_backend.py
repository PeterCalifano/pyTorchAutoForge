"""Compute pair interactions with the shapiq library.

Two groups interact if their joint effect is not the sum of their single effects, as in a product. SHAP
values split such an effect between the two groups. Interactions show it as a value of the pair.
"""

from importlib import import_module
from types import ModuleType

import numpy as np

from pyTorchAutoForge.evaluation.explainability._group_masking import GroupMasking


def Compute_interactions(masking: GroupMasking, *, max_evaluations: int, seed: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Compute the own effect of each group and the interaction of each pair of groups.

    shapiq chooses the groups to hide and computes the values, the k-SII index of order 2. The masking
    object builds the inputs and calls the model. All ``2**G`` combinations of groups are used if
    ``max_evaluations`` allows it. Otherwise shapiq fits the values to random combinations.

    Args:
        masking: Model, batch, background and groups.
        max_evaluations: Maximum number of combinations of visible groups for each sample.
        seed: Seed of the random combinations.

    Returns:
        Symmetric matrices of shape ``[B, G, G]``, base values of shape ``[B]``, and ``"exact"`` or
        ``"regression"``. The layout is that of SHAP: own effects on the diagonal, and half of the
        interaction of a pair in each of its two entries. The sum of a row is the SHAP value of the group,
        or an estimate of it for ``"regression"``.

    Raises:
        ValueError: If there is only one group, ``max_evaluations`` is too small for the number of pairs, or
            the job needs too many model rows.
    """
    num_groups_ = masking.num_groups
    if num_groups_ < 2:
        raise ValueError("Interactions need at least two groups.")

    # Use all combinations if possible. Otherwise ask for twice as many evaluations as unknown values, as a rule of
    # thumb for a usable fit.
    is_exact_ = 2**num_groups_ <= max_evaluations
    min_evaluations_ = min(2**num_groups_, num_groups_ * (num_groups_ + 1))
    if max_evaluations < min_evaluations_:
        raise ValueError(f"The pairs of {num_groups_} groups need max_evaluations of at least {min_evaluations_}, "
                         f"got {max_evaluations}. Increase it, or use fewer and larger groups.")
    masking.check_cost(2**num_groups_ if is_exact_ else max_evaluations)

    shapiq_ = _Import_shapiq()
    values_ = np.zeros((masking.num_samples, num_groups_, num_groups_))
    base_values_ = np.empty(masking.num_samples)
    for sample_ in range(masking.num_samples):

        # Give shapiq the output of one sample as a function of the visible groups.
        def evaluate_(visible: np.ndarray, sample: int = sample_) -> np.ndarray:
            return masking(visible, np.full(len(visible), sample))

        if is_exact_:
            effects_ = shapiq_.ExactComputer(evaluate_, n_players=num_groups_)("k-SII", order=2)
        else:
            approximator_ = shapiq_.KernelSHAPIQ(n=num_groups_, max_order=2, index="k-SII", random_state=seed)
            effects_ = approximator_.approximate(max_evaluations, evaluate_)

        # Write the own effects to the diagonal, and half of each pair to both sides of it.
        base_values_[sample_] = effects_.baseline_value
        for first_ in range(num_groups_):
            values_[sample_, first_, first_] = effects_[(first_,)]
            for second_ in range(first_ + 1, num_groups_):
                values_[sample_, [first_, second_], [second_, first_]] = effects_[(first_, second_)] / 2

    return values_, base_values_, "exact" if is_exact_ else "regression"


def _Import_shapiq() -> ModuleType:
    """Import shapiq, which is an optional dependency."""
    try:
        return import_module("shapiq")
    except ImportError as error_:
        raise ImportError('Interactions need shapiq: pip install "pyTorchAutoForge[explain-interactions]"') from error_
