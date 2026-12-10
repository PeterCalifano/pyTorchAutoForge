"""Check an explanation: hide the groups it calls important and measure how much the output changes.

Random groups are hidden for comparison. An explanation that found the important groups changes the output
more than they do. The test needs no ground truth, so it works on real data.
"""

import numpy as np
import torch

from pyTorchAutoForge.evaluation.explainability._group_masking import GroupMasking
from pyTorchAutoForge.evaluation.explainability.result import DeletionTestResult, ExplainerResult


def Run_deletion_test(masking: GroupMasking,
                      result: ExplainerResult,
                      *,
                      hidden_fraction: float,
                      random_orders: int,
                      seed: int) -> DeletionTestResult:
    """Hide the top groups of each sample, then the same number of random groups.

    Args:
        masking: Model, batch, background and groups to hide.
        result: Explanation of the same batch.
        hidden_fraction: Fraction of the groups to hide. At least one group is hidden and one stays visible.
        random_orders: Number of random choices per sample.
        seed: Seed of the random choices.

    Returns:
        Absolute change of the output for the top groups, and its mean for the random groups.

    Raises:
        ValueError: If there is nothing to choose from, or the values do not belong to the groups.
    """
    candidates_, values_ = _Sum_over_groups(masking, result)
    num_samples_, num_candidates_ = values_.shape
    if not 0 < hidden_fraction < 1 or random_orders < 1 or num_candidates_ < 2:
        raise ValueError("The deletion test needs at least two groups, 0 < hidden_fraction < 1 and random_orders >= 1, "
                         f"got {num_candidates_} groups, {hidden_fraction} and {random_orders}.")

    # Choose the positions to hide, shape [B, 1 + random_orders, num_hidden], with the top groups first.
    num_hidden_ = min(max(1, round(hidden_fraction * num_candidates_)), num_candidates_ - 1)
    random_scores_ = np.random.default_rng(seed).random((num_samples_, random_orders, num_candidates_))
    random_groups_ = random_scores_.argsort(axis=2)[:, :, :num_hidden_]
    hidden_ = np.concatenate([_Find_top_groups(values_, num_hidden_)[:, np.newaxis], random_groups_], axis=1)

    # Mark every group as visible, then hide the chosen ones.
    visible_ = np.ones((num_samples_, 1 + random_orders, masking.num_groups), dtype=bool)
    np.put_along_axis(visible_, candidates_[hidden_], False, axis=2)

    # Evaluate all choices in one call, then compare each output with the prediction of its sample.
    sample_index_ = np.repeat(np.arange(num_samples_), 1 + random_orders)
    outputs_ = masking(visible_.reshape(-1, masking.num_groups), sample_index_).reshape(num_samples_, -1)
    changes_ = np.abs(outputs_ - result.predictions[:, np.newaxis])

    return DeletionTestResult(top_change=changes_[:, 0], random_change=changes_[:, 1:].mean(axis=1), num_hidden=num_hidden_)


def _Find_top_groups(values: np.ndarray, num_hidden: int) -> np.ndarray:
    """Find the groups that change the output most when they are hidden together, according to the values.

    These are the groups with the highest or the lowest values. The largest absolute values are not a good
    choice: a positive and a negative group cancel out, and a right explanation would fail the test.

    Returns:
        Positions of the groups in the columns of ``values``, shape ``[B, num_hidden]``.
    """
    # Take both ends of the sorted values, and keep the end with the larger sum.
    order_ = values.argsort(axis=1)
    lowest_, highest_ = order_[:, :num_hidden], order_[:, -num_hidden:]
    lowest_sum_ = np.take_along_axis(values, lowest_, axis=1).sum(axis=1, keepdims=True)
    highest_sum_ = np.take_along_axis(values, highest_, axis=1).sum(axis=1, keepdims=True)
    return np.where(np.abs(lowest_sum_) > np.abs(highest_sum_), lowest_, highest_)


def _Sum_over_groups(masking: GroupMasking, result: ExplainerResult) -> tuple[np.ndarray, np.ndarray]:
    """Compute one value per group from a SHAP result or from a result with one value per input element.

    Returns:
        Numbers of the groups that have values, shape ``[N]``, and their values, shape ``[B, N]``.
    """
    # SHAP values already belong to groups.
    if result.groups is not None:
        result_groups_ = result.groups if isinstance(result.groups, tuple) else (result.groups,)
        if not all(np.array_equal(groups_.cpu().numpy(), own_) for groups_, own_ in zip(masking.groups, result_groups_)):
            raise ValueError("SHAP values belong to the groups they were computed for. Do not pass other groups.")
        return np.arange(masking.num_groups), np.asarray(result.values)

    # Grad-CAM explains only the image of a tuple of inputs. Leave the groups of the other inputs visible.
    arrays_ = result.values if isinstance(result.values, tuple) else (result.values,)
    groups_per_array_ = [groups_.cpu() for groups_ in masking.groups]
    if len(arrays_) < len(groups_per_array_):
        groups_per_array_ = [next(groups_ for groups_ in groups_per_array_ if groups_.ndim == 3)]

    # Add up the values of the pixels or time steps in each group.
    sums_ = torch.zeros(masking.num_samples, masking.num_groups, dtype=torch.float64)
    for array_, groups_ in zip(arrays_, groups_per_array_):
        # The single channel of Grad-CAM holds for all channels of the image.
        elements_ = torch.as_tensor(array_, dtype=torch.float64).expand(-1, *groups_.shape)
        sums_.index_add_(1, groups_.flatten(), elements_.flatten(start_dim=1))

    # Return only the groups that have values, so that the random choices use the same groups.
    candidates_ = torch.cat([groups_.unique() for groups_ in groups_per_array_])
    return candidates_.numpy(), sums_[:, candidates_].numpy()
