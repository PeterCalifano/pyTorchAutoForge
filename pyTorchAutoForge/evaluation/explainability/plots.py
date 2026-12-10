"""Figures of an explanation. Each function returns the figure and leaves showing and saving to the caller."""

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from scipy.cluster import hierarchy

if TYPE_CHECKING:
    from pyTorchAutoForge.evaluation.explainability.result import ExplainerResult

# Light enough for the black lines on the bars and inside the violins.
_FILL_COLOR = "#8fb3d9"


def Plot_importance(result: "ExplainerResult", *, max_features: int = 20, group_similar: bool = False) -> Figure:
    """Plot the mean absolute value of each feature as bars.

    The line on each bar covers the middle half of the samples, from the lower to the upper quartile of
    the absolute value. It shows the differences between samples, not the error of the bar.

    Args:
        result: Explanation with one value per feature.
        max_features: Number of features to plot, the most important ones.
        group_similar: Place features with similar contributions next to each other, instead of sorting
            them by importance.

    Returns:
        Figure with one bar per feature.
    """
    values_ = _Select_features(result, max_features)
    if group_similar:
        values_ = values_.iloc[:, _Order_by_similarity(values_.to_numpy())]

    figure_, axes_ = _Make_feature_axes(result, values_)
    sns.barplot(data=values_.abs(), orient="h", errorbar=("pi", 50), color=_FILL_COLOR, width=0.7, ax=axes_)
    axes_.set(xlabel=f"Mean absolute {result.method} value (line: middle half of the samples)", ylabel="")
    return figure_


def Plot_distribution(result: "ExplainerResult", *, max_features: int = 20) -> Figure:
    """Plot the distribution of the signed values of each feature over the batch as violins.

    Args:
        result: Explanation with one value per feature.
        max_features: Number of features to plot, the most important ones.

    Returns:
        Figure with one violin per feature, sorted by importance. The inner lines are the quartiles.
    """
    values_ = _Select_features(result, max_features)
    figure_, axes_ = _Make_feature_axes(result, values_)
    sns.violinplot(data=values_, orient="h", cut=0, density_norm="width", inner="quart", color=_FILL_COLOR, linewidth=1, ax=axes_)
    axes_.axvline(0.0, color="black", linewidth=1)
    axes_.set(xlabel=f"{result.method} value", ylabel="")
    return figure_


def Plot_interactions(result: "ExplainerResult", *, max_features: int = 12) -> Figure:
    """Plot the mean absolute own effects and pair interactions as a matrix.

    Args:
        result: Result of ``ModelExplainer.interactions``.
        max_features: Number of features to plot, at least two: the strongest pair, then those with the largest own
            effects and interactions.

    Returns:
        Figure with the own effects on the diagonal and the full interaction of each pair below it.

    Raises:
        ValueError: If the result has no interactions, or ``max_features`` is less than two.
    """
    if result.method != "interactions" or result.feature_names is None:
        raise ValueError("Only the result of ModelExplainer.interactions has values for pairs.")
    if max_features < 2:
        raise ValueError(f"A pair needs max_features of at least 2, got {max_features}.")

    # Show the full interaction of a pair, which the matrix splits into two halves.
    matrix_ = np.abs(np.asarray(result.values)).mean(axis=0)
    matrix_ = 2 * matrix_ - np.diag(np.diag(matrix_))

    # Go through the entries from the largest one and keep both features of each.
    entries_ = np.column_stack(np.tril_indices(len(matrix_)))
    ranked_ = entries_[np.argsort(-matrix_[entries_[:, 0], entries_[:, 1]], kind="stable")]

    # Put the strongest pair first, unless it is below 1% of the largest value, which the plot does not print. Plot the
    # kept features in their original order.
    strongest_ = ranked_[ranked_[:, 0] != ranked_[:, 1]][:1]
    if matrix_[strongest_[0, 0], strongest_[0, 1]] > 0.01 * matrix_.max():
        ranked_ = np.concatenate([strongest_, ranked_])
    shown_ = sorted(list(dict.fromkeys(ranked_.flatten().tolist()))[:max_features])
    names_ = pd.Index(result.feature_names)
    table_ = pd.DataFrame(matrix_, index=names_, columns=names_).iloc[shown_, shown_]

    # Print only values above 1% of the largest one. The others are rounding or estimation errors, or too small to matter.
    labels_ = [[f"{value_:.2g}" if value_ > 0.01 * matrix_.max() else "" for value_ in row_] for row_ in table_.to_numpy()]

    size_ = 2.5 + 0.55 * len(shown_)
    figure_, axes_ = plt.subplots(figsize=(size_ + 1.0, size_), layout="constrained")
    sns.heatmap(table_, mask=np.triu(np.ones(table_.shape, dtype=bool), k=1), cmap="Blues", vmin=0.0,
                annot=np.array(labels_), fmt="", square=True, cbar_kws={"label": "Mean absolute value"}, ax=axes_)
    axes_.tick_params(axis="y", rotation=0)
    plt.setp(axes_.get_xticklabels(), rotation=40, ha="right")
    subset_ = f", top {len(shown_)} of {len(matrix_)} features" if len(shown_) < len(matrix_) else ""
    estimated_ = "estimated " if result.standard_errors is not None else ""
    axes_.set_title(f"{result.target_name}\n{estimated_}own effects (diagonal) and interactions{subset_}")
    return figure_


def Plot_image(result: "ExplainerResult", sample: int = 0) -> Figure:
    """Plot the image of one sample and the map of its values side by side.

    Red regions increase the output and blue regions decrease it. The color scale is symmetric around zero.
    Gradient values are summed over the channels. With groups, each pixel shows the value of its group.

    Args:
        result: Explanation of a batch of images ``[B, C, H, W]``. In a tuple of inputs, the first input with
            this shape is used.
        sample: Position of the sample in the batch.

    Returns:
        Figure with the image in gray on the left and the values in color on the right.

    Raises:
        ValueError: If no input is a batch of images, or the result has interactions.
    """
    if result.method == "interactions":
        raise ValueError("An image cannot show the values of pairs. Use plot_interactions.")

    image_, map_ = _Extract_image(result, sample)
    limit_ = float(np.abs(map_).max()) or 1.0

    figure_, (image_axes_, map_axes_) = plt.subplots(1, 2, figsize=(8.5, 4.0), layout="constrained")
    image_axes_.imshow(image_, cmap="gray")
    image_axes_.set_title(f"Sample {sample}")
    colors_ = map_axes_.imshow(map_, cmap="RdBu_r", vmin=-limit_, vmax=limit_, interpolation="nearest")
    map_axes_.set_title(result.target_name)
    figure_.colorbar(colors_, ax=map_axes_, label=f"{result.method} value")
    for axes_ in (image_axes_, map_axes_):
        axes_.set(xticks=[], yticks=[])
    return figure_


def _Select_features(result: "ExplainerResult", max_features: int) -> pd.DataFrame:
    """Return the values of the most important features, one column per feature."""
    values_ = result.to_frame()
    order_ = np.argsort(-np.abs(values_.to_numpy()).mean(axis=0), kind="stable")
    return values_.iloc[:, order_[:max_features]]


def _Order_by_similarity(values: np.ndarray) -> np.ndarray:
    """Order the columns so that features with similar contributions are next to each other."""
    if values.shape[1] < 3:
        return np.arange(values.shape[1])

    # Scale each column to length 1 to compare the pattern over the samples and not the size. Columns of zeros stay zero.
    lengths_ = np.linalg.norm(values, axis=0)
    patterns_ = values / np.where(lengths_ > 0, lengths_, 1.0)
    order_: np.ndarray = hierarchy.leaves_list(hierarchy.linkage(patterns_.T, method="average", optimal_ordering=True))
    return order_


def _Make_feature_axes(result: "ExplainerResult", values: pd.DataFrame) -> tuple[Figure, Axes]:
    """Create axes with room for one row per feature and a title that says how many features are left out."""
    num_shown_ = values.shape[1]
    num_features_ = len(result.feature_names or ())
    subset_ = f", top {num_shown_} of {num_features_} features" if num_shown_ < num_features_ else ""

    # The style applies only inside the context.
    with sns.axes_style("whitegrid"):
        figure_, axes_ = plt.subplots(figsize=(7.0, 1.2 + 0.32 * num_shown_), layout="constrained")
    axes_.set_title(f"{result.target_name}{subset_}")
    return figure_, axes_


def _Extract_image(result: "ExplainerResult", sample: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the gray image and the map of values of one sample, both with shape ``[H, W]``."""
    inputs_ = result.inputs if isinstance(result.inputs, tuple) else (result.inputs,)
    image_index_ = next((index_ for index_, input_ in enumerate(inputs_) if input_.ndim == 4), None)
    if image_index_ is None:
        raise ValueError(f"No input has the shape [B, C, H, W], got {[input_.shape for input_ in inputs_]}.")
    image_ = inputs_[image_index_][sample].mean(axis=0)

    # SHAP: look up the value of the group of each pixel. The channels of a pixel normally share a group.
    if result.groups is not None:
        groups_ = result.groups[image_index_] if isinstance(result.groups, tuple) else result.groups
        return image_, np.asarray(result.values)[sample][groups_].mean(axis=0)

    # Gradients: one map per channel. Grad-CAM has one map, also for a tuple of inputs.
    maps_ = result.values[image_index_] if isinstance(result.values, tuple) else result.values
    return image_, maps_[sample].sum(axis=0)
