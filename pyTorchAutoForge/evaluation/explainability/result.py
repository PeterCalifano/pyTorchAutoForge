"""Result of an explanation, independent of the library that computed it."""

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@dataclass(frozen=True, eq=False)
class ExplainerResult:
    """Contribution of each input to one model output, for each sample of a batch.

    All arrays are NumPy arrays on the CPU. The result does not hold the model.

    Attributes:
        method: Name of the ModelExplainer method that computed the values.
        values: Contributions. SHAP gives one column per group, shape ``[B, G]``. Gradient methods
            give the shape of the inputs, as a tuple if the inputs are a tuple. Grad-CAM gives one map of
            shape ``[B, 1, H, W]`` for the image. Interactions give a matrix per sample, shape ``[B, G, G]``.
        predictions: Explained output of each sample, shape ``[B]``.
        inputs: Explained batch, as a tuple if the inputs are a tuple.
        base_values: Output for the baseline or background, shape ``[B]``. None for methods whose
            values do not add up to the prediction.
        standard_errors: Sampling error of ``values``. None if the method does not estimate it.
        groups: Group number of each input element, with the structure of one sample. The number is
            also the column of ``values``. None for gradient methods.
        feature_names: Name of each column of ``values``, if it has shape ``[B, G]``.
        target_name: Name of the explained output, used in plots.
        columns: Column labels of the inputs, if they were a data frame.
        settings: Settings of the method, such as the number of steps.

    Example:
        >>> values = np.array([[1.0, -4.0], [3.0, -2.0]])
        >>> result = ExplainerResult("shap", values, predictions=values.sum(axis=1), inputs=values, feature_names=("a", "b"))
        >>> result.importance()["mean_absolute"].to_dict()
        {'b': 3.0, 'a': 2.0}
    """

    method: str
    values: np.ndarray | tuple[np.ndarray, ...]
    predictions: np.ndarray
    inputs: np.ndarray | tuple[np.ndarray, ...]
    base_values: np.ndarray | None = None
    standard_errors: np.ndarray | None = None
    groups: np.ndarray | tuple[np.ndarray, ...] | None = None
    feature_names: tuple[str, ...] | None = None
    target_name: str = "output"
    columns: tuple[Any, ...] | None = None
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def residuals(self) -> np.ndarray | None:
        """Part of each prediction that the values do not explain: prediction - base - sum of values."""
        if self.base_values is None:
            return None

        arrays_ = self.values if isinstance(self.values, tuple) else (self.values,)
        residuals_: np.ndarray = self.predictions - self.base_values
        for array_ in arrays_:
            residuals_ = residuals_ - array_.reshape(len(array_), -1).sum(axis=1, dtype=np.float64)
        return residuals_

    def to_frame(self) -> pd.DataFrame:
        """Return the values as a table with one row per sample and one column per feature.

        Raises:
            ValueError: If the result has one value per pixel or time step instead of one per feature.
        """
        if self.feature_names is None or isinstance(self.values, tuple) or self.values.ndim != 2:
            raise ValueError("The result has no table of values [B, G]. Use plot_image for images, pair_importance for "
                             "interactions, or shap with groups.")
        return pd.DataFrame(self.values.astype(np.float64), columns=pd.Index(self.feature_names, name="feature"))

    def importance(self) -> pd.DataFrame:
        """Summarize the values of each feature over the batch.

        Returns:
            One row per feature, with the largest mean absolute value first. The columns are the mean
            absolute value, then the mean, standard deviation, minimum, quartiles and maximum of the signed
            values.

        Raises:
            ValueError: If the result does not have one value per feature.
        """
        values_ = self.to_frame()
        statistics_ = pd.DataFrame({
            "mean_absolute": values_.abs().mean(),
            "mean": values_.mean(),
            "std": values_.std(ddof=0),
            "min": values_.min(),
            "q25": values_.quantile(0.25),
            "median": values_.median(),
            "q75": values_.quantile(0.75),
            "max": values_.max(),
        })
        return statistics_.sort_values("mean_absolute", ascending=False, kind="stable")

    def pair_importance(self) -> pd.DataFrame:
        """Summarize the interaction of each pair of features over the batch.

        Returns:
            One row per pair, with the largest mean absolute interaction first. The columns are the mean absolute
            value and the mean of the signed value. A positive interaction increases the output.

        Raises:
            ValueError: If the result does not come from ``ModelExplainer.interactions``.
        """
        if self.method != "interactions" or self.feature_names is None:
            raise ValueError("Only the result of ModelExplainer.interactions has values for pairs.")

        # Take each pair once, and add up its two halves.
        first_, second_ = np.triu_indices(len(self.feature_names), k=1)
        pairs_ = 2 * np.asarray(self.values)[:, first_, second_]
        names_ = np.array(self.feature_names)
        statistics_ = pd.DataFrame({"mean_absolute": np.abs(pairs_).mean(axis=0), "mean": pairs_.mean(axis=0)},
                                   index=pd.MultiIndex.from_arrays([names_[first_], names_[second_]], names=["first", "second"]))
        return statistics_.sort_values("mean_absolute", ascending=False, kind="stable")

    def plot_importance(self, *, max_features: int = 20, group_similar: bool = False) -> "Figure":
        """Plot the mean absolute value of each feature as bars. See ``plots.Plot_importance``."""
        from pyTorchAutoForge.evaluation.explainability import plots

        return plots.Plot_importance(self, max_features=max_features, group_similar=group_similar)

    def plot_distribution(self, *, max_features: int = 20) -> "Figure":
        """Plot the distribution of the values of each feature as violins. See ``plots.Plot_distribution``."""
        from pyTorchAutoForge.evaluation.explainability import plots

        return plots.Plot_distribution(self, max_features=max_features)

    def plot_interactions(self, *, max_features: int = 12) -> "Figure":
        """Plot the mean own effects and interactions as a matrix. See ``plots.Plot_interactions``."""
        from pyTorchAutoForge.evaluation.explainability import plots

        return plots.Plot_interactions(self, max_features=max_features)

    def plot_image(self, sample: int = 0) -> "Figure":
        """Plot the image of one sample next to its values. See ``plots.Plot_image``."""
        from pyTorchAutoForge.evaluation.explainability import plots

        return plots.Plot_image(self, sample)

    def save(self, path: str | Path) -> None:
        """Write the result to one ``.npz`` file, without pickled objects.

        Args:
            path: File to write. The name is used as it is, so ``Load`` takes the same path.

        Raises:
            ValueError: If the inputs were a data frame with column labels other than text and numbers.
        """
        if not all(isinstance(label_, (str, int, float)) for label_ in self.columns or ()):
            raise ValueError("Only data frames with text or numbers as column labels can be saved. Rename the columns first.")

        # Arrays become entries of the archive, and the entries of a tuple get a number: values/0, values/1.
        # All other fields go into one JSON text.
        arrays_: dict[str, np.ndarray] = {}
        texts_: dict[str, Any] = {}
        for field_ in fields(self):
            value_ = getattr(self, field_.name)
            if isinstance(value_, np.ndarray):
                arrays_[field_.name] = value_
            elif isinstance(value_, tuple) and isinstance(value_[0], np.ndarray):
                arrays_ |= {f"{field_.name}/{index_}": array_ for index_, array_ in enumerate(value_)}
            else:
                texts_[field_.name] = value_

        # Settings can be NumPy numbers, which JSON does not know.
        arrays_["json"] = np.array(json.dumps(texts_, default=np.generic.item))
        with Path(path).open("wb") as file_:
            np.savez(file_, **arrays_)  # type: ignore[arg-type]  # NumPy types every keyword like allow_pickle.

    @staticmethod
    def Load(path: str | Path) -> "ExplainerResult":
        """Read a result that was written with ``save``.

        Args:
            path: File to read.

        Returns:
            Result with the same fields as the saved one.
        """
        with np.load(path, allow_pickle=False) as archive_:
            contents_: dict[str, Any] = json.loads(archive_["json"].item())
            for key_ in archive_.files:
                name_, _, index_ = key_.partition("/")
                if index_:
                    contents_.setdefault(name_, []).append(archive_[key_])
                elif name_ != "json":
                    contents_[name_] = archive_[key_]

        # JSON has no tuples, and the fields have no lists.
        contents_ = {name_: tuple(value_) if isinstance(value_, list) else value_ for name_, value_ in contents_.items()}
        return ExplainerResult(**contents_)


@dataclass(frozen=True, eq=False)
class DeletionTestResult:
    """Effect of hiding the most important groups, compared with random groups.

    Attributes:
        top_change: Absolute change of the mean output over the background when the top groups are hidden,
            shape ``[B]``.
        random_change: The same for random groups, averaged over the random choices, shape ``[B]``.
        num_hidden: Number of hidden groups.
    """

    top_change: np.ndarray
    random_change: np.ndarray
    num_hidden: int

    @property
    def ratio(self) -> float:
        """Mean change for the top groups divided by the mean change for random groups.

        A ratio well above 1 means that the explanation found groups that drive the output. A ratio near 1
        means that its choice is not better than chance, or that all groups matter equally. The ratio is infinite
        if the random groups have no effect.
        """
        top_, random_ = float(self.top_change.mean()), float(self.random_change.mean())
        if random_ == 0:
            return float("inf") if top_ > 0 else float("nan")
        return top_ / random_
