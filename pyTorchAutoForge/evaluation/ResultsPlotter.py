"""Plot regression residuals using the same output units as the evaluator."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeAlias

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

UnitScalings: TypeAlias = dict[str, float] | Sequence[float] | NDArray[np.generic] | float


def _Unit_scale_factors(
    values: UnitScalings, names: Sequence[str] | None,
) -> NDArray[np.float64]:
    """Resolve named scale factors in the same order as the model outputs."""
    # Match the configured output names even when the dictionary was built in another order.
    if isinstance(values, dict):
        try:
            values = [values[name_] for name_ in (names if names is not None else values)]
        except KeyError as error_:
            raise ValueError(f"Missing unit scaling for {error_.args[0]!r}.") from error_

    # Allow one common factor or one per output. A plot can override the units later.
    factors_ = np.asarray(values, dtype=np.float64)
    if factors_.ndim > 1 or (names is not None and factors_.size not in (1, len(names))):
        raise ValueError("Provide one unit scaling or one per output.")
    if not factors_.size or not np.isfinite(factors_).all() or (factors_ == 0).any():
        raise ValueError("Unit scalings must be finite and nonzero.")
    return factors_


def _Output_names(
    count: int, names: Sequence[str] | None, units: Sequence[str] | None,
) -> Sequence[str]:
    """Use one label per output in reports and plots."""
    if count < 1:
        raise ValueError("Provide at least one output.")
    if names is None:
        names = [f"Output {index_}" for index_ in range(count)]
    if len(names) != count or (units is not None and len(units) != count):
        raise ValueError("Supply one name and unit per output.")
    return names


def _Output_grid(count: int, size: int) -> tuple[Figure, list[Axes]]:
    """Lay out one panel per output, without empty panels on the last row."""
    columns_ = int(np.ceil(np.sqrt(count)))
    rows_ = int(np.ceil(count / columns_))
    fig_, axes_ = plt.subplots(
        rows_, columns_, figsize=(columns_ * size, rows_ * size), squeeze=False
    )
    for extra_ in axes_.flat[count:]:
        fig_.delaxes(extra_)
    return fig_, list(axes_.flat[:count])


class PlotBackend(Enum):
    """Library that draws the error histograms."""

    MATPLOTLIB = "matplotlib"
    SEABORN = "seaborn"

@dataclass
class ResultsPlotterConfig:
    """Set output labels, units and histogram formatting."""

    save_figs: bool = False
    unit_scalings: UnitScalings | None = None
    num_of_bins: int = 100
    colours: list[str] = field(default_factory=list)
    units: tuple[str, ...] | list[str] | None = None
    entriesNames: tuple[str, ...] | list[str] | None = None
    output_folder: str = "eval_results"

class ResultsPlotterHelper:
    """Plot one signed error histogram per output, with an optional mean line.

    Args:
        stats: Saved errors to plot when a call does not supply statistics.
        backend_module_: Matplotlib or Seaborn histogram implementation.
        config: Output labels, scale factors, colours and output directory.
    """

    def __init__(
        self, stats: Mapping[str, object] | None = None,
        backend_module_: PlotBackend = PlotBackend.SEABORN,
        config: ResultsPlotterConfig | None = None,
    ) -> None:
        # Keep the caller's settings unchanged when choosing an unused output folder.
        config_ = config or ResultsPlotterConfig()
        self.loaded_stats = stats
        self.backend_module = backend_module_
        self.stats: Mapping[str, object] | None = None
        self.entriesNames = config_.entriesNames
        self.units = config_.units
        self.unit_scalings = config_.unit_scalings
        self.save_figs = config_.save_figs
        self.colours = config_.colours
        self.num_of_bins = config_.num_of_bins
        self.output_folder = config_.output_folder

        # Determine output folder. Reuse requested folder when possible; append numeric suffix only if needed.
        base_output_folder = self.output_folder
        folder_id = 0
        tmp_output_folder = base_output_folder

        while os.path.isdir(tmp_output_folder) and len(os.listdir(tmp_output_folder)) > 0:
            folder_id += 1
            tmp_output_folder = f"{base_output_folder}_{folder_id}"

        if os.path.isdir(tmp_output_folder) and len(os.listdir(tmp_output_folder)) == 0:
            print(f"Output folder {tmp_output_folder} exists but is empty. Using it...")

        # Define the output folder
        self.output_folder = tmp_output_folder

        # Create the output folder if it does not exist
        print(f"Output results will be saved to folder {tmp_output_folder}")
        os.makedirs(self.output_folder, exist_ok=True) if self.output_folder is not None else None

    def histPredictionErrors(
        self,
        stats: Mapping[str, object] | None = None,
        entriesNames: Sequence[str] | None = None,
        units: Sequence[str] | None = None,
        unit_scalings: UnitScalings | None = None,
        colours: list[str] | None = None,
        num_of_bins: int | None = None,
    ) -> None:
        """Show or save the error distributions in the requested units.

        Args:
            stats: Mapping with signed errors under `prediction_err` and optionally
                their means under `mean_prediction_err`.
            entriesNames: One label per output.
            units: One unit per output, when supplied.
            unit_scalings: One factor, a sequence or a mapping by label.
            colours: Histogram colours in output order.
            num_of_bins: Override the configured histogram bin count.

        Raises:
            TypeError: The statistics are not a mapping.
            ValueError: Errors are missing or their shape, means, labels or units disagree.
        """
        # Validate read-only mappings before creating a figure.
        stats_ = self.loaded_stats if stats is None else stats
        if stats_ is not None and not isinstance(stats_, Mapping):
            raise TypeError("Expected a mapping of evaluation statistics.")
        if stats_ is None or "prediction_err" not in stats_:
            raise ValueError("Provide prediction_err to plot the errors.")
        errors_ = np.asarray(stats_["prediction_err"])
        if errors_.ndim != 2 or not errors_.shape[0]:
            raise ValueError("Provide prediction_err with shape (samples, outputs).")
        count_ = errors_.shape[1]
        means_ = np.asarray(stats_["mean_prediction_err"]) if "mean_prediction_err" in stats_ else None
        if means_ is not None and means_.shape != (count_,):
            raise ValueError("Provide one mean_prediction_err value per output.")

        # Resolve the units once for both the histogram and the mean line.
        units = self.units if units is None else units
        names_ = _Output_names(count_, self.entriesNames if entriesNames is None else entriesNames, units)
        scalings_ = self.unit_scalings if unit_scalings is None else unit_scalings
        scales_ = _Unit_scale_factors(1.0 if scalings_ is None else scalings_, names_)
        factors_ = np.broadcast_to(scales_, (count_,))
        if num_of_bins is None:
            num_of_bins = self.num_of_bins
        self.stats = stats_

        # Use a palette matching the number of outputs if no complete list was supplied.
        colours_ = self.colours if colours is None else colours
        palette_: Sequence[str | tuple[float, float, float] | tuple[float, float, float, float]]
        if len(colours_) >= count_:
            palette_ = colours_
        elif self.backend_module == PlotBackend.MATPLOTLIB:
            colormap_ = plt.get_cmap("viridis", count_)
            palette_ = list(colormap_(np.arange(count_)))
        elif self.backend_module == PlotBackend.SEABORN:
            palette_ = sns.color_palette("husl", count_)
        else:
            raise ValueError("Invalid backend module selected.")

        # Use the same grid for single and multiple outputs.
        fig_, axes_ = _Output_grid(count_, size=10)
        for index_, (name_, axis_) in enumerate(zip(names_, axes_, strict=True)):
            data_ = errors_[:, index_] * factors_[index_]
            colour_ = palette_[index_]
            if self.backend_module == PlotBackend.MATPLOTLIB:
                axis_.hist(
                    data_, bins=num_of_bins, color=colour_, alpha=0.8, edgecolor="black", label=name_
                )
            else:
                sns.histplot(data_, bins=num_of_bins, color=colour_, kde=True, ax=axis_)

            # A caller may supply residuals without a summary statistic.
            if means_ is not None:
                mean_ = means_[index_] * factors_[index_]
                axis_.axvline(
                    mean_, color=colour_, linestyle="--", linewidth=1, label=f"Mean: {mean_:.2f}"
                )
            unit_ = units[index_] if units is not None else "N/D"
            axis_.set(title=name_, xlabel=f"Error [{unit_}]", ylabel="# Samples")
            axis_.grid(True)
            if axis_.get_legend_handles_labels()[1]:
                axis_.legend()

        # Save this figure even when another plot was already open.
        fig_.tight_layout()
        if self.save_figs:
            path_ = os.path.join(self.output_folder, "prediction_errors_all_components.png")
            fig_.savefig(path_, bbox_inches="tight")
        else:
            plt.show()
