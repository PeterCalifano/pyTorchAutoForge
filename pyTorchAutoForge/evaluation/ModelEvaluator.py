"""Report supervised regression statistics and plot the evaluated samples."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from matplotlib.figure import Figure
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader

from pyTorchAutoForge.evaluation.metrics import RegressionMetrics
from pyTorchAutoForge.evaluation.ResultsPlotter import (
    ResultsPlotterHelper,
    UnitScalings,
    _Output_grid,
    _Output_names,
    _Unit_scale_factors,
)
from pyTorchAutoForge.optimization.training import EngineConfig, TrainingStep, TrainingEngine
from pyTorchAutoForge.optimization.training._detail.phase_state import step_modules
from pyTorchAutoForge.utils.conversion_utils import torch_to_numpy


@dataclass(frozen=True, eq=False)
class RegressionReport:
    """Summarize one evaluation in the requested display units.

    Attributes:
        errors: Signed errors with shape (samples, outputs), in loader order.
        error_labels: Output names with their units, in the same order as the errors.
        statistics: One vector per statistic, with one value per output.
        mean_loss: Mean loss in model units, weighted by each batch's loss count.
            This is None if no loss was supplied or all counts were zero.
    """

    errors: NDArray[np.generic]
    error_labels: tuple[str, ...]
    statistics: dict[str, NDArray[np.generic]]
    mean_loss: float | None

    @property
    def num_samples(self) -> int:
        """Return the number of observations included in the report."""
        return self.errors.shape[0]


class ModelEvaluator:
    """Evaluate one regressor and use its residuals in statistics and plots.

    Args:
        model: Model whose first batch input gives the predictions.
        loss_fn: Supervised mean loss, or None to collect only regression statistics.
        dataloader: Batches of input and target tensors, in the desired sample order.
        plotter: Labels, units and output settings for the statistics and plots.
        device: PyTorch device for the model and batch.
        error_fn: Return errors per sample from predictions and targets.
        plot_predictions_vs_targets: Keep samples for prediction plots.
        output_scale_factors: Convert model outputs to display units. Takes precedence
            over the plotter's conversion factors.
        augmentation_module: Optional paired transform, also applied during evaluation.
        boxplot_variable: One independent variable per sample for a box plot.
        boxplot_variable_label: Horizontal axis label for the box plot.
        dependence_variable: Independent variable for a dependence plot.
        dependence_variable_label: Its horizontal axis label.

    Raises:
        TypeError: The plotter is not a ResultsPlotterHelper.
        ValueError: A scale factor is missing, zero or nonfinite.
    """

    def __init__(self, model: nn.Module,
                 loss_fn: nn.Module | None,
                 dataloader: DataLoader[Sequence[torch.Tensor]],
                 plotter: ResultsPlotterHelper,
                 device: torch.device | str | None = None,
                 error_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
                 plot_predictions_vs_targets: bool = False,
                 output_scale_factors: NDArray[np.generic] | torch.Tensor | None = None,
                 augmentation_module: nn.Module | None = None,
                 boxplot_variable: NDArray[np.generic] | None = None,
                 boxplot_variable_label: str = "Independent variable #0",
                 dependence_variable: NDArray[np.generic] | None = None,
                 dependence_variable_label: str = "Independent variable #0") -> None:

        # Avoid probing the GPU driver for a caller-selected device.
        if device is None:
            from pyTorchAutoForge.utils import GetDeviceMulti

            device = GetDeviceMulti()

        # Keep the model and its inputs on the same device.
        self.loss_fcn = loss_fn
        self.dataloader = dataloader
        self.error_fn = error_fn
        self.device = device
        self.model = model.to(self.device)
        self.stats: RegressionReport | None = None
        self.plotter = plotter
        self.augmentation_module = augmentation_module

        if not isinstance(self.plotter, ResultsPlotterHelper):
            raise TypeError(
                "plotter must be an instance of ResultsPlotterHelper")

        # Store variables for additional plots
        self.boxplot_variable = boxplot_variable
        self.boxplot_variable_label = boxplot_variable_label
        self.dependence_variable = dependence_variable
        self.dependence_variable_label = dependence_variable_label

        # Flag to determine plots
        self.plot_predictions_vs_targets = plot_predictions_vs_targets

        # Storage attributes
        self.predicted_values: NDArray[np.generic] | None = None
        self.target_values: NDArray[np.generic] | None = None

        # Convert residuals once. Plots of raw predictions use the same conversion.
        factors_ = self.plotter.unit_scalings
        if output_scale_factors is not None:
            factors_ = torch_to_numpy(torch.as_tensor(output_scale_factors).reshape(-1))
        self.output_scale_factors: torch.Tensor | None = None
        if factors_ is not None:
            self.output_scale_factors = torch.from_numpy(
                _Unit_scale_factors(factors_, self.plotter.entriesNames)
            )

        # Reuse the directory chosen and created by the plotter.
        self.base_output_folder = self.plotter.output_folder

    def evaluate(self) -> RegressionReport:
        """Evaluate the supplied batches and save a per-output table.

        Returns:
            The report also stored in `stats`. Only requested plots retain the
            predictions and targets.

        Raises:
            ValueError: If validation has no batches, the loss is invalid or
                the supplied labels and units disagree with the errors.
        """
        # Preserve the caller's sampler, batch boundaries and collation.
        metrics_ = RegressionMetrics(
            target_scale=self.output_scale_factors,
            error_fn=self.error_fn,
            save_predictions=(
                self.plot_predictions_vs_targets
                or self.boxplot_variable is not None
                or self.dependence_variable is not None
            ),
        )
        training_step_ = TrainingStep.paired(
            self.loss_fcn, augmentation=self.augmentation_module, augment_validation=True
        )
        engine_ = TrainingEngine(
            self.model, None, training_step_, EngineConfig(device=str(self.device)), metrics=metrics_,
            auxiliary_modules=step_modules(training_step_, device=self.device),
        )
        result_ = engine_.evaluate(self.dataloader)

        # Convert only the requested samples. Keep raw predictions in model units.
        errors_ = torch_to_numpy(torch.cat(metrics_.errors))
        units_ = self.plotter.units
        names_ = _Output_names(errors_.shape[1], self.plotter.entriesNames, units_)
        labels_ = tuple(names_) if units_ is None else tuple(
            f"{name_} ({unit_})" for name_, unit_ in zip(names_, units_, strict=True)
        )
        self.predicted_values = (
            torch_to_numpy(torch.cat(metrics_.predictions)) if metrics_.predictions else None
        )
        self.target_values = torch_to_numpy(torch.cat(metrics_.targets)) if metrics_.targets else None

        # Use the same statistics for the table, plots and return value.
        self.stats = RegressionReport(
            errors=errors_,
            error_labels=labels_,
            statistics={key_: torch_to_numpy(value_) for key_, value_ in metrics_.statistics.items()},
            mean_loss=result_.loss,
        )
        self.save_stats(self.stats, output_folder=self.base_output_folder)
        return self.stats

    def save_stats(self, stats: RegressionReport, output_folder: str = ".") -> None:
        """Print the per-output statistics and write them to `eval_stats.json`.

        Args:
            stats: Report returned by `evaluate`.
            output_folder: Existing directory for the table.
        """
        # Keep individual observations and the scalar loss out of the per-output table.
        frame_ = pd.DataFrame.from_dict(
            stats.statistics, orient="index", columns=list(stats.error_labels)
        )
        print(frame_.round(2).to_markdown(tablefmt="github"))
        frame_.to_json(os.path.join(output_folder, "eval_stats.json"), orient="index", indent=2)

    def plot_results(
        self,
        entriesNames: list[str] | None = None,
        units: list[str] | None = None,
        unit_scalings: UnitScalings | None = None,
        colours: list[str] | None = None,
        num_of_bins: int = 100,
    ) -> None:
        """Plot error histograms and any requested sample plots.

        Args:
            entriesNames: Label for each output.
            units: Physical unit for each output.
            unit_scalings: Factors that convert each model output to plot units.
            colours: Histogram color for each output.
            num_of_bins: Number of histogram bins per output.

        Raises:
            ValueError: If results are missing, names and units disagree, or a
                plot variable does not have one value per evaluated sample.
        """
        # Check every requested plot before allocating figures or publishing files.
        report_ = self.stats
        if report_ is None:
            raise ValueError("Run evaluate() before making plots.")
        for name_, variable_ in (
            ("boxplot_variable", self.boxplot_variable),
            ("dependence_variable", self.dependence_variable),
        ):
            if variable_ is not None and variable_.shape not in (
                (report_.num_samples,), (report_.num_samples, 1)
            ):
                raise ValueError(f"{name_} needs one value per sample ({report_.num_samples}).")
        predictions_, targets_ = self.predicted_values, self.target_values
        plot_errors_ = self.boxplot_variable is not None or self.dependence_variable is not None
        if self.plot_predictions_vs_targets or plot_errors_:
            if predictions_ is None or targets_ is None:
                raise ValueError("Run evaluate() with the requested plots enabled.")
            if predictions_.shape != targets_.shape:
                raise ValueError("Sample plots need one prediction and target per output.")
            if plot_errors_ and predictions_.shape != report_.errors.shape:
                raise ValueError("An error plot needs one residual per output and sample.")

        # The report already uses display units. Convert only by the ratio of
        # new and original factors so that redrawing never rescales the stored arrays.
        units_ = self.plotter.units if units is None else units
        names_ = _Output_names(
            report_.errors.shape[1], self.plotter.entriesNames if entriesNames is None else entriesNames,
            units_,
        )
        factors_ = self.output_scale_factors.numpy() if self.output_scale_factors is not None else None
        ratio_: float | NDArray[np.float64] = 1.0
        if unit_scalings is not None:
            override_ = _Unit_scale_factors(unit_scalings, names_)
            ratio_ = override_ if factors_ is None else override_ / factors_
            factors_ = override_
        self.plotter.histPredictionErrors(
            {
                "prediction_err": report_.errors,
                "mean_prediction_err": report_.statistics["mean_prediction_err"],
            },
            entriesNames=names_, units=units_, unit_scalings=ratio_,
            colours=colours, num_of_bins=num_of_bins,
        )
        if predictions_ is None or targets_ is None:
            return

        # Convert the predictions and targets from model units once for all sample plots.
        displayed_predictions_ = predictions_ if factors_ is None else np.multiply(predictions_, factors_)
        displayed_targets_ = targets_ if factors_ is None else np.multiply(targets_, factors_)
        if self.plot_predictions_vs_targets:
            # A custom error can reduce a vector to one value per sample.
            prediction_names_ = names_ if len(names_) == displayed_predictions_.shape[1] else _Output_names(
                displayed_predictions_.shape[1], None, None
            )
            self._plot_predictions(displayed_predictions_, displayed_targets_, prediction_names_)
        if plot_errors_:
            errors_ = report_.errors if unit_scalings is None else np.multiply(report_.errors, ratio_)
            with sns.axes_style("whitegrid"):
                if self.boxplot_variable is not None:
                    self._plot_boxes(self.boxplot_variable.ravel(), errors_, names_, units_)
                if self.dependence_variable is not None:
                    self._plot_dependence(
                        self.dependence_variable.ravel(), displayed_predictions_, displayed_targets_,
                        errors_, names_, units_,
                    )
        if sys.stdout.isatty() and plt.get_backend().lower() != "agg":
            plt.show()

    def _save_figure(self, figure: Figure, filename: str) -> None:
        """Save the specified sample plot when requested or running headless."""
        figure.tight_layout()
        if self.plotter.save_figs or not sys.stdout.isatty():
            figure.savefig(os.path.join(self.base_output_folder, filename), dpi=300, bbox_inches="tight")

    def _plot_predictions(
        self, predictions: NDArray[np.generic], targets: NDArray[np.generic], names: Sequence[str]
    ) -> None:
        """Compare every prediction to its target with a line of perfect agreement."""
        figure_, axes_ = _Output_grid(len(names), size=10)
        for index_, axis_ in enumerate(axes_):
            predicted_, target_ = predictions[:, index_], targets[:, index_]
            axis_.scatter(target_, predicted_, alpha=0.6, edgecolors="none")
            limits_ = [min(predicted_.min(), target_.min()), max(predicted_.max(), target_.max())]
            axis_.plot(limits_, limits_, linestyle="--", color="red", linewidth=2)
            axis_.set(title=names[index_], xlabel="Target", ylabel="Predicted")
        self._save_figure(figure_, "predictions_vs_targets.png")

    def _plot_boxes(
        self,
        variable: NDArray[np.generic],
        errors: NDArray[np.generic],
        names: Sequence[str],
        units: Sequence[str] | None,
    ) -> None:
        """Bin the independent variable once and show each output's errors by bin."""
        # Center one box on the observed value when the predictor is constant.
        values_ = np.asarray(variable, dtype=np.float64)
        edges_ = np.histogram_bin_edges(values_, bins=1 if np.ptp(values_) == 0 else 25)
        centers_ = 0.5 * (edges_[:-1] + edges_[1:])
        bins_ = pd.cut(values_, bins=edges_, labels=centers_, include_lowest=True)
        figure_, axes_ = _Output_grid(len(names), size=12)
        for index_, axis_ in enumerate(axes_):
            # Keep each sample visible even when the box or whiskers hide outliers.
            sns.boxplot(
                x=bins_, y=errors[:, index_], ax=axis_, color="navy", whis=(0.1, 99),
                boxprops={"alpha": 0.5, "edgecolor": "navy", "facecolor": "lightblue"},
                medianprops={"color": "navy"}, whiskerprops={"color": "navy", "linewidth": 2.0},
                capprops={"color": "navy"},
                flierprops={"marker": "x", "markeredgecolor": "crimson", "markersize": 6, "alpha": 0.8},
            )
            sns.stripplot(
                x=bins_, y=errors[:, index_], ax=axis_, color="orange", size=2.5, alpha=0.6, jitter=0.2
            )

            # Preserve the positions of empty bins along the independent variable.
            axis_.minorticks_on()
            axis_.grid(which="major", axis="y", linestyle="--", linewidth=0.8, alpha=0.8)
            axis_.grid(which="minor", axis="y", linestyle=":", linewidth=0.6, alpha=0.5)
            axis_.set_xticks(np.arange(centers_.size), labels=np.round(centers_, 1), rotation=60)
            unit_ = units[index_] if units is not None else "-"
            axis_.set(
                title=names[index_], xlabel=self.boxplot_variable_label, ylabel=f"Prediction error [{unit_}]"
            )
        self._save_figure(figure_, "error_boxplot.png")

    def _plot_dependence(
        self,
        variable: NDArray[np.generic],
        predictions: NDArray[np.generic],
        targets: NDArray[np.generic],
        errors: NDArray[np.generic],
        names: Sequence[str],
        units: Sequence[str] | None,
    ) -> None:
        """Compare predictions, targets and errors against the same independent variable."""
        figure_, axes_ = plt.subplots(2, len(names), figsize=(16 * len(names), 24), squeeze=False)
        for index_, name_ in enumerate(names):
            # Overlay predictions and targets in the top panel for each output.
            top_, bottom_ = axes_[:, index_]
            suffix_ = f" [{units[index_]}]" if units is not None else ""
            for label_, data_ in (("Predicted", predictions), ("Target", targets)):
                top_.scatter(variable, data_[:, index_], label=label_, edgecolor=(0, 0, 0, 0.85), alpha=0.9)
            top_.set(title=f"{name_} predictions vs targets", ylabel=f"Value{suffix_}")

            # Add the local trend only when the independent variable varies.
            trend_ = bool(np.ptp(variable))
            sns.regplot(
                x=variable, y=errors[:, index_], ax=bottom_, fit_reg=trend_, lowess=trend_,
                line_kws={"color": "blue", "lw": 1.2, "label": "LOWESS fit"},
                scatter_kws={"alpha": 0.9, "color": "red", "s": 12, "edgecolor": (0, 0, 0, 0.4)},
            )
            bottom_.axhline(0, linestyle="--", color="black")
            bottom_.set(title=f"{name_} prediction errors", ylabel=f"Error{suffix_}")
            for axis_ in (top_, bottom_):
                axis_.set_xlabel(self.dependence_variable_label)
                if axis_.get_legend_handles_labels()[1]:
                    axis_.legend(loc="best")
                axis_.grid(True, which="both", linestyle="--", linewidth=0.6)
                axis_.minorticks_on()
        self._save_figure(figure_, "dependence_plot_all_outputs.png")
