"""Check signed error histograms through the public plotting interface."""

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pytest

from pyTorchAutoForge.evaluation.ResultsPlotter import PlotBackend, ResultsPlotterConfig, ResultsPlotterHelper


def test_read_only_errors_use_the_configured_units(tmp_path: Path) -> None:
    """Use a read-only mapping and allow another set of errors without means."""
    # The mean of -1 and 3 is 1. In the display units, its line belongs at 2.
    stats_ = MappingProxyType({
        "prediction_err": np.array([[-1.0], [3.0]]), "mean_prediction_err": np.array([1.0]),
    })
    plotter_ = ResultsPlotterHelper(stats_, PlotBackend.SEABORN, ResultsPlotterConfig(
        output_folder=str(tmp_path), entriesNames=["x"], unit_scalings={"x": 2.0},
        units=["mm"], save_figs=True,
    ))
    try:
        plotter_.histPredictionErrors(num_of_bins=2)
        axis_ = plt.gcf().axes[0]
        assert axis_.get_xlabel() == "Error [mm]"
        assert "Mean: 2.00" in axis_.get_legend_handles_labels()[1]
    finally:
        plt.close()

    # Override the observations without reusing the previous mean.
    try:
        plotter_.histPredictionErrors({"prediction_err": np.array([[1.0], [5.0]])})
        assert "Mean: 2.00" not in plt.gcf().axes[0].get_legend_handles_labels()[1]
    finally:
        plt.close()


def test_histogram_requires_a_mapping_with_errors(tmp_path: Path) -> None:
    """Report malformed inputs before opening a plot."""
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(output_folder=str(tmp_path)))
    with pytest.raises(TypeError, match="mapping"):
        plotter_.histPredictionErrors(cast(Mapping[str, object], "invalid_stats"))
    with pytest.raises(ValueError, match="prediction_err"):
        plotter_.histPredictionErrors({"mean_prediction_err": np.array([1.0])})


@pytest.mark.parametrize("expected_means", [(1.0,), (1.0, 12.0)])
def test_matplotlib_histogram_uses_generated_palette(
    tmp_path: Path, expected_means: tuple[float, ...],
) -> None:
    # Exercise one axis and multiple axes with nonoverlapping ranges.
    plotter_ = ResultsPlotterHelper(
        backend_module_=PlotBackend.MATPLOTLIB,
        config=ResultsPlotterConfig(output_folder=str(tmp_path), save_figs=True, colours=[]),
    )
    stats_ = {
        "prediction_err": np.array([[0.0, 9.0], [1.0, 12.0], [2.0, 15.0]])[:, :len(expected_means)],
        "mean_prediction_err": np.array(expected_means),
    }

    try:
        plotter_.histPredictionErrors(stats=stats_, num_of_bins=3)
        plot_path_ = tmp_path / "prediction_errors_all_components.png"
        assert plot_path_.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        mean_lines_ = [np.asarray(line_.get_xdata())[0] for ax_ in plt.gcf().axes for line_ in ax_.lines]
        assert mean_lines_ == list(expected_means)
    finally:
        plt.close()


def test_plot_backend_is_found_by_its_library_name() -> None:
    assert PlotBackend("matplotlib") is PlotBackend.MATPLOTLIB
    assert PlotBackend("seaborn") is PlotBackend.SEABORN
