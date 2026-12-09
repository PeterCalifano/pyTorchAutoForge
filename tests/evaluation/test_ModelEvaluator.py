import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.evaluation import ModelEvaluator, ResultsPlotterConfig, ResultsPlotterHelper


class DictMeanLoss(torch.nn.Module):
    """Return a batch mean squared error under the requested key."""

    def __init__(self, loss_key: str) -> None:
        super().__init__()
        self.loss_key = loss_key

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the scalar MSE of tensors shaped (batch, outputs)."""
        return {self.loss_key: torch.nn.functional.mse_loss(predicted, target, reduction="mean")}


@pytest.mark.parametrize("loss_key", [None, "lossValue", "loss_value"])
def test_evaluate_regressor_uses_sample_mean(tmp_path: Path, loss_key: str | None) -> None:
    # Give the two batches different means and different sizes.
    samples_ = torch.tensor([[1.0, 1.0], [1.0, 1.0], [4.0, 4.0]])
    loader_ = DataLoader(
        TensorDataset(samples_, torch.zeros_like(samples_)), batch_size=2, shuffle=False,
    )
    loss_: torch.nn.Module = (
        torch.nn.MSELoss(reduction="mean") if loss_key is None else DictMeanLoss(loss_key)
    )
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(output_folder=str(tmp_path)))
    evaluator_ = ModelEvaluator(torch.nn.Identity(), loss_, loader_, plotter_, device="cpu")

    # Check the sample mean and the residuals saved with the printed table.
    stats_ = evaluator_.evaluateRegressor()
    assert stats_["avg_loss"] == pytest.approx(6.0)
    table_ = json.loads((tmp_path / "eval_stats.json").read_text())
    assert table_["mean_prediction_err"] == {"Output 0": 2.0, "Output 1": 2.0}


@pytest.mark.parametrize("with_boxplot", [False, True])
def test_make_output_plots_without_prediction_scatter(tmp_path: Path, with_boxplot: bool) -> None:
    # Request a histogram, with an independent variable only for the boxplot case.
    samples_ = torch.tensor([[1.0, -1.0], [2.0, -3.0], [4.0, -5.0]])
    targets_ = torch.ones_like(samples_)
    loader_ = DataLoader(
        TensorDataset(samples_, targets_), batch_size=2, shuffle=False,
    )
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(
        output_folder=str(tmp_path), save_figs=True,
    ))
    evaluator_ = ModelEvaluator(
        torch.nn.Identity(), torch.nn.MSELoss(reduction="mean"), loader_, plotter_, device="cpu",
        make_plot_predict_vs_target=False,
        indep_variable_boxplot=np.array([1.0, 2.0, 3.0]) if with_boxplot else None,
    )

    # Check the saved plot selection without opening a window.
    try:
        evaluator_.evaluateRegressor()
        evaluator_.makeOutputPlots(unit_scalings=10.0, num_of_bins=3)
        expected_plots_ = {"prediction_errors_all_components.png"}
        if with_boxplot:
            evaluator_.makeOutputPlots(unit_scalings=10.0, num_of_bins=3)
            np.testing.assert_array_equal(evaluator_.predicted_values, samples_.numpy())
            np.testing.assert_array_equal(evaluator_.target_values, targets_.numpy())
            expected_plots_.add("error_boxplot.png")
        assert {file_.name for file_ in tmp_path.glob("*.png")} == expected_plots_
    finally:
        plt.close("all")
