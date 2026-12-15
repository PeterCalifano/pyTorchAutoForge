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

    calls: torch.Tensor

    def __init__(self, loss_key: str) -> None:
        super().__init__()
        self.loss_key = loss_key
        self.dropout = torch.nn.Dropout(p=1.0)
        self.register_buffer("calls", torch.tensor(0))

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Count calls and zero the error only in training mode."""
        self.calls.add_(1)
        return {self.loss_key: self.dropout(predicted - target).square().mean()}


@pytest.mark.parametrize("loss_key", [None, "lossValue"])
def test_evaluate_uses_sample_mean(tmp_path: Path, loss_key: str | None) -> None:
    # Give the two batches different means and different sizes.
    samples_ = torch.tensor([[1.0, 1.0], [1.0, 1.0], [4.0, 4.0]])
    # Select only the first three rows. Rebuilding the loader would include the outlier.
    samples_ = torch.cat([samples_, torch.tensor([[100.0, 100.0]])])
    loader_ = DataLoader(
        TensorDataset(samples_, torch.zeros_like(samples_)), batch_size=2, sampler=[0, 1, 2],
    )
    loss_: torch.nn.Module = (
        torch.nn.MSELoss(reduction="mean") if loss_key is None else DictMeanLoss(loss_key)
    )
    # Start the loss in training mode so evaluation must change and restore it.
    loss_.train()
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(output_folder=str(tmp_path)))
    evaluator_ = ModelEvaluator(torch.nn.Identity(), loss_, loader_, plotter_, device="cpu")

    # Check the sample mean and the residuals saved with the printed table.
    stats_ = evaluator_.evaluate()
    assert stats_.num_samples == 3
    assert stats_.mean_loss == pytest.approx(6.0)
    if isinstance(loss_, DictMeanLoss):
        assert loss_.training
        assert loss_.calls.item() == 0
    table_ = json.loads((tmp_path / "eval_stats.json").read_text())
    assert table_["mean_prediction_err"] == {"Output 0": 2.0, "Output 1": 2.0}


@pytest.mark.parametrize("values", [None, (1.0, 2.0, 3.0), (2.0, 2.0, 2.0)])
def test_plot_results_without_prediction_scatter(
    tmp_path: Path, values: tuple[float, ...] | None
) -> None:
    """Plot constant and varying independent variables without modifying predictions."""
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
        plot_predictions_vs_targets=False,
        boxplot_variable=np.array(values) if values is not None else None,
    )

    # Check the saved plot selection without opening a window.
    style_ = plt.rcParams["axes.facecolor"]
    try:
        evaluator_.evaluate()
        evaluator_.plot_results(unit_scalings=10.0, num_of_bins=3)
        assert plt.rcParams["axes.facecolor"] == style_
        expected_plots_ = {"prediction_errors_all_components.png"}
        if values == (2.0, 2.0, 2.0):
            # All samples belong in a single box at x = 2.
            ticks_ = plt.gcf().axes[0].get_xticklabels()
            assert [float(tick_.get_text()) for tick_ in ticks_] == [2.0]
        if values is not None:
            evaluator_.plot_results(unit_scalings=10.0, num_of_bins=3)
            np.testing.assert_array_equal(evaluator_.predicted_values, samples_.numpy())
            np.testing.assert_array_equal(evaluator_.target_values, targets_.numpy())
            expected_plots_.add("error_boxplot.png")
        assert {file_.name for file_ in tmp_path.glob("*.png")} == expected_plots_
    finally:
        plt.close("all")


def test_optional_loss_and_scaled_errors_use_the_collated_targets(tmp_path: Path) -> None:
    def Transform_batch(rows: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        # Return a deliberately different target from the underlying dataset.
        return torch.stack([x_ for x_, _ in rows]), torch.tensor([[2.0], [3.0]])

    samples_ = torch.tensor([[1.0], [5.0]])
    loader_ = DataLoader(
        TensorDataset(samples_, torch.zeros_like(samples_)), batch_size=2, collate_fn=Transform_batch
    )
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(output_folder=str(tmp_path)))
    evaluator_ = ModelEvaluator(
        torch.nn.Identity(), None, loader_, plotter_, device="cpu",
        output_scale_factors=torch.tensor([2.0]), plot_predictions_vs_targets=True,
    )

    # Errors -1 and 2 in model units become -2 and 4 in physical units.
    stats_ = evaluator_.evaluate()
    np.testing.assert_array_equal(stats_.errors, [[-2.0], [4.0]])
    np.testing.assert_array_equal(evaluator_.target_values, [[2.0], [3.0]])
    assert stats_.mean_loss is None


def test_named_output_scales_and_custom_errors_agree_in_the_report_and_plot(tmp_path: Path) -> None:
    """Match scale factors to columns even when inserted in the opposite order."""
    features_ = torch.tensor([[1., -2.], [3., -4.]])
    loader_ = DataLoader(TensorDataset(features_, torch.zeros_like(features_)), batch_size=2)
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(
        output_folder=str(tmp_path), entriesNames=["x", "y"], units=["cm", "kg"],
        unit_scalings={"y": 10., "x": 2.}, save_figs=True,
    ))
    evaluator_ = ModelEvaluator(
        torch.nn.Identity(), torch.nn.MSELoss(), loader_, plotter_, device="cpu",
        error_fn=lambda prediction, target: target - prediction,
    )

    # The reversed errors -2 and 3 yield -4 and 30, in output order.
    stats_ = evaluator_.evaluate()
    np.testing.assert_array_equal(stats_.statistics["mean_prediction_err"], [-4., 30.])
    assert stats_.mean_loss == pytest.approx(7.5)
    try:
        # Redraw at x3 and x4 from the raw values without changing saved statistics.
        evaluator_.plot_results(unit_scalings={"y": 4., "x": 3.}, num_of_bins=2)
        means_ = [
            line_.get_label() for axis_ in plt.gcf().axes for line_ in axis_.lines
            if str(line_.get_label()).startswith("Mean")
        ]
        assert means_ == ["Mean: -6.00", "Mean: 12.00"]
        np.testing.assert_array_equal(stats_.errors, [[-2., 20.], [-6., 40.]])
    finally:
        plt.close("all")


@pytest.mark.parametrize("variable", ["boxplot_variable", "dependence_variable"])
def test_plot_rejects_mismatched_samples_before_drawing(tmp_path: Path, variable: str) -> None:
    """Reject a one-row independent variable for two observations before writing any plot."""
    samples_ = torch.tensor([[2.0], [3.0]])
    loader_ = DataLoader(TensorDataset(samples_, torch.ones_like(samples_)), batch_size=2)
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(
        output_folder=str(tmp_path), save_figs=True,
    ))
    evaluator_ = ModelEvaluator(
        torch.nn.Identity(), None, loader_, plotter_, device="cpu",
        boxplot_variable=np.array([5.0]) if variable == "boxplot_variable" else None,
        dependence_variable=np.array([5.0]) if variable == "dependence_variable" else None,
    )

    # The table remains available even when the requested plot cannot be drawn.
    report_ = evaluator_.evaluate()
    np.testing.assert_array_equal(report_.errors, [[1.0], [2.0]])
    before_ = plt.get_fignums()
    with pytest.raises(ValueError, match=variable):
        evaluator_.plot_results()
    assert plt.get_fignums() == before_
    assert not list(tmp_path.glob("*.png"))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_evaluation_preserves_sample_precision_in_numpy(tmp_path: Path, dtype: torch.dtype) -> None:
    """Convert bfloat16 for NumPy without rounding higher-precision predictions."""
    # The second value is distinguishable from 1 only in double precision.
    value_ = 2.0 if dtype == torch.bfloat16 else 1.0000000001
    samples_ = torch.tensor([[value_]], dtype=dtype)
    loader_ = DataLoader(TensorDataset(samples_, torch.zeros_like(samples_)))
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(output_folder=str(tmp_path)))
    evaluator_ = ModelEvaluator(
        torch.nn.Identity(), None, loader_, plotter_, device="cpu", plot_predictions_vs_targets=True,
    )

    # A zero target leaves the original prediction as the signed error.
    report_ = evaluator_.evaluate()
    np.testing.assert_array_equal(report_.errors, [[value_]])
    np.testing.assert_array_equal(evaluator_.predicted_values, [[value_]])
    np.testing.assert_array_equal(evaluator_.target_values, [[0.0]])
