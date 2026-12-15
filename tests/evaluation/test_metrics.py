"""Known-answer checks of the evaluation metric accumulators."""

import pytest
import torch

from pyTorchAutoForge.evaluation import RegressionMetrics
from pyTorchAutoForge.optimization.training import StepResult, PairedOutput


@pytest.mark.parametrize(
    "num_samples",
    [11, pytest.param(2**24 + 1, marks=pytest.mark.slow, id="above-torch-quantile-limit")],
)
def test_abs_error_quantiles_interpolate_linearly_between_ranks(num_samples: int) -> None:
    # Errors 0, 1, ..., n - 1 sit at their own rank, so the q quantile is q * (n - 1).
    # The second case has more samples than torch.quantile accepts along one axis.
    predictions_ = torch.arange(num_samples, dtype=torch.float32).unsqueeze(1)
    targets_ = torch.zeros_like(predictions_)
    output_ = PairedOutput(inputs=targets_, predictions=predictions_, targets=targets_)

    metrics_ = RegressionMetrics()
    metrics_.update(StepResult(outputs=output_))
    values_ = metrics_.compute()

    last_ = num_samples - 1
    assert values_["quant68_abs_prediction_err/0"] == pytest.approx(0.68 * last_, rel=1e-6)
    assert values_["quant95_abs_prediction_err/0"] == pytest.approx(0.95 * last_, rel=1e-6)
    assert values_["quant99_abs_prediction_err/0"] == pytest.approx(0.99 * last_, rel=1e-6)
    assert values_["quant99p7_abs_prediction_err/0"] == pytest.approx(0.997 * last_, rel=1e-6)
