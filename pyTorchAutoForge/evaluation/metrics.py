"""Accumulate classification accuracy and regression errors over one evaluation pass."""

from __future__ import annotations

from collections.abc import Callable
from math import floor, isfinite

import torch
from torch import Tensor

from pyTorchAutoForge.optimization.training import StepResult, PairedOutput


class ClassificationAccuracy:
    """Count correct class predictions over valid targets, including short batches.

    Args:
        ignore_index: Class index excluded from scoring, as in cross entropy.
        threshold: Score each label independently at this threshold. Use
            0.0 for logits or 0.5 for probabilities. Omit for top-1 accuracy.
    """

    def __init__(
        self, ignore_index: int | None = None, *, threshold: float | None = None
    ) -> None:
        if threshold is not None and not isfinite(threshold):
            raise ValueError("threshold must be finite.")
        self.threshold = threshold
        self.ignore_index = ignore_index
        self.reset()

    def reset(self) -> None:
        """Start a new phase without carrying counts across the split."""
        self.correct = 0
        self.count = 0

    def update(self, result: StepResult[None]) -> None:
        """Count correct class predictions or individual binary decisions."""
        output_ = result.outputs
        if not isinstance(output_, PairedOutput):
            raise TypeError("ClassificationAccuracy requires PairedOutput from TrainingStep.paired.")

        # Argmax over a single logit always predicts class zero. Use the loss's
        # decision threshold for independent labels, including binary masks.
        predictions_ = output_.predictions
        targets_ = output_.targets
        if self.threshold is not None:
            if predictions_.shape != targets_.shape:
                raise ValueError("Binary predictions and targets must have the same shape.")
            matches_ = (predictions_ >= self.threshold) == (targets_ >= 0.5)
        else:
            if predictions_.ndim < 2 or predictions_.shape[1] < 2:
                raise ValueError("Set threshold for a single classification score.")
            if targets_.shape == predictions_.shape:
                targets_ = targets_.argmax(dim=1)
            labels_ = predictions_.argmax(dim=1)
            if labels_.shape != targets_.shape:
                raise ValueError("Provide one class index or probability vector per prediction.")
            matches_ = labels_ == targets_
        if self.ignore_index is not None:
            matches_ = matches_[targets_ != self.ignore_index]
        self.correct += int(matches_.sum())
        self.count += matches_.numel()

    def compute(self) -> dict[str, float | None]:
        """Return the fraction correct, or no score without any valid target."""
        return {"accuracy": self.correct / self.count if self.count else None}


class RegressionMetrics:
    """Collect per-output residual statistics in the units of the original labels.

    Args:
        target_scale: Factors that convert errors to the original units.
        error_fn: Per-example errors. Omit for prediction minus target.
        max_samples: Maximum number of examples to retain for summary statistics.
            The loss still includes the whole phase.
        save_predictions: Keep predictions and targets for scatter plots.
    """

    def __init__(
        self,
        *,
        target_scale: Tensor | None = None,
        error_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
        max_samples: int | None = None,
        save_predictions: bool = False,
    ) -> None:
        if max_samples is not None and (type(max_samples) is not int or max_samples < 1):
            raise ValueError("The regression sample limit must be a positive integer.")
        self.target_scale = target_scale
        self.error_fn = error_fn or torch.sub
        self.max_samples = max_samples
        self.save_predictions = save_predictions
        self.reset()

    def reset(self) -> None:
        """Release samples from the previous phase."""
        self.count = 0
        self.errors: list[Tensor] = []
        self.predictions: list[Tensor] = []
        self.targets: list[Tensor] = []
        self.statistics: dict[str, Tensor] = {}

    def update(self, result: StepResult[None]) -> None:
        """Use the existing model output and keep only the requested sample."""
        output_ = result.outputs
        if not isinstance(output_, PairedOutput):
            raise TypeError("RegressionMetrics requires PairedOutput from TrainingStep.paired.")

        # Detach the sample so retaining errors never retains a training graph.
        remaining_ = None if self.max_samples is None else self.max_samples - self.count
        if remaining_ == 0 or len(output_.predictions) == 0:
            return
        predictions_ = output_.predictions[:remaining_].detach()
        targets_ = output_.targets[:remaining_].detach()
        errors_ = self.error_fn(predictions_, targets_).detach()

        # Keep the sample dimension intact when scaling scalar responses.
        if not errors_.ndim or len(errors_) != len(predictions_):
            raise ValueError("Regression errors need one row per sample.")
        errors_ = errors_.reshape(len(errors_), -1)
        if self.target_scale is not None:
            if self.target_scale.numel() not in (1, errors_.shape[1]):
                raise ValueError("Supply one scale or one per error column.")
            errors_ = errors_ * self.target_scale.reshape(-1).to(errors_.device)

        # Keep the samples used by the report, including errors supplied by the user.
        self.errors.append(errors_.cpu())
        self.count += len(errors_)
        if self.save_predictions:
            self.predictions.append(predictions_.cpu().reshape(len(predictions_), -1))
            self.targets.append(targets_.cpu().reshape(len(targets_), -1))

    def compute(self) -> dict[str, float]:
        """Compute the vectors used by the evaluator and flatten them for run loggers."""
        if not self.errors:
            return {}

        errors_ = torch.cat(self.errors)
        if errors_.dtype not in (torch.float32, torch.float64):
            errors_ = errors_.float()
        absolute_ = errors_.abs()

        # Sort once and interpolate linearly between ranks, as torch.quantile does.
        # torch.quantile rejects more than 2**24 samples along the reduced axis.
        sorted_ = absolute_.sort(dim=0).values
        last_ = len(sorted_) - 1
        quantiles_: list[Tensor] = []
        for level_ in (0.68, 0.95, 0.99, 0.997):
            position_ = level_ * last_
            lower_ = floor(position_)
            upper_ = min(lower_ + 1, last_)
            quantiles_.append(torch.lerp(sorted_[lower_], sorted_[upper_], position_ - lower_))

        # Sorting moves NaN to the end. Return NaN for that output, as torch.quantile does.
        has_nan_ = absolute_.isnan().any(dim=0)
        q68_, q95_, q99_, q997_ = (value_.masked_fill(has_nan_, torch.nan) for value_ in quantiles_)

        self.statistics = {
            "mean_prediction_err": errors_.mean(0),
            "median_prediction_err": errors_.median(0).values,
            "std_prediction_err": errors_.std(0, unbiased=self.count > 1),
            "mean_abs_prediction_err": absolute_.mean(0),
            "median_abs_prediction_err": absolute_.median(0).values,
            "quant68_abs_prediction_err": q68_,
            "quant95_abs_prediction_err": q95_,
            "quant99_abs_prediction_err": q99_,
            "quant99p7_abs_prediction_err": q997_,
            "max_abs_prediction_err": absolute_.amax(0),
        }
        return {
            f"{name_}/{index_}": float(value_)
            for name_, vector_ in self.statistics.items()
            for index_, value_ in enumerate(vector_)
        }
