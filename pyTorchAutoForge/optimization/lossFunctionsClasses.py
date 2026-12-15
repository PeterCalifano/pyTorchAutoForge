"""Bind user loss functions to the PyTorch module interface."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from torch import Tensor, nn

LossOutput = Tensor | Mapping[str, Tensor | float]


class CustomLossFcn(nn.Module):
    """Bind a mean criterion to fixed arguments and an optional target count.

    Args:
        loss_fn: Function of predictions and targets. Return a scalar tensor or
            a mapping with the scalar under ``lossValue`` and extra scalar metrics.
            A mean over a varying number of elements can give that number under
            ``lossCount``, so that accumulated batches are weighted by it. This
            count is known only after the forward pass, so accumulation must keep
            the graphs with ``AccumulationStrategy.RETAIN_GRAPHS``.
            A supplied module is registered as a child so its parameters follow
            device moves and are available to the optimizer.
        loss_params: Optional mapping passed as a third positional argument.
        count_fn: Function of the targets that returns the number of elements
            in the mean, such as the valid pixels of a mask. It receives the
            targets as the loss does. The count is known before the forward pass,
            so accumulated batches can each call backward at once.

    Example:
        >>> import torch
        >>> def Masked_mse(predictions, targets):
        ...     valid = targets >= 0
        ...     return (predictions[valid] - targets[valid]).square().mean()
        >>> from pyTorchAutoForge.optimization.training import TrainingStep
        >>> loss = CustomLossFcn(Masked_mse, count_fn=lambda targets: (targets >= 0).sum())
        >>> TrainingStep.paired(loss).loss_counts((torch.zeros(3), torch.tensor([1.0, -1.0, 2.0])))
        {'target': 2.0}
    """

    def __init__(
        self,
        loss_fn: Callable[..., LossOutput],
        loss_params: Mapping[str, object] | None = None,
        *,
        count_fn: Callable[[Tensor], Tensor | float] | None = None,
    ) -> None:
        super().__init__()

        # Store the function and its settings. nn.Module registers a module value as a child.
        self.loss_fn = loss_fn
        self.loss_params = loss_params
        self.count_fn = count_fn

    def forward(self, predictions: Tensor, targets: Tensor) -> LossOutput:
        """Evaluate the loss without detaching its computation graph.

        Args:
            predictions: Model outputs.
            targets: Corresponding training targets.

        Returns:
            The scalar loss or the mapping consumed by ``TrainingStep``.
        """
        # Keep two-argument PyTorch losses callable without an extra None argument.
        if self.loss_params is None:
            return self.loss_fn(predictions, targets)
        return self.loss_fn(predictions, targets, self.loss_params)
