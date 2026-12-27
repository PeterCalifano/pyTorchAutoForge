"""Separate gradient contribution from the parameter update in automatic optimization.

An ``UpdatePolicy`` first receives one or more objectives through ``backward``, which
only accumulates gradients. It then either changes the parameters once in ``optimizer_step`` or
discards the gradients in ``discard``. ``AutomaticOptimization`` is the default policy.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor, nn
from torch.amp.grad_scaler import GradScaler


@dataclass(frozen=True)
class StepContext:
    """Read-only training progress passed to the step.

    It holds only the current progress. Persistent step state is stored elsewhere.

    Attributes:
        training: True in a training phase, False in evaluation.
        epoch: Current epoch index.
        optimizer_steps: Number of committed parameter updates so far.
        grad_scale: Current loss scale of the gradient scaler.
        device: Device of the training step.
        stage_name: Name of the current training stage, if stages are used.
        epoch_id: Version of the current ``EpochInfo``, if any.
    """

    training: bool
    epoch: int
    optimizer_steps: int
    grad_scale: float
    device: torch.device
    stage_name: str | None = None
    epoch_id: str | None = None


@runtime_checkable
class SupportsStepContext(Protocol):
    """Receive training progress without changing the forward signature."""

    def set_context(self, context: StepContext) -> None:
        """Receive the current progress before a forward contribution.

        Args:
            context: Current training progress.
        """
        ...


@runtime_checkable
class StepListener(Protocol):
    """Step that updates auxiliary state, such as teachers or queues, after an update.

    The engine calls exactly one of the two methods for each update.
    """

    def on_optimizer_step(self, context: StepContext) -> None:
        """Apply the pending auxiliary updates once, after the parameters changed.

        Args:
            context: Progress after the update.
        """
        ...

    def on_step_skipped(self, context: StepContext) -> None:
        """Discard the pending auxiliary updates after a skipped or failed update.

        Args:
            context: Progress at the time of the abort.
        """
        ...


class UpdatePolicy(Protocol):
    """Interface for custom update rules.

    The engine is tested with one optimizer on one device.
    """

    def backward(self, objective: Tensor, scaler: GradScaler) -> None:
        """Backpropagate one objective without stepping or changing the scale.

        Args:
            objective: Scalar objective of one microbatch or window.
            scaler: Gradient scaler of the engine.
        """
        ...

    def optimizer_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: GradScaler,
        max_grad_norm: float | None,
    ) -> bool:
        """Unscale, clip, step, update the scale and zero the gradients, once.

        Args:
            model: Trained model.
            optimizer: Optimizer that owns the parameters.
            scaler: Gradient scaler of the engine.
            max_grad_norm: Clip the total gradient norm to this value. ``None`` skips
                clipping.

        Returns:
            True if the parameters were updated.
        """
        ...

    def discard(self, optimizer: torch.optim.Optimizer) -> None:
        """Clear the gradients of a discarded update.

        Args:
            optimizer: Optimizer that owns the parameters.
        """
        ...


def optimizer_parameters(optimizer: torch.optim.Optimizer) -> Iterator[Tensor]:
    """Iterate over all parameter groups in optimizer order.

    Args:
        optimizer: Optimizer whose parameters need validation or clipping.

    Yields:
        Each tensor in the order in which the optimizer steps it.
    """
    # Read the current groups because a stage can change which parameters are trained.
    for group in optimizer.param_groups:
        yield from group["params"]


class AutomaticOptimization:
    """Default update policy: scaled backward, then one unscale, clip and step per update."""

    def backward(self, objective: Tensor, scaler: GradScaler) -> None:
        """Accumulate the gradients of the scaled objective without changing the scaler.

        Args:
            objective: Scalar objective of one microbatch or window.
            scaler: Gradient scaler. A disabled scaler leaves the objective unscaled.
        """
        torch.autograd.backward(scaler.scale(objective))

    def optimizer_step(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scaler: GradScaler,
        max_grad_norm: float | None,
    ) -> bool:
        """Apply the accumulated gradients once.

        Args:
            model: Trained model. Not used by this policy.
            optimizer: Optimizer that owns the parameters.
            scaler: Gradient scaler of the engine.
            max_grad_norm: Clip the total gradient norm to this value. ``None`` skips
                clipping.

        Returns:
            True if the parameters were updated. False if the AMP scaler found an
            overflow and skipped the step.

        Raises:
            RuntimeError: If no optimizer parameter received a gradient.
            FloatingPointError: If a gradient is not finite and AMP is disabled.
        """
        # Reuse the same parameters for gradient checks and clipping.
        parameters = list(optimizer_parameters(optimizer))

        # An objective that reaches no optimizer parameter points to a wiring error.
        if not any(parameter.grad is not None for parameter in parameters):
            raise RuntimeError(
                "Objective produced no gradients for registered optimizer parameters."
            )

        # With AMP enabled, the scaler detects overflow and skips the step. Without AMP,
        # a nonfinite gradient would reach the parameters, so reject it here.
        if not scaler.is_enabled():
            for parameter in parameters:
                gradient = parameter.grad
                if gradient is None:
                    continue

                # A sparse embedding update need only check the touched rows.
                if gradient.is_sparse:
                    gradient = gradient.coalesce().values()

                all_finite = bool(torch.isfinite(gradient).all())
                if not all_finite:
                    raise FloatingPointError("Nonfinite gradient. The update was discarded.")

        # Clipping needs the true gradient norm, so unscale the gradients first.
        if max_grad_norm is not None:
            scaler.unscale_(optimizer)

            # A finite pair of gradients can still overflow the joint norm.
            # Let GradScaler handle ordinary AMP overflows and skipped updates.
            nn.utils.clip_grad_norm_(
                parameters, max_grad_norm, error_if_nonfinite=not scaler.is_enabled()
            )

        # The scaler lowers its scale only when it skipped the step for an overflow. A scale
        # that stayed equal or grew means the step ran. A disabled scaler always reports 1.
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        # Clear the gradients so that the next update starts from zero.
        optimizer.zero_grad(set_to_none=True)
        return scaler.get_scale() >= old_scale

    def discard(self, optimizer: torch.optim.Optimizer) -> None:
        """Clear the gradients so that a failed update does not leak into later updates.

        Args:
            optimizer: Optimizer that owns the parameters.
        """
        optimizer.zero_grad(set_to_none=True)
