"""Apply the manager's paired augmentation and target units exactly once."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor

from pyTorchAutoForge.optimization.training.update_policies import StepContext
from pyTorchAutoForge.utils.conversion_utils import Divide_targets_by_scale

from .argument_checks import require_bools


def _is_stage_name_sequence(names: Sequence[str]) -> bool:
    """Tell whether ``names`` is a sequence of nonempty stage names, not a single string."""
    # A string would turn stage membership into substring matching.
    if isinstance(names, (str, bytes)):
        return False
    return all(isinstance(name, str) and name.strip() for name in names)


def _matches_scale(scale: Tensor, divisor: Tensor) -> bool:
    """Compare two target scales at the floating precision that both share."""
    scale = scale.to(device=divisor.device)
    reference = divisor

    # Round the more precise scale to the dtype of the other one, so that a decimal
    # scale given in float64 still matches the same scale stored in float32.
    if scale.is_floating_point() and divisor.is_floating_point():
        if scale.element_size() > divisor.element_size():
            scale = scale.to(divisor.dtype)
        elif scale.element_size() < divisor.element_size():
            reference = divisor.to(scale.dtype)
    return torch.equal(scale, reference)


def _is_valid_scale(target_scale: Tensor) -> bool:
    """Tell whether a target scale is fixed, finite and nonzero."""
    if target_scale.requires_grad:
        return False
    if not torch.isfinite(target_scale).all():
        return False
    return not (target_scale == 0).any()


class PairedBatch:
    """Select the input and target tensors and apply the configured training transforms."""

    def __init__(
        self,
        *,
        augmentation: Callable[[Tensor, Tensor], Sequence[Tensor]] | None,
        augment_validation: bool,
        augmentation_grad_enabled: bool,
        augmentation_stages: Sequence[str] | None,
        target_scale: Tensor | None,
    ) -> None:
        """Check the transform settings and the units of the targets."""
        # Reject truthy configuration strings before they change an evaluation pass.
        require_bools(
            augment_validation=augment_validation,
            augmentation_grad_enabled=augmentation_grad_enabled,
        )
        self.augmentation = augmentation

        # Check the stage names before they are compared with the running stage.
        if augmentation_stages is not None and not _is_stage_name_sequence(augmentation_stages):
            raise TypeError("Pass augmentation_stages as a sequence of stage names.")
        self.augmentation_stages = augmentation_stages
        self.augment_validation = augment_validation
        self.augmentation_grad_enabled = augmentation_grad_enabled

        # Use the image transform's divisor on unaugmented validation batches too.
        divisor = getattr(augmentation, "target_scale", None)
        self._scaled_by_augmentation = divisor is not None
        if divisor is not None:
            if not isinstance(divisor, Tensor):
                divisor = torch.as_tensor(divisor)

            # A scale given to the step must agree with the one the transform applies.
            if target_scale is not None and not _matches_scale(target_scale, divisor):
                raise ValueError("The step and the augmentation specify different target scales.")
            target_scale = divisor

        # A trainable, infinite or zero divisor would corrupt every target.
        if target_scale is not None and not _is_valid_scale(target_scale):
            raise ValueError("The target scale must be fixed, finite and nonzero.")
        self.target_scale = target_scale

    def scale_targets(self, targets: Tensor) -> Tensor:
        """Use the same units for precomputed counts and the actual loss."""
        if self.target_scale is None:
            return targets

        return Divide_targets_by_scale(targets, self.target_scale)

    @staticmethod
    def read(batch: object) -> Sequence[Any]:
        """Require two tensor fields before taking an input and a target."""
        # Reject a bare tensor. Its first two rows would look like a training pair.
        if not isinstance(batch, Sequence) or len(batch) < 2:
            raise TypeError("A paired batch must start with (inputs, targets).")

        if not isinstance(batch[0], Tensor) or not isinstance(batch[1], Tensor):
            raise TypeError("Paired inputs and targets must both be tensors.")

        return batch

    def transform(
        self, batch: object, *, training: bool, context: StepContext | None
    ) -> tuple[Any, ...]:
        """Transform the input and target together while retaining extra fields."""
        # Share the same layout check between the early counts and the actual forward.
        pair = self.read(batch)
        inputs, targets = pair[0], pair[1]

        # Transfer only the pair. Extra fields may include large CPU metadata.
        if context is not None:
            inputs = inputs.to(context.device)
            targets = targets.to(context.device)

        # Apply the transform only in the requested phases and stages.
        augment = training or self.augment_validation
        if self.augmentation_stages is not None:
            stage = context.stage_name if context is not None else None
            augment = augment and stage in self.augmentation_stages

        # Respect the surrounding gradient mode, including during validation.
        if self.augmentation is not None and augment:
            grad_enabled = torch.is_grad_enabled() and self.augmentation_grad_enabled
            with torch.set_grad_enabled(grad_enabled):
                inputs, targets = self.augmentation(inputs, targets)

        # Scale the target once even when validation bypasses the transform.
        if not (augment and self._scaled_by_augmentation):
            targets = self.scale_targets(targets)

        return (inputs, targets, *pair[2:])
