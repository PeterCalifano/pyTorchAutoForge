"""Compute gradient attributions with Captum, in batches of limited size.

Captum calls the model through ModelCall, which returns one number per sample. Each function below runs
Captum on a few rows at a time, so that the memory does not grow with the number of samples or steps.
"""

from collections.abc import Iterator
from importlib import import_module
from types import ModuleType
from typing import TypeAlias

import torch
from torch import nn
from torch.nn import functional as F

from pyTorchAutoForge.evaluation.explainability._model_call import ModelCall, Run_batched

_Tensors: TypeAlias = tuple[torch.Tensor, ...]


def Compute_integrated_gradients(call: ModelCall,
                                 baseline: _Tensors,
                                 *,
                                 steps: int,
                                 batch_size: int) -> _Tensors:
    """Compute Captum Integrated Gradients in batches of samples and integration points.

    Args:
        call: Model and inputs to explain.
        baseline: One reference row or one row per input sample.
        steps: Number of integration points per sample.
        batch_size: Maximum number of integration points per model call.

    Returns:
        Attributions with the shape of each input.
    """
    if steps < 1:
        raise ValueError("steps must be at least one.")
    method_ = _Import_captum().IntegratedGradients(call)
    _Check_gradients(call)

    # Explain a few samples at a time. Captum then splits their integration points with the same limit.
    def attribute_(rows: slice, limit: int) -> _Tensors:
        inputs_ = tuple(input_[rows] for input_ in call.inputs)
        baselines_ = tuple(reference_ if len(reference_) == 1 else reference_[rows] for reference_ in baseline)
        values_: _Tensors = method_.attribute(inputs_, baselines=baselines_, n_steps=steps, internal_batch_size=limit)
        return values_

    return _Join_batches(Run_batched(call.num_samples, batch_size, attribute_))


def Compute_gradient_shap(call: ModelCall,
                          background: _Tensors,
                          *,
                          samples: int,
                          batch_size: int) -> _Tensors:
    """Average gradient times input change at random points between inputs and background samples.

    This is GradientSHAP. The GradientShap class of Captum draws the background of each input in a
    tuple separately, so it would combine an image with the prior of another sample. Here one draw
    selects the background of all inputs, and Captum computes the gradients.

    Args:
        call: Model and inputs to explain. The caller seeds the random state.
        background: Background samples, in the same order for every model input.
        samples: Number of random points per sample.
        batch_size: Maximum number of points per model call.

    Returns:
        Attributions with the shape of each input.
    """
    if samples < 1:
        raise ValueError("samples must be at least one.")

    # Draw everything first, so the batch size does not change the result.
    device_ = call.inputs[0].device
    num_points_ = call.num_samples * samples
    background_ids_ = torch.randint(len(background[0]), (num_points_,), device=device_)
    positions_ = torch.rand(num_points_, device=device_)

    method_ = _Import_captum().Saliency(call)
    _Check_gradients(call)

    # Add up in float32 or better, because the sum of many half-precision values overflows or loses digits.
    totals_ = tuple(torch.zeros_like(input_, dtype=torch.promote_types(input_.dtype, torch.float32)) for input_ in call.inputs)

    def attribute_(rows: slice, _limit: int) -> tuple[torch.Tensor, _Tensors]:
        # Consecutive rows are the random points of the same sample.
        sample_ids_ = torch.arange(rows.start, rows.stop, device=device_) // samples

        # Place each point between its background sample and the input. All inputs of a tuple use the same position.
        starts_ = tuple(reference_[background_ids_[rows]] for reference_ in background)
        changes_ = tuple(input_[sample_ids_] - start_ for input_, start_ in zip(call.inputs, starts_))
        points_ = tuple((start_ + positions_[rows].to(start_).reshape(-1, *[1] * (start_.ndim - 1)) * change_).requires_grad_()
                        for start_, change_ in zip(starts_, changes_))

        # Multiply the gradient with the change, which gives the contribution along the line.
        gradients_ = method_.attribute(points_, abs=False)
        return sample_ids_, tuple(gradient_ * change_ for gradient_, change_ in zip(gradients_, changes_))

    # Average the points of each sample, which can lie in different batches.
    for sample_ids_, values_ in Run_batched(num_points_, batch_size, attribute_):
        for total_, value_ in zip(totals_, values_):
            total_.index_add_(0, sample_ids_, value_.to(total_))
    return tuple(total_ / samples for total_ in totals_)


def Compute_saliency(call: ModelCall, *, absolute: bool, batch_size: int) -> _Tensors:
    """Compute the gradient of the output with respect to the inputs.

    Args:
        call: Model and inputs to explain.
        absolute: Return gradient magnitudes.
        batch_size: Maximum number of samples per model call.

    Returns:
        Saliency with the shape of each input.
    """
    method_ = _Import_captum().Saliency(call)
    _Check_gradients(call)

    def attribute_(rows: slice, _limit: int) -> _Tensors:
        inputs_ = tuple(input_[rows].requires_grad_() for input_ in call.inputs)
        values_: _Tensors = method_.attribute(inputs_, abs=absolute)
        return values_

    return _Join_batches(Run_batched(call.num_samples, batch_size, attribute_))


def Compute_grad_cam(call: ModelCall, layer: nn.Module, *, batch_size: int) -> _Tensors:
    """Resize Captum's signed layer map to the first image input.

    Args:
        call: Model and inputs to explain, including an image batch of shape ``[B, C, H, W]``.
        layer: Model layer with a spatial tensor output of shape ``[B, C, h, w]``.
        batch_size: Maximum number of samples per model call.

    Returns:
        One tensor of shape ``[B, 1, H, W]``, in a tuple.

    Raises:
        ValueError: If the input or layer has no image dimensions.
    """
    image_ = next((input_ for input_ in call.inputs if input_.ndim == 4), None)
    if image_ is None:
        raise ValueError("Grad-CAM requires an image input with shape [B, C, H, W].")
    method_ = _Import_captum().LayerGradCam(call, layer)

    def attribute_(rows: slice, _limit: int) -> _Tensors:
        inputs_ = tuple(input_[rows].requires_grad_() for input_ in call.inputs)

        # Keep negative values. The usual Grad-CAM drops them, but a regression output can also decrease.
        map_ = method_.attribute(inputs_, relu_attributions=False)
        if not isinstance(map_, torch.Tensor) or map_.ndim != 4:
            raise ValueError("The Grad-CAM layer must return a tensor with shape [B, C, h, w].")

        return (F.interpolate(map_.detach(), size=image_.shape[-2:], mode="bilinear", align_corners=False),)

    return _Join_batches(Run_batched(call.num_samples, batch_size, attribute_))


def _Check_gradients(call: ModelCall) -> None:
    """Raise ValueError if the output of the first sample has no gradient with respect to one of the inputs."""
    inputs_ = tuple(input_[:1].clone().requires_grad_() for input_ in call.inputs)
    with torch.enable_grad():
        output_ = call(*inputs_).sum()

    # Torch returns None for an input that the output does not use. Captum would fail there with an unclear error.
    gradients_ = torch.autograd.grad(output_, inputs_, allow_unused=True) if output_.requires_grad else (None,)
    if any(gradient_ is None for gradient_ in gradients_):
        raise ValueError("The output has no gradient with respect to at least one input. Use shap for this output.")


def _Import_captum() -> ModuleType:
    """Import Captum on first use, because it is an optional dependency."""
    try:
        return import_module("captum.attr")
    except ImportError as error_:
        raise ImportError('Gradient methods need Captum. Install it with: pip install "pyTorchAutoForge[explain]"') from error_


def _Join_batches(batches: Iterator[_Tensors]) -> _Tensors:
    """Join attribution batches in input order, on the CPU to keep GPU memory free."""
    return tuple(torch.cat(parts_) for parts_ in zip(*(tuple(value_.cpu() for value_ in batch_) for batch_ in batches)))
