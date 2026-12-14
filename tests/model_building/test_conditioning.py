"""Known-answer checks for feature-wise affine modulation and FiLM."""

from pathlib import Path

import numpy as np
import pytest
import torch

from pyTorchAutoForge.model_building import AffineModulation, FiLMGenerator
from tests.onnx_helpers import Cpu_session


def test_film_starts_as_identity() -> None:
    """Use identity scale and zero shift for every sample and channel."""
    layer_ = FiLMGenerator(2, 3)
    conditioning_ = torch.tensor([[2.0, -4.0], [-1.0, 3.0]])
    features_ = torch.arange(24.0).reshape(2, 3, 2, 2)

    scale_, shift_ = layer_(conditioning_)

    torch.testing.assert_close(scale_, torch.ones(2, 3, 1, 1))
    torch.testing.assert_close(shift_, torch.zeros(2, 3, 1, 1))
    torch.testing.assert_close(AffineModulation()(features_, scale_, shift_), features_)


def test_film_broadcasts_scale_and_shift_over_volume() -> None:
    """Apply a different signed affine transform to each channel across three axes."""
    features_ = torch.arange(1.0, 17.0).reshape(1, 2, 2, 2, 2)
    scale_ = torch.tensor([2.0, -1.0]).reshape(1, 2, 1, 1, 1)
    shift_ = torch.tensor([-1.0, 10.0]).reshape(1, 2, 1, 1, 1)
    expected_ = torch.tensor([1, 3, 5, 7, 9, 11, 13, 15, 1, 0, -1, -2, -3, -4, -5, -6])

    actual_ = AffineModulation()(features_, scale_, shift_)

    torch.testing.assert_close(actual_, expected_.to(features_).reshape_as(features_))


def test_film_backpropagates_through_scale_and_shift_to_conditioning() -> None:
    """Check the input derivative of a one-unit generator at tanh(0)."""
    layer_ = FiLMGenerator(1, 1, hidden_size=1, param_shape=(1,))
    with torch.no_grad():
        layer_.generator[0].weight.fill_(2.0)
        layer_.generator[0].bias.zero_()
        layer_.generator[2].weight.copy_(torch.tensor([[3.0], [-1.0]]))
    conditioning_ = torch.zeros(1, 1, requires_grad=True)
    features_ = torch.tensor([[[1.0, 4.0]]])

    scale_, shift_ = layer_(conditioning_)
    AffineModulation()(features_, scale_, shift_).sum().backward()

    # At zero the two output derivatives are 6 and -2, summed over both pixels.
    torch.testing.assert_close(conditioning_.grad, torch.tensor([[26.0]]))


def test_film_rejects_bool_and_float_sizes() -> None:
    """Reject True and 2.0 for every size argument and feature dimension."""
    for bad_size_ in (True, 2.0):
        with pytest.raises(TypeError, match="conditioning_size must be an int"):
            FiLMGenerator(bad_size_, 4)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="num_channels must be an int"):
            FiLMGenerator(2, bad_size_)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="hidden_size must be an int"):
            FiLMGenerator(2, 4, hidden_size=bad_size_)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"param_shape\[1\] must be an int"):
            FiLMGenerator(2, 4, param_shape=(1, bad_size_))  # type: ignore[arg-type]


def _Run_in_onnx_runtime(module: torch.nn.Module, export_inputs: tuple[torch.Tensor, ...],
                         run_inputs: tuple[torch.Tensor, ...], input_names: list[str],
                         output_names: list[str], onnx_path: Path) -> list[np.ndarray]:
    """Export the module with a dynamic batch axis, then run other inputs in ONNX Runtime."""
    torch.onnx.export(
        module, export_inputs, str(onnx_path), dynamo=False, opset_version=17,
        input_names=input_names, output_names=output_names,
        dynamic_axes={name_: {0: "batch"} for name_ in input_names + output_names},
    )
    session_ = Cpu_session(onnx_path)
    feeds_ = {name_: tensor_.numpy()
              for name_, tensor_ in zip(input_names, run_inputs, strict=True)}
    return session_.run(None, feeds_)


@pytest.mark.export
def test_film_and_modulation_match_eager_in_onnx_runtime(tmp_path: Path) -> None:
    """Export both modules with a batch of 2 and run them with a batch of 3."""
    torch.manual_seed(0)
    film_ = FiLMGenerator(3, 4, hidden_size=8).eval()
    modulation_ = AffineModulation().eval()

    # Give the generator nonzero output weights, so that the fields depend on the input.
    with torch.no_grad():
        film_.generator[2].weight.normal_()
        export_scale_, export_shift_ = film_(torch.randn(2, 3))
        conditioning_ = torch.randn(3, 3)
        features_ = torch.randn(3, 4, 5, 6)
        scale_, shift_ = film_(conditioning_)
        expected_output_ = modulation_(features_, scale_, shift_)

    # FiLM: both fields must match, with the batch of 3.
    runtime_scale_, runtime_shift_ = _Run_in_onnx_runtime(
        film_, (torch.randn(2, 3),), (conditioning_,), ["conditioning"], ["scale", "shift"],
        tmp_path / "film.onnx")
    np.testing.assert_allclose(runtime_scale_, scale_.numpy(), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(runtime_shift_, shift_.numpy(), rtol=1e-6, atol=1e-6)

    # Modulation: the modulated features must match.
    (runtime_output_,) = _Run_in_onnx_runtime(
        modulation_, (torch.randn(2, 4, 5, 6), export_scale_, export_shift_),
        (features_, scale_, shift_), ["features", "scale", "bias"], ["output"],
        tmp_path / "modulation.onnx")
    np.testing.assert_allclose(runtime_output_, expected_output_.numpy(), rtol=1e-6, atol=1e-6)
