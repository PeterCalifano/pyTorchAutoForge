"""Check gradient explanations against models with known answers."""

import random
import warnings
from functools import partial

import numpy as np
import pytest
import torch
from torch import nn

from pyTorchAutoForge.evaluation.explainability import ModelExplainer


@pytest.fixture(scope="module", autouse=True)
def _Require_captum() -> None:
    pytest.importorskip("captum")


class _Product(nn.Module):
    def __init__(self, capacity: int) -> None:
        super().__init__()
        self.capacity = capacity
        self.largest_call = 0

    def forward(self, table: torch.Tensor) -> torch.Tensor:
        self.largest_call = max(self.largest_call, len(table))
        if len(table) > self.capacity:
            raise torch.cuda.OutOfMemoryError("Simulated CUDA limit for model rows.")
        return table[:, 0] * table[:, 1]


def test_integrated_gradients_preserve_baselines_under_batching() -> None:
    """Use each row's baseline, including when a CUDA OOM forces a smaller batch."""
    table_ = torch.tensor([[3., 5.], [2., 0.], [4., 5.]], dtype=torch.float64)
    baseline_ = torch.tensor([[1., 2.], [-1., 3.], [2., 1.]], dtype=torch.float64)

    for batch_size_, capacity_ in ((1, 64), (64, 64), (64, 1)):
        model_ = _Product(capacity_)
        result_ = ModelExplainer(model_).integrated_gradients(table_, baseline=baseline_, steps=5, batch_size=batch_size_)

        assert model_.largest_call <= batch_size_
        if capacity_ < batch_size_:
            assert model_.largest_call > capacity_
        np.testing.assert_array_equal(result_.predictions, [15., 0., 20.])
        np.testing.assert_array_equal(result_.base_values, [2., -3., 2.])
        np.testing.assert_allclose(result_.values, [[7., 6.], [4.5, -1.5], [6., 12.]], atol=1e-6, rtol=0)
        np.testing.assert_allclose(np.asarray(result_.residuals), [0., 0., 0.], atol=1e-6, rtol=0)


class _PackedScore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.largest_call = 0

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        image_, prior_ = inputs
        self.largest_call = max(self.largest_call, len(image_))
        pixel_, entry_ = image_[:, 0, 1, 0], prior_[:, 1]
        decoy_ = image_[:, 0, 0, 1] + prior_[:, 2]
        return decoy_, pixel_ + entry_ + (pixel_ - entry_) * (pixel_ - 3) / 4


def test_missed_effect_gives_a_warning_next_to_large_effects_that_cancel() -> None:
    class Threshold(nn.Module):
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return 10_000 * (inputs[:, 0] - inputs[:, 1]) + torch.relu(inputs[:, 2] - 0.9)

    # The last input has an effect only above 0.9. Two steps miss this part of the path, and with it the whole change of 0.1.
    inputs_ = torch.ones(1, 3, dtype=torch.float64)
    with pytest.warns(UserWarning, match="miss more than"):
        ModelExplainer(Threshold()).integrated_gradients(inputs_, baseline=0.0, steps=2)

    # Many steps find it, without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result_ = ModelExplainer(Threshold()).integrated_gradients(inputs_, baseline=0.0, steps=256)
    np.testing.assert_allclose(result_.values, [[10_000.0, -10_000.0, 0.1]], atol=0.005)


def test_gradient_shap_keeps_packed_backgrounds_paired() -> None:
    """Keep the image and prior paired and keep their random draws when splitting batches."""
    images_ = torch.ones((2, 1, 2, 2))
    images_[:, 0, 1, 0] = 3.
    priors_ = torch.tensor([[1., 3., 4.], [2., 3., 5.]])
    reference_images_ = torch.zeros_like(images_)
    reference_images_[:, 0, 1, 0] = torch.tensor([1., 3.])
    reference_priors_ = torch.tensor([[8., 1., 2.], [3., -1., 4.]])

    def select_score_(outputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return outputs[1]

    model_ = _PackedScore()
    explainer_ = ModelExplainer(model_, target=select_score_, unpack_inputs=False)
    background_ = (reference_images_, reference_priors_)
    small_ = explainer_.gradient_shap((images_, priors_), background=background_, samples=13, batch_size=3, seed=29)
    assert model_.largest_call <= 3
    large_ = explainer_.gradient_shap((images_, priors_), background=background_, samples=13, batch_size=64, seed=29)

    # Each paired path has pixel = entry or pixel = 3. The interaction vanishes along both paths.
    np.testing.assert_array_equal(small_.predictions, [6., 6.])
    np.testing.assert_array_equal(small_.base_values, [2., 2.])
    np.testing.assert_allclose(np.asarray(small_.residuals), [0., 0.], atol=1e-6, rtol=0)
    assert isinstance(small_.values, tuple) and isinstance(large_.values, tuple)
    image_values_, prior_values_ = small_.values
    assert image_values_.shape == images_.shape and prior_values_.shape == priors_.shape
    assert np.count_nonzero(image_values_) == 2 and np.all(image_values_[:, 0, 1, 0] > 0)
    assert np.count_nonzero(prior_values_) == 2 and np.all(prior_values_[:, 1] > 0)
    for small_values_, large_values_ in zip(small_.values, large_.values):
        np.testing.assert_allclose(small_values_, large_values_, atol=1e-6, rtol=0)


def test_linear_saliency_and_gradient_shap() -> None:
    """Keep signed gradients and scale contributions by the change from the background."""
    model_ = nn.Linear(3, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model_.weight.copy_(torch.tensor([[2., -3., 0.5]], dtype=torch.float64))
    table_ = torch.tensor([[4., 2., 1.], [0., 3., -2.]], dtype=torch.float64)
    background_ = torch.tensor([[1., -1., 2.]], dtype=torch.float64)

    explainer_ = ModelExplainer(model_)
    saliency_ = explainer_.saliency(table_, absolute=False, batch_size=1)
    shap_ = explainer_.gradient_shap(table_, background=background_, samples=7, batch_size=1, seed=4)

    assert isinstance(saliency_.values, np.ndarray) and saliency_.values.dtype == np.float64
    np.testing.assert_array_equal(saliency_.values, [[2., -3., 0.5], [2., -3., 0.5]])
    np.testing.assert_array_equal(shap_.base_values, [6., 6.])
    np.testing.assert_array_equal(shap_.values, [[6., -9., -0.5], [-2., -12., -2.]])


def test_output_that_ignores_an_input_is_an_error() -> None:
    """Refuse to explain the image head of a model that also takes a prior."""
    class TwoHeads(nn.Module):
        def forward(self, image: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return 2 * image.sum(dim=(1, 2, 3)), prior.sum(dim=1)

    inputs_ = (torch.ones(1, 1, 2, 2), torch.ones(1, 3))
    explainer_ = ModelExplainer(TwoHeads(), target=lambda outputs: outputs[0], unpack_inputs=True)
    for compute_ in (explainer_.saliency, explainer_.integrated_gradients, partial(explainer_.gradient_shap, background=0.)):
        with pytest.raises(ValueError, match="no gradient"):
            compute_(inputs_)


def test_half_precision_gradient_shap_keeps_its_sum() -> None:
    """Add up 4096 contributions of 1, which is more than float16 can count to."""
    class Identity(nn.Module):
        def forward(self, table: torch.Tensor) -> torch.Tensor:
            return table[:, 0]

    result_ = ModelExplainer(Identity()).gradient_shap(torch.ones(1, 1, dtype=torch.float16), background=0., samples=4096)
    np.testing.assert_array_equal(result_.values, [[1.]])


class _LeftSide(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.AvgPool2d(2)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pooled_: torch.Tensor = self.layer(images)
        return -pooled_[:, :, :, 0].sum(dim=(1, 2))


def test_grad_cam_keeps_negative_regions_at_image_scale() -> None:
    """Upsample the layer map and keep the negative side that drives the output."""
    model_ = _LeftSide()
    images_ = torch.zeros((2, 1, 4, 8))
    images_[0, :, :, :2] = 4.
    images_[1, :, :, :2] = 8.

    result_ = ModelExplainer(model_).grad_cam(images_, layer=model_.layer, batch_size=1)

    assert isinstance(result_.values, np.ndarray) and result_.values.shape == (2, 1, 4, 8)
    np.testing.assert_array_equal(result_.values[:, 0, 0, 0], [-1., -2.])
    np.testing.assert_array_equal(result_.values[..., 4:], 0.)


class _RecurrentScore(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.rnn = nn.RNN(1, 1, nonlinearity="relu", bias=False, batch_first=True)
        self.score = nn.Linear(1, 1, bias=False)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        # Consume random numbers without changing the linear recurrence.
        random.random()
        np.random.random()
        torch.rand((), device=sequence.device)
        hidden_, _ = self.rnn(sequence)
        scores_: torch.Tensor = self.score(hidden_[:, -1])
        return scores_


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_recurrent_gradients_preserve_model_and_random_state() -> None:
    """Explain an eval-mode recurrent forward on CUDA and restore the caller's state."""
    model_ = _RecurrentScore().to("cuda:0").train()
    model_.score.requires_grad_(False).eval()
    input_weight_ = model_.rnn.get_parameter("weight_ih_l0")
    with torch.no_grad():
        input_weight_.fill_(2.)
        model_.rnn.get_parameter("weight_hh_l0").fill_(0.5)
        model_.score.weight.fill_(3.)
    input_weight_.grad = torch.full_like(input_weight_, 9.)
    sequences_ = torch.tensor([[[1.], [2.], [3.]], [[3.], [1.], [2.]]], device="cuda:0")

    training_ = tuple(module_.training for module_ in model_.modules())
    gradients_ = tuple(parameter_.grad for parameter_ in model_.parameters())
    python_state_ = random.getstate()
    numpy_state_ = np.random.get_state()
    torch_state_ = torch.get_rng_state()
    cuda_state_ = torch.cuda.get_rng_state(0)
    with torch.backends.cudnn.flags(enabled=True):
        result_ = ModelExplainer(model_).integrated_gradients(sequences_, baseline=0., steps=5, batch_size=3)
        assert torch.backends.cudnn.enabled

    np.testing.assert_allclose(result_.values, [[[1.5], [6.], [18.]], [[4.5], [3.], [12.]]], atol=3e-6, rtol=0)
    np.testing.assert_allclose(np.asarray(result_.residuals), [0., 0.], atol=3e-6, rtol=0)
    assert tuple(module_.training for module_ in model_.modules()) == training_
    assert all(parameter_.grad is gradient_ for parameter_, gradient_ in zip(model_.parameters(), gradients_))
    torch.testing.assert_close(input_weight_.grad, torch.full_like(input_weight_, 9.))
    assert random.getstate() == python_state_
    np.testing.assert_equal(np.random.get_state(), numpy_state_)
    assert torch.equal(torch.get_rng_state(), torch_state_)
    assert torch.equal(torch.cuda.get_rng_state(0), cuda_state_)
