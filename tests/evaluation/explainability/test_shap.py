"""SHAP values and the deletion test, on models whose answers are known."""

import itertools
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from torch import nn

from pyTorchAutoForge.evaluation.explainability import ModelExplainer, Patch_groups, Time_groups, _shap_backend

shap = pytest.importorskip("shap")


class PixelTimesPrior(nn.Module):
    """Multiply one pixel by one prior entry. Takes one tuple and returns a tuple, like the PTAF models with priors."""

    def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        image_, prior_ = inputs
        return image_[:, 0, 5, 1] * prior_[:, 1], prior_


def test_product_of_two_columns_gives_hand_computed_values() -> None:
    # f = a * b at (3, 5), with the background {(0, 0), (2, 4)}:
    # nothing visible: (0 + 8) / 2 = 4, only a: (0 + 12) / 2 = 6, only b: (0 + 10) / 2 = 5, both: 15.
    # a: ((6 - 4) + (15 - 5)) / 2 = 6 and b: ((5 - 4) + (15 - 6)) / 2 = 5.
    inputs_ = np.array([[3.0, 5.0]])
    background_ = np.array([[0.0, 0.0], [2.0, 4.0]])
    result_ = ModelExplainer(lambda table: table[:, 0] * table[:, 1]).shap(inputs_, background=background_)
    np.testing.assert_allclose(result_.values, [[6.0, 5.0]])
    np.testing.assert_allclose(np.asarray(result_.base_values), [4.0])

    # A model of a data frame and a background with other columns and another order give the same values.
    explainer_ = ModelExplainer(lambda frame: frame["a"] * frame["b"])
    frame_background_ = pd.DataFrame({"b": [0.0, 4.0], "unused": [9.0, 9.0], "a": [0.0, 2.0]})
    frame_result_ = explainer_.shap(pd.DataFrame(inputs_, columns=pd.Index(["a", "b"])), background=frame_background_)
    np.testing.assert_allclose(frame_result_.values, [[6.0, 5.0]])
    assert frame_result_.feature_names == ("a", "b")

    # Hiding the top feature a leaves only b visible: |5 - 15| = 10.
    deletion_ = explainer_.deletion_test(frame_result_, background=frame_background_)
    np.testing.assert_allclose(deletion_.top_change, [10.0])


def test_effects_that_cancel_are_not_an_error() -> None:
    # The product has the effect 1, half for each of its columns, and the last column has -1. The output stays at zero.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result_ = ModelExplainer(lambda x: x[:, 0] * x[:, 1] - x[:, 2]).shap(np.ones((1, 3)), background=0.0)
    np.testing.assert_allclose(result_.values, [[0.5, 0.5, -1.0]], atol=1e-12)

    # The effects 0.7, 0.4 and -1.1 cancel, so the output does not change. The tree explainer computes in single precision,
    # so its values leave a larger rounding error. This must not raise an error.
    inputs_ = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
    model_ = DecisionTreeRegressor(random_state=0).fit(inputs_, inputs_ @ np.array([0.7, 0.4, -1.1]))
    result_ = ModelExplainer(model_).shap(np.ones((1, 3)), background=0.0)
    assert result_.settings["algorithm"] == "tree"
    np.testing.assert_allclose(result_.values, [[0.7, 0.4, -1.1]], atol=1e-6)

    # An output that does not depend on the inputs still gives a warning.
    with pytest.warns(UserWarning, match="say little"):
        ModelExplainer(lambda x: np.full(len(x), 5.0)).shap(np.ones((1, 3)), background=0.0)


def test_wrong_sum_is_found_next_to_large_effects_that_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    # The output changes by 0.1, and two effects of 10,000 cancel. The tree explainer has single precision.
    inputs_ = np.array(list(itertools.product([0.0, 1.0], repeat=3)))
    model_ = DecisionTreeRegressor().fit(inputs_, 10_000 * (inputs_[:, 0] - inputs_[:, 1]) + 0.1 * inputs_[:, 2])
    explainer_ = ModelExplainer(model_)
    result_ = explainer_.shap(np.ones((1, 3)), background=0.0)
    np.testing.assert_allclose(result_.values, [[10_000.0, -10_000.0, 0.1]], atol=1e-3)

    # Let the tree explainer miss the 0.1.
    wrong_ = _shap_backend.ShapValues(np.array([[10_000.0, -10_000.0, 0.0]]), np.zeros(1), None, "tree")
    monkeypatch.setattr(_shap_backend, "Compute_tree_shap", lambda *_: wrong_)
    with pytest.raises(ValueError, match="do not add up"):
        explainer_.shap(np.ones((1, 3)), background=0.0)


def test_small_change_with_a_large_weight_is_not_lost() -> None:
    # The standard masker of SHAP treats 1 and 1.000008 as equal.
    model_ = ModelExplainer(lambda table: 1e5 * table[:, 0] + table[:, 1])
    result_ = model_.shap(np.array([[1.000008, 2.0]]), background=np.array([[1.0, 2.0]]))
    np.testing.assert_allclose(result_.values, [[0.8, 0.0]], atol=1e-6)


@pytest.mark.parametrize("background", [0.5, 256.0])
def test_background_that_does_not_fit_the_input_type_is_an_error(background: float) -> None:
    with pytest.raises(ValueError, match="cannot hold"):
        ModelExplainer(lambda table: table[:, 0]).shap(np.array([[3, 5]], dtype=np.uint8), background=background)


def test_spiking_state_must_not_leak_between_calls() -> None:
    class IntegrateAndFire(nn.Module):
        """Count the spikes of a neuron with threshold 1 that keeps its voltage."""

        def __init__(self, resets: bool) -> None:
            super().__init__()
            self.resets = resets
            self.voltage: torch.Tensor | float = 0.0

        def forward(self, pulses: torch.Tensor) -> torch.Tensor:
            if self.resets:
                self.voltage = 0.0
            count_ = torch.zeros(len(pulses))
            for pulse_ in pulses.unbind(dim=1):
                self.voltage = self.voltage + pulse_
                spike_ = (self.voltage >= 1).float()
                self.voltage = self.voltage - spike_
                count_ = count_ + spike_
            return count_

    # One pulse of 0.6 gives no spike and two give one spike, so each pulse gets half of it.
    pulses_ = torch.tensor([[0.6, 0.6]])
    result_ = ModelExplainer(IntegrateAndFire(resets=True)).shap(pulses_, background=0.0, batch_size=1)
    np.testing.assert_allclose(result_.values, [[0.5, 0.5]])
    with pytest.raises(ValueError, match="keeps state"):
        ModelExplainer(IntegrateAndFire(resets=False)).shap(pulses_, background=0.0, batch_size=1)


def test_model_that_changes_its_input_in_place() -> None:
    class DoubleInPlace(nn.Module):
        def forward(self, table: torch.Tensor) -> torch.Tensor:
            return table.mul_(2).sum(dim=1)

    inputs_ = torch.tensor([[1.0, 2.0]])
    explainer_ = ModelExplainer(DoubleInPlace())
    result_ = explainer_.shap(inputs_, background=0.0)
    np.testing.assert_allclose(result_.values, [[2.0, 4.0]])
    np.testing.assert_allclose(explainer_.deletion_test(result_, background=0.0).top_change, [4.0])
    assert inputs_.tolist() == [[1.0, 2.0]]


def test_image_patch_and_prior_entry_get_the_hand_computed_values() -> None:
    # The same product as above. Pixel (5, 1) is in patch 2 of the four patches of a 6 x 7 image with patch size 4.
    # The three prior entries are groups 4 to 6. The base is 4 only if each background image keeps its own prior.
    images_, priors_ = torch.rand(3, 2, 6, 7), torch.rand(3, 3)
    images_[:, 0, 5, 1] = torch.tensor([3.0, 0.0, 2.0])
    priors_[:, 1] = torch.tensor([5.0, 0.0, 4.0])

    explainer_ = ModelExplainer(PixelTimesPrior(), target=lambda outputs: outputs[0])
    result_ = explainer_.shap((images_[:1], priors_[:1]), background=(images_[1:], priors_[1:]),
                            groups=(Patch_groups((2, 6, 7), patch_size=4), None))
    np.testing.assert_allclose(result_.values, [[0, 0, 6, 0, 0, 5, 0]], atol=1e-6)
    np.testing.assert_allclose(np.asarray(result_.base_values), [4.0], atol=1e-6)


def test_recurrent_model_gives_all_credit_to_the_changed_frame() -> None:
    class LastState(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(2, 8, batch_first=True)
            self.head = nn.Linear(8, 1)

        def forward(self, sequence: torch.Tensor) -> torch.Tensor:
            score_: torch.Tensor = self.head(self.gru(sequence)[0][:, -1])
            return score_

    # The sequence differs from the background only in frame 5, which is in the interval of frames 4 and 5.
    torch.manual_seed(0)
    background_ = torch.randn(1, 7, 2)
    sequence_ = background_.clone()
    sequence_[:, 5] += 3.0
    model_ = LastState()
    result_ = ModelExplainer(model_).shap(sequence_, background=background_, groups=Time_groups((7, 2), frames_per_group=2))

    change_ = (model_(sequence_) - model_(background_)).item()
    np.testing.assert_allclose(result_.values, [[0, 0, change_, 0]], atol=1e-6)


def test_permutation_values_and_standard_errors_match_the_theory() -> None:
    # The product of three of 20 features that change from 0 to 1 has the SHAP values 1/3, 1/3, 1/3 and 0 for the others.
    # A permutation gives a feature 1/2 if it is the first or last of the three and 0 if it is in the middle. This has
    # the standard deviation sqrt(2) / 6, so 200 permutations give a standard error of sqrt(2) / 6 / sqrt(200) = 0.0167.
    result_ = ModelExplainer(lambda table: table[:, 2] * table[:, 5] * table[:, 11]).shap(
        np.ones((4, 20)), background=np.zeros((1, 20)), permutations=200, seed=1)
    assert result_.settings["algorithm"] == "permutation"
    assert result_.standard_errors is not None

    expected_ = np.zeros(20)
    expected_[[2, 5, 11]] = 1 / 3
    assert (np.abs(result_.values - expected_) <= 4 * result_.standard_errors).all()
    np.testing.assert_allclose(result_.standard_errors[:, [2, 5, 11]], 0.0167, rtol=0.1)


@pytest.mark.parametrize("kind", ["random forest", "PTAF XGBoost wrapper"])
def test_tree_values_equal_exact_values_through_predict(kind: str) -> None:
    # More than 100 background samples, because SHAP keeps only 100 of an array.
    inputs_ = np.random.default_rng(0).normal(size=(150, 4))
    outputs_ = np.exp(0.5 * inputs_[:, 0] * inputs_[:, 1] + 0.2 * inputs_[:, 2])

    if kind == "random forest":
        model_ = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0).fit(inputs_, outputs_)
    else:
        if shap.__version__ < "0.54":
            pytest.skip("SHAP 0.49 cannot load models of XGBoost 3.1")
        xgboost_module_ = pytest.importorskip("pyTorchAutoForge.classical_ml.xgboost_regression")
        model_ = xgboost_module_.XGBoostTabularDataRegressor(
            xgboost_module_.TabularRegressorConfig(n_estimators=20, max_depth=3, objective="reg:squarederror"))
        model_.model.fit(inputs_, outputs_)

    result_ = ModelExplainer(model_).shap(inputs_[:5], background=inputs_)
    exact_ = ModelExplainer(model_.predict).shap(inputs_[:5], background=inputs_)
    np.testing.assert_allclose(result_.values, exact_.values, atol=1e-5)
    np.testing.assert_allclose(np.asarray(result_.base_values), np.asarray(exact_.base_values), atol=1e-5)

    assert result_.settings["algorithm"] == "tree"


def test_categorical_columns_are_explained_through_predict() -> None:
    # The categories 0 to 3 have the effects 0, 3, -1 and 2, which have no order.
    inputs_ = np.array(list(itertools.product([0.0, 1.0], range(4))) * 20)
    outputs_ = 2 * inputs_[:, 0] + np.array([0.0, 3.0, -1.0, 2.0])[inputs_[:, 1].astype(int)]
    settings_: dict[str, Any] = {"categorical_features": [1], "learning_rate": 1.0, "min_samples_leaf": 1}
    model_ = HistGradientBoostingRegressor(**settings_).fit(inputs_, outputs_)
    with pytest.raises(ValueError, match="categorical"):
        ModelExplainer(model_).shap(np.array([[1.0, 2.0]]), background=0.0)

    result_ = ModelExplainer(model_.predict).shap(np.array([[1.0, 2.0]]), background=0.0)
    np.testing.assert_allclose(result_.values, [[2.0, -1.0]], atol=1e-3)

    # The same kind of model without categorical columns is read directly.
    numeric_ = HistGradientBoostingRegressor(min_samples_leaf=1).fit(inputs_, outputs_)
    assert ModelExplainer(numeric_).shap(np.array([[1.0, 2.0]]), background=0.0).settings["algorithm"] == "tree"


@pytest.mark.parametrize(("settings", "message"), [({"missing": 0.0}, "missing"), ({"objective": "reg:gamma"}, "add up")])
def test_xgboost_models_that_shap_misreads_are_an_error(settings: dict[str, Any], message: str) -> None:
    xgboost_ = pytest.importorskip("xgboost")
    if shap.__version__ < "0.54":
        pytest.skip("SHAP 0.49 cannot load models of XGBoost 3.1")

    # Outputs far from 1, so that the output and its logarithm differ.
    inputs_ = np.random.default_rng(0).normal(size=(50, 2))
    model_ = xgboost_.XGBRegressor(n_estimators=20, max_depth=2, **settings).fit(inputs_, 10 * np.exp(inputs_[:, 0]))
    with pytest.raises(ValueError, match=message):
        ModelExplainer(model_).shap(inputs_[:5], background=inputs_)

    # The way out that the message names.
    result_ = ModelExplainer(model_.predict).shap(inputs_[:5], background=inputs_)
    np.testing.assert_allclose(np.asarray(result_.base_values), model_.predict(inputs_).mean(), rtol=1e-5)


def test_tree_subclass_is_explained_through_its_own_predict() -> None:
    class ReversedColumns(DecisionTreeRegressor):
        def predict(self, X: np.ndarray, check_input: bool = True) -> np.ndarray:
            return np.asarray(super().predict(X[:, ::-1], check_input))

    # The tree uses the first column, which is the second column of the input to predict.
    model_ = ReversedColumns().fit([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], [0.0, 0.0, 1.0, 1.0])
    result_ = ModelExplainer(model_).shap(np.ones((1, 2)), background=np.zeros((1, 2)))
    np.testing.assert_allclose(result_.values, [[0.0, 1.0]])


def test_row_limits_hold_also_after_the_memory_runs_out() -> None:
    calls_: list[int] = []
    rows_in_memory_ = 100

    def model_(table: np.ndarray) -> np.ndarray:
        calls_.append(len(table))
        if len(table) > rows_in_memory_:
            raise torch.cuda.OutOfMemoryError
        return np.asarray(table[:, 0] * table[:, 1])

    # 12 samples x 4 combinations x 2 background samples = 96 rows.
    inputs_ = np.tile([[3.0, 5.0]], (12, 1))
    background_ = np.array([[0.0, 0.0], [2.0, 4.0]])
    with pytest.raises(ValueError, match="96 model rows"):
        ModelExplainer(model_).shap(inputs_, background=background_, max_rows=95)
    assert sum(calls_) < 95  # Only the check that the model is repeatable.

    calls_.clear()
    result_ = ModelExplainer(model_).shap(inputs_, background=background_, max_rows=96, batch_size=3)
    np.testing.assert_allclose(result_.values, np.tile([[6.0, 5.0]], (12, 1)))
    assert max(calls_) <= 3

    # Only batches of up to 5 rows fit. The final prediction of the 12 samples must not fail either.
    rows_in_memory_ = 5
    result_ = ModelExplainer(model_).shap(inputs_, background=background_, batch_size=64)
    np.testing.assert_allclose(result_.values, np.tile([[6.0, 5.0]], (12, 1)))


def test_deletion_test_prefers_the_right_explanation() -> None:
    # The largest effects are 4 and -5. Hiding both would change the output by only 1. The test must hide two features that
    # act in the same direction: 4 + 4 = 8.
    weights_ = np.array([4.0, -5.0, 4.0, -1.0] + [0.1] * 16)
    explainer_ = ModelExplainer(lambda table: table @ weights_)
    right_ = explainer_.shap(np.ones((3, 20)), background=np.zeros((1, 20)))
    wrong_ = replace(right_, values=np.asarray(right_.values)[:, ::-1])

    right_test_ = explainer_.deletion_test(right_, background=0.0, hidden_fraction=0.1)
    np.testing.assert_allclose(right_test_.top_change, 8.0)
    assert right_test_.ratio > 3
    assert explainer_.deletion_test(wrong_, background=0.0, hidden_fraction=0.1).ratio < 0.5


def test_deletion_test_hides_image_patches_for_a_grad_cam_map() -> None:
    class BrightSpotTimesPrior(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Conv2d(1, 1, kernel_size=1, bias=False)
            nn.init.ones_(self.layer.weight)

        def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            image_, prior_ = inputs
            features_: torch.Tensor = self.layer(image_)
            return features_.sum(dim=(1, 2, 3)) * prior_[:, 0]

    # The output is 3 * 5 = 15 and becomes 0 without the patch of the only bright pixel.
    images_, priors_ = torch.zeros(1, 1, 6, 8), torch.tensor([[5.0, 1.0]])
    images_[0, 0, 5, 1] = 3.0
    model_ = BrightSpotTimesPrior()
    explainer_ = ModelExplainer(model_)
    pytest.importorskip("captum")
    right_ = explainer_.grad_cam((images_, priors_), layer=model_.layer)
    wrong_ = replace(right_, values=np.flip(right_.values, axis=2).copy())

    right_test_, wrong_test_ = (
        explainer_.deletion_test(result_, background=(torch.zeros(1, 1, 6, 8), torch.full((1, 2), 1000.0)),
                                 groups=(Patch_groups((1, 6, 8), patch_size=2), None), random_orders=50)
        for result_ in (right_, wrong_))
    np.testing.assert_allclose(right_test_.top_change, 15.0)
    np.testing.assert_allclose(wrong_test_.top_change, 0.0)

    # Grad-CAM says nothing about the prior, so the random choices must not hide it. The output would be 3000.
    assert right_test_.random_change.max() <= 15.0


def test_deletion_test_keeps_the_integer_indices_of_an_embedding() -> None:
    class EmbeddingSum(nn.Module):
        """Add the embedding of each index, and an optional offset. Index i adds i to the output."""

        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(10, 4)
            with torch.no_grad():
                self.embedding.weight.copy_(torch.arange(10.0)[:, None].expand(10, 4) / 4)

        def forward(self, indices: torch.Tensor, offset: torch.Tensor | None = None) -> torch.Tensor:
            output_: torch.Tensor = self.embedding(indices).sum(dim=(1, 2))
            return output_ if offset is None else output_ + offset[:, 0]

    # The output is 1 + 2 + 7 = 10, and the background index 0 adds nothing. Hiding index 7 leaves 3: |3 - 10| = 7.
    indices_, background_ = torch.tensor([[1, 2, 7]]), torch.zeros(1, 3, dtype=torch.long)
    explainer_ = ModelExplainer(EmbeddingSum())
    result_ = explainer_.shap(indices_, background=background_)
    np.testing.assert_allclose(result_.values, [[1.0, 2.0, 7.0]])
    deletion_ = explainer_.deletion_test(result_, background=background_, hidden_fraction=1 / 3)
    np.testing.assert_allclose(deletion_.top_change, [7.0])

    # In a tuple, the indices stay integers and the offset stays a float. The output is 10 + 2.5, and hiding 7 leaves 5.5.
    explainer_ = ModelExplainer(EmbeddingSum(), unpack_inputs=True)
    pair_background_ = (background_, torch.zeros(1, 1))
    result_ = explainer_.shap((indices_, torch.tensor([[2.5]])), background=pair_background_)
    np.testing.assert_allclose(result_.values, [[1.0, 2.0, 7.0, 2.5]])
    deletion_ = explainer_.deletion_test(result_, background=pair_background_, hidden_fraction=0.25)
    np.testing.assert_allclose(deletion_.top_change, [7.0])
