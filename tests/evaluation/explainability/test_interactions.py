"""Pair interactions, on models whose answers are known."""

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from pyTorchAutoForge.evaluation.explainability import ModelExplainer, Patch_groups

pytest.importorskip("shapiq")


def test_image_patch_and_prior_interact() -> None:
    class PixelTimesPrior(nn.Module):
        """Use one pixel alone and multiplied by a prior entry: 2 * pixel + 3 * pixel * prior."""

        def forward(self, inputs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
            image_, prior_ = inputs
            return 2 * image_[:, 0, 5, 1] + 3 * image_[:, 0, 5, 1] * prior_[:, 1]

    # Pixel (5, 1) is in patch 2 of four patches. The prior entries are groups 4 and 5. With a zero background, the patch
    # has the own effect 2 * pixel and the interaction 3 * pixel * prior with group 5.
    images_, priors_ = torch.rand(2, 1, 6, 8), torch.rand(2, 2)
    images_[:, 0, 5, 1] = torch.tensor([1.0, 2.0])
    priors_[:, 1] = torch.tensor([2.0, -1.0])
    names_ = ("top left", "top right", "bottom left", "bottom right", "a", "b")
    explainer_ = ModelExplainer(PixelTimesPrior(), feature_names=names_)
    groups_ = (Patch_groups((1, 6, 8), patch_size=4), None)
    result_ = explainer_.interactions((images_, priors_), background=0.0, groups=groups_)

    expected_ = np.zeros((2, 6, 6))
    expected_[:, 2, 2] = [2.0, 4.0]
    expected_[:, 2, 5] = expected_[:, 5, 2] = [3.0, -3.0]
    np.testing.assert_allclose(result_.values, expected_, atol=1e-5)

    # Use two background pairs of pixel and prior, (0, 1) and (1, 0). For a background pair (p, q), the own effects are
    # (pixel - p) * (2 + 3 * q) and 3 * p * (prior - q), and the interaction is 3 * (pixel - p) * (prior - q). The values are the
    # means over the two pairs. Mixing the pixel of one pair with the prior of the other gives different values.
    background_ = (torch.rand(2, 1, 6, 8), torch.rand(2, 2))
    background_[0][:, 0, 5, 1] = torch.tensor([0.0, 1.0])
    background_[1][:, 1] = torch.tensor([1.0, 0.0])
    paired_ = explainer_.interactions((images_, priors_), background=background_, groups=groups_)

    expected_[:, 2, 2] = [2.5, 6.0]
    expected_[:, 5, 5] = [3.0, -1.5]
    expected_[:, 2, 5] = expected_[:, 5, 2] = [0.75, -3.75]
    np.testing.assert_allclose(paired_.values, expected_, atol=1e-5)
    np.testing.assert_allclose(np.asarray(paired_.base_values), 1.0, atol=1e-5)

    # The full interactions are 6 and -6.
    pairs_ = result_.pair_importance()
    assert pairs_.index[0] == ("bottom left", "b")
    np.testing.assert_allclose(pairs_.iloc[0], [6.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(pairs_.iloc[1:], 0.0, atol=1e-5)

    # The figure shows the own effect of 3 and the interaction of 6, averaged over the two samples.
    shown_ = np.ma.filled(result_.plot_interactions().axes[0].collections[0].get_array(), 0.0).reshape(6, 6)
    assert shown_[2, 2] == pytest.approx(3.0)
    assert shown_[5, 2] == pytest.approx(6.0)
    assert shown_.sum() == pytest.approx(9.0, abs=1e-4)

    # An image cannot show pairs.
    with pytest.raises(ValueError, match="plot_interactions"):
        result_.plot_image()


def test_table_with_effects_of_three_columns_and_effects_that_cancel() -> None:
    table_ = np.ones((1, 3))

    # The product of three columns gives each of them the SHAP value 1/3 and each pair the interaction 1/2. The own effect is
    # the rest of the SHAP value: 1/3 - 2 * 1/4 = -1/6.
    product_ = ModelExplainer(lambda x: x[:, 0] * x[:, 1] * x[:, 2]).interactions(table_, background=0.0)
    np.testing.assert_allclose(product_.values[0], np.full((3, 3), 1 / 4) - np.eye(3) * 5 / 12, atol=1e-12)

    # The interaction of 1 and the own effect of -1 cancel. This is a valid result, so there is no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cancelled_ = ModelExplainer(lambda x: x[:, 0] * x[:, 1] - x[:, 2]).interactions(table_, background=0.0)
    np.testing.assert_allclose(cancelled_.values[0], [[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, -1.0]], atol=1e-12)

    # A figure of two columns shows the strongest pair, even if another column has a larger own effect.
    result_ = ModelExplainer(lambda x: 10 * x[:, 0] + 9 * x[:, 1] * x[:, 2]).interactions(table_, background=0.0)
    labels_ = [label_.get_text() for label_ in result_.plot_interactions(max_features=2).axes[0].get_yticklabels()]
    assert labels_ == ["x1", "x2"]

    # Without interactions it shows the columns with the largest own effects. One column is not a pair.
    result_ = ModelExplainer(lambda x: x[:, 0] + 10 * x[:, 2]).interactions(table_, background=0.0)
    labels_ = [label_.get_text() for label_ in result_.plot_interactions(max_features=2).axes[0].get_yticklabels()]
    assert labels_ == ["x0", "x2"]
    with pytest.raises(ValueError, match="at least 2"):
        result_.plot_interactions(max_features=1)

    # The columns 1 and "1" would have the same name in the table of pairs.
    frame_ = pd.DataFrame(table_, columns=pd.Index([1, "1", "z"], dtype=object))
    with pytest.raises(ValueError, match="same name"):
        ModelExplainer(lambda table: table.iloc[:, 0] * table["z"]).interactions(frame_, background=0.0)


def test_many_columns_find_the_interacting_pairs() -> None:
    # 20 columns have too many combinations, so the values are estimated. At an input of ones and a zero background, the
    # own effects are the weights, and the pairs have the interactions 3 and -2.
    weights_ = np.linspace(-1.0, 1.0, 20)
    frame_ = pd.DataFrame(np.ones((1, 20)), columns=pd.Index([f"c{i_}" for i_ in range(20)]))
    num_rows_: list[int] = []

    def predict_(table: pd.DataFrame) -> np.ndarray:
        num_rows_.append(len(table))
        columns_ = table.to_numpy()
        return np.asarray(columns_ @ weights_ + 3 * columns_[:, 0] * columns_[:, 1] - 2 * columns_[:, 2] * columns_[:, 5])

    explainer_ = ModelExplainer(predict_)
    result_ = explainer_.interactions(frame_, background=0.0, max_evaluations=2000)

    # Both estimates together stay within the budget, apart from a few rows for the checks of the model.
    assert 1500 < sum(num_rows_) < 2020

    assert result_.settings["algorithm"] == "regression"
    np.testing.assert_allclose(np.diagonal(result_.values[0]), weights_, atol=0.2)
    pairs_ = result_.pair_importance()["mean"]
    assert pairs_.index.to_list()[:2] == [("c0", "c1"), ("c2", "c5")]
    np.testing.assert_allclose(pairs_.iloc[:2], [3.0, -2.0], atol=0.2)
    assert pairs_.iloc[2:].abs().max() < 0.2

    # The same seed gives the same estimate, and another seed gives another one.
    repeated_, other_ = (explainer_.interactions(frame_, background=0.0, max_evaluations=2000, seed=seed_) for seed_ in (0, 1))
    np.testing.assert_array_equal(repeated_.values, result_.values)
    assert not np.allclose(other_.values, result_.values, atol=1e-6)

    with pytest.raises(ValueError, match="at least 840"):
        explainer_.interactions(frame_, background=0.0, max_evaluations=800)


def test_poor_estimate_gives_a_warning_with_the_right_error() -> None:
    # Effects of three and four columns disturb the fit. A product of n columns with the weight w gives each of its pairs the
    # interaction w / (n - 1), so the pairs of columns 0 to 2 have 1.5, and those of columns 3 to 6 have -2/3.
    expected_ = np.zeros((20, 20))
    expected_[:3, :3], expected_[3:7, 3:7] = 1.5, -2 / 3
    explainer_ = ModelExplainer(lambda x: 3 * x[:, :3].prod(axis=1) - 2 * x[:, 3:7].prod(axis=1))

    # The smallest possible budget gives a poor estimate, and the standard errors have the size of the true errors.
    with pytest.warns(UserWarning, match="Increase max_evaluations"):
        result_ = explainer_.interactions(np.ones((1, 20)), background=0.0, max_evaluations=840)
    assert result_.standard_errors is not None
    is_pair_ = ~np.eye(20, dtype=bool)
    true_error_ = np.linalg.norm((np.asarray(result_.values)[0] - expected_ / 2)[is_pair_])
    assert np.linalg.norm(result_.standard_errors[0][is_pair_]) == pytest.approx(true_error_, rel=0.2)

    # The warning does not depend on a large own effect, or on a second sample with large and simple interactions.
    mixed_ = ModelExplainer(lambda x: 3 * x[:, :3].prod(axis=1) - 2 * x[:, 3:7].prod(axis=1)
                            + 5000 * x[:, 8] + x[:, 9] * x[:, 10])
    inputs_ = np.ones((2, 20))
    inputs_[1, :7], inputs_[1, 9:11] = 0.0, 100.0
    with pytest.warns(UserWarning, match="1 of 2 samples are poor estimates"):
        mixed_.interactions(inputs_, background=0.0, max_evaluations=840)

    # A model without interactions gives only rounding errors, which are not worth a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ModelExplainer(lambda x: x @ np.linspace(-1000.0, 900.0, 20)).interactions(np.ones((1, 20)), background=0.0)

        # The large offset of a network in single precision gives larger rounding errors.
        network_ = nn.Linear(20, 1)
        nn.init.constant_(network_.bias, 1000.0)
        ModelExplainer(network_).interactions(torch.ones(2, 20), background=0.0)

    # A large budget gives a good estimate without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result_ = explainer_.interactions(np.ones((1, 20)), background=0.0, max_evaluations=20_000)
    np.testing.assert_allclose(np.asarray(result_.values)[0][is_pair_], expected_[is_pair_] / 2, atol=0.1)
