"""Pair interactions, on models whose answers are known."""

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
    explainer_ = ModelExplainer(PixelTimesPrior(), feature_names=("top left", "top right", "bottom left", "bottom right", "a", "b"))
    groups_ = (Patch_groups((1, 6, 8), patch_size=4), None)
    result_ = explainer_.interactions((images_, priors_), background=0.0, groups=groups_)

    expected_ = np.zeros((2, 6, 6))
    expected_[:, 2, 2] = [2.0, 4.0]
    expected_[:, 2, 5] = expected_[:, 5, 2] = [3.0, -3.0]
    np.testing.assert_allclose(result_.values, expected_, atol=1e-5)

    # The rows add up to the SHAP values, which come from another library. Use a background of several image and prior pairs.
    background_ = (torch.rand(3, 1, 6, 8), torch.rand(3, 2))
    rows_ = np.asarray(explainer_.interactions((images_, priors_), background=background_, groups=groups_).values).sum(axis=2)
    np.testing.assert_allclose(rows_, explainer_.shap((images_, priors_), background=background_, groups=groups_).values, atol=1e-5)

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

    # A smaller figure keeps both groups of the strongest pair. An image cannot show pairs.
    labels_ = [label_.get_text() for label_ in result_.plot_interactions(max_features=2).axes[0].get_yticklabels()]
    assert labels_ == ["bottom left", "b"]
    with pytest.raises(ValueError, match="plot_interactions"):
        result_.plot_image()


def test_many_columns_find_the_interacting_pairs() -> None:
    # 20 columns have too many combinations, so the values are estimated. At an input of ones and a zero background, the
    # own effects are the weights, and the pairs have the interactions 3 and -2.
    weights_ = np.linspace(-1.0, 1.0, 20)
    frame_ = pd.DataFrame(np.ones((1, 20)), columns=pd.Index([f"c{i_}" for i_ in range(20)]))
    explainer_ = ModelExplainer(lambda table: table @ weights_ + 3 * table["c0"] * table["c1"] - 2 * table["c2"] * table["c5"])
    result_ = explainer_.interactions(frame_, background=0.0, max_evaluations=2000)

    assert result_.settings["algorithm"] == "regression"
    np.testing.assert_allclose(np.diagonal(result_.values[0]), weights_, atol=0.2)
    pairs_ = result_.pair_importance()["mean"]
    assert pairs_.index.to_list()[:2] == [("c0", "c1"), ("c2", "c5")]
    np.testing.assert_allclose(pairs_.iloc[:2], [3.0, -2.0], atol=0.2)
    assert pairs_.iloc[2:].abs().max() < 0.2

    with pytest.raises(ValueError, match="at least 420"):
        explainer_.interactions(frame_, background=0.0, max_evaluations=400)
