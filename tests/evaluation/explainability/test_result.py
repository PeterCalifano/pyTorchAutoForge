"""Statistics, files and figures of an explanation, on values known from the construction of the input."""

from collections.abc import Iterator
from dataclasses import fields
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from torch import nn

from pyTorchAutoForge.evaluation.explainability import ExplainerResult, ModelExplainer, Patch_groups

pytest.importorskip("shap")


@pytest.fixture(autouse=True)
def close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def test_saved_image_result_rebuilds_the_prediction_and_marks_the_patch(tmp_path: Path) -> None:
    class PixelAndPrior(nn.Module):
        def forward(self, image: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
            return -2.0 * image[:, 0, 5, 1] + prior[:, 0]

    # Pixel (5, 1) is in the patch of rows 4 to 5 and columns 0 to 3. It contributes -2 * 3 = -6.
    images_, priors_ = torch.rand(2, 3, 6, 7), torch.rand(2, 2)
    images_[1, 0, 5, 1] = 3.0
    result_ = ModelExplainer(PixelAndPrior(), target_name="range", unpack_inputs=True).shap(
        (images_, priors_), background=0.0, groups=(Patch_groups((3, 6, 7), patch_size=4), None), permutations=2)

    path_ = tmp_path / "explanation"
    result_.save(path_)
    loaded_ = ExplainerResult.Load(path_)
    for field_ in fields(ExplainerResult):
        np.testing.assert_equal(getattr(loaded_, field_.name), getattr(result_, field_.name))

    prediction_ = -2.0 * images_[:, 0, 5, 1] + priors_[:, 0]
    np.testing.assert_allclose(loaded_.base_values + np.asarray(loaded_.values).sum(axis=1), prediction_, atol=1e-6)

    expected_map_ = np.zeros((6, 7))
    expected_map_[4:, :4] = -6.0
    map_ = loaded_.plot_image(sample=1).axes[1].images[0]
    np.testing.assert_allclose(np.asarray(map_.get_array()), expected_map_, atol=1e-6)
    np.testing.assert_allclose(map_.get_clim(), (-6.0, 6.0), atol=1e-6)


def test_gradient_map_is_summed_over_the_channels() -> None:
    values_ = np.zeros((1, 3, 4, 5))
    values_[0, :, 1, 2] = [1.0, 2.0, -5.0]
    result_ = ExplainerResult("saliency", values=values_, predictions=np.zeros(1), inputs=np.random.rand(1, 3, 4, 5))

    expected_map_ = np.zeros((4, 5))
    expected_map_[1, 2] = -2.0
    np.testing.assert_allclose(np.asarray(result_.plot_image().axes[1].images[0].get_array()), expected_map_)


def test_table_statistics_and_figures_show_the_known_values(tmp_path: Path) -> None:
    # A linear model with a zero background has the values weight * input.
    frame_ = pd.DataFrame({"unused": [1.0, 2.0, 3.0, 4.0], "a": [1.0, 2.0, -1.0, 0.0], "b": [1.0, -1.0, 1.0, -1.0],
                          "like a": [2.0, 4.0, -2.0, 0.0]})
    model_ = ModelExplainer(lambda table: (4.0 * table["a"] - 3.0 * table["b"] + table["like a"]).to_numpy())
    result_ = model_.shap(frame_, background=0.0)
    path_ = tmp_path / "table.npz"
    result_.save(path_)
    result_ = ExplainerResult.Load(path_)
    assert result_.columns == ("unused", "a", "b", "like a")

    # The values of a are 4, 8, -4 and 0.
    importance_ = result_.importance()
    assert list(importance_.index) == ["a", "b", "like a", "unused"]
    np.testing.assert_allclose(importance_.loc["a"], [4.0, 2.0, np.sqrt(20.0), -4.0, -1.0, 2.0, 5.0, 8.0])

    def read_bars_(figure: Figure) -> dict[str, float]:
        axes_ = figure.axes[0]
        names_ = [label_.get_text() for label_ in axes_.get_yticklabels()]
        return dict(zip(names_, (bar_.get_width() for bar_ in axes_.patches if isinstance(bar_, Rectangle)), strict=True))

    style_ = plt.rcParams.copy()
    assert read_bars_(result_.plot_importance()) == pytest.approx({"a": 4.0, "b": 3.0, "like a": 2.0, "unused": 0.0})
    grouped_names_ = list(read_bars_(result_.plot_importance(max_features=3, group_similar=True)))
    assert abs(grouped_names_.index("a") - grouped_names_.index("like a")) == 1

    violin_axes_ = result_.plot_distribution().axes[0]
    extents_ = violin_axes_.collections[0].get_datalim(violin_axes_.transData)
    np.testing.assert_allclose([extents_.x0, extents_.x1], [-4.0, 8.0])
    assert plt.rcParams == style_
