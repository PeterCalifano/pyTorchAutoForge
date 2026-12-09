# Model explainability

`ModelExplainer` measures how much each input, or group of inputs, contributes to one output of a
model. It uses SHAP for any model and Captum for the gradient methods of Torch models.
Import `ModelExplainer` from `pyTorchAutoForge.evaluation`. Install both backends with
`pip install "pyTorchAutoForge[explain]"`, or use the `explain-shap` and `explain-captum` extras individually.
The `explain-interactions` extra adds shapiq for `interactions`.

## Choose a method

| Model and question | Method |
|---|---|
| A tree regressor, prediction function, or Torch model. How does hiding each feature, patch, or time interval affect the output? | `shap` |
| The same models. Which pairs of features, patches, or inputs act together? | `interactions` |
| A differentiable Torch model. How much does each input element contribute relative to one baseline? | `integrated_gradients` |
| A differentiable Torch model with several representative reference samples | `gradient_shap` |
| A differentiable Torch model. How sensitive is the output to small changes at the given input? | `saliency` |
| A CNN. Which regions of a convolutional layer drive the output? | `grad_cam` with a spatial layer |

Explain one number per sample. For an output shaped `[B, K]`, pass a column index as `target`. For
a tuple or dictionary output, pass a function that selects a number per sample. A tensor or array
shaped `[B]` or `[B, 1]` needs no target. The result holds CPU arrays. Use `to_frame()` and
`plot_importance()` for feature or group values and `plot_image()` for spatial values.

## Table

SHAP uses one group per column of a `[B, F]` input. Data frame columns label the results and match
the background by name.

```python
import pandas as pd

from pyTorchAutoForge.evaluation import ModelExplainer


def Product(table: pd.DataFrame) -> pd.Series:
    """Predict the product of the two features."""
    return table["a"] * table["b"]


# Put the background columns in a different order to show that they are
# matched by name.
inputs_ = pd.DataFrame({"a": [3.0], "b": [5.0]})
background_ = pd.DataFrame({"b": [0.0, 4.0], "a": [0.0, 2.0]})
result_ = ModelExplainer(Product).shap(inputs_, background=background_)
print(
    result_.to_frame().round(6).to_dict(orient="records")
)  # [{'a': 6.0, 'b': 5.0}]
```

The contributions sum to 11: the prediction of 15 minus the base value of 4. The base value is the mean
prediction over the background samples, here `(0 * 0 + 2 * 4) / 2`.

## Image patches and deletion test

For `[B, C, H, W]` images, `Patch_groups` groups all channels in each patch. In this example only
the upper-right patch affects the score.

```python
import torch
from torch import nn

from pyTorchAutoForge.evaluation import ModelExplainer, Patch_groups


class PatchScore(nn.Module):
    """Sum the pixels of the upper-right patch."""

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # Read only one patch so its effect is known.
        return image[:, :, :2, 2:].sum(dim=(1, 2, 3))


# Brighten the patch the model reads and use a black image as the reference.
images_ = torch.zeros(1, 1, 4, 4)
images_[0, 0, :2, 2:] = 1.0
groups_ = Patch_groups((1, 4, 4), patch_size=2)
explainer_ = ModelExplainer(PatchScore())
result_ = explainer_.shap(images_, background=0.0, groups=groups_)
figure_ = result_.plot_image()

# Hide one of four patches to compare the chosen patch with random choices.
deletion_ = explainer_.deletion_test(
    result_,
    background=0.0,
    hidden_fraction=0.25,
    random_orders=64,
)
print(deletion_.top_change.tolist())  # [4.0]
print(deletion_.random_change.tolist(), deletion_.ratio)
```

`top_change` and `random_change` give the absolute output change per sample. The test replaces the
same number of top-ranked or random groups with values from the background. `ratio` divides the
batch means. A ratio well above 1 means the selected groups drive the output more than the random
groups for this background and fraction. Near 1, the groups are about as effective as the random
choices. The ratio is infinite when only the random change is zero and undefined when both changes are zero.
For pixel or frame attributions, pass the groups to `deletion_test` so it can sum the values inside them.

## Image and prior

Pass the inputs as a tuple. Set `unpack_inputs=True` for a model with `forward(image, prior)`.
The default passes the whole tuple as one argument. To use SHAP here, pass `groups=(patches, None)`
for a table-shaped prior. If you give background samples for both inputs, each image stays paired
with its prior.

```python
import torch
from torch import nn

from pyTorchAutoForge.evaluation import ModelExplainer


class FusedScore(nn.Module):
    """Predict a score using both the image and the prior."""

    def forward(
        self,
        image: torch.Tensor,
        prior: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Use a pixel and a prior entry so their contributions can be checked
        # separately.
        return {"score": image[:, 0, 0, 0] + 2.0 * prior[:, 0]}


# Select the score in the model's dictionary and explain it relative to zero
# on both inputs.
image_ = torch.tensor([[[[3.0, 0.0], [0.0, 0.0]]]])
prior_ = torch.tensor([[2.0]])
explainer_ = ModelExplainer(
    FusedScore(),
    target=lambda output: output["score"],
    unpack_inputs=True,
)
result_ = explainer_.integrated_gradients(
    (image_, prior_),
    baseline=0.0,
    steps=16,
)
image_values_, prior_values_ = result_.values
print(
    round(float(image_values_.sum()), 6),
    round(float(prior_values_.sum()), 6),
)  # 3.0 4.0
```

## Sequence

`Time_groups` groups consecutive frames across all features in a sample shaped `[T, ...]`.

```python
import torch
from torch import nn

from pyTorchAutoForge.evaluation import ModelExplainer, Time_groups


class FrameScore(nn.Module):
    """Read one feature from the fourth frame."""

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        # Read frame index 3, which belongs to the second interval below.
        return sequence[:, 3, 1]


# Group pairs of frames to find the interval that drives the output.
sequence_ = torch.zeros(1, 6, 2)
sequence_[0, 3, 1] = 5.0
groups_ = Time_groups((6, 2), frames_per_group=2)
result_ = ModelExplainer(FrameScore()).shap(
    sequence_,
    background=0.0,
    groups=groups_,
)
print(result_.importance()["mean_absolute"].idxmax())  # group 1
```

## Interactions

Two groups interact when their joint effect is not the sum of their single effects. SHAP splits this joint
effect between them. `interactions` gives it as a value of the pair.

```python
import pandas as pd

from pyTorchAutoForge.evaluation import ModelExplainer


def Error_model(table: pd.DataFrame) -> pd.Series:
    """Predict an error that depends on the range, and on the product of
    phase angle and noise."""
    return 2.0 * table["range"] + 3.0 * table["phase"] * table["noise"]


# With a background of zero, the product is a pure interaction: 3 * 1 * 2 = 6.
inputs_ = pd.DataFrame({"range": [4.0], "phase": [1.0], "noise": [2.0]})
result_ = ModelExplainer(Error_model).interactions(inputs_, background=0.0)
print(
    result_.pair_importance().round(6)["mean"].to_dict()["phase", "noise"]
)  # 6.0
figure_ = result_.plot_interactions()
```

`values` has one matrix per sample, with the k-SII index of order 2. Each pair has half of its interaction in both of its
entries. The diagonal has the own effect of each group: its SHAP value minus these halves. So
`result_.values.sum(axis=-1)` gives the SHAP values.

An effect that needs three or more groups has no entry of its own. It is spread over the pairs and own effects of these
groups. For `x * y * z` with all inputs at 1 and a background of 0, each pair has the interaction 1/2 and each
input has the own effect -1/6, although changing one input alone has no effect.

The values are exact if `max_evaluations` allows all `2**G` combinations of `G` groups, which the default does for up
to 12 groups. With more groups they are estimates:

- `standard_errors` is the spread of two independent estimates. It is rough for a single pair, and more reliable for
  all pairs together.
- A warning appears if this error is more than 30% of the interactions of a sample. The order of the pairs can then
  be wrong.
- Both estimates can miss an effect that needs a rare combination, such as an output that changes only when eight given
  inputs are all visible. There is no warning then. Before you rely on the order of the pairs, repeat the call with a
  much larger `max_evaluations`.
- Fewer and larger groups help most. With 49 image patches, a good estimate can need 100,000 evaluations per sample.
- From 45 groups on, the default is too small and raises an error.
- The fit needs CPU memory that `batch_size` does not limit. It grows with `max_evaluations` and the number of pairs.

## Read warnings

- **Flat output.** The prediction is almost the same as the reference, and all values are small. Check the target and
  use a reference that gives a meaningful comparison.
- **Large residual.** `residuals` is the part of the prediction change left after adding the
  attributions. For a non-flat output, the gradient warning means the residual exceeds 5% of the
  change. Try more `steps` for Integrated Gradients or more `samples` for GradientSHAP. Use SHAP
  if a larger budget still leaves a large residual. Saliency and Grad-CAM have no residual.
  In single precision, the check ignores residuals below about 1e-6 times the sum of the absolute values.

## Unsupported cases

- **Stateful or random forward passes.** The same input must give repeatable outputs. Reset
  membrane voltage and other carried state at the start of each spiking network `forward` call.
- **Gradient methods on spiking networks.** A hard threshold has no gradient, and a surrogate
  gradient is the gradient of a smooth function used in place of the threshold. So the values of
  Integrated Gradients and GradientSHAP do not add up to the change in the output, even with more
  steps. Use SHAP with `Time_groups`, which needs no gradients. Some surrogate widths give a rough
  ranking of the inputs. Check it with `deletion_test`.
- **Tree models SHAP misreads.** Use `ModelExplainer(model.predict)` to run SHAP through
  predictions. Use this for scikit-learn models with categorical columns, XGBoost models with
  custom missing-value sentinels or unsupported objectives such as gamma, or a SHAP error saying
  the values do not add up.
- **Missing gradients.** Gradient methods need a differentiable Torch model with floating-point
  inputs that all affect the selected output. Use SHAP for discrete inputs or disconnected branches.
  Call gradient methods outside `torch.inference_mode()`.

## Memory and runtime

- Lower `batch_size` to limit rows per model call. The default is 256 for SHAP and deletion tests
  and 32 for gradient methods. The explainer halves the batch and retries after a CUDA out-of-memory error.
- SHAP's `max_rows` limits the total number of masked rows to 5 million by default. Use fewer input samples, a smaller
  representative background, or larger patches or time intervals. With permutation SHAP, fewer
  `permutations` reduce work and increase sampling error. See `result.standard_errors` when available.

Run `python examples/example_ModelExplainer.py ./explainer-plots` for a trained CNN with SHAP,
Integrated Gradients, deletion scores, and saved figures.

## API reference

- {class}`~pyTorchAutoForge.evaluation.explainability.explainer.ModelExplainer`
- {class}`~pyTorchAutoForge.evaluation.explainability.result.ExplainerResult` and
  {class}`~pyTorchAutoForge.evaluation.explainability.result.DeletionTestResult`
- {func}`~pyTorchAutoForge.evaluation.explainability.groups.Patch_groups` and
  {func}`~pyTorchAutoForge.evaluation.explainability.groups.Time_groups`
