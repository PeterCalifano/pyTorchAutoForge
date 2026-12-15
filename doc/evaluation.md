# Evaluation

{mod}`pyTorchAutoForge.evaluation` computes the prediction errors of a regression model on a data
loader, plots them, and profiles the inference of a model. The same package holds
`ModelExplainer`, which the [model explainability guide](model_explainer.md) covers.

## Example

Evaluate a model with a known error: it adds 0.1 to the first output and subtracts 0.2 from the
second.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")  # Save the figures without a display.
import torch
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.evaluation import (
    ModelEvaluator,
    ResultsPlotterConfig,
    ResultsPlotterHelper,
)


class Offset(torch.nn.Module):
    """Return the input shifted by a fixed offset."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + torch.tensor([0.1, -0.2])


# Use the inputs as targets, so that every prediction error equals the offset.
samples_ = torch.randn(100, 2)
loader_ = DataLoader(TensorDataset(samples_, samples_), batch_size=25)

with TemporaryDirectory() as tmp_dir_:
    plotter_ = ResultsPlotterHelper(config=ResultsPlotterConfig(
        save_figs=True, entriesNames=["x", "y"], units=["m", "m"],
        output_folder=str(Path(tmp_dir_, "eval"))))
    evaluator_ = ModelEvaluator(
        Offset(),
        torch.nn.MSELoss(),
        loader_,
        plotter_,
        device="cpu",
        plot_predictions_vs_targets=True,
    )
    stats_ = evaluator_.evaluate()
    evaluator_.plot_results()

    print(stats_.statistics["mean_prediction_err"].round(3), stats_.num_samples)
    print(
        sorted(path_.name for path_ in Path(plotter_.output_folder).iterdir())
    )
```

Output, after the printed table of statistics:

```text
[ 0.1 -0.2] 100
['eval_stats.json', 'prediction_errors_all_components.png', 'predictions_vs_targets.png']
```

## Evaluate a regression model

{class}`~pyTorchAutoForge.evaluation.ModelEvaluator.ModelEvaluator` takes the model, the loss
function, a data loader that yields `(inputs, targets)`, and a `ResultsPlotterHelper`. Without
`device`, PTAF selects a device, which can be a GPU.

`evaluate()` runs the model over the loader once, in order. The prediction error of each
sample is `prediction - target`, or the result of `error_fn(prediction, target)` if given.
The method returns a `RegressionReport` and stores it in `evaluator_.stats`. This attribute is
`None` before the first evaluation. Read the signed errors of `N` samples and `K` outputs from
`report.errors`, a NumPy array of shape `[N, K]`. Read the number of samples from
`report.num_samples` and the names with units from `report.error_labels`.

Each value in `report.statistics` is one vector of length `K`.

- `mean_prediction_err`, `median_prediction_err` and `std_prediction_err` describe signed errors.
- `mean_abs_prediction_err`, `median_abs_prediction_err` and `max_abs_prediction_err` describe
  absolute errors.
- `quant68_abs_prediction_err`, `quant95_abs_prediction_err`, `quant99_abs_prediction_err` and
  `quant99p7_abs_prediction_err` give the 68%, 95%, 99% and 99.7% quantiles of absolute errors.

`report.mean_loss` combines batch means using the [same counts as training](training_engine.md#training-loss-terms).
For example, `nn.MSELoss(reduction="mean")` counts elements. To count only valid targets, wrap
the loss as `CustomLossFcn(loss, count_fn=...)` or return `lossValue` and `lossCount` from it.
A batch with a zero count contributes
no loss. If every count is zero or `loss_fn=None`, `report.mean_loss` is `None`.

The count applies only to the loss. The error table and plots still include every sample.
A custom loss that ignores a missing label cannot tell the evaluator which output to exclude.
The evaluator and manager both use `TrainingEngine.evaluate` with `TrainingStep.paired`.
It keeps the loader's sampler and collate function.

The method prints the statistics as a table and saves them to `eval_stats.json` in the output
folder of the plotter. The file contains the vectors only. PTAF installs `tabulate` to format the table.

Convert targets to model units once in the loader or in the paired transform. For example, a
model predicting 2 for a raw label of 4 needs a target divisor of 2. Passing that raw 4 directly
and multiplying the error by 2 instead gives a displayed error of −4. The display scale leaves
the loss in model units. NumPy receives bfloat16 samples as float32 and preserves float64.

`output_scale_factors` multiplies the errors of each output, for example to convert normalized
targets back to physical units. Without it, the evaluator uses `unit_scalings` of the plotter.
For example, with `entriesNames=["x", "y"]`, the mapping `{"y": 10, "x": 2}` scales the first column
by two and the second by ten. Use one finite, nonzero factor or one per output. A scale override in
`plot_results` changes the displayed units and leaves the saved values intact.

`plot_results()` plots a histogram of the errors of each output. Set
`plot_predictions_vs_targets=True` to also plot predictions against targets. With
`boxplot_variable` or `dependence_variable`, an array with one value per sample,
the evaluator collects the samples needed to plot the errors against that variable.
A length mismatch raises `ValueError` before any plots are drawn.
If the independent variable is constant, each output has a single box at that value.

## Plot saved errors

{class}`~pyTorchAutoForge.evaluation.ResultsPlotter.ResultsPlotterHelper` plots histograms from any
mapping, including a read-only mapping, with a `prediction_err` array of shape `[N, K]`. It draws a line at the mean error if
`mean_prediction_err` is present. A missing `prediction_err` raises `ValueError`.
For an evaluator report, use `evaluator_.plot_results()` so the display scale is applied once.
{class}`~pyTorchAutoForge.evaluation.ResultsPlotter.ResultsPlotterConfig` sets:

- `entriesNames` and `units`: one name and one unit per output;
- `unit_scalings`: factors that multiply the errors, as a dictionary keyed by entry name, a list
  or one number;
- `save_figs`: save `prediction_errors_all_components.png` instead of showing the figure;
- `output_folder` (default `"eval_results"`): if this folder exists and is not empty, the plotter
  uses `<output_folder>_1`, `<output_folder>_2` and so on. Read the folder it chose from
  `plotter.output_folder`.

Call `plotter.histPredictionErrors(stats)`, or pass `stats` to the constructor and call it without
arguments. With `backend_module_=PlotBackend.MATPLOTLIB` and no custom palette, the plotter
samples one color per output from the Viridis colormap.

## Profile inference

{class}`~pyTorchAutoForge.evaluation.ModelProfiler.ModelProfilerHelper` runs one forward pass under
the Torch profiler.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pyTorchAutoForge.evaluation import ModelProfilerHelper

model_ = torch.nn.Sequential(
    torch.nn.Linear(8, 16),
    torch.nn.ReLU(),
    torch.nn.Linear(16, 1),
)

with TemporaryDirectory() as tmp_dir_:
    trace_path_ = Path(tmp_dir_, "trace.json")
    profiler_ = ModelProfilerHelper(model_, input_shape_or_sample=(1, 8),
                                    output_prof_filename=str(trace_path_))
    # Prints the 20 operations with the largest total CPU time.
    profiler_.run_prof()
    summary_ = profiler_.make_summary()  # torchinfo summary of the layers.
    print(trace_path_.is_file(), summary_.total_params)
```

Output, after the profiler and torchinfo tables:

```text
True 161
```

`input_shape_or_sample` is a sample tensor or array, or a shape. For a shape, the helper uses a
random sample with batch size 1 and ignores the first entry of the shape. `output_prof_filename`
saves a Chrome trace, which `chrome://tracing` or Perfetto can open. Set `record_shapes=True` on
the constructor to record tensor shapes. `run_prof()` keeps that setting unless you override it.
To profile on a GPU, add `ProfilerActivity.CUDA` to `activities` and pass a device such as
`"cuda:0"`. The table sorts CPU profiles by total CPU time and GPU profiles by total device time.

## API reference

- {class}`~pyTorchAutoForge.evaluation.ModelEvaluator.ModelEvaluator`
- {class}`~pyTorchAutoForge.evaluation.ResultsPlotter.ResultsPlotterHelper` and
  {class}`~pyTorchAutoForge.evaluation.ResultsPlotter.ResultsPlotterConfig`
- {class}`~pyTorchAutoForge.evaluation.ModelProfiler.ModelProfilerHelper`
- {mod}`pyTorchAutoForge.evaluation.explainability`: see the
  [model explainability guide](model_explainer.md).
