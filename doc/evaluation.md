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
        make_plot_predict_vs_target=True,
    )
    stats_ = evaluator_.evaluateRegressor()
    evaluator_.makeOutputPlots()

    print(stats_["mean_prediction_err"].round(3), stats_["num_samples"])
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

`evaluateRegressor()` runs the model over the loader once, in order. The prediction error of each
sample is `prediction - target`, or the result of `custom_eval_fcn(prediction, target)` if given.
The method returns a dictionary of NumPy arrays with one value per output:

- `prediction_err`: the errors, shape `[N, K]` for `N` samples and `K` outputs;
- `mean_prediction_err`, `median_prediction_err`, `std_prediction_err`: statistics of the signed
  errors;
- `average_abs_prediction_err`, `median_abs_prediction_err`, `max_abs_prediction_err`: statistics
  of the absolute errors;
- `quant68_abs_prediction_err`, `quant95_abs_prediction_err`, `quant99p7_abs_prediction_err`: the
  68%, 95% and 99.7% quantiles of the absolute errors.

It also holds `num_samples`, `error_labels` (names and units from the plotter config) and `avg_loss`.
`avg_loss` weights each batch mean by its sample count, then divides by the total sample count.
Use a mean-reduced loss such as `nn.MSELoss(reduction="mean")`. A dictionary loss can return the
mean under `"lossValue"` or `"loss_value"`.

The method prints the statistics as a table and saves them to `eval_stats.json` in the output
folder of the plotter. PTAF installs `tabulate` to format the table.

`output_scale_factors` multiplies the errors of each output, for example to convert normalized
targets back to physical units. Without it, the evaluator uses `unit_scalings` of the plotter.

`makeOutputPlots()` plots a histogram of the errors of each output. Set
`make_plot_predict_vs_target=True` to also plot predictions against targets. With
`indep_variable_boxplot` or `indep_variable_dependenceplot`, an array with one value per sample,
the evaluator collects the samples needed to plot the errors against that variable.

## Plot saved errors

{class}`~pyTorchAutoForge.evaluation.ResultsPlotter.ResultsPlotterHelper` plots histograms from any
dictionary with a `prediction_err` array of shape `[N, K]`. It draws a line at the mean error if
`mean_prediction_err` is present.
{class}`~pyTorchAutoForge.evaluation.ResultsPlotter.ResultsPlotterConfig` sets:

- `entriesNames` and `units`: one name and one unit per output;
- `unit_scalings`: factors that multiply the errors, as a dictionary keyed by entry name, a list
  or one number;
- `save_figs`: save `prediction_errors_all_components.png` instead of showing the figure;
- `output_folder` (default `"eval_results"`): if this folder exists and is not empty, the plotter
  uses `<output_folder>_1`, `<output_folder>_2` and so on. Read the folder it chose from
  `plotter.output_folder`.

Call `plotter.histPredictionErrors(stats)`, or pass `stats` to the constructor and call it without
arguments. With `backend_module_=backend_module.MATPLOTLIB` and no custom palette, the plotter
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
