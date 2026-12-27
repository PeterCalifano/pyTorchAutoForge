# Classical machine learning

{mod}`pyTorchAutoForge.classical_ml` fits two kinds of regression model to tabular data:

- {class}`~pyTorchAutoForge.classical_ml.xgboost_regression.XGBoostTabularDataRegressor` fits
  gradient-boosted trees with XGBoost.
- {class}`~pyTorchAutoForge.classical_ml.symbolic_regression.OptimizationHelperPySR` searches for a
  formula that fits the data with PySR.

Importing the package loads neither backend. Each one is imported when a model is built.

## Install

```bash
pip install "pyTorchAutoForge[xgboost]"       # XGBoost only
pip install "pyTorchAutoForge[pysr]"          # PySR only
pip install "pyTorchAutoForge[classical-ml]"  # both
```

PySR runs its search in Julia. On first use, PySR downloads and installs Julia and the Julia
packages it needs. This step needs network access and can take several minutes. Later runs reuse
the installation.

## XGBoost example

Fit a noisy linear function of two features with early stopping, then save and reload the model.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyTorchAutoForge.classical_ml import (
    TabularRegressorConfig,
    XGBoostTabularDataRegressor,
)

# Make 800 samples of y = 3 x0 - 2 x1 + noise.
# Use 600 to train and 200 to validate.
rng_ = np.random.default_rng(42)
features_ = rng_.normal(size=(800, 2))
targets_ = (
    3.0 * features_[:, 0]
    - 2.0 * features_[:, 1]
    + rng_.normal(0.0, 0.2, size=800)
)

# Stop when the validation RMSE has not improved for 8 rounds.
config_ = TabularRegressorConfig(
    n_estimators=200,
    max_depth=3,
    early_stopping_rounds=8,
    n_jobs=4,
    verbosity=0,
)
regressor_ = XGBoostTabularDataRegressor(config_)
result_ = regressor_.fit(
    features_[:600],
    targets_[:600],
    features_[600:],
    targets_[600:],
)
metrics_ = result_.validation_metrics
print(result_.best_iteration, round(metrics_.r2, 3), round(metrics_.mape, 1))

# Save in XGBoost's JSON format and check that the loaded model predicts
# the same values.
with TemporaryDirectory() as tmp_dir_:
    path_ = Path(tmp_dir_, "regressor.json")
    regressor_.save(path_)
    loaded_ = XGBoostTabularDataRegressor.load(path_)
    print(
        np.array_equal(
            loaded_.predict(features_[600:]),
            regressor_.predict(features_[600:]),
        )
    )
```

Output:

```text
175 0.994 107.6
True
```

R² is 0.994, but the mean absolute percentage error (MAPE) is 107.6%. The targets cross zero, and
the errors of targets near zero are divided by small numbers. See {ref}`classical-ml-metrics`.

## Configure and fit XGBoost

{class}`~pyTorchAutoForge.classical_ml.xgboost_regression.TabularRegressorConfig` holds the keyword
arguments of `xgboost.XGBRegressor` and passes them unchanged. The defaults are:

| Field | Default | Field | Default |
|---|---|---|---|
| `n_estimators` | `200` | `objective` | `"reg:squarederror"` |
| `max_depth` | `10` | `tree_method` | `"auto"` |
| `learning_rate` | `0.1` | `booster` | `"gbtree"` |
| `subsample` | `0.8` | `verbosity` | `1` |
| `colsample_bytree` | `0.8` | `n_jobs` | `-1` (all cores) |
| `gamma` | `0.0` | `random_state` | `42` |
| `reg_alpha` | `0.0` | `eval_metric` | `"rmse"` |
| `reg_lambda` | `1.0` | `early_stopping_rounds` | `None` |

The constructor checks the bounds and raises `ValueError` for a count or learning rate that is not
positive, or a sampling ratio outside (0, 1]. `regressor.model` is the unfitted
`XGBRegressor`. Parameters set on it with `set_params` apply to the next fit.

`fit(X_train, y_train, X_val, y_val)` takes features with shape `(n, n_features)` as a NumPy array
or a pandas data frame. Targets have shape `(n,)`, or `(n, n_outputs)` for several outputs. NaN or
infinite targets raise `ValueError`. Pass the validation features and targets together or not at
all. Each fit trains a copy of `regressor.model` and replaces `regressor.model` only if the fit
succeeds.

Early stopping needs validation data. With `early_stopping_rounds` set, XGBoost stops after that
many rounds without an improvement of the validation metric, and predicts with the trees up to the
best round.
`result.best_iteration` is that round, counted from zero.

`fit` returns an
{class}`~pyTorchAutoForge.classical_ml.xgboost_regression.XGBoostTrainingResult` with the fitted
`model`, `train_metrics`, `validation_metrics` (or `None`), `eval_history`, `mlflow_run_id` and
`best_iteration`. In `eval_history`, the key `validation_0` holds the metric of each round on the
training data and `validation_1` on the validation data.

Other methods of the regressor:

- `predict(X)` returns an array of shape `(n,)` for one output and `(n, n_outputs)` for several.
- `evaluate_model_metrics(X, y)` scores the model on new data.
- `save(path)` writes XGBoost's JSON format; the path must end in `.json`.
  `XGBoostTabularDataRegressor.load(path)` reads it back. Its `config` argument sets the
  parameters of later fits.
- `evaluate_feature_importance(importance_type="gain", output_folder=None)` returns the score of
  each feature and a sorted table. With `output_folder`, it also saves a bar plot (PNG) and the
  table (CSV). Features without names are called `f0`, `f1`, and so on. Pass `feature_names` to the
  constructor, or a data frame to `fit`, to name them.
- `get_xgb_model_info()` returns the number of leaves (`n_params`) and the size of the model in
  MiB (`size_mb`).

(classical-ml-metrics)=
## Metrics

{class}`~pyTorchAutoForge.classical_ml.xgboost_regression.GoodnessOfFitMeter` holds `mse`, `mae`,
`r2`, `rmse`, `mape` and `median_ae`. `compute_fit_metrics(y_true, y_pred)` fills them and returns
them as a dictionary. `to_dict()` returns the same dictionary, and `print_metrics()` prints them.

- MAE, RMSE and the median absolute error are in target units. MSE is in squared target units.
- For several outputs, each metric is the mean of the per-output values. R² is the mean of the R²
  of each output.
- MAPE is a percentage. It is NaN if any target is zero, and large if the targets cross zero, as
  in the example. Use MAE or RMSE for such targets.

## Log XGBoost fits to MLflow

MLflow logging is off by default. With `mlflow_logging=True`, `fit` logs to the active MLflow run.
If no run is active, it starts a run named `run_name` and ends it after the fit. MLflow writes to
the tracking URI of the session.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np

from pyTorchAutoForge.classical_ml import (
    TabularRegressorConfig,
    XGBoostTabularDataRegressor,
)

rng_ = np.random.default_rng(0)
features_ = rng_.normal(size=(200, 2))
targets_ = features_[:, 0] + 2.0 * features_[:, 1]

with TemporaryDirectory() as tmp_dir_:
    # Keep the MLflow files in the temporary folder.
    mlflow.set_tracking_uri(Path(tmp_dir_, "mlruns").as_uri())
    regressor_ = XGBoostTabularDataRegressor(
        TabularRegressorConfig(n_estimators=20, verbosity=0),
        mlflow_logging=True,
        log_model=False,
    )
    result_ = regressor_.fit(
        features_[:150],
        targets_[:150],
        features_[150:],
        targets_[150:],
        run_name="xgb-example",
    )
    run_ = mlflow.get_run(result_.mlflow_run_id)
    print(
        sorted(
            key_ for key_ in run_.data.metrics if key_.startswith("validation")
        )
    )
```

Output:

```text
['validation_0_rmse', 'validation_1_rmse', 'validation_mae', 'validation_mape', 'validation_median_ae', 'validation_mse', 'validation_r2', 'validation_rmse']
```

The fit logs:

- the parameters of the estimator, including changes made with `set_params`;
- the metric of each round as `validation_0_<metric>` (training data) and `validation_1_<metric>`
  (validation data), with the round as step;
- the final metrics as `train_<name>` and `validation_<name>`, without NaN values;
- the fitted model as the artifact `model`, unless `log_model=False`.

`fit` passes `input_example` and `registered_model_name` to `mlflow.xgboost.log_model` only if you
give them. `evaluate_feature_importance` logs its figure to the run of the last fit.

## PySR example

Search for `y = 1.5 x0² - x1 + 0.5` with the polynomial operators and the quick budget.

```python
from tempfile import TemporaryDirectory

import numpy as np
import sympy

from pyTorchAutoForge.classical_ml import (
    Make_pysr_config,
    OptimizationHelperPySR,
    PySRFormulaFamily,
    PySRSearchBudget,
)

rng_ = np.random.default_rng(42)
features_ = rng_.uniform(-2.0, 2.0, size=(128, 2))
targets_ = 1.5 * features_[:, 0] ** 2 - features_[:, 1] + 0.5

# Write the PySR run directory to a temporary folder instead of ./outputs.
with TemporaryDirectory() as tmp_dir_:
    config_ = Make_pysr_config(
        PySRFormulaFamily.POLYNOMIAL,
        PySRSearchBudget.QUICK,
        output_directory=tmp_dir_,
        verbosity=0,
    )
    result_ = OptimizationHelperPySR(config_).optimize(features_, targets_)

# Simplify the selected formula and round its constants to 3 decimals.
formula_ = sympy.simplify(result_.model.sympy())
print(
    formula_.xreplace(
        {number_: round(number_, 3) for number_ in formula_.atoms(sympy.Float)}
    )
)
```

Output:

```text
1.5*x0**2 - x1 + 0.5
```

The search is random, so the formula that PySR selects can have a different form in each run, for
example `x0*1.5*x0 - x1 + 0.49999997`. `sympy.simplify` turns these forms into the same
expression.

## Configure a PySR search

{func}`~pyTorchAutoForge.classical_ml.symbolic_regression.Make_pysr_config` builds a
{class}`~pyTorchAutoForge.classical_ml.symbolic_regression.PySymbolicRegrConfig` from a formula
family and a search budget. The formula family sets the operators and their nesting:

| `PySRFormulaFamily` | Operators |
|---|---|
| `POLYNOMIAL` | `+ - *` with square and cube |
| `RATIONAL` | `+ - * /`, with no division inside a division |
| `POWER_LAW` | `+ - * / ^`, where each exponent is one constant or one variable |
| `TRIGONOMETRIC` | `+ - * /` with `sin`, `cos` and `atan`, none inside another of them |
| `EXPONENTIAL` | `+ - * /` with `exp` and `log`, neither inside itself |
| `GENERAL` | The operators and constraints of `PySymbolicRegrConfig`: `+ * / - ^` with `cos`, `exp`, `sqrt`, `log` and `abs` |

The budget sets the size and length of the search:

| `PySRSearchBudget` | Iterations | Populations | Population size | Time limit |
|---|---|---|---|---|
| `QUICK` | 50 | 15 | 30 | 120 s |
| `STANDARD` (default) | 500 | 30 | 50 | 1800 s |
| `THOROUGH` | 20000 | 84 | 75 | none |

`robust_loss=True` uses 85% squared error plus 15% absolute error as the loss, instead of squared
error. Other keyword arguments set any field of `PySymbolicRegrConfig` after the preset, for
example `maxsize=20` or `timeout_in_seconds=600`. An unknown name raises `TypeError`. You can
also create `PySymbolicRegrConfig` directly. Its defaults match the `GENERAL` family with the
`THOROUGH` budget.

`OptimizationHelperPySR(config)` builds a `PySRRegressor` from the config. `optimize(X, y)` fits it
on features of shape `(n, n_features)` and targets of shape `(n,)` or `(n, n_outputs)`. NumPy
arrays and Torch tensors are accepted. You can also pass the data to the constructor and call
`optimize()` without arguments. `optimize` returns a
{class}`~pyTorchAutoForge.classical_ml.symbolic_regression.PySRFitResult` with the fitted
`model`, the data shapes and `run_directory`.

With `batching=None` (the default), PySR uses batches of `batch_size` (default 100) samples when
there are more than 1000 samples. Set `batching=True` or `False` to choose.

## Physical units

Give one unit per feature column in `input_units`, and one unit for the target in `output_units`:
a string for one target, or a list in target-column order. Units are DynamicQuantities
expressions such as `"m"`, `"s"` and `"m/s^2"`. PySR then penalizes formulas whose units do not
match. `dimensional_constraint_penalty` sets the penalty, and `None` uses the PySR default.
`dimensionless_constants_only=True` keeps the fitted constants without units.

```python
config_ = Make_pysr_config(
    PySRFormulaFamily.RATIONAL,
    PySRSearchBudget.QUICK,
    input_units=["m", "s"],
    output_units="m/s",
    dimensionless_constants_only=True,
)
```

Use `"1"` for dimensionless counts such as pixels. For pixel distances with a known pixel size,
convert the values to a supported unit, such as metres, before the fit.

## Run directories and checkpoints

PySR saves each fit in a run directory. Without `output_directory`, it creates the run directory
under `./outputs` in the current folder. `result.run_directory` is the path of the run directory.

To reload a fitted model, set `checkpoint_path` to that run directory in a new config. The helper
then loads the model with `PySRRegressor.from_file` instead of building a new one. The loaded model
keeps its saved search settings, unless `update_save_settings=True`. Units in the config replace
the saved units. Without units in the config, the loaded model keeps its fitted units.

With `warm_start=True` (the default), the next `optimize` call continues the previous search. Set
`warm_start=False` for an independent search on new data. `update_model_settings(config)` applies
the settings of a new config to the current model. Set `warm_start=False` in that config if the
new operators differ from the old ones.

## Deprecated names

These names still work. All of them except the `save_model` attribute emit a `DeprecationWarning`.

- `RunRegression`, `RunRegressionPolyOnly` and `RunRegressionPCApreProc`: use `Make_pysr_config`
  and `OptimizationHelperPySR.optimize`.
- `PySymbolicRegrPolyOnlyConfig` is now `PySymbolicRegrRationalConfig`, because the search also
  divides. This config runs a long search over rational formulas: 20000 iterations, 35
  populations of 100, and no time limit.
- The `save_model` keyword and attribute of `XGBoostTabularDataRegressor` are now `log_model`.

Import the deprecated functions and `PySymbolicRegrPolyOnlyConfig` from
`pyTorchAutoForge.classical_ml.symbolic_regression`. The package does not export them.

## API reference

- {mod}`pyTorchAutoForge.classical_ml.xgboost_regression`
- {mod}`pyTorchAutoForge.classical_ml.symbolic_regression`
- `examples/example_XGBoostRegression.py` and `examples/example_PySRPresets.py` in the repository.
