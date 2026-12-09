"""Tests for the XGBoost and PySR wrappers in pyTorchAutoForge.extra."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_extra_modules_import_without_optional_backends() -> None:
    """Import both wrappers and the setup package without loading any optional backend."""
    # Run a fresh interpreter in which importing xgboost, pysr, juliacall, mlflow or torch fails.
    command_ = [
        sys.executable,
        "-c",
        textwrap.dedent(
            """
            import builtins
            import sys

            blocked_roots_ = {"xgboost", "pysr", "juliacall", "mlflow", "torch"}
            import_original_ = builtins.__import__

            def import_blocker_(name, globals=None, locals=None, fromlist=(), level=0):
                if name.split(".")[0] in blocked_roots_:
                    raise AssertionError(f"unexpected backend import: {name}")
                return import_original_(name, globals, locals, fromlist, level)

            builtins.__import__ = import_blocker_
            import pyTorchAutoForge.extra.xgboost_regression_module as xgb_module
            import pyTorchAutoForge.extra.experimental_pysr_module as pysr_module
            from pyTorchAutoForge.setup import BaseConfigClass

            print(xgb_module.TabularRegressorConfig(n_estimators=1).n_estimators)
            print(pysr_module.PySymbolicRegrConfig.from_dict({"niterations": 1}).niterations)
            assert issubclass(pysr_module.PySymbolicRegrConfig, BaseConfigClass)
            assert blocked_roots_.isdisjoint(sys.modules)
            """
        ),
    ]
    result_ = subprocess.run(
        command_,
        cwd=str(REPO_ROOT),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )

    assert result_.returncode == 0, result_.stderr
    assert result_.stdout.strip().splitlines() == ["1", "1"]


def test_goodness_of_fit_meter_computes_expected_metrics() -> None:
    """Compute the metrics of a hand-checked two-sample case."""
    import pandas as pd

    from pyTorchAutoForge.extra.xgboost_regression_module import GoodnessOfFitMeter

    # Errors are 0 and 1, so MSE = MAE = MedAE = 0.5. SS_res = 1 and SS_tot = 0.5
    # give R² = -1. Relative errors 0 and 0.5 give MAPE = 25 %.
    meter_ = GoodnessOfFitMeter()
    metrics_ = meter_.compute_fit_metrics(
        np.array([1.0, 2.0]),
        np.array([1.0, 3.0]),
        print_metrics=False,
    )

    assert metrics_["mse"] == pytest.approx(0.5)
    assert metrics_["mae"] == pytest.approx(0.5)
    assert metrics_["r2"] == pytest.approx(-1.0)
    assert metrics_["rmse"] == pytest.approx(np.sqrt(0.5))
    assert metrics_["mape"] == pytest.approx(25.0)
    assert metrics_["median_ae"] == pytest.approx(0.5)

    # Read the metrics through the public interchange entry point.
    frame_ = pd.api.interchange.from_dataframe(meter_, allow_copy=False)
    assert frame_.to_dict(orient="records") == [metrics_]


def test_goodness_of_fit_meter_averages_r2_per_output() -> None:
    """Check per-output R² and MAPE, including zero and tiny references."""
    from pyTorchAutoForge.extra.xgboost_regression_module import GoodnessOfFitMeter

    # Predict each column's mean, so R² is 0 for both outputs. The zero reference makes MAPE NaN.
    targets_ = np.array([[0.0, 10.0], [2.0, 12.0]])
    predictions_ = np.array([[1.0, 11.0], [1.0, 11.0]])
    meter_ = GoodnessOfFitMeter()
    metrics_ = meter_.compute_fit_metrics(targets_, predictions_, print_metrics=False)
    assert metrics_["r2"] == pytest.approx(0.0)
    mape_ = metrics_["mape"]
    assert isinstance(mape_, float) and np.isnan(mape_)

    # Give one output 100% error and the other 0%, so the average is 50%.
    # References of 1e-20 would give a wrong MAPE if clipped at machine epsilon.
    targets_ = np.array([[1e-20, -1.0], [2e-20, -2.0]])
    predictions_ = np.array([[2e-20, -1.0], [4e-20, -2.0]])
    metrics_ = meter_.compute_fit_metrics(targets_, predictions_, print_metrics=False)
    assert metrics_["mape"] == pytest.approx(50.0)

    # Reject a single output paired with two reference columns.
    with pytest.raises(ValueError, match="shape"):
        meter_.compute_fit_metrics(targets_, predictions_[:, :1], print_metrics=False)


def test_xgboost_regressor_smoke(tmp_path: Path) -> None:
    """Fit a linear target, then save importance files and read the model info."""
    pytest.importorskip("xgboost")
    from sklearn.exceptions import NotFittedError

    from pyTorchAutoForge.extra.xgboost_regression_module import (
        TabularRegressorConfig,
        XGBoostTabularDataRegressor,
    )

    # Build a linear target from two features.
    x_data_ = np.column_stack(
        [
            np.linspace(-1.0, 1.0, 32),
            np.linspace(1.0, 3.0, 32),
        ]
    )
    y_data_ = 2.0 * x_data_[:, 0] - 0.25 * x_data_[:, 1] + 0.5
    config_ = TabularRegressorConfig(
        n_estimators=8,
        max_depth=2,
        learning_rate=0.3,
        subsample=1.0,
        colsample_bytree=1.0,
        n_jobs=1,
        verbosity=0,
    )
    regressor_ = XGBoostTabularDataRegressor(
        config_,
        mlflow_logging=False,
        feature_names=("linear_a", "linear_b"),
    )

    # Require a fitted estimator before predicting.
    with pytest.raises(NotFittedError):
        regressor_.predict(x_data_)

    # Fit on the first 24 rows and validate on the last 8.
    result_ = regressor_.fit(
        x_data_[:24],
        y_data_[:24],
        x_data_[24:],
        y_data_[24:],
        verbose=False,
    )
    importance_result_ = regressor_.evaluate_feature_importance(output_folder=tmp_path)
    model_info_ = regressor_.get_xgb_model_info()

    # Each of the 8 trees splits at least once, so there are more leaves than trees.
    assert result_.mlflow_run_id is None
    assert result_.validation_metrics is not None
    assert set(result_.train_metrics.to_dict()) == {
        "mse",
        "mae",
        "r2",
        "rmse",
        "mape",
        "median_ae",
    }
    assert {"feature", "importance"}.issubset(set(importance_result_.table.columns))
    assert importance_result_.figure_path is not None
    assert importance_result_.figure_path.exists()
    assert importance_result_.csv_path is not None
    assert importance_result_.csv_path.exists()
    assert set(model_info_) == {"n_params", "size_mb"}
    assert model_info_["n_params"] > config_.n_estimators
    assert model_info_["size_mb"] > 0.0


def test_xgboost_refit_preserves_previous_model() -> None:
    """Check that a refit leaves the model of the earlier result unchanged."""
    pytest.importorskip("xgboost")
    from pyTorchAutoForge.extra.xgboost_regression_module import (
        TabularRegressorConfig,
        XGBoostTabularDataRegressor,
    )

    # Fit one tree to each constant (n, 1) target in turn. With reg_lambda=0 and
    # learning_rate=1, the leaf value is the mean residual, so predictions are exact.
    features_ = np.arange(8, dtype=float).reshape(4, 2)
    config_ = TabularRegressorConfig(
        n_estimators=1,
        max_depth=1,
        learning_rate=1.0,
        reg_lambda=0.0,
        subsample=1.0,
        colsample_bytree=1.0,
        n_jobs=1,
        verbosity=0,
    )
    regressor_ = XGBoostTabularDataRegressor(config_, mlflow_logging=False)
    first_ = regressor_.fit(features_, np.full((4, 1), 3.0))
    second_ = regressor_.fit(features_, np.full((4, 1), 7.0))

    # Check that both results score and predict their own targets.
    assert first_.train_metrics.r2 == pytest.approx(1.0)
    assert second_.train_metrics.r2 == pytest.approx(1.0)
    np.testing.assert_allclose(first_.model.predict(features_), np.full(4, 3.0))
    np.testing.assert_allclose(second_.model.predict(features_), np.full(4, 7.0))


def Test_xgboost_json_round_trip(tmp_path: Path) -> None:
    """Predict the same values after loading a native XGBoost model."""
    pytest.importorskip("xgboost")
    from pyTorchAutoForge.extra.xgboost_regression_module import (
        TabularRegressorConfig,
        XGBoostTabularDataRegressor,
    )

    # Fit the even rows of a linear target, so that the trees have splits.
    features_ = np.arange(48, dtype=float).reshape(24, 2)
    targets_ = 2.0 * features_[:, 0] + 1.0
    config_ = TabularRegressorConfig(n_estimators=6, max_depth=2, n_jobs=1, verbosity=0)
    regressor_ = XGBoostTabularDataRegressor(config_, mlflow_logging=False)
    regressor_.fit(features_[::2], targets_[::2])

    # Reload the model and compare its predictions on the odd rows.
    path_ = tmp_path / "model.json"
    regressor_.save(path_)
    loaded_ = XGBoostTabularDataRegressor.load(path_)
    np.testing.assert_array_equal(
        loaded_.predict(features_[1::2]), regressor_.predict(features_[1::2]),
    )


def Test_xgboost_early_stopping_uses_validation() -> None:
    """Select round zero when training improves and validation gets worse."""
    pytest.importorskip("xgboost")
    from pyTorchAutoForge.extra.xgboost_regression_module import (
        TabularRegressorConfig,
        XGBoostTabularDataRegressor,
    )

    # Give the same feature values opposite targets in training and validation.
    validation_features_ = np.array([[-1.0], [1.0]])
    features_ = np.tile(validation_features_, (16, 1))
    targets_ = features_[:, 0]
    config_ = TabularRegressorConfig(
        n_estimators=20, max_depth=1, learning_rate=0.3,
        subsample=1.0, colsample_bytree=1.0, n_jobs=1, verbosity=0,
    )
    regressor_ = XGBoostTabularDataRegressor(config_, mlflow_logging=False)
    regressor_.model.set_params(base_score=0.0, early_stopping_rounds=5)

    # Require validation data even when set_params turned on early stopping.
    with pytest.raises(ValueError, match="early_stopping_rounds.*validation"):
        regressor_.fit(features_, targets_)

    # Validation RMSE rises every round, so round 0 is best and fitting stops
    # 5 rounds later, after 6 rounds. Training RMSE falls every round.
    result_ = regressor_.fit(features_, targets_, validation_features_, -validation_features_[:, 0])
    assert result_.best_iteration == 0
    assert len(result_.eval_history["validation_1"]["rmse"]) == 6
    assert np.all(np.diff(result_.eval_history["validation_0"]["rmse"]) < 0)
    assert np.all(np.diff(result_.eval_history["validation_1"]["rmse"]) > 0)


def Test_xgboost_logs_to_the_fit_tracking_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Create no run for bad inputs, and log importance to the store used by the fit."""
    pytest.importorskip("xgboost")
    from pyTorchAutoForge.extra.xgboost_regression_module import (
        TabularRegressorConfig,
        XGBoostTabularDataRegressor,
    )

    # Use a private file store for all tracking and registry operations.
    fit_uri_ = (tmp_path / "fit").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", fit_uri_)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", fit_uri_)
    mlflow_ = pytest.importorskip("mlflow")
    assert mlflow_.get_tracking_uri() == fit_uri_
    assert mlflow_.active_run() is None
    client_ = mlflow_.MlflowClient(tracking_uri=fit_uri_)

    # Build the regressor with the deprecated save_model keyword, then override n_estimators.
    features_ = np.arange(24, dtype=float).reshape(12, 2)
    targets_ = features_[:, 0] + 1.0
    config_ = TabularRegressorConfig(n_estimators=4, max_depth=1, n_jobs=1, verbosity=0)
    with pytest.warns(DeprecationWarning, match="save_model"):
        regressor_ = XGBoostTabularDataRegressor(config_, mlflow_logging=True, save_model=True)
    regressor_.model.set_params(n_estimators=1)

    # Reject invalid feature and target widths before creating a run.
    empty_targets_ = np.empty((features_.shape[0], 0))
    with pytest.raises(ValueError, match="y_train.*at least one output"):
        regressor_.fit(features_, empty_targets_)
    with pytest.raises(ValueError, match="X_val.*X_train"):
        regressor_.fit(features_, targets_, features_[:, :1], targets_)
    with pytest.raises(ValueError, match="y_val.*at least one output"):
        regressor_.fit(features_, targets_, features_, empty_targets_)
    with pytest.raises(ValueError, match="y_val.*y_train"):
        regressor_.fit(features_, targets_, features_, features_)
    assert client_.search_runs(["0"]) == []

    # Log the n_estimators set with set_params, not the config value.
    result_ = regressor_.fit(features_, targets_, input_example=features_[:2])
    assert result_.model.get_booster().num_boosted_rounds() == 1
    run_id_ = result_.mlflow_run_id
    assert run_id_ is not None
    assert client_.get_run(run_id_).data.params["n_estimators"] == "1"

    # Change the tracking URI. The importance figure must still go to the store of the fit.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "other").as_uri())
    regressor_.evaluate_feature_importance()
    assert "features_importance_gain.png" in {
        artifact_.path for artifact_ in client_.list_artifacts(run_id_)
    }


def Test_xgboost_multioutput_linear_model_info() -> None:
    """Count the coefficients and biases of both outputs and reject their importance plot."""
    pytest.importorskip("xgboost")
    from pyTorchAutoForge.extra.xgboost_regression_module import (
        TabularRegressorConfig,
        XGBoostTabularDataRegressor,
    )

    # Fit two outputs with two coefficients and one bias each, 6 parameters in total.
    features_ = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets_ = np.column_stack((features_[:, 0] + 1.0, features_[:, 1] + 2.0))
    config_ = TabularRegressorConfig(booster="gblinear", n_estimators=4, n_jobs=1, verbosity=0)
    regressor_ = XGBoostTabularDataRegressor(config_, mlflow_logging=False)
    regressor_.fit(features_, targets_)
    info_ = regressor_.get_xgb_model_info()
    assert info_["n_params"] == 6
    assert info_["size_mb"] > 0.0

    # Multi-output gblinear gives one score per output, which a per-feature table cannot hold.
    with pytest.raises(ValueError, match="multi-output gblinear.*not supported"):
        regressor_.evaluate_feature_importance(importance_type="weight")


def test_pysr_config_builds_reusable_kwargs() -> None:
    """Convert a config to PySRRegressor kwargs without wrapper-only fields or empty dicts."""
    from pyTorchAutoForge.extra.experimental_pysr_module import (
        PySymbolicRegrConfig,
        PySymbolicRegrPolyOnlyConfig,
        PySymbolicRegrRationalConfig,
    )

    # Set search bounds and empty every optional operator dict.
    config_ = PySymbolicRegrConfig(
        niterations=2,
        populations=1,
        population_size=5,
        select_k_features=2,
        output_directory="symbolic_runs",
        timeout_in_seconds=3.0,
        constraints={},
        nested_constraints={},
        complexity_of_operators={},
        extra_sympy_mappings={},
    )
    # The old name of the rational config still works but warns.
    with pytest.warns(DeprecationWarning, match="PySymbolicRegrPolyOnlyConfig"):
        legacy_config_ = PySymbolicRegrPolyOnlyConfig(niterations=2, populations=1)
    assert isinstance(legacy_config_, PySymbolicRegrRationalConfig)

    # Keep configured bounds and drop empty mappings and wrapper controls.
    kwargs_ = config_.to_pysr_kwargs()

    assert kwargs_["niterations"] == 2
    assert kwargs_["select_k_features"] == 2
    assert kwargs_["output_directory"] == "symbolic_runs"
    assert kwargs_["timeout_in_seconds"] == 3.0
    assert "checkpoint_path" not in kwargs_
    assert "update_save_settings" not in kwargs_
    assert {
        "constraints",
        "nested_constraints",
        "complexity_of_operators",
        "extra_sympy_mappings",
    }.isdisjoint(kwargs_)


class _StubPySRRegressor:
    """Stand in for PySRRegressor and record its settings and units without Julia."""

    def __init__(self, **kwargs: object) -> None:
        self.constructor_kwargs: dict[str, object] = kwargs
        self.__dict__.update(kwargs)
        self.output_directory_: str = str(kwargs["output_directory"])
        self.run_id_: str = "stub"
        self.X_units_: list[str] | None = None
        self.y_units_: str | list[str] | None = None
        self.fit_count: int = 0

    @classmethod
    def from_file(cls, *, run_directory: str) -> _StubPySRRegressor:
        """Return a model as if loaded from a speed run fitted with units m, s and m/s."""
        checkpoint_ = Path(run_directory)
        model_ = cls(output_directory=str(checkpoint_.parent))
        model_.run_id_ = checkpoint_.name
        model_.X_units_ = ["m", "s"]
        model_.y_units_ = "m/s"
        return model_

    def set_params(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)

    def fit(self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        X_units: list[str] | None = None,
        y_units: str | list[str] | None = None,
    ) -> None:
        # Like PySR, clear the stored units when a fit passes none.
        self.X_units_ = X_units
        self.y_units_ = y_units
        self.fit_count += 1


def Test_pysr_fit_passes_units_at_fit_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Pass the units to fit, not to the constructor, and reject a wrong unit count."""
    from pyTorchAutoForge.extra import experimental_pysr_module

    # Replace PySR with the stub.
    monkeypatch.setattr(
        experimental_pysr_module, "_import_pysr_regressor", lambda: _StubPySRRegressor,
    )

    # Reject a single feature unit for two columns before fitting.
    features_ = np.array([[10.0, 2.0], [24.0, 3.0]])
    targets_ = np.array([5.0, 8.0])
    config_ = experimental_pysr_module.PySymbolicRegrConfig(
        output_directory=str(tmp_path),
        input_units=["m"],
        output_units="m/s",
        dimensional_constraint_penalty=200.0,
        dimensionless_constants_only=True,
    )
    helper_ = experimental_pysr_module.OptimizationHelperPySR(config_)
    model_ = helper_.model
    assert isinstance(model_, _StubPySRRegressor)
    with pytest.raises(ValueError, match="input_units.*Expected 2, got 1"):
        helper_.optimize(features_, targets_)
    assert model_.fit_count == 0

    # Fit the speed target with one unit per feature and per target.
    config_.input_units = ["m", "s"]
    helper_.optimize(features_, targets_)
    constructor_kwargs_ = model_.constructor_kwargs
    assert {"input_units", "output_units", "X_units", "y_units"}.isdisjoint(constructor_kwargs_)
    assert constructor_kwargs_["dimensional_constraint_penalty"] == 200.0
    assert constructor_kwargs_["dimensionless_constants_only"] is True
    assert model_.X_units_ == ["m", "s"]
    assert model_.y_units_ == "m/s"


def Test_pysr_resume_preserves_checkpoint_units(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Keep the checkpoint units that the config omits and replace those it gives."""
    from pyTorchAutoForge.extra import experimental_pysr_module

    # Load the stub checkpoint, which stores units m, s and m/s.
    monkeypatch.setattr(
        experimental_pysr_module, "_import_pysr_regressor", lambda: _StubPySRRegressor,
    )
    features_ = np.array([[10.0, 2.0], [24.0, 3.0]])
    targets_ = np.array([5.0, 8.0])
    checkpoint_ = tmp_path / "checkpoint"
    config_ = experimental_pysr_module.PySymbolicRegrConfig(checkpoint_path=checkpoint_)
    helper_ = experimental_pysr_module.OptimizationHelperPySR(config_)

    # Resume with no configured units so fit must get them from the loaded model.
    result_ = helper_.optimize(features_, targets_)
    assert result_.checkpoint_path == checkpoint_
    assert result_.model.X_units_ == ["m", "s"]
    assert result_.model.y_units_ == "m/s"

    # Give new feature units and keep the target unit of the checkpoint.
    config_.input_units = ["km", "h"]
    model_ = helper_.optimize().model
    assert model_.X_units_ == ["km", "h"]
    assert model_.y_units_ == "m/s"


def Test_pysr_preset_switch_clears_previous_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """Clear stale operator settings and use the new units and batching on refit."""
    from pyTorchAutoForge.extra import experimental_pysr_module
    from pyTorchAutoForge.extra.experimental_pysr_module import (
        Make_pysr_config,
        OptimizationHelperPySR,
        PySRFormulaFamily,
        PySRSearchBudget,
    )

    # Replace PySR with the stub.
    monkeypatch.setattr(
        experimental_pysr_module, "_import_pysr_regressor", lambda: _StubPySRRegressor,
    )

    # Fit with explicit batching, a feature limit, and the general constraints.
    output_directory_ = str(tmp_path)
    general_ = Make_pysr_config(
        PySRFormulaFamily.GENERAL, PySRSearchBudget.QUICK,
        output_directory=output_directory_, batching=True, select_k_features=2,
        input_units=["m", "s"], output_units="m/s",
    )
    features_ = np.array([[10.0, 2.0], [24.0, 3.0]])
    targets_ = np.array([5.0, 8.0])
    helper_ = OptimizationHelperPySR(general_)
    helper_.optimize(features_, targets_)

    # Switch to the polynomial preset with automatic batching, no feature limit and no input units.
    polynomial_ = Make_pysr_config(
        PySRFormulaFamily.POLYNOMIAL, PySRSearchBudget.QUICK,
        output_directory=output_directory_, warm_start=False, batching=None,
        unary_operators=[], select_k_features=None, timeout_in_seconds=None,
        input_units=None, output_units="km/h",
    )
    model_ = helper_.update_model_settings(polynomial_)
    assert model_.constraints == model_.nested_constraints == model_.complexity_of_operators == {}
    assert model_.unary_operators == []
    assert model_.select_k_features is None
    assert model_.timeout_in_seconds is None

    # Refit on the 2 stored rows: automatic batching stays off and no input units are passed.
    fitted_ = helper_.optimize().model
    assert fitted_.batching is False
    assert fitted_.X_units_ is None
    assert fitted_.y_units_ == "km/h"


def test_pysr_test_prediction_evaluates_torch_without_julia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evaluate a known torch linear model in inference mode and restore its training mode."""
    pytest.importorskip("torch")
    import torch

    from pyTorchAutoForge.extra import experimental_pysr_module

    def reject_pysr_import() -> None:
        """Fail if Torch prediction tries to load PySR."""
        raise AssertionError("Torch prediction must not import PySR")

    def check_inference_mode(
        module_: torch.nn.Module, args_: tuple[torch.Tensor, ...]
    ) -> None:
        """Check the module mode during the forward pass."""
        assert not module_.training
        assert torch.is_inference_mode_enabled()

    # Set y = 2*x0 - x1 + 1 and check the mode inside the forward pass.
    # The references 1, 2 and 10 are this formula at the three inputs.
    monkeypatch.setattr(experimental_pysr_module, "_import_pysr_regressor", reject_pysr_import)
    model_ = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model_.weight.copy_(torch.tensor([[2.0, -1.0]]))
        assert model_.bias is not None
        model_.bias.fill_(1.0)
    model_.train()
    model_.register_forward_pre_hook(check_inference_mode)
    inputs_ = torch.tensor([[0.0, 0.0], [2.0, 3.0], [4.0, -1.0]])
    reference_ = np.array([1.0, 2.0, 10.0])

    # Compare exact references in both supported single-output shapes.
    for targets_ in (reference_, reference_[:, None]):
        error_ = experimental_pysr_module.TestPrediction(model_, inputs_, targets_)
        assert error_.shape == (3,)
        np.testing.assert_array_equal(error_, np.zeros(3))
        assert model_.training

    # Reject 2 references for 3 samples. Without the check, the (3, 1) output would
    # broadcast against them to shape (3, 2).
    with pytest.raises(ValueError, match="shape"):
        experimental_pysr_module.TestPrediction(model_, inputs_, reference_[:2])
    assert model_.training

    # Check that unsigned operands are not subtracted as uint8, where 0 - 3 gives 253.
    integer_inputs_ = torch.zeros((1, 1), dtype=torch.uint8)
    integer_targets_ = np.array([3], dtype=np.uint8)
    error_ = experimental_pysr_module.TestPrediction(
        torch.nn.Identity(), integer_inputs_, integer_targets_,
    )
    np.testing.assert_array_equal(error_, np.array([3.0]))
