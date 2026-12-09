"""Fit XGBoost with early stopping and reload the model from JSON."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyTorchAutoForge.extra.xgboost_regression_module import (
    TabularRegressorConfig,
    XGBoostTabularDataRegressor,
)


def Run_xgboost_regression() -> None:
    """Print regression metrics and check that predictions match after a JSON round trip."""
    # Generate two features and a noisy linear target.
    rng_ = np.random.default_rng(42)
    features_ = rng_.normal(size=(800, 2))
    targets_ = 3.0 * features_[:, 0] - 2.0 * features_[:, 1] + rng_.normal(0.0, 0.2, size=800)
    train_count_ = 600
    validation_features_ = features_[train_count_:]

    # Stop when validation RMSE has not improved for 8 rounds.
    config_ = TabularRegressorConfig(
        n_estimators=200, max_depth=3, early_stopping_rounds=8, n_jobs=4, verbosity=0,
    )
    regressor_ = XGBoostTabularDataRegressor(config_, mlflow_logging=False)
    result_ = regressor_.fit(
        features_[:train_count_], targets_[:train_count_],
        validation_features_, targets_[train_count_:],
    )

    # Report the best round and the metrics for both splits.
    print(f"Best iteration (zero-based) = {result_.best_iteration}")
    print("Training metrics")
    result_.train_metrics.print_metrics()
    print("Validation metrics")
    assert result_.validation_metrics is not None
    result_.validation_metrics.print_metrics()

    # Save the fitted estimator and compare predictions after reloading it.
    with TemporaryDirectory(prefix="ptaf-xgboost-") as directory_:
        path_ = Path(directory_) / "regressor.json"
        regressor_.save(path_)
        loaded_ = XGBoostTabularDataRegressor.load(path_, config=config_)
        np.testing.assert_array_equal(
            loaded_.predict(validation_features_), regressor_.predict(validation_features_),
        )
    print("Saved and loaded predictions match exactly.")


if __name__ == "__main__":
    Run_xgboost_regression()
