"""XGBoost regression helpers for tabular data.

XGBoost and MLflow are imported inside the functions that use them, so this
module imports without them.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Literal, TypeAlias, TYPE_CHECKING
import warnings

import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from pandas.core.interchange.dataframe_protocol import DataFrame as DataFrameInterchange
    from torch import Tensor

    DataframeOrNDArray: TypeAlias = pd.DataFrame | np.ndarray
    RegressionArrayLike: TypeAlias = pd.DataFrame | np.ndarray | Tensor
else:
    DataframeOrNDArray: TypeAlias = Any
    RegressionArrayLike: TypeAlias = Any
    DataFrameInterchange: TypeAlias = Any

Metrics_type_alias: TypeAlias = float | np.ndarray | None


def _import_xgboost() -> Any:
    """Import XGBoost, or raise an ImportError that names the install extras."""
    try:
        import xgboost as xgb
    except ImportError as import_error_:
        raise ImportError(
            "XGBoost support requires the optional dependency 'xgboost'. "
            "Install pyTorchAutoForge with extra '[xgboost]' or '[classical-ml]'."
        ) from import_error_

    return xgb


def _import_mlflow() -> Any:
    """Import MLflow with its XGBoost flavor, or raise an ImportError."""
    try:
        import mlflow
        import mlflow.xgboost  # noqa: F401
    except ImportError as import_error_:
        raise ImportError(
            "MLflow logging for XGBoost requires the optional dependency 'mlflow'."
        ) from import_error_

    return mlflow


def _to_numpy(data_: RegressionArrayLike) -> Any:
    """Convert a tensor to a NumPy array and return any other input unchanged."""
    if hasattr(data_, "detach") and callable(data_.detach):
        return data_.detach().cpu().numpy()
    return data_


def _sample_count(data_: RegressionArrayLike) -> int:
    """Return the length of the first axis.

    Raises:
        ValueError: The data has no shape or zero dimensions.
    """
    shape_ = getattr(data_, "shape", None)
    if shape_ is None or len(shape_) == 0:
        raise ValueError("Input data must have a shape with at least one dimension.")
    return int(shape_[0])


def _validate_features(name_: str, data_: RegressionArrayLike) -> None:
    """Check that the features form a 2D matrix with at least one row and column.

    Raises:
        ValueError: The data has no shape, is not 2D, or has an empty axis.
    """
    shape_ = getattr(data_, "shape", None)
    if shape_ is None:
        raise ValueError(f"{name_} must have a shape attribute.")
    if len(shape_) != 2:
        raise ValueError(f"{name_} must be a 2D feature matrix. Got shape {shape_}.")
    if int(shape_[0]) == 0:
        raise ValueError(f"{name_} must contain at least one sample.")
    if int(shape_[1]) == 0:
        raise ValueError(f"{name_} must contain at least one feature.")


def _validate_targets(*, name_: str,
    target_data_: RegressionArrayLike,
    expected_samples_: int,
) -> int:
    """Validate the shape and values of regression targets.

    Args:
        name_: Target argument name for error messages.
        target_data_: Targets with shape (n,) or (n, n_outputs).
        expected_samples_: Required number of samples n.

    Returns:
        Number of target outputs: 1 for shape (n,), otherwise n_outputs.

    Raises:
        ValueError: The shape is invalid, there are no outputs, or a target is
            NaN or infinite.
    """
    # Check the sample and output axes before inspecting their values.
    shape_ = getattr(target_data_, "shape", None)
    if shape_ is None:
        raise ValueError(f"{name_} must have a shape attribute.")
    if len(shape_) not in (1, 2):
        raise ValueError(f"{name_} must be a 1D or 2D target array.")
    if int(shape_[0]) != expected_samples_:
        raise ValueError(
            f"{name_} sample count {shape_[0]} does not match feature sample "
            f"count {expected_samples_}."
        )
    n_outputs_ = 1 if len(shape_) == 1 else int(shape_[1])
    if n_outputs_ == 0:
        raise ValueError(f"{name_} must contain at least one output.")

    # Reject non-finite targets before passing them to XGBoost.
    if not np.isfinite(np.asarray(_to_numpy(target_data_), dtype=float)).all():
        raise ValueError(f"{name_} must contain only finite values. Found NaN or infinity.")
    return n_outputs_


@dataclass
class GoodnessOfFitMeter:
    """
    Store regression metrics of point predictions.

    The fields are None until ``compute_fit_metrics`` runs.

    Example:
        >>> meter_ = GoodnessOfFitMeter()
        >>> meter_.compute_fit_metrics(np.array([1.0, 2.0]), np.array([1.0, 3.0]), print_metrics=False)
        {'mse': 0.5, 'mae': 0.5, 'r2': -1.0, 'rmse': 0.7071067811865476, 'mape': 25.0, 'median_ae': 0.5}
    """

    mse: Metrics_type_alias = None
    mae: Metrics_type_alias = None
    r2: Metrics_type_alias = None
    rmse: Metrics_type_alias = None
    mape: Metrics_type_alias = None
    median_ae: Metrics_type_alias = None

    # Public API
    def to_dict(self) -> dict[str, Metrics_type_alias]:
        """Return the metrics as a dict keyed by field name."""
        return {
            "mse": self.mse,
            "mae": self.mae,
            "r2": self.r2,
            "rmse": self.rmse,
            "mape": self.mape,
            "median_ae": self.median_ae,
        }

    def __iter__(self) -> Iterator[tuple[str, Metrics_type_alias]]:
        """Yield (name, value) pairs in field order."""
        yield from self.to_dict().items()

    def __dataframe__(self, nan_as_null: bool = False,
        allow_copy: bool = True,
    ) -> DataFrameInterchange:
        """Export metrics through the dataframe interchange protocol.

        Args:
            nan_as_null: Passed to pandas, which ignores it (deprecated in pandas 2).
            allow_copy: Let pandas copy data. If False, an export that needs a copy fails.

        Returns:
            Interchange object with one row and a column for each metric.

        Example:
            >>> GoodnessOfFitMeter(mse=0.5).__dataframe__().num_rows()
            1
        """
        import pandas as pd

        return pd.DataFrame([self.to_dict()]).__dataframe__(
            nan_as_null=nan_as_null, allow_copy=allow_copy,
        )

    def compute_fit_metrics(self,
        y_true: RegressionArrayLike,
        y_pred: RegressionArrayLike,
        *,
        print_metrics: bool = True,
    ) -> dict[str, Metrics_type_alias]:
        """Compute the regression metrics and store them in the fields.

        Args:
            y_true: Targets with shape (n,), (n, 1), or (n, n_outputs).
            y_pred: Predictions with the same shape. For one output, (n,) and
                (n, 1) can be mixed.
            print_metrics: Print the metrics if True.

        Returns:
            Metrics averaged uniformly over outputs. MAE, RMSE and median absolute
            error use target units. MSE uses squared target units. R² is unitless.
            MAPE is a percentage and is NaN if any reference target is zero.

        Raises:
            ValueError: Shapes are incompatible or values are empty or non-finite.
        """
        # Flatten (n, 1) columns before comparing shapes.
        y_true_ = np.asarray(_to_numpy(y_true))
        y_pred_ = np.asarray(_to_numpy(y_pred))
        if y_true_.ndim == 2 and y_true_.shape[1] == 1:
            y_true_ = y_true_[:, 0]
        if y_pred_.ndim == 2 and y_pred_.shape[1] == 1:
            y_pred_ = y_pred_[:, 0]
        if y_true_.ndim not in (1, 2) or y_true_.shape != y_pred_.shape:
            raise ValueError(
                f"y_true shape {y_true_.shape} is incompatible with y_pred shape "
                f"{y_pred_.shape}. Expected matching 1D or 2D arrays."
            )

        # Average each metric uniformly over the outputs.
        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            median_absolute_error,
            r2_score,
        )

        y_true_ = y_true_.astype(float, copy=False)
        y_pred_ = y_pred_.astype(float, copy=False)
        mse_per_output_ = mean_squared_error(y_true_, y_pred_, multioutput="raw_values")
        self.mse = float(np.mean(mse_per_output_))
        self.mae = float(mean_absolute_error(y_true_, y_pred_))
        self.r2 = float(r2_score(y_true_, y_pred_, multioutput="uniform_average"))
        self.rmse = float(np.mean(np.sqrt(mse_per_output_)))
        self.median_ae = float(median_absolute_error(y_true_, y_pred_))

        # Compute MAPE here because sklearn clips |y_true| at machine epsilon.
        # Report NaN if any reference is zero.
        self.mape = np.nan
        if np.all(y_true_ != 0):
            relative_errors_ = np.abs(y_true_ - y_pred_) / np.abs(y_true_)
            self.mape = float(np.mean(relative_errors_.mean(axis=0)) * 100.0)

        if print_metrics:
            self.print_metrics()

        return self.to_dict()

    def print_metrics(self) -> None:
        """Print the metrics, one per line.

        Raises:
            TypeError: A metric is None because ``compute_fit_metrics`` has not run.
        """
        print("\n\033[38;5;201m------- Regression Metrics -------\033[0m")
        print(f"Mean Squared Error (MSE): {self.mse:.4g} (Lower is better)")
        print(f"Mean Absolute Error (MAE): {self.mae:.4g} (Lower is better)")
        print(f"R^2 Score: {self.r2:.4g} (Higher is better)")
        print(f"Root Mean Squared Error (RMSE): {self.rmse:.4g} (Lower is better)")
        print(
            f"Mean Absolute Percentage Error (MAPE): {self.mape:.4g} % (Lower is better)"
        )
        print(f"Median Absolute Error (MedAE): {self.median_ae:.4g} (Lower is better)")
        print("\033[38;5;201m---------------------------------\033[0m")


@dataclass
class TabularRegressorConfig:
    """Hold the keyword arguments of ``xgboost.XGBRegressor``.

    Each field is passed to the regressor unchanged. See the XGBoost
    documentation for their meaning.

    Attributes:
        early_stopping_rounds: Stop after this many rounds without improvement
            on the validation metric. Requires validation data when set.
    """

    n_estimators: int = 200
    max_depth: int = 10
    learning_rate: float = 0.1
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    gamma: float = 0.0
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0
    objective: str = "reg:squarederror"
    tree_method: str = "auto"
    booster: str = "gbtree"
    verbosity: int = 1
    n_jobs: int = -1
    random_state: int = 42
    eval_metric: str = "rmse"
    early_stopping_rounds: int | None = None

    # Public API
    def validate(self) -> None:
        """Check the hyperparameter bounds.

        Raises:
            ValueError: A count or the learning rate is not positive, or a
                sampling ratio is outside (0, 1].
        """
        if self.n_estimators <= 0:
            raise ValueError("n_estimators must be positive.")
        if self.max_depth <= 0:
            raise ValueError("max_depth must be positive.")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive.")
        if not 0.0 < self.subsample <= 1.0:
            raise ValueError("subsample must be in (0, 1].")
        if not 0.0 < self.colsample_bytree <= 1.0:
            raise ValueError("colsample_bytree must be in (0, 1].")
        if self.early_stopping_rounds is not None and self.early_stopping_rounds <= 0:
            raise ValueError("early_stopping_rounds must be positive when provided.")


@dataclass
class XGBoostTrainingResult:
    """Training output from :class:`XGBoostTabularDataRegressor`.

    Attributes:
        model: Fitted ``xgboost.XGBRegressor``.
        train_metrics: Metrics on the training data.
        validation_metrics: Metrics on the validation data, or None without it.
        eval_history: Per-round metrics from XGBoost. The key ``validation_0``
            holds the training data and ``validation_1`` the validation data.
        mlflow_run_id: ID of the MLflow run, or None when logging is off.
        best_iteration: Zero-based best round with early stopping, otherwise None.
    """

    model: Any
    train_metrics: GoodnessOfFitMeter
    validation_metrics: GoodnessOfFitMeter | None
    eval_history: dict[str, dict[str, list[float]]]
    mlflow_run_id: str | None = None
    best_iteration: int | None = None


@dataclass
class XGBoostFeatureImportanceResult:
    """Feature importance scores and the paths of any saved files.

    Attributes:
        importance: Score of each feature, keyed by feature name.
        table: pandas DataFrame with columns ``feature`` and ``importance``,
            sorted by decreasing importance.
        figure_path: Saved PNG plot, or None if no output folder was given.
        csv_path: Saved CSV table, or None if no output folder was given.
    """

    importance: dict[str, float]
    table: Any
    figure_path: Path | None = None
    csv_path: Path | None = None


@dataclass
class XGBoostModelInfo:
    """Store the size and learned parameter count of a fitted booster.

    Attributes:
        n_params: Number of leaf values for trees or coefficients plus biases for gblinear.
        size_mb: Serialized booster size in MiB.
    """

    n_params: int
    size_mb: float

    # Public API
    def to_dict(self) -> dict[str, int | float]:
        """Return the fields as a dict."""
        return asdict(self)


class XGBoostTabularDataRegressor:
    """
    Fit, score and save an ``xgboost.XGBRegressor`` on tabular data.

    MLflow is imported and used only when ``mlflow_logging=True``.

    Example:
        >>> X_ = np.arange(12, dtype=float).reshape(6, 2)
        >>> y_ = X_[:, 0] - X_[:, 1]
        >>> config_ = TabularRegressorConfig(n_estimators=2, max_depth=2, n_jobs=1, verbosity=0)
        >>> regressor_ = XGBoostTabularDataRegressor(config_, mlflow_logging=False)
        >>> result_ = regressor_.fit(X_, y_, verbose=False)
        >>> sorted(result_.train_metrics.to_dict())
        ['mae', 'mape', 'median_ae', 'mse', 'r2', 'rmse']
    """

    # Public API
    def __init__(self,
        config: TabularRegressorConfig,
        mlflow_logging: bool = False,
        log_model: bool | None = None,
        feature_names: tuple[str, ...] | None = None,
        *,
        save_model: bool | None = None,
    ) -> None:
        """Create an unfitted XGBoost regressor from a config.

        Args:
            config: XGBoost hyperparameters.
            mlflow_logging: Log parameters, metrics and artifacts to MLflow.
            log_model: Log the fitted model when MLflow is enabled. Defaults to True.
            feature_names: Optional names in feature-column order. ``fit`` gives
                them to the booster if the training data has no column names.
            save_model: Deprecated keyword alias for log_model.

        Raises:
            ValueError: Hyperparameters are invalid or the model logging flags disagree.
            ImportError: XGBoost is not installed.
        """
        # Map the deprecated save_model keyword to log_model.
        if save_model is not None:
            warnings.warn(
                "save_model is deprecated. Use log_model.", DeprecationWarning, stacklevel=2,
            )
            if log_model is not None and log_model != save_model:
                raise ValueError("log_model and save_model must agree when both are provided.")
            log_model = save_model

        # Check the config and build an unfitted estimator from it.
        config.validate()
        self.config = config
        self.params = asdict(config)
        xgb_ = _import_xgboost()
        self.model = xgb_.XGBRegressor(**self.params)
        self.history: dict[str, dict[str, list[float]]] = {}
        self.feature_names: tuple[str, ...] | None = feature_names
        self._mlflow_run_id: str | None = None
        self._mlflow_tracking_uri: str | None = None
        self.mlflow_logging = mlflow_logging
        self.log_model: bool = True if log_model is None else log_model

    @property
    def save_model(self) -> bool:
        """Return ``log_model``. Kept for code that reads the old attribute name."""
        return self.log_model

    @save_model.setter
    def save_model(self, enabled: bool) -> None:
        """Set ``log_model`` through the old attribute name."""
        self.log_model = enabled

    def fit(self,
        X_train: DataframeOrNDArray,
        y_train: DataframeOrNDArray,
        X_val: DataframeOrNDArray | None = None,
        y_val: DataframeOrNDArray | None = None,
        verbose: bool = False,
        run_name: str | None = None,
        *,
        input_example: DataframeOrNDArray | None = None,
        registered_model_name: str | None = None,
    ) -> XGBoostTrainingResult:
        """Fit a new copy of the estimator and score it.

        The copy keeps the parameters set on ``self.model``, for example with
        ``set_params``. ``self.model`` is replaced only if the fit succeeds.

        Args:
            X_train: Training features with shape (n_train, n_features).
            y_train: Finite training targets with shape (n_train,) or
                (n_train, n_outputs).
            X_val: Optional validation features with shape (n_val, n_features).
            y_val: Finite validation targets with shape (n_val,) or (n_val, n_outputs).
            verbose: Let XGBoost print the evaluation metrics after each round.
            run_name: Name of the MLflow run to start. Ignored if a run is
                already active, because the fit logs to that run.
            input_example: Optional feature rows with shape (n_examples, n_features)
                to log with the MLflow model.
            registered_model_name: Optional registry name for the logged MLflow model.

        Returns:
            Fitted model, regression metrics, evaluation history, MLflow run ID
            and the zero-based best iteration when early stopping is enabled.

        Raises:
            ValueError: Feature or target shapes are invalid, validation data is
                incomplete, early stopping lacks validation data, a target is
                NaN or infinite, or feature_names has the wrong length.
            ImportError: MLflow logging is on and MLflow is not installed.
        """
        # Check all inputs before starting an MLflow run, so a bad call leaves no empty run.
        _validate_features("X_train", X_train)
        n_outputs_ = _validate_targets(
            name_="y_train",
            target_data_=y_train,
            expected_samples_=_sample_count(X_train),
        )
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val and y_val must be provided together.")
        if X_val is not None and y_val is not None:
            _validate_features("X_val", X_val)
            if X_val.shape[1] != X_train.shape[1]:
                raise ValueError(
                    f"X_val must match X_train feature count ({X_train.shape[1]}). "
                    f"Got {X_val.shape[1]}."
                )
            n_val_outputs_ = _validate_targets(
                name_="y_val",
                target_data_=y_val,
                expected_samples_=_sample_count(X_val),
            )
            if n_val_outputs_ != n_outputs_:
                raise ValueError(
                    f"y_val must match y_train output count ({n_outputs_}). Got {n_val_outputs_}."
                )
        if self.feature_names is not None and len(self.feature_names) != X_train.shape[1]:
            raise ValueError(
                "feature_names length must match X_train feature count. "
                f"Got {len(self.feature_names)} names for {X_train.shape[1]} features."
            )

        # Clone the estimator: the copy keeps the caller's parameters but not the fitted booster.
        from sklearn.base import clone

        model_ = (
            clone(self.model) if self.model is not None
            else _import_xgboost().XGBRegressor(**self.params)
        )

        # Read early stopping from the clone, since set_params may have changed it.
        model_params_ = model_.get_params()
        if model_params_.get("early_stopping_rounds") is not None and X_val is None:
            raise ValueError("early_stopping_rounds requires X_val and y_val validation data.")

        # Put validation last, because XGBoost early stopping uses the last eval set.
        eval_set_: list[tuple[DataframeOrNDArray, DataframeOrNDArray]] = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set_.append((X_val, y_val))

        # Log to the active MLflow run if there is one.
        # Otherwise start a run and end it after the fit.
        mlflow_ = _import_mlflow() if self.mlflow_logging else None
        tracking_uri_: str | None = mlflow_.get_tracking_uri() if mlflow_ is not None else None
        active_run_ = mlflow_.active_run() if mlflow_ is not None else None
        run_context_ = (
            mlflow_.start_run(run_name=run_name)
            if mlflow_ is not None and active_run_ is None
            else nullcontext(active_run_)
        )
        with run_context_ as run_:
            mlflow_run_id_: str | None = run_.info.run_id if run_ is not None else None
            if mlflow_ is not None:
                mlflow_.log_params(model_params_)

            # Fit, then name the booster features if the input had no column names.
            model_.fit(
                X_train,
                y_train,
                verbose=verbose,
                eval_set=eval_set_,
            )

            booster_ = model_.get_booster()
            if self.feature_names is not None and booster_.feature_names is None:
                booster_.feature_names = list(self.feature_names)

            history_ = model_.evals_result() or {}
            best_iteration_: int | None = getattr(model_, "best_iteration", None)

            # Score the new estimator on the training and validation data.
            train_metrics_ = GoodnessOfFitMeter()
            train_metrics_.compute_fit_metrics(
                y_train, model_.predict(X_train), print_metrics=False
            )
            validation_metrics_: GoodnessOfFitMeter | None = None
            if X_val is not None and y_val is not None:
                validation_metrics_ = GoodnessOfFitMeter()
                validation_metrics_.compute_fit_metrics(
                    y_val, model_.predict(X_val), print_metrics=False
                )

            # Log only finite metrics. MAPE is NaN when a reference target is zero.
            if mlflow_ is not None:
                self._log_eval_history(mlflow_, history_)
                mlflow_.log_metrics(
                    {
                        f"train_{key_}": value_
                        for key_, value_ in train_metrics_.to_dict().items()
                        if isinstance(value_, float) and np.isfinite(value_)
                    }
                )
                if validation_metrics_ is not None:
                    mlflow_.log_metrics(
                        {
                            f"validation_{key_}": value_
                            for key_, value_ in validation_metrics_.to_dict().items()
                            if isinstance(value_, float) and np.isfinite(value_)
                        }
                    )
                if self.log_model:
                    self._log_fitted_model(
                        mlflow_, model_, input_example, registered_model_name,
                    )

        # Keep the new model and its MLflow run, which evaluate_feature_importance logs to.
        self.model = model_
        self.history = history_
        self._mlflow_run_id = mlflow_run_id_
        self._mlflow_tracking_uri = tracking_uri_
        return XGBoostTrainingResult(
            model=model_,
            train_metrics=train_metrics_,
            validation_metrics=validation_metrics_,
            eval_history=history_,
            mlflow_run_id=mlflow_run_id_,
            best_iteration=best_iteration_,
        )

    def save(self, path: str | Path) -> None:
        """Save the fitted estimator in XGBoost's JSON format.

        Args:
            path: Destination filename ending in ``.json``.

        Raises:
            ValueError: The filename does not end in ``.json``.
            sklearn.exceptions.NotFittedError: The estimator is not fitted.
        """
        # XGBoost picks the file format from the suffix, so require .json.
        path_ = Path(path)
        if path_.suffix != ".json":
            raise ValueError("XGBoost JSON model paths must end in '.json'.")
        self.model.save_model(path_)

    @classmethod
    def load(cls,
        path: str | Path,
        *,
        config: TabularRegressorConfig | None = None,
        mlflow_logging: bool = False,
        log_model: bool | None = None,
        feature_names: tuple[str, ...] | None = None,
    ) -> XGBoostTabularDataRegressor:
        """Load a model saved in XGBoost's JSON format.

        Args:
            path: Path to an XGBoost JSON model.
            config: Hyperparameters for later fits. Defaults to TabularRegressorConfig().
            mlflow_logging: Enable MLflow logging for later fits.
            log_model: Log the model artifact in later fits. Defaults to True.
            feature_names: Feature-column names for later fits. Defaults to the saved names.

        Returns:
            Regressor that predicts from features in the training column order.

        Raises:
            ValueError: The supplied config is invalid.
            xgboost.core.XGBoostError: XGBoost cannot read the model file.
        """
        # Load the fitted booster and keep its saved feature names for later fits.
        regressor_ = cls(
            config if config is not None else TabularRegressorConfig(),
            mlflow_logging=mlflow_logging,
            log_model=log_model,
            feature_names=feature_names,
        )
        regressor_.model.load_model(Path(path))
        saved_names_ = regressor_.model.get_booster().feature_names
        if feature_names is None and saved_names_ is not None:
            regressor_.feature_names = tuple(saved_names_)
        return regressor_

    def predict(self, X: DataframeOrNDArray) -> np.ndarray:
        """Predict target values from tabular features.

        Args:
            X: Feature matrix with shape (n_samples, n_features), in training column order.

        Returns:
            Target values in training units with shape (n_samples,) for one output
            or (n_samples, n_outputs) for multiple outputs.

        Raises:
            ValueError: X has an invalid shape or an empty axis.
            sklearn.exceptions.NotFittedError: The estimator is not fitted.
        """
        _validate_features("X", X)
        return np.asarray(self.model.predict(X))

    def evaluate_model_metrics(self,
        X: DataframeOrNDArray,
        y_true: DataframeOrNDArray,
        *,
        print_metrics: bool = True,
    ) -> GoodnessOfFitMeter:
        """Score the model's predictions on X against y_true.

        Args:
            X: Features with shape (n_samples, n_features).
            y_true: Targets with shape (n_samples,) or (n_samples, n_outputs).
            print_metrics: Print the metrics if True.

        Returns:
            Metrics as computed by ``GoodnessOfFitMeter.compute_fit_metrics``.

        Raises:
            ValueError: X has an invalid shape, or y_true does not match the predictions.
            sklearn.exceptions.NotFittedError: The estimator is not fitted.
        """
        y_pred_ = self.predict(X)
        fit_metrics_ = GoodnessOfFitMeter()
        fit_metrics_.compute_fit_metrics(y_true, y_pred_, print_metrics=print_metrics)
        return fit_metrics_

    def evaluate_feature_importance(self,
        importance_type: Literal["weight", "gain", "cover"] = "gain",
        output_folder: str | Path | None = None,
    ) -> XGBoostFeatureImportanceResult:
        """Compute and plot the feature importance of the fitted booster.

        With MLflow logging on, the figure is logged to the run of the last fit.

        Args:
            importance_type: XGBoost importance measure. gblinear supports only "weight".
            output_folder: Optional directory for the PNG and CSV files. It is
                created if missing.

        Returns:
            Per-feature scores, a table sorted by importance and optional file paths.

        Raises:
            ValueError: The fitted model provides no importance scores or uses
                a multi-output linear booster.
            xgboost.core.XGBoostError: gblinear is used with a type other than "weight".
        """
        # Reject multi-output gblinear, which returns one score per output for each feature.
        booster_ = self.model.get_booster()
        learner_ = json.loads(booster_.save_config())["learner"]
        if learner_["gradient_booster"]["name"] == "gblinear":
            model_params_ = learner_["learner_model_param"]
            if max(int(model_params_["num_target"]), int(model_params_["num_class"])) > 1:
                raise ValueError("Feature importance for multi-output gblinear is not supported.")
        features_importance_ = booster_.get_score(importance_type=importance_type)
        if not features_importance_:
            raise ValueError(
                "XGBoost returned no feature importance because the trees have no splits."
            )

        # Sort the features by importance and plot the largest at the top.
        import pandas as pd
        import matplotlib.pyplot as plt

        df_importance_ = pd.DataFrame(
            list(features_importance_.items()),
            columns=["feature", "importance"],
        ).sort_values("importance", ascending=False)

        figure_path_: Path | None = None
        csv_path_: Path | None = None
        fig_, ax_ = plt.subplots()
        try:
            df_importance_.plot.barh(x="feature", y="importance", ax=ax_)
            ax_.invert_yaxis()
            ax_.set_title("Feature Importance")
            fig_.tight_layout()

            # Log to the tracking store of the fit, even if the global tracking URI has changed.
            run_id_ = self._mlflow_run_id
            if self.mlflow_logging and run_id_ is not None:
                mlflow_ = _import_mlflow()
                mlflow_.MlflowClient(tracking_uri=self._mlflow_tracking_uri).log_figure(
                    run_id_, fig_, f"features_importance_{importance_type}.png"
                )

            # Save the figure and the table if a folder is given.
            if output_folder is not None:
                output_folder_ = Path(output_folder)
                output_folder_.mkdir(parents=True, exist_ok=True)
                figure_path_ = output_folder_ / f"features_importance_{importance_type}.png"
                csv_path_ = output_folder_ / f"features_importance_{importance_type}.csv"
                fig_.savefig(figure_path_)
                df_importance_.to_csv(csv_path_, index=False)
        finally:
            # Close the figure even when artifact saving fails.
            plt.close(fig_)

        return XGBoostFeatureImportanceResult(
            importance={key_: float(value_) for key_, value_ in features_importance_.items()},
            table=df_importance_,
            figure_path=figure_path_,
            csv_path=csv_path_,
        )

    def get_xgb_model_info(self) -> dict[str, int | float]:
        """Return the size and learned parameter count of the fitted booster.

        Returns:
            A dict with ``size_mb`` in MiB and ``n_params``. The parameter
            count is the number of leaf values for trees or the number
            of coefficients plus biases for linear boosters.

        Raises:
            TypeError: The model is neither an XGBoost regressor nor classifier.
            sklearn.exceptions.NotFittedError: The estimator is not fitted.
        """
        xgb_ = _import_xgboost()
        if not isinstance(self.model, (xgb_.XGBRegressor, xgb_.XGBClassifier)):
            raise TypeError("model must be XGBRegressor or XGBClassifier.")

        # Measure the serialized size and read the booster type.
        booster_ = self.model.get_booster()
        booster_config_ = json.loads(booster_.save_config())
        booster_type_ = booster_config_["learner"]["gradient_booster"]["name"]
        size_mb_ = len(booster_.save_raw()) / 1024**2

        # Count coefficients and biases for gblinear, leaves for tree boosters.
        if booster_type_ == "gblinear":
            dump_payload_ = json.loads(booster_.get_dump(dump_format="json")[0])
            n_params_ = len(dump_payload_["weight"]) + len(dump_payload_["bias"])
        else:
            tree_df_ = booster_.trees_to_dataframe()
            n_params_ = int((tree_df_.Feature == "Leaf").sum())
        return XGBoostModelInfo(n_params=n_params_, size_mb=size_mb_).to_dict()

    # Internal methods
    def _log_fitted_model(self,
        mlflow_: Any,
        model_: Any,
        input_example_: DataframeOrNDArray | None,
        registered_model_name_: str | None,
    ) -> None:
        """Log the fitted estimator as ``model`` with MLflow 2 or 3.

        Args:
            mlflow_: MLflow module with the active training run.
            model_: Fitted XGBoost estimator.
            input_example_: Optional example with shape (n_examples, n_features).
            registered_model_name_: Optional name for the model registry entry.
        """
        # MLflow 3 renamed the artifact_path argument to name.
        major_version_ = int(mlflow_.__version__.split(".", 1)[0])
        name_kwargs_ = {"name" if major_version_ >= 3 else "artifact_path": "model"}
        mlflow_.xgboost.log_model(
            model_,
            input_example=input_example_,
            registered_model_name=registered_model_name_,
            **name_kwargs_,
        )

    def _log_eval_history(self,
        mlflow_: Any,
        history_: dict[str, dict[str, list[float]]],
    ) -> None:
        """Log each round's evaluation metrics to the active MLflow run.

        Metric names are ``<eval set>_<metric>``, for example ``validation_1_rmse``,
        and the round index is the step.
        """
        for dataset_name_, metrics_ in history_.items():
            for metric_name_, values_ in metrics_.items():
                for index_, value_ in enumerate(values_):
                    mlflow_.log_metric(
                        f"{dataset_name_}_{metric_name_}",
                        float(value_),
                        step=index_,
                    )
