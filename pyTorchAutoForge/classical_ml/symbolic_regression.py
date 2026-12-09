"""PySR symbolic regression helpers.

PySR is imported only to build, load or type-check a model. The config classes
and the deprecated functions therefore import without PySR or Julia.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
import sys
from typing import Any, TypeAlias, TYPE_CHECKING
import warnings

import numpy as np

from pyTorchAutoForge.setup import BaseConfigClass

if TYPE_CHECKING:
    from torch import Tensor

    ArrayLike: TypeAlias = np.ndarray | Tensor
else:
    ArrayLike: TypeAlias = Any

_ARITHMETIC_OPERATORS: tuple[str, ...] = ("+", "-", "*", "/")


def _import_pysr_regressor() -> Any:
    """Import ``PySRRegressor``, or raise an ImportError that names the install extras."""
    try:
        from pysr import PySRRegressor
    except ImportError as import_error_:
        raise ImportError(
            "PySR support requires the optional dependency 'pysr'. "
            "Install pyTorchAutoForge with extra '[pysr]' or '[classical-ml]'."
        ) from import_error_

    return PySRRegressor


def _to_numpy(data_: ArrayLike) -> np.ndarray:
    """Convert a tensor or array-like input to ``np.ndarray`` without copying NumPy input."""
    if hasattr(data_, "detach") and callable(data_.detach):
        return np.asarray(data_.detach().cpu().numpy())
    return np.asarray(data_)


def _validate_regression_data(input_data_: np.ndarray, output_data_: np.ndarray) -> None:
    """Check the array dimensions and that both arrays have the same nonzero sample count.

    Raises:
        ValueError: An array has the wrong number of dimensions, there are no
            samples, or the sample counts differ.
    """
    if input_data_.ndim != 2:
        raise ValueError(
            f"input_data must be a 2D feature matrix. Got shape {input_data_.shape}."
        )
    if output_data_.ndim not in (1, 2):
        raise ValueError(
            f"output_data must be a 1D or 2D target array. Got shape {output_data_.shape}."
        )
    if input_data_.shape[0] == 0:
        raise ValueError("input_data must contain at least one sample.")
    if input_data_.shape[0] != output_data_.shape[0]:
        raise ValueError(
            "input_data and output_data sample counts differ: "
            f"{input_data_.shape[0]} != {output_data_.shape[0]}."
        )


@dataclass
class PySymbolicRegrConfig(BaseConfigClass):
    """Hold the settings of a PySR symbolic regression search.

    ``to_pysr_kwargs`` passes most fields to ``PySRRegressor`` unchanged.

    Units are DynamicQuantities expressions such as ``"m"``, ``"s"`` and
    ``"m/s^2"``. Use ``"1"`` for dimensionless counts such as pixels. For
    calibrated pixel distances, convert the values to a supported unit first.
    To use a custom symbol with a known scale, register it with DynamicQuantities
    ``@register_unit`` in the Julia session that will run PySR.

    Attributes:
        checkpoint_path: Optional run directory containing a saved PySR model.
        update_save_settings: Apply this config's search settings to the model
            loaded from checkpoint_path. If False, the loaded model keeps its own.
        warm_start: Continue the previous search on later fits when True.
        batching: Use batches when True. None enables batching above 1000 samples.
        output_directory: Optional parent directory for new PySR run directories.
        timeout_in_seconds: Optional PySR search time limit in seconds.
        input_units: Unit strings in feature-column order, one per feature.
        output_units: One unit string for a single target, or a list in target-column order.
        dimensional_constraint_penalty: Additive loss penalty for a dimensionally
            inconsistent expression. None uses the PySR default.
        dimensionless_constants_only: Restrict fitted constants to dimensionless
            values when using units.

    Example:
        >>> config_ = PySymbolicRegrConfig(niterations=1, populations=1)
        >>> kwargs_ = config_.to_pysr_kwargs()
        >>> kwargs_["niterations"], kwargs_["populations"]
        (1, 1)
    """

    checkpoint_path: str | Path | None = None
    update_save_settings: bool = False
    warm_start: bool = True
    maxsize: int = 35
    niterations: int = 20000
    population_size: int = 75
    populations: int = 3 * 28
    annealing: bool = True
    parsimony: float = 0.0
    optimize_probability: float = 0.15
    optimizer_iterations: int = 10
    warmup_maxsize_by: int | float = 0
    model_selection: str = "best"
    elementwise_loss: str = "loss(prediction, target) = (prediction - target)^2"
    batching: bool | None = None
    batch_size: int = 100
    select_k_features: int | None = None
    binary_operators: list[str] = field(
        default_factory=lambda: ["+", "*", "/", "-", "^"]
    )
    unary_operators: list[str] = field(
        default_factory=lambda: ["cos", "exp", "sqrt", "log", "abs"]
    )
    constraints: dict[str, tuple[int, int] | list[int] | int] = field(
        default_factory=lambda: {
            "^": (-1, 20),
            "log": 20,
            "sqrt": 20,
            "cos": 20,
            "exp": 20,
            "abs": 30,
        }
    )
    nested_constraints: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            "cos": {"cos": 0, "exp": 1},
            "exp": {"cos": 1, "exp": 0},
            "abs": {"abs": 0},
            "sqrt": {"sqrt": 0, "log": 1, "cos": 1},
            "log": {"log": 1, "exp": 0},
        }
    )
    complexity_of_operators: dict[str, int] = field(
        default_factory=lambda: {"cos": 1}
    )
    extra_sympy_mappings: dict[str, Any] = field(default_factory=dict)
    denoise: bool = False
    turbo: bool = False
    verbosity: int = 1
    output_directory: str | None = None
    timeout_in_seconds: float | None = None
    input_units: list[str] | None = None
    output_units: str | list[str] | None = None
    dimensional_constraint_penalty: float | None = None
    dimensionless_constants_only: bool = False

    # Public API
    def validate(self) -> None:
        """Check the search parameter bounds.

        Raises:
            ValueError: A size, count or iteration number is not positive.
        """
        if self.maxsize <= 0:
            raise ValueError("maxsize must be positive.")
        if self.niterations <= 0:
            raise ValueError("niterations must be positive.")
        if self.population_size <= 0:
            raise ValueError("population_size must be positive.")
        if self.populations <= 0:
            raise ValueError("populations must be positive.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if self.select_k_features is not None and self.select_k_features <= 0:
            raise ValueError("select_k_features must be positive when provided.")

    def to_pysr_kwargs(self, *, include_unset: bool = False) -> dict[str, Any]:
        """Convert the config to ``PySRRegressor`` keyword arguments.

        Args:
            include_unset: Include None values and empty dicts, so that setting
                them on a model clears its old settings.

        Returns:
            Every field except checkpoint_path, update_save_settings and the
            units, which ``OptimizationHelperPySR`` handles at fit time. Without
            include_unset, None values and empty dicts are left out so that
            PySR uses its defaults.

        Raises:
            ValueError: A search parameter is outside its supported bounds.
        """
        self.validate()
        excluded_fields_ = {
            "checkpoint_path", "update_save_settings", "input_units", "output_units",
        }

        # Leave out unset options so that a new model uses the PySR defaults.
        return {
            key_: value_
            for key_, value_ in asdict(self).items()
            if key_ not in excluded_fields_
            and (
                include_unset
                or (value_ is not None and not (isinstance(value_, dict) and not value_))
            )
        }


class PySRFormulaFamily(Enum):
    """Select the operators and constraints for a symbolic search.

    Attributes:
        POLYNOMIAL: + - * with square and cube.
        RATIONAL: + - * / with no division inside a division.
        POWER_LAW: + - * / ^ where each exponent is a single constant or variable.
        TRIGONOMETRIC: + - * / with sin, cos and atan, none inside another of them.
        EXPONENTIAL: + - * / with exp and log, neither nested in itself.
        GENERAL: The operators and constraints of PySymbolicRegrConfig.
    """

    POLYNOMIAL = "polynomial"
    RATIONAL = "rational"
    POWER_LAW = "power_law"
    TRIGONOMETRIC = "trigonometric"
    EXPONENTIAL = "exponential"
    GENERAL = "general"


class PySRSearchBudget(Enum):
    """Select the iteration, population and time limits for a search.

    Attributes:
        QUICK: 50 iterations, 15 populations of 30, 120 s limit.
        STANDARD: 500 iterations, 30 populations of 50, 1800 s limit.
        THOROUGH: 20000 iterations, 84 populations of 75, no time limit.
    """

    QUICK = "quick"
    STANDARD = "standard"
    THOROUGH = "thorough"


def _Make_rational_nested_constraints() -> dict[str, dict[str, int]]:
    """Return a new nested constraint that forbids division inside division."""
    return {"/": {"/": 0}}


def Make_pysr_config(family: PySRFormulaFamily,
    budget: PySRSearchBudget = PySRSearchBudget.STANDARD,
    robust_loss: bool = False,
    **overrides: Any,
) -> PySymbolicRegrConfig:
    """Create a PySR config for a formula family and a search budget.

    Args:
        family: Operator family and nesting constraints.
        budget: Iteration, population and timeout preset. Timeouts use seconds.
        robust_loss: Mix squared error (85%) and absolute error (15%) when True.
            Otherwise use squared error.
        **overrides: Named PySymbolicRegrConfig fields to apply after the preset.

    Returns:
        New config. Fields that neither the preset nor the overrides set keep
        the PySymbolicRegrConfig defaults.

    Raises:
        TypeError: An override names an unknown config field.

    Example:
        >>> config_ = Make_pysr_config(PySRFormulaFamily.POLYNOMIAL, PySRSearchBudget.QUICK)
        >>> config_.to_pysr_kwargs()["niterations"]
        50
    """
    # Set the iteration, population and time limits for the chosen budget.
    budgets_: dict[PySRSearchBudget, tuple[int, int, int, float | None]] = {
        PySRSearchBudget.QUICK: (50, 15, 30, 120),
        PySRSearchBudget.STANDARD: (500, 30, 50, 1800),
        PySRSearchBudget.THOROUGH: (20000, 84, 75, None),
    }
    niterations_, populations_, population_size_, timeout_in_seconds_ = budgets_[budget]
    settings_: dict[str, Any] = {
        "niterations": niterations_,
        "populations": populations_,
        "population_size": population_size_,
        "timeout_in_seconds": timeout_in_seconds_,
    }

    # Start the other families from + - * / with no constraints, then add their own settings.
    if family is not PySRFormulaFamily.GENERAL:
        arithmetic_ = list(_ARITHMETIC_OPERATORS)
        trig_ = ["sin", "cos", "atan"]
        family_settings_: dict[PySRFormulaFamily, dict[str, Any]] = {
            PySRFormulaFamily.POLYNOMIAL: {
                "binary_operators": arithmetic_[:3],
                "unary_operators": ["square", "cube"],
            },
            PySRFormulaFamily.RATIONAL: {"nested_constraints": _Make_rational_nested_constraints()},
            PySRFormulaFamily.POWER_LAW: {
                "binary_operators": arithmetic_ + ["^"],
                "constraints": {"^": (-1, 1)},
            },
            PySRFormulaFamily.TRIGONOMETRIC: {
                "unary_operators": trig_,
                "nested_constraints": {outer_: dict.fromkeys(trig_, 0) for outer_ in trig_},
            },
            PySRFormulaFamily.EXPONENTIAL: {
                "unary_operators": ["exp", "log"],
                "nested_constraints": {"exp": {"exp": 0}, "log": {"log": 0}},
            },
        }
        settings_.update(
            binary_operators=arithmetic_, unary_operators=[], constraints={},
            nested_constraints={}, complexity_of_operators={},
        )
        settings_.update(family_settings_[family])

    # Select the optional mixed loss and apply caller overrides last.
    if robust_loss:
        settings_["elementwise_loss"] = (
            "loss(prediction, target) = "
            "0.85 * (prediction - target)^2 + 0.15 * abs(prediction - target)"
        )
    settings_.update(overrides)
    return PySymbolicRegrConfig(**settings_)


@dataclass
class PySymbolicRegrRationalConfig(PySymbolicRegrConfig):
    """Settings for a long search over rational formulas.

    Formulas use + - * / with no division inside a division. The search runs
    20000 iterations, as ``PySRSearchBudget.THOROUGH`` does, but over 35
    populations of 100 instead of 84 of 75. It has no time limit.
    """

    maxsize: int = 50
    niterations: int = 20000
    population_size: int = 100
    populations: int = 35
    binary_operators: list[str] = field(
        default_factory=lambda: list(_ARITHMETIC_OPERATORS)
    )
    unary_operators: list[str] = field(default_factory=list)
    constraints: dict[str, tuple[int, int] | list[int] | int] = field(default_factory=dict)
    nested_constraints: dict[str, dict[str, int]] = field(
        default_factory=_Make_rational_nested_constraints,
    )
    complexity_of_operators: dict[str, int] = field(default_factory=dict)
    parsimony: float = 0.0
    optimize_probability: float = 0.2
    optimizer_iterations: int = 20


@dataclass
class PySymbolicRegrPolyOnlyConfig(PySymbolicRegrRationalConfig):
    """Deprecated name of :class:`PySymbolicRegrRationalConfig`."""

    def __post_init__(self) -> None:
        """Warn that this name is deprecated."""
        # The old name promised polynomials, but the search also divides.
        # stacklevel 3 skips __post_init__ and __init__ to point at the caller.
        warnings.warn(
            "PySymbolicRegrPolyOnlyConfig is deprecated. Use PySymbolicRegrRationalConfig "
            "or Make_pysr_config with PySRFormulaFamily.RATIONAL.",
            DeprecationWarning,
            stacklevel=3,
        )


@dataclass
class PySRFitResult:
    """Fitted PySR model with the data shapes and run directories.

    Attributes:
        model: Fitted PySR regressor.
        input_shape: Feature shape (n, n_features).
        output_shape: Target shape (n,) or (n, n_outputs).
        checkpoint_path: Checkpoint run directory from the config, or None.
        run_directory: Directory where PySR saved this fit. Pass it as
            ``checkpoint_path`` in a new config to reload the model.
    """

    model: Any
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    checkpoint_path: Path | None = None
    run_directory: Path | None = None


class OptimizationHelperPySR:
    """
    Build or load a PySR model and fit it.

    PySR is imported only to build, load or type-check a model.
    """

    # Public API
    def __init__(self,
        config: PySymbolicRegrConfig,
        model: Any | None = None,
        input_data: ArrayLike | None = None,
        output_data: ArrayLike | None = None,
    ) -> None:
        """Create the helper and build or load a model if none is given.

        Args:
            config: Search settings.
            model: Existing PySR model. If None, the helper loads
                config.checkpoint_path or builds a new model from the config.
            input_data: Features with shape (n, n_features) for ``optimize``.
            output_data: Targets with shape (n,) or (n, n_outputs) for ``optimize``.

        Raises:
            ValueError: Both arrays are given and their shapes are invalid or do not match.
            ImportError: No model is given and PySR is not installed.
        """
        self.config = config
        self.model = model
        self._checkpoint_path = (
            Path(config.checkpoint_path) if config.checkpoint_path is not None else None
        )
        # Store the data as NumPy arrays. NumPy input is stored without a copy.
        self.input_data = _to_numpy(input_data) if input_data is not None else None
        self.output_data = _to_numpy(output_data) if output_data is not None else None

        # Check the shapes only if both arrays are given. optimize rejects a single array.
        if self.input_data is not None and self.output_data is not None:
            _validate_regression_data(self.input_data, self.output_data)

        # Keep a model given by the caller. Otherwise load or build one.
        if self.model is not None:
            return

        self.model = self._build_or_load_model()

    def optimize(self,
        input_data: ArrayLike | None = None,
        output_data: ArrayLike | None = None,
    ) -> PySRFitResult:
        """Fit the model on a pair of features and targets.

        With ``warm_start=True``, PySR continues its previous search on the next
        fit. Use ``warm_start=False`` for an independent search on new data.
        Configured units apply in column order and override checkpoint units.
        If units are omitted, a model loaded from a checkpoint keeps its fitted
        units. Supply units for every input column if the checkpoint records
        units only for selected features. If ``config.batching`` is None, PySR
        uses batches for more than 1000 samples.

        Args:
            input_data: New features with shape (n, n_features), or None to
                reuse the stored features.
            output_data: New targets with shape (n,) or (n, n_outputs), or None
                to reuse the stored targets. Give both arguments or neither.

        Returns:
            Fitted model, input and output shapes, and the run directory.

        Raises:
            ValueError: Data is missing, unpaired, or has incompatible shapes or unit counts.
            TypeError: The model is not a PySR regressor.
        """
        # Check the new pair before it replaces the stored data.
        if (input_data is None) != (output_data is None):
            raise ValueError("input_data and output_data must be provided together.")
        input_data_ = _to_numpy(input_data) if input_data is not None else self.input_data
        output_data_ = _to_numpy(output_data) if output_data is not None else self.output_data
        if input_data_ is None or output_data_ is None:
            raise ValueError("input_data and output_data must be provided before optimize.")
        _validate_regression_data(input_data_, output_data_)

        # Reuse a loaded model's fitted units, because PySR fit clears units it is not given.
        input_units_ = self.config.input_units
        output_units_ = self.config.output_units
        if self._checkpoint_path is not None:
            if input_units_ is None:
                input_units_ = getattr(self.model, "X_units_", None)
            if output_units_ is None:
                output_units_ = getattr(self.model, "y_units_", None)

        # Require one unit per feature column and one per target column.
        unit_kwargs_: dict[str, str | list[str]] = {}
        if input_units_ is not None:
            n_features_ = input_data_.shape[1]
            if len(input_units_) != n_features_:
                raise ValueError(
                    f"input_units must contain one unit per feature. "
                    f"Expected {n_features_}, got {len(input_units_)}."
                )
            unit_kwargs_["X_units"] = input_units_

        if output_units_ is not None:
            n_outputs_ = 1 if output_data_.ndim == 1 else output_data_.shape[1]
            n_output_units_ = 1 if isinstance(output_units_, str) else len(output_units_)
            if n_output_units_ != n_outputs_:
                raise ValueError(
                    f"output_units must contain one unit per target. "
                    f"Expected {n_outputs_}, got {n_output_units_}."
                )
            unit_kwargs_["y_units"] = output_units_

        # Check the model type before changing its settings.
        PySRRegressor_ = _import_pysr_regressor()
        if not isinstance(self.model, PySRRegressor_):
            raise TypeError("model must be a PySRRegressor instance.")

        # Choose automatic batching from the current data size.
        batching_ = self.config.batching
        if batching_ is None:
            batching_ = input_data_.shape[0] > 1000
        self.model.set_params(batching=batching_)
        self.model.fit(input_data_, output_data_, **unit_kwargs_)

        # Store the data only after the fit succeeds.
        self.input_data = input_data_
        self.output_data = output_data_
        return PySRFitResult(
            model=self.model,
            input_shape=input_data_.shape,
            output_shape=output_data_.shape,
            checkpoint_path=self._checkpoint_path,
            run_directory=Path(self.model.output_directory_) / self.model.run_id_,
        )

    def update_model_settings(self,
        config: PySymbolicRegrConfig | None = None,
        model: Any | None = None,
    ) -> Any:
        """Set a config's search settings on a model and use the config for later fits.

        Set ``warm_start=False`` when switching to an incompatible operator set
        after fitting. None values and empty dicts in the config clear the
        model's previous settings.

        Args:
            config: New settings. Defaults to the helper's current config.
            model: Model to update. Defaults to the helper's model.

        Returns:
            The model with updated settings.

        Raises:
            ValueError: The config or model is missing, or a setting is invalid.
        """
        target_config_ = config if config is not None else self.config
        target_model_ = model if model is not None else self.model
        if target_config_ is None:
            raise ValueError("config must be provided.")
        if target_model_ is None:
            raise ValueError("model must be provided.")

        # Include None values and empty dicts so that they clear the old settings.
        for key_, value_ in target_config_.to_pysr_kwargs(include_unset=True).items():
            setattr(target_model_, key_, value_)

        self.config = target_config_
        return target_model_

    # Internal methods
    def _build_or_load_model(self) -> Any:
        """Load the model from config.checkpoint_path, or build one from the config.

        A loaded model gets the config's search settings only if
        update_save_settings is True.
        """
        PySRRegressor_ = _import_pysr_regressor()
        if self._checkpoint_path is not None:
            model_ = PySRRegressor_.from_file(run_directory=str(self._checkpoint_path))
            if self.config.update_save_settings:
                self.update_model_settings(config=self.config, model=model_)
            return model_

        return PySRRegressor_(**self.config.to_pysr_kwargs())


def _run_with_config(*, input_data: ArrayLike,
    output_data: ArrayLike,
    config: PySymbolicRegrConfig,
    checkpoint_path: str | Path | None,
    update_save_settings: bool = False,
) -> Any:
    """Fit the data with OptimizationHelperPySR for the deprecated functions.

    Returns:
        Fitted PySR regressor.
    """
    # Apply the legacy checkpoint arguments to a copy, not to the caller's config.
    if checkpoint_path is not None or update_save_settings:
        checkpoint_path_ = config.checkpoint_path if checkpoint_path is None else checkpoint_path
        config = replace(
            config,
            checkpoint_path=checkpoint_path_,
            update_save_settings=update_save_settings or config.update_save_settings,
        )

    # Fit the data with the helper.
    helper_ = OptimizationHelperPySR(
        config=config,
        input_data=input_data,
        output_data=output_data,
    )
    return helper_.optimize().model


def RunRegression(input_data: np.ndarray,
    output_data: np.ndarray,
    checkpoint_path: str | Path | None = None,
    update_save_settings: bool = False,
    *,
    config: PySymbolicRegrConfig | None = None,
    budget: PySRSearchBudget = PySRSearchBudget.STANDARD,
) -> Any:
    """Fit a PySR model with the general preset. Deprecated.

    Without a config, the search uses the mixed loss of ``robust_loss=True``
    and a parsimony of 1e-6.

    Args:
        input_data: Features with shape (n, n_features).
        output_data: Targets with shape (n,) or (n, n_outputs).
        checkpoint_path: Optional run directory. Overrides the config path if supplied.
        update_save_settings: Apply settings to a loaded model if True. The config
            can also enable this option.
        config: Optional complete search settings. If given, budget is ignored.
        budget: Search budget for the default general preset.

    Returns:
        Fitted PySR regressor.

    Raises:
        ValueError: Feature and target shapes or search settings are invalid.
    """
    # Point callers to OptimizationHelperPySR for new code.
    warnings.warn(
        "RunRegression is deprecated. Use PySymbolicRegrConfig and "
        "OptimizationHelperPySR.optimize instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Use the caller's config, or the general preset with the mixed loss and a small parsimony.
    config_ = config if config is not None else Make_pysr_config(
        PySRFormulaFamily.GENERAL,
        budget,
        robust_loss=True,
        parsimony=0.000001,
    )
    return _run_with_config(
        input_data=input_data,
        output_data=output_data,
        config=config_,
        checkpoint_path=checkpoint_path,
        update_save_settings=update_save_settings,
    )


def RunRegressionPolyOnly(input_data: np.ndarray,
    output_data: np.ndarray,
    checkpoint_path: str | Path | None = None,
    *,
    config: PySymbolicRegrConfig | None = None,
    budget: PySRSearchBudget = PySRSearchBudget.STANDARD,
) -> Any:
    """Fit a PySR model with the rational preset. Deprecated.

    Args:
        input_data: Features with shape (n, n_features).
        output_data: Targets with shape (n,) or (n, n_outputs).
        checkpoint_path: Optional run directory. Overrides the config path if supplied.
        config: Optional complete search settings. If given, budget is ignored.
        budget: Search budget for the default rational preset.

    Returns:
        Fitted PySR regressor.

    Raises:
        ValueError: Feature and target shapes or search settings are invalid.
    """
    # Point callers to Make_pysr_config and OptimizationHelperPySR for new code.
    warnings.warn(
        "RunRegressionPolyOnly is deprecated. Use Make_pysr_config with "
        "PySRFormulaFamily.RATIONAL and OptimizationHelperPySR.optimize.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Use the caller's config, or the rational preset.
    config_ = config if config is not None else Make_pysr_config(PySRFormulaFamily.RATIONAL, budget)
    return _run_with_config(
        input_data=input_data,
        output_data=output_data,
        config=config_,
        checkpoint_path=checkpoint_path,
    )


def RunRegressionPCApreProc(input_data: np.ndarray,
    output_data: np.ndarray,
    checkpoint_path: str | Path | None = None,
    *,
    config: PySymbolicRegrConfig | None = None,
    budget: PySRSearchBudget = PySRSearchBudget.STANDARD,
) -> Any:
    """Fit a PySR model with the trigonometric preset on PCA features. Deprecated.

    The function does not apply PCA. Pass features that are already projected.

    Args:
        input_data: PCA features with shape (n, n_components).
        output_data: Targets with shape (n,) or (n, n_outputs).
        checkpoint_path: Optional run directory. Overrides the config path if supplied.
        config: Optional complete search settings. If given, budget is ignored.
        budget: Search budget for the default trigonometric preset.

    Returns:
        Fitted PySR regressor.

    Raises:
        ValueError: Feature and target shapes or search settings are invalid.
    """
    # Point callers to OptimizationHelperPySR for new code.
    warnings.warn(
        "RunRegressionPCApreProc is deprecated. Apply PCA outside PTAF, then use "
        "OptimizationHelperPySR.optimize.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Use the caller's config, or the trigonometric preset with this function's loss and limits.
    config_ = config if config is not None else Make_pysr_config(
        PySRFormulaFamily.TRIGONOMETRIC,
        budget,
        maxsize=25,
        elementwise_loss=(
            "loss(prediction, target) = "
            "0.75 * (prediction - target)^2 + 0.25 * abs(prediction - target)"
        ),
        parsimony=1.0,
        optimize_probability=0.5,
        optimizer_iterations=20,
    )
    return _run_with_config(
        input_data=input_data,
        output_data=output_data,
        config=config_,
        checkpoint_path=checkpoint_path,
    )


def TestPrediction(model: Any,
    input_vector: ArrayLike,
    reference_output: ArrayLike,
) -> np.ndarray:
    """Return per-sample absolute prediction errors in target units.

    Args:
        model: Fitted PySR regressor or Torch module.
        input_vector: Features with shape (n, n_features). Use a tensor for Torch.
        reference_output: Reference targets with shape (n,), (n, 1) or (n, n_outputs).

    Returns:
        Absolute errors with shape (n,) for single output or (n, n_outputs).
        Integer operands are promoted to floating point before subtraction.

    Raises:
        TypeError: The model type is unsupported or Torch inputs are not tensors.
        ValueError: Prediction and reference shapes are incompatible.
    """
    # Look up torch in sys.modules instead of importing it. A torch model means torch is loaded.
    torch_ = sys.modules.get("torch")
    if torch_ is not None and isinstance(model, torch_.nn.Module):
        if not isinstance(input_vector, torch_.Tensor):
            raise TypeError("input_vector must be a torch.Tensor for torch.nn.Module.")

        # Evaluate without autograd and restore every module's mode afterwards.
        training_modes_ = [(module_, module_.training) for module_ in model.modules()]
        try:
            model.eval()
            with torch_.inference_mode():
                predictions_ = _to_numpy(model(input_vector))
        finally:
            for module_, training_ in training_modes_:
                module_.training = training_
    else:
        # Otherwise require a PySR model.
        try:
            PySRRegressor_ = _import_pysr_regressor()
        except ImportError:
            PySRRegressor_ = None
        if PySRRegressor_ is None or not isinstance(model, PySRRegressor_):
            raise TypeError("model must be a PySRRegressor or torch.nn.Module instance.")
        predictions_ = np.asarray(model.predict(_to_numpy(input_vector)))

    # Flatten (n, 1) columns, then require equal shapes so that the subtraction cannot broadcast.
    reference_output_ = _to_numpy(reference_output)
    if predictions_.ndim == 2 and predictions_.shape[1] == 1:
        predictions_ = predictions_[:, 0]
    if reference_output_.ndim == 2 and reference_output_.shape[1] == 1:
        reference_output_ = reference_output_[:, 0]
    if reference_output_.ndim not in (1, 2) or predictions_.shape != reference_output_.shape:
        raise ValueError(
            f"Prediction shape {predictions_.shape} is incompatible with reference shape "
            f"{reference_output_.shape}. Expected matching 1D or 2D arrays."
        )
    # Convert integer operands to float, because unsigned subtraction wraps around.
    if np.issubdtype(predictions_.dtype, np.integer):
        predictions_ = predictions_.astype(float)
    if np.issubdtype(reference_output_.dtype, np.integer):
        reference_output_ = reference_output_.astype(float)
    error_: np.ndarray = np.abs(predictions_ - reference_output_)
    return error_


class sklearnModelManager:
    """Deprecated placeholder for the removed sklearn model manager."""

    # Public API
    def __init__(self) -> None:
        """Warn that the class is deprecated."""
        warnings.warn(
            "sklearnModelManager is deprecated and remains only as a compatibility shell.",
            DeprecationWarning,
            stacklevel=2,
        )

    def load_model_checkpoint(self) -> None:
        """Raise NotImplementedError, because checkpoint loading was removed."""
        raise NotImplementedError("sklearnModelManager.load_model_checkpoint was removed.")

    def optimize_model(self) -> None:
        """Raise NotImplementedError, because optimization was removed."""
        raise NotImplementedError("sklearnModelManager.optimize_model was removed.")
