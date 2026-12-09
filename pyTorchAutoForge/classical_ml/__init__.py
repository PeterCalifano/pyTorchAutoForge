"""Classical machine learning regressors: XGBoost for tabular data and PySR for symbolic regression.

Install the backends with the ``xgboost``, ``pysr`` or ``classical-ml`` extras. Importing this package loads none
of them; each backend is imported when a model is built.

The deprecated ``RunRegression*`` functions, ``PySymbolicRegrPolyOnlyConfig`` and ``TestPrediction`` are only
available from ``pyTorchAutoForge.classical_ml.symbolic_regression``. ``TestPrediction`` stays out of this package,
because pytest collects any imported function whose name starts with ``Test``.
"""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

if TYPE_CHECKING:
    from .symbolic_regression import (
        Make_pysr_config,
        OptimizationHelperPySR,
        PySRFitResult,
        PySRFormulaFamily,
        PySRSearchBudget,
        PySymbolicRegrConfig,
        PySymbolicRegrRationalConfig,
    )
    from .xgboost_regression import (
        GoodnessOfFitMeter,
        TabularRegressorConfig,
        XGBoostFeatureImportanceResult,
        XGBoostModelInfo,
        XGBoostTabularDataRegressor,
        XGBoostTrainingResult,
    )

__all__ = [
    "GoodnessOfFitMeter",
    "Make_pysr_config",
    "OptimizationHelperPySR",
    "PySRFitResult",
    "PySRFormulaFamily",
    "PySRSearchBudget",
    "PySymbolicRegrConfig",
    "PySymbolicRegrRationalConfig",
    "TabularRegressorConfig",
    "XGBoostFeatureImportanceResult",
    "XGBoostModelInfo",
    "XGBoostTabularDataRegressor",
    "XGBoostTrainingResult",
]

# Map each public name to its module, so the backends load only when a name is used
_SYMBOL_TO_MODULE: dict[str, str] = {
    **dict.fromkeys(
        ("Make_pysr_config", "OptimizationHelperPySR", "PySRFitResult", "PySRFormulaFamily", "PySRSearchBudget",
         "PySymbolicRegrConfig", "PySymbolicRegrRationalConfig"),
        ".symbolic_regression",
    ),
    **dict.fromkeys(
        ("GoodnessOfFitMeter", "TabularRegressorConfig", "XGBoostFeatureImportanceResult", "XGBoostModelInfo",
         "XGBoostTabularDataRegressor", "XGBoostTrainingResult"),
        ".xgboost_regression",
    ),
}
Install_lazy_exports(__name__, _SYMBOL_TO_MODULE)
