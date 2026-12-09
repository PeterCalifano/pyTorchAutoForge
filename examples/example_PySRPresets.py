"""Find a polynomial and a speed equation with PySR presets."""

from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from pyTorchAutoForge.extra.experimental_pysr_module import (
    Make_pysr_config,
    OptimizationHelperPySR,
    PySRFormulaFamily,
    PySRSearchBudget,
)


def Run_pysr_presets() -> None:
    """Print the selected equations and elapsed seconds for two small searches."""
    rng_ = np.random.default_rng(42)

    # Write the run directories of both searches to a temporary directory.
    with TemporaryDirectory(prefix="ptaf-pysr-") as directory_:
        # Fit y = 1.5 x0^2 - x1 + 0.5 on two dimensionless inputs.
        polynomial_features_ = rng_.uniform(-2.0, 2.0, size=(128, 2))
        polynomial_targets_ = (
            1.5 * polynomial_features_[:, 0] ** 2 - polynomial_features_[:, 1] + 0.5
        )
        polynomial_config_ = Make_pysr_config(
            PySRFormulaFamily.POLYNOMIAL, PySRSearchBudget.QUICK,
            output_directory=directory_, verbosity=0,
        )
        start_time_ = perf_counter()
        polynomial_result_ = OptimizationHelperPySR(polynomial_config_).optimize(
            polynomial_features_, polynomial_targets_,
        )
        equation_ = polynomial_result_.model.sympy()
        print(f"Polynomial ({perf_counter() - start_time_:.2f} s) = {equation_}", flush=True)

        # Fit speed in m/s from distance in m and elapsed time in s, with unitless constants.
        speed_features_ = rng_.uniform(0.5, 15.0, size=(128, 2))
        speed_targets_ = speed_features_[:, 0] / speed_features_[:, 1]
        speed_config_ = Make_pysr_config(
            PySRFormulaFamily.RATIONAL, PySRSearchBudget.QUICK,
            output_directory=directory_, verbosity=0,
            input_units=["m", "s"], output_units="m/s", dimensionless_constants_only=True,
        )
        start_time_ = perf_counter()
        speed_result_ = OptimizationHelperPySR(speed_config_).optimize(
            speed_features_, speed_targets_,
        )
        equation_ = speed_result_.model.sympy()
        print(f"Speed in m/s ({perf_counter() - start_time_:.2f} s) = {equation_}", flush=True)


if __name__ == "__main__":
    Run_pysr_presets()
