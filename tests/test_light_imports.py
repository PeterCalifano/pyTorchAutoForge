"""Public names load on demand. Each test runs new Python processes, because imports change the state of a process."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Stop each script if it would test another installed copy of the library.
_CHECK_ORIGIN = f"""
import sys
import pyTorchAutoForge
assert pyTorchAutoForge.__file__.startswith({str(REPO_ROOT)!r}), pyTorchAutoForge.__file__
"""


def _Run_in_new_process(code: str, *arguments: str) -> str:
    """Run the code in a new Python process that imports the library from this repository. Return what it prints."""
    command_ = [sys.executable, "-c", _CHECK_ORIGIN + code, *arguments]
    result_ = subprocess.run(command_, cwd=REPO_ROOT, capture_output=True, text=True)
    assert result_.returncode == 0, result_.stderr
    return result_.stdout


def test_evaluation_is_imported_without_the_heavy_packages() -> None:
    # Python raises ImportError for a module that is None in sys.modules, as if the package were not installed.
    _Run_in_new_process("""
for name in ("torch", "shap", "captum", "matplotlib", "seaborn", "sklearn", "pandas", "mlflow"):
    sys.modules[name] = None

from pyTorchAutoForge import evaluation
assert set(evaluation.__all__) <= set(dir(evaluation))
""")


def test_class_is_not_hidden_by_the_module_of_the_same_name() -> None:
    # Import the class from its module, its package and the top level, in this order and in the opposite one.
    imports_ = ["from pyTorchAutoForge.evaluation.ModelEvaluator import ModelEvaluator as from_module",
                "from pyTorchAutoForge.evaluation import ModelEvaluator as from_package",
                "from pyTorchAutoForge import ModelEvaluator as from_top_level"]
    for step_ in (1, -1):
        _Run_in_new_process("\n".join(imports_[::step_])
                            + "\nassert isinstance(from_module, type) and from_package is from_module is from_top_level")


def test_every_public_name_gives_an_object_of_the_library() -> None:
    _Run_in_new_process("""
from pyTorchAutoForge import evaluation

for name in evaluation.__all__:
    assert getattr(evaluation, name).__module__.startswith("pyTorchAutoForge."), name
""")
