"""Public names load on demand. Each test runs new Python processes, because imports change the state of a process."""

import json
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
    result_ = subprocess.run(command_, cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result_.returncode == 0, result_.stderr
    return result_.stdout


def test_label_file_is_read_without_the_heavy_packages(tmp_path: Path) -> None:
    label_file_ = tmp_path / "000001.yaml"
    label_file_.write_text("""
geometric:
  ui32ImageSize: [1024, 768]
  dCentreOfFigure: [510.25, 380.5]
  dDistanceToObjCentre: 1250000
  dBoundBoxCoordinates: [433.0, 501.0, 145.0, 170.0]
  charBBoxCoordsOrder: xywh
auxiliary: {dPhaseAngleInDeg: 73.5}
""")

    output_ = _Run_in_new_process("""
import json
import numpy, yaml
loaded_before = set(sys.modules)
from pyTorchAutoForge.datasets import LabelsContainer, Parse_ptaf_datakeys

labels = LabelsContainer.load_from_yaml(sys.argv[1])
keys = Parse_ptaf_datakeys(["centre_of_figure", "range_to_com", "bbox_xywh", "phase_angle"])
print(json.dumps([labels.ui32_image_size, labels.get_labels(keys).tolist()]))

# Reading labels needs NumPy and PyYAML, and no other package outside the standard library.
packages = {name.split(".")[0] for name in set(sys.modules) - loaded_before} - set(sys.stdlib_module_names)
assert packages <= {"pyTorchAutoForge", "numpy", "yaml"}, packages
""", str(label_file_))

    # Read all that was printed, so that a message about a missing package also fails the test.
    assert json.loads(output_) == [[1024, 768], [510.25, 380.5, 1250000.0, 433.0, 501.0, 145.0, 170.0, 73.5]]


def test_packages_are_imported_without_the_heavy_packages() -> None:
    _Run_in_new_process("""
for name in ("torch", "torchvision", "kornia", "sklearn", "pandas", "matplotlib", "cv2", "scipy", "mlflow", "optuna", "shap", "captum",
             "xgboost", "pysr", "juliacall"):
    sys.modules[name] = None

from pyTorchAutoForge import classical_ml, datasets, evaluation, model_building, optimization, utils
for package in (classical_ml, datasets, evaluation, model_building, optimization, utils):
    assert set(package.__all__) <= set(dir(package)), package

# The regressor configs and the PySR presets are plain dataclasses, so they need no backend
classical_ml.TabularRegressorConfig()
classical_ml.Make_pysr_config(classical_ml.PySRFormulaFamily.POLYNOMIAL, classical_ml.PySRSearchBudget.QUICK)

# Python raises ImportError for a module that is None in sys.modules, as if it were not installed. The error names it.
try:
    datasets.DataloaderIndex
except ImportError as error:
    assert "torch" in str(error), error
else:
    raise AssertionError("DataloaderIndex needs torch")
""")


def test_package_gives_its_modules_and_builders_without_further_imports() -> None:
    # Existing code uses modules through their package, and builds a backbone from its configuration alone.
    _Run_in_new_process("""
import pickle
from pyTorchAutoForge import datasets, model_building

assert model_building.backbones.efficient_net.__name__ == "pyTorchAutoForge.model_building.backbones.efficient_net"
assert model_building.factories.block_factories.__name__ == "pyTorchAutoForge.model_building.factories.block_factories"
assert datasets.noise_models.NoiseErrorsAugs.__name__ == "pyTorchAutoForge.datasets.noise_models.NoiseErrorsAugs"
assert pickle.loads(pickle.dumps(datasets)) is datasets
""")
    _Run_in_new_process("""
import torch
from pyTorchAutoForge.model_building import BackboneConfig, BackboneFactory, EfficientNetConfig

config = EfficientNetConfig(device="cpu", input_resolution=(64, 64), feature_tapping_output_resolution_channels=None)
model = BackboneFactory(BackboneConfig(feature_extractor_cfg=config)).eval()
assert type(model[0]).__name__ == "EfficientNetBackbone"
assert model(torch.zeros(2, 3, 64, 64)).shape[0] == 2
""")


def test_explicit_cpu_setup_does_not_query_cuda(tmp_path: Path) -> None:
    """Build the training and evaluation inputs without probing the GPU driver."""
    _Run_in_new_process("""
from unittest.mock import patch
import torch

# A CUDA probe can initialize the driver before the loader workers start.
with patch("torch.cuda.is_available", side_effect=AssertionError("unexpected CUDA probe")):
    from pyTorchAutoForge.optimization import ModelTrainingManagerConfig, TaskType
    from pyTorchAutoForge.evaluation import ModelEvaluator, ResultsPlotterConfig, ResultsPlotterHelper
    from pyTorchAutoForge.model_building import EfficientNetConfig

    training = ModelTrainingManagerConfig(tasktype=TaskType.REGRESSION, device="cpu",
                                          epochs=1, mlflow_logging=False)
    backbone = EfficientNetConfig(device="cpu", input_resolution=(64, 64),
                                  feature_tapping_output_resolution_channels=None)
    plotter = ResultsPlotterHelper(config=ResultsPlotterConfig(output_folder=sys.argv[1]))
    loader = torch.utils.data.DataLoader([(torch.tensor([2.0]), torch.tensor([2.0]))])
    evaluator = ModelEvaluator(torch.nn.Identity(), None, loader, plotter, device="cpu")
    assert training.device == backbone.device == evaluator.device == "cpu"
""", str(tmp_path / "plots"))


def test_class_is_not_hidden_by_the_module_of_the_same_name() -> None:
    # List the modules that load others of this list last, so that each class is really imported for the first time.
    paths_ = ("datasets.DataloaderIndex", "datasets.AugmentationsManager",
              "model_building.ModelAutoBuilder", "model_building.ModelAssembler", "optimization.ModelTrainingManager",
              "evaluation.ModelEvaluator")

    # Import each class from its module, its package and the top level, in this order and in the opposite one.
    for step_ in (1, -1):
        code_ = ""
        for path_ in paths_:
            package_, name_ = path_.split(".")
            imports_ = [f"from pyTorchAutoForge.{path_} import {name_} as from_module",
                        f"from pyTorchAutoForge.{package_} import {name_} as from_package",
                        f"from pyTorchAutoForge import {name_} as from_top_level"]
            code_ += "\n".join(imports_[::step_])
            code_ += f"\nassert isinstance(from_module, type) and from_package is from_module is from_top_level, {name_!r}\n"
        _Run_in_new_process(code_)


def test_threads_can_load_different_names_at_the_same_time() -> None:
    # Each name starts the import of torch. If one module asks for a submodule of torch first, torch is loaded incompletely.
    _Run_in_new_process("""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from pyTorchAutoForge import datasets, model_building, utils

names = [(datasets, "DataloaderIndex"), (datasets, "ImagesLabelsCachedDataset"), (datasets, "AugmentationsManager"),
         (model_building, "ConvolutionalBlock2d"), (model_building, "Conv2dAdapterConfig"), (utils, "GetDeviceMulti")]
barrier = Barrier(len(names))

def load(package, name):
    barrier.wait()
    return getattr(package, name)

with ThreadPoolExecutor(len(names)) as pool:
    assert all(callable(export) for export in pool.map(load, *zip(*names)))
""")


def test_every_public_name_gives_an_object_of_the_library() -> None:
    _Run_in_new_process("""
from pyTorchAutoForge import classical_ml, datasets, evaluation, model_building, optimization, utils

for package in (classical_ml, datasets, evaluation, model_building, optimization, utils):
    for name in package.__all__:
        assert getattr(package, name).__module__.startswith("pyTorchAutoForge."), name
""")


def test_weight_round_trip_does_not_load_the_training_loop(tmp_path: Path) -> None:
    """Load a model for inference where training is unavailable."""
    output_ = _Run_in_new_process("""
import torch
from pyTorchAutoForge.api.torch import SaveModel, LoadModel

# A CPU inference process should have no reason to construct the trainer.
model = torch.nn.Linear(1, 1, bias=False)
with torch.no_grad():
    model.weight.fill_(3.)
path = SaveModel(model, sys.argv[1])
restored = LoadModel(torch.nn.Linear(1, 1, bias=False), path)
print(restored(torch.tensor([[2.]])).item())
for module in ("engine", "training_plan", "run_observers"):
    assert "pyTorchAutoForge.optimization.training." + module not in sys.modules, module
""", str(tmp_path / "inference.pth"))
    assert output_.strip() == "6.0"
