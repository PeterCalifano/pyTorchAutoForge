"""Check that each lazy package declares the same public names in ``__all__`` and its map."""

from importlib import import_module

import pytest

# Every package whose __init__.py calls Install_lazy_exports.
_LAZY_PACKAGES = (
    "pyTorchAutoForge.api.onnx",
    "pyTorchAutoForge.classical_ml",
    "pyTorchAutoForge.datasets",
    "pyTorchAutoForge.datasets.noise_models",
    "pyTorchAutoForge.evaluation",
    "pyTorchAutoForge.hparams_optim",
    "pyTorchAutoForge.model_building",
    "pyTorchAutoForge.model_building.backbones",
    "pyTorchAutoForge.model_building.factories",
    "pyTorchAutoForge.monitoring",
    "pyTorchAutoForge.optimization",
    "pyTorchAutoForge.optimization.training",
    "pyTorchAutoForge.setup",
    "pyTorchAutoForge.utils",
)


@pytest.mark.parametrize("package_name", _LAZY_PACKAGES)
def test_all_matches_the_lazy_map_and_eager_imports(package_name: str) -> None:
    # A name in __all__ comes from the lazy map or from an import in __init__.py.
    # A map entry missing from __all__ is public but undeclared.
    package_ = import_module(package_name)
    public_ = set(getattr(package_, "__all__", ()))
    lazy_ = set(vars(package_)["_lazy_exports"])
    eager_ = {name_ for name_ in public_ - lazy_ if name_ in vars(package_)}

    assert lazy_ <= public_, f"Names missing from __all__: {sorted(lazy_ - public_)}"
    assert public_ == lazy_ | eager_, f"Names in no map: {sorted(public_ - lazy_ - eager_)}"
