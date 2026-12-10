"""Config loading (BaseConfigClass) and runtime setup (AutoForgeInit)."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

from .BaseConfigClass import BaseConfigClass

if TYPE_CHECKING:
    from .AutoForgeInit import AutoForgeInit

__all__ = [
    "BaseConfigClass",
    "AutoForgeInit",
]

# Import AutoForgeInit on first use, because its module loads torch and matplotlib.
# The name stays bound to the class even after its submodule is imported.
Install_lazy_exports(__name__, {"AutoForgeInit": ".AutoForgeInit"})

