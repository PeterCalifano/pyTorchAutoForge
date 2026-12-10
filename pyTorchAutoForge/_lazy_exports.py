"""Load the public names of a package on first use.

An ``__init__.py`` that imports its modules also loads every dependency of those modules. With ``Install_lazy_exports``
the ``__init__.py`` only says which module defines each public name. The module is imported when the name is first used.
"""

import sys
from importlib import import_module
from types import ModuleType
from typing import Any


class _LazyPackage(ModuleType):
    """Package that imports its public names and submodules on first use."""

    _lazy_exports: dict[str, str]

    def __getattr__(self, name: str) -> Any:
        """Find a public name or a submodule. The type depends on the name."""
        # Read a public name from its module each time. A stored copy would be out of date after a test replaced the original.
        # Report an AttributeError as ImportError, because `from package import name` hides its message.
        if name in self._lazy_exports:
            try:
                return getattr(import_module(self._lazy_exports[name], self.__name__), name)
            except AttributeError as error_:
                raise ImportError(f"cannot import '{name}' from '{self.__name__}': {error_}") from error_

        # Import submodules too, because existing code uses `package.module` without importing the module first.
        # Pass on the error if the submodule exists but one of its dependencies is missing.
        try:
            return import_module(f".{name}", self.__name__)
        except ModuleNotFoundError as error_:
            if error_.name != f"{self.__name__}.{name}":
                raise
        raise AttributeError(f"module '{self.__name__}' has no attribute '{name}'")

    def __setattr__(self, name: str, value: object) -> None:
        """Set an attribute, but never replace a public name with the submodule of the same name."""
        # Python attaches each imported submodule to its package. Skip it here, because it would hide the class.
        is_submodule_ = isinstance(value, ModuleType) and value.__name__ == f"{self.__name__}.{name}"
        if name in self._lazy_exports and is_submodule_:
            return
        super().__setattr__(name, value)

    def __dir__(self) -> list[str]:
        """List the public names even before their modules are loaded."""
        return sorted({*super().__dir__(), *self._lazy_exports})

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickle the package by name. cloudpickle, which MLflow uses, does this only for plain modules."""
        return import_module, (self.__name__,)


def Install_lazy_exports(package_name: str, exports: dict[str, str]) -> None:
    """Make a package import its public names on first use.

    Call it in the ``__init__.py`` of the package::

        Install_lazy_exports(__name__, {"LabelsContainer": ".LabelsClasses"})

    Args:
        package_name: ``__name__`` of the package.
        exports: For each public name, the module that defines it, relative to the package.
    """
    package_ = sys.modules[package_name]

    # Store the map before changing the class, because the methods of the new class read it.
    package_.__dict__["_lazy_exports"] = exports
    package_.__class__ = _LazyPackage
