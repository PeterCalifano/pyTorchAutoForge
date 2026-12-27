"""Assemble a sequence of modules with stable names for training and export."""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import nn


class ModelAssembler(nn.Sequential):
    """Run modules in order and name each one by its class and position.

    Args:
        device: Move all parameters and buffers to this device after registration.
            Leave it unset to preserve their current devices. PyTorch also passes
            a named sequence here when slicing an existing assembly.
        *modules: Executable modules. Each receives the preceding module's output.

    Raises:
        TypeError: If a module has no ``forward``, or a named sequence and positional
            modules are both supplied.

    Example:
        >>> model_ = ModelAssembler("cpu", nn.ReLU(), nn.Sigmoid())
        >>> model_.get_submodule("ReLU_0")(torch.tensor([-1., 1.]))
        tensor([0., 1.])
        >>> model_(torch.tensor([-1.])).item()
        0.5
    """

    def __init__(
        self,
        device: torch.device | str | OrderedDict[str, nn.Module] | None = None,
        *modules: nn.Module,
    ) -> None:
        # Keep the original module names when nn.Sequential constructs a slice.
        if isinstance(device, OrderedDict):
            if modules:
                raise TypeError("Pass a named sequence or positional modules separately.")
            named_ = device
            device = None
        else:
            if device is not None and not isinstance(device, (str, torch.device)):
                raise TypeError("Pass a device or None before the modules in ModelAssembler.")
            named_ = OrderedDict(
                (f"{type(module_).__name__}_{index_}", module_)
                for index_, module_ in enumerate(modules)
            )

        super().__init__(named_)

        # Let PyTorch move shared parameters, nested modules and buffers together.
        if device is not None:
            self.to(device)

    def add_module(self, name: str, module: nn.Module | None) -> None:
        """Check that each module has a ``forward`` and name layers appended by nn.Sequential."""
        # Reject containers with no forward method before the first training call.
        if not isinstance(module, nn.Module) or type(module).forward is nn.Module.forward:
            raise TypeError(
                f"Module {name!r} needs a forward method. Use nn.Sequential for a chain "
                "or MultiHeadRegressor for parallel heads."
            )

        # Sequential supplies numeric keys on append, extend and in-place addition.
        # A slice can already contain that position from the original assembly.
        if name.isdecimal():
            position_ = int(name)
            name = f"{type(module).__name__}_{position_}"
            while name in self._modules:
                position_ += 1
                name = f"{type(module).__name__}_{position_}"
        super().add_module(name, module)

    def _replace_layers(self, layers: list[nn.Module]) -> None:
        """Validate all new names before replacing the registered sequence."""
        # Reuse construction rules. Keep this object's hooks and the layers themselves.
        self._modules = ModelAssembler(None, *layers)._modules

    def insert(self, index: int, module: nn.Module) -> ModelAssembler:
        """Insert a layer and update class-and-position names after the insertion."""
        # Sequential's insert assumes numeric dictionary keys, which this class lacks.
        if not -len(self) <= index <= len(self):
            raise IndexError(f"Index out of range: {index}")
        layers_ = list(self)
        layers_.insert(index, module)
        self._replace_layers(layers_)
        return self

    def __delitem__(self, idx: int | slice) -> None:
        """Renumber retained layers without reverting to numeric names."""
        layers_ = list(self)
        del layers_[idx]
        self._replace_layers(layers_)

    def __setitem__(self, idx: int, module: nn.Module) -> None:
        """Update the class name when a position receives a different type of layer."""
        layers_ = list(self)
        layers_[idx] = module
        self._replace_layers(layers_)
