"""ONNX export and runtime APIs."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

if TYPE_CHECKING:
    from .OnnxModelHandler import OnnxModelHandler, OnnxOpsetMismatchError
    from .OnnxRuntimeApi import OnnxRuntimeApi, SessionProviderInfo

__all__ = ["OnnxModelHandler", "OnnxOpsetMismatchError", "OnnxRuntimeApi", "SessionProviderInfo"]

Install_lazy_exports(__name__, {
    "OnnxModelHandler": ".OnnxModelHandler",
    "OnnxOpsetMismatchError": ".OnnxModelHandler",
    "OnnxRuntimeApi": ".OnnxRuntimeApi",
    "SessionProviderInfo": ".OnnxRuntimeApi",
})
