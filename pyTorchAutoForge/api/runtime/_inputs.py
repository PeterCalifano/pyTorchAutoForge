"""Identify inference models and bind their named inputs for either runtime."""

import hashlib
import os

from collections.abc import Mapping, Sequence
from typing import TypeAlias

import numpy
import torch

from pyTorchAutoForge.utils import torch_to_numpy

_Input: TypeAlias = torch.Tensor | numpy.ndarray
ModelInputs: TypeAlias = _Input | Sequence[_Input] | Mapping[str, _Input]


def _Source_cache_key(source_kind: str, source_payload: str | bytes) -> tuple[str | int, ...]:
    """Identify a model without re-reading all its weights for every forward call.

    Args:
        source_kind: Backend source kind, such as ``"file"``, ``"proto"`` or ``"bytes"``.
        source_payload: Absolute path or serialized model bytes.

    Returns:
        The kind and either a content digest or path with modification time and size.
    """
    if isinstance(source_payload, bytes):
        return source_kind, hashlib.sha256(source_payload).hexdigest(), len(source_payload)
    stat_ = os.stat(source_payload)
    return source_kind, source_payload, stat_.st_mtime_ns, stat_.st_size


def _Bind_model_inputs(
    input_names: Sequence[str], model_inputs: object,
) -> dict[str, numpy.ndarray]:
    """Build the input mapping in the order declared by a graph or engine.

    Args:
        input_names: Ordered names reported by the backend.
        model_inputs: One tensor or array, positional values, or a mapping by name.

    Returns:
        Arrays in the source dtype, ready for backend-specific device transfer.

    Raises:
        ValueError: If the input names or number of values differ from the model.
        TypeError: If an input is neither a tensor nor a NumPy array.
    """
    if model_inputs is None:
        raise ValueError("model_inputs is required for inference.")

    # Check all keys before copying a tensor from an accelerator.
    values_: Sequence[object]
    if isinstance(model_inputs, Mapping):
        missing_ = sorted(set(input_names).difference(model_inputs))
        extra_ = sorted(set(model_inputs).difference(input_names), key=str)
        if missing_ or extra_:
            raise ValueError(
                f"Invalid input names. missing={missing_}, extra={extra_}, expected={input_names}"
            )
        values_ = [model_inputs[name_] for name_ in input_names]
    elif isinstance(model_inputs, (str, bytes, bytearray)):
        raise TypeError("Pass input tensors or NumPy arrays. Model paths and bytes are not inputs.")
    elif isinstance(model_inputs, Sequence):
        if len(model_inputs) != len(input_names):
            raise ValueError(f"Expected {len(input_names)} inputs, got {len(model_inputs)}.")
        values_ = model_inputs
    else:
        if len(input_names) != 1:
            raise ValueError(f"Single input value provided but model expects {len(input_names)} inputs.")
        values_ = [model_inputs]

    # Delegate conversion to the existing utility so dtypes and tensor gradients
    # are handled identically by ONNX Runtime and TensorRT.
    feed_: dict[str, numpy.ndarray] = {}
    for name_, value_ in zip(input_names, values_, strict=True):
        if not isinstance(value_, (torch.Tensor, numpy.ndarray)):
            raise TypeError(f"Input {name_!r} requires a torch.Tensor or numpy.ndarray.")
        feed_[name_] = torch_to_numpy(value_)
    return feed_
