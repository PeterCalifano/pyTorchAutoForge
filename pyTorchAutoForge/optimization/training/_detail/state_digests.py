"""Fingerprint model, optimizer and generator state for local training comparisons.

Hash tensor and array bytes together with shape and dtype. Include the type of
each mapping key and distinguish lists from tuples. The result is a diagnostic
for runs with the same software and hardware.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from enum import Enum

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _NormBase

from .config_digests import sha256_json
from .phase_state import frozen_batchnorm_layers


class FrozenNormRule(Enum):
    """Select the normalization buffers that must stay unchanged within a stage.

    ``pyTorchAutoForge.optimization.training.training_checks`` exports this enum.

    Attributes:
        FROZEN_BATCHNORM: Buffers of BatchNorm modules whose parameters are all frozen.
            A BatchNorm without affine parameters is not selected.
        ALL_RUNNING_STATISTICS: Every running-statistics buffer of every normalization
            module. Use it when the mode policy keeps all BatchNorm modules in
            evaluation mode.
        NONE: No buffers. The audit checks parameters only.

    Example:
        >>> FrozenNormRule("frozen_batchnorm") is FrozenNormRule.FROZEN_BATCHNORM
        True
    """

    FROZEN_BATCHNORM = "frozen_batchnorm"
    ALL_RUNNING_STATISTICS = "all_running_statistics"
    NONE = "none"


def _encode_state(item: object) -> object:
    """Preserve the types of arrays, scalars and containers in a JSON tree."""
    # Resolve conjugate and negative views before reinterpreting their bytes.
    # A uint8 view also works for bfloat16, which NumPy cannot represent.
    if isinstance(item, Tensor):
        tensor = item.detach().cpu()
        if tensor.is_quantized:
            # Hash the integer storage and its units. A raw byte view of a quantized
            # tensor is unsupported and would omit the scale and zero point.
            if tensor.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                parameters: tuple[object, ...] = (tensor.q_scale(), tensor.q_zero_point())
            else:
                parameters = (
                    tensor.q_per_channel_scales(),
                    tensor.q_per_channel_zero_points(),
                    tensor.q_per_channel_axis(),
                )
            return {
                "tensor_dtype": str(item.dtype),
                "qscheme": str(tensor.qscheme()),
                "parameters": _encode_state(parameters),
                "values": _encode_state(tensor.int_repr()),
            }
        values = tensor.resolve_conj().resolve_neg().contiguous().reshape(-1)
        return {
            "tensor_dtype": str(item.dtype),
            "shape": list(item.shape),
            "sha256": hashlib.sha256(values.view(torch.uint8).numpy().tobytes()).hexdigest(),
        }

    if isinstance(item, np.ndarray):
        return {
            "numpy_dtype": str(item.dtype),
            "shape": list(item.shape),
            "sha256": hashlib.sha256(item.tobytes()).hexdigest(),
        }

    # Encode a mapping as a list of (typed key, value) pairs. The key text starts with the
    # key's type name. Break ties in the text by type so that 1 and "1" sort
    # in the same order even when the dictionary was rebuilt in reverse.
    if isinstance(item, Mapping):
        return [
            (type(key).__qualname__ + ":" + str(key), _encode_state(entry))
            for key, entry in sorted(
                item.items(), key=lambda pair: (str(pair[0]), type(pair[0]).__qualname__)
            )
        ]

    # Record the sequence type, so that a tuple and a list with equal entries differ.
    if isinstance(item, (tuple, list)):
        return {
            "sequence_type": type(item).__qualname__,
            "values": [_encode_state(entry) for entry in item],
        }

    # PyTorch permits these typed values inside a module's extra state.
    if isinstance(item, bytes):
        return {"bytes": item.hex()}
    if isinstance(item, (torch.device, torch.dtype)):
        return {type(item).__qualname__: str(item)}

    # ReduceLROnPlateau uses signed infinity for the worst possible score.
    if isinstance(item, float) and math.isinf(item):
        return {"float": str(item)}
    if item is None or isinstance(item, (str, int, float, bool)):
        return item
    raise TypeError(f"Unsupported state fingerprint value: {type(item).__qualname__}")


def state_digest(value: object) -> str:
    """Return a SHA-256 digest of nested training state.

    Args:
        value: Nested tensors, NumPy arrays, mappings, sequences, JSON scalars,
            bytes, PyTorch devices and data types.

    Returns:
        The hexadecimal digest.

    Raises:
        TypeError: If the value contains an unsupported type.
        ValueError: If the value contains a NaN scalar.
    """
    return sha256_json(_encode_state(value))


def named_tensor_digests(named: Iterable[tuple[str, Tensor]]) -> dict[str, str]:
    """Hash each named tensor and reject duplicate names.

    Args:
        named: ``(name, tensor)`` pairs, for example from ``named_parameters()``.

    Returns:
        ``name -> digest``, in input order.

    Raises:
        ValueError: If a name appears twice.
    """
    result: dict[str, str] = {}
    for name, tensor in named:
        if name in result:
            raise ValueError(f"Duplicate tensor name {name!r}.")
        result[name] = state_digest(tensor)
    return result


def frozen_norm_buffers(model: nn.Module, rule: FrozenNormRule) -> list[tuple[str, Tensor]]:
    """Collect running buffers protected by the declared audit rule.

    Args:
        model: Model to search.
        rule: Rule that selects the normalization modules.

    Returns:
        ``(name, buffer)`` pairs, named as in ``model.named_buffers()``.
    """
    if rule is FrozenNormRule.NONE:
        return []
    # Include InstanceNorm in the all-statistics rule. The frozen rule uses the
    # same set of BatchNorm layers as the stage's mode policy.
    layers: Iterable[tuple[str, nn.Module]]
    if rule is FrozenNormRule.FROZEN_BATCHNORM:
        layers = frozen_batchnorm_layers(model)
    else:
        layers = (
            (name, layer) for name, layer in model.named_modules() if isinstance(layer, _NormBase)
        )

    # Keep the full path so a changed statistic can be traced to its module.
    return [
        (f"{name}.{key}" if name else key, value)
        for name, layer in layers
        for key, value in layer.named_buffers(recurse=False)
    ]
