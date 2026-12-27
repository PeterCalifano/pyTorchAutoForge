"""Serialize model files and atomically replace saved artifacts.

A model with metadata has two files. ``name.pth`` holds the state dictionary and
``name.pth.json`` holds metadata and the SHA-256 digest of the weights. A bare state
dictionary and a training checkpoint each need only one file.
Every file is written to a temporary file first and then renamed over the target, so a
reader sees either the old file or the new one, never a partial file.
"""

from __future__ import annotations

import json
import math
from collections import Counter, OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import torch
from torch import Tensor, nn

from pyTorchAutoForge import __version__
from pyTorchAutoForge._file_io import Atomic_write, Sha256

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.model_metadata import ModelMetadata

# Leaf types that torch.load(weights_only=True) reads back without a custom class.
_PLAIN_VALUE_TYPES = (
    bool,
    int,
    float,
    str,
    bytes,
    Tensor,
    nn.Parameter,
    torch.dtype,
    torch.device,
    torch.Size,
)


def validate_import_path(target: str) -> None:
    """Check a model factory or export loader name without importing it.

    Args:
        target: Absolute Python module and a top-level callable.

    Raises:
        TypeError: If the target is not a string.
        ValueError: If the module or callable name is invalid.
    """
    if not isinstance(target, str):
        raise TypeError("The import path must be a string.")

    # Split "package.module:function" into the module path and the callable name.
    module, _, function = target.partition(":")

    # Reject relative paths and expressions before the caller chooses code to run.
    module_is_valid = all(part.isidentifier() for part in module.split("."))
    if not function.isidentifier() or not module_is_valid:
        raise ValueError("Use an absolute 'package.module:function' name.")


def to_json_value(value: object) -> object:
    """Copy JSON-compatible values and serialize enums by value.

    The copy is detached from the caller's containers. Tuples become lists, because JSON
    has only arrays.

    Args:
        value: Value to copy.

    Returns:
        A new value made of ``dict``, ``list``, ``str``, ``bool``, ``int``, finite
        ``float`` and ``None``.

    Raises:
        ValueError: If a float is NaN or infinite.
        TypeError: If a mapping key is not a string or a value has an unsupported type.
    """
    # Store an enum by its value, which may itself need conversion.
    if isinstance(value, Enum):
        return to_json_value(value.value)

    # Return JSON scalars unchanged. Strings are immutable, so no copy is needed.
    if value is None or isinstance(value, (str, bool, int)):
        return value

    # The sidecar is written with allow_nan=False, so reject NaN and infinity here, where
    # the error names the metadata.
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Metadata must contain finite numbers.")
        return value

    # JSON object keys are strings. Reject other keys instead of converting them.
    if isinstance(value, Mapping):
        has_invalid_key = any(not isinstance(key, str) for key in value)
        if has_invalid_key:
            raise TypeError("Metadata keys must be strings.")
        return {key: to_json_value(item) for key, item in value.items()}

    # Copy tuples and lists into new lists.
    if isinstance(value, (tuple, list)):
        return [to_json_value(item) for item in value]

    raise TypeError(f"Unsupported metadata value {type(value).__qualname__}.")


def _validate_save_values(value: object, location: str) -> None:
    """Reject state that would need a custom class when loaded with ``weights_only``.

    Args:
        value: Model or training state to serialize.
        location: Path to the current field, including the registered component name.

    Raises:
        TypeError: If a state value would require custom pickle support.
    """
    # Accept built-in containers and PyTorch's state dict types. Subclasses can have
    # their own pickle reducers even when the corresponding base type is safe.
    if value is None or type(value) in _PLAIN_VALUE_TYPES:
        return

    # Check every key and value of a built-in dictionary.
    if isinstance(value, dict) and type(value) in (dict, OrderedDict, Counter):
        for key, item in value.items():
            _validate_save_values(key, f"{location} key")
            _validate_save_values(item, f"{location}.{key}")

        # Keep version metadata that PyTorch attaches to module state dictionaries.
        if isinstance(value, OrderedDict):
            _validate_save_values(vars(value), f"{location} attributes")
        return

    # Check every item of a built-in tuple or list.
    if isinstance(value, (tuple, list)) and type(value) in (tuple, list):
        for index, item in enumerate(value):
            _validate_save_values(item, f"{location}[{index}]")
        return

    raise TypeError(
        f"{location} contains {type(value).__name__}. Save tensors and plain Python values."
    )


def atomic_save(
    path: Path, payload: object, *, sidecar: Mapping[str, object] | None = None
) -> None:
    """Stage a PyTorch file and any JSON description before replacing either.

    Args:
        path: Destination of the PyTorch file.
        payload: State dictionary or training checkpoint.
        sidecar: Model metadata to store with the digest of the weights.

    Raises:
        TypeError: If the values cannot be saved as plain PyTorch state.
        IsADirectoryError: If a destination is a directory.
    """
    # Reject data our reader cannot recover before opening any output stream.
    _validate_save_values(payload, "state")

    with ExitStack() as staging:
        # Close the weights first. If serialization of either file fails, both
        # temporary files are discarded. Between renames the digest protects readers.
        # The sidecar stream is entered first, so the exit stack closes it last.
        description: BinaryIO | None = None
        if sidecar is not None:
            description = staging.enter_context(Atomic_write(sidecar_path(path)))

        # Serialize the payload into the temporary weights file.
        stream = staging.enter_context(Atomic_write(path))
        torch.save(payload, stream)

        if sidecar is not None and description is not None:
            # Hash these bytes even if another writer replaces the destination.
            stream.seek(0)
            metadata = {**sidecar, "weights_sha256": Sha256(stream)}

            # Write indented JSON with a final newline. allow_nan=False rejects NaN.
            sidecar_text = json.dumps(metadata, indent=2, allow_nan=False)
            description.write(sidecar_text.encode("utf-8") + b"\n")
            description.flush()


def sidecar_path(path: Path) -> Path:
    """Return the sidecar path of a weights file: ``name.pth`` gives ``name.pth.json``.

    Args:
        path: Weights file.

    Returns:
        The sidecar path.
    """
    return path.with_name(path.name + ".json")


def has_model_sidecar(path: Path) -> bool:
    """Return whether ``path`` is a ``.pth`` file with a sidecar next to it.

    Args:
        path: Candidate weights file.

    Returns:
        ``True`` if the sidecar file exists.
    """
    return path.suffix == ".pth" and sidecar_path(path).is_file()


def _is_weight_entry(key: object, value: object) -> bool:
    """Return whether one state dictionary entry has a format that PyTorch writes.

    Args:
        key: Entry name.
        value: Entry value.

    Returns:
        ``True`` for a named tensor, dtype, packed tuple of tensors, ``None`` or any value
        stored under an ``_extra_state`` key.
    """
    # Entry names are dotted parameter and buffer names.
    if not isinstance(key, str):
        return False

    # Reserve nested dictionaries for modules that implement get_extra_state().
    if key.rsplit(".", 1)[-1] == "_extra_state":
        return True

    # Accept an empty entry, a tensor or a recorded dtype.
    if value is None or isinstance(value, (Tensor, torch.dtype)):
        return True

    # PyTorch can pack weights and an optional bias together in one tuple.
    return isinstance(value, tuple) and all(
        item is None or isinstance(item, Tensor) for item in value
    )


def check_weight_entries(state: object, path: Path) -> Mapping[str, object]:
    """Require the same state dictionary format on both sides of a save.

    Args:
        state: Weights from a file or a module, including any state dictionary hooks.
        path: File to identify in the error message.

    Returns:
        The original mapping with its PyTorch version metadata.

    Raises:
        ValueError: If a training payload or a nested record replaces named tensors.
    """
    # PyTorch can pack weights and an optional bias together and record their dtype.
    # Reserve nested dictionaries for modules that implement get_extra_state().
    if not isinstance(state, Mapping) or not all(
        _is_weight_entry(key, value) for key, value in state.items()
    ):
        raise ValueError(
            f"Invalid model state dictionary in {path}. Use named tensors and "
            "store other module data with get_extra_state()."
        )
    return state


def save_model_state(
    path: Path, model: nn.Module, state: Mapping[str, object], metadata: ModelMetadata | None
) -> Path:
    """Write weights and, when requested, a sidecar that holds their digest.

    Args:
        path: Weights file. A file with metadata must end in ``.pth``.
        model: Model whose module names and types are recorded in the sidecar.
        state: State dictionary to save.
        metadata: Model metadata, or ``None`` for a bare state dictionary.

    Returns:
        ``path``.

    Raises:
        ValueError: If the weights or the metadata path are invalid.
        TypeError: If the metadata has an invalid type.
    """
    # Import here because model_metadata imports this module too.
    from pyTorchAutoForge.optimization.training.model_metadata import ModelMetadata

    from .config_digests import named_module_types

    # Do not let a state dictionary hook overwrite readable weights with an invalid file.
    check_weight_entries(state, path)

    # Save bare weights without a sidecar.
    if metadata is None:
        atomic_save(path, state)
        return path

    # Check the path and the metadata type before writing anything.
    if path.suffix != ".pth":
        raise ValueError(f"Use a .pth path for trained model weights: {path}")
    if not isinstance(metadata, ModelMetadata):
        raise TypeError("metadata requires ModelMetadata or None.")

    # Record the module tree and the library versions next to the declared metadata. The
    # module paths are informational; loading never imports them.
    sidecar = {
        "format": "ptaf-model",
        "format_version": 1,
        "weights_file": path.name,
        **metadata.to_dict(),
        "modules": named_module_types(model),
        "torch_version": str(torch.__version__),
        "ptaf_version": __version__,
    }

    atomic_save(path, state, sidecar=sidecar)
    return path


def _is_sidecar_header(value: object, weights_name: str) -> bool:
    """Return whether a parsed sidecar has the PTAF format, version 1 and the weights name.

    Args:
        value: Parsed JSON value.
        weights_name: File name of the weights that the sidecar must name.

    Returns:
        ``True`` if the header fields match.
    """
    if not isinstance(value, dict) or value.get("format") != "ptaf-model":
        return False

    # Compare the version type with "is", because True == 1 and a JSON true must not pass
    # as version 1.
    version = value.get("format_version")
    if type(version) is not int or version != 1:
        return False

    # The sidecar must name this weights file.
    return value.get("weights_file") == weights_name


def read_sidecar(path: Path, stream: BinaryIO) -> ModelMetadata:
    """Read the sidecar of ``path`` and check it against the open weights stream.

    The caller opens the weights file once and passes the stream. The digest is computed
    from that stream, so the checked bytes are the bytes that the caller loads next, even if
    the file at ``path`` is replaced in between.

    Args:
        path: Weights file.
        stream: Weights file opened in binary mode, at position 0. It is read to the end.

    Returns:
        The declared metadata.

    Raises:
        ValueError: If the sidecar is invalid or its digest does not match the weights.
    """
    # Import here because model_metadata imports this module too.
    from pyTorchAutoForge.optimization.training.model_metadata import ModelMetadata

    if path.suffix != ".pth":
        raise ValueError(f"Use a .pth path for trained model weights: {path}")
    sidecar = sidecar_path(path)

    try:
        # Parse the sidecar and check its header before reading the declared fields.
        value = json.loads(sidecar.read_text(encoding="utf-8"))
        if not _is_sidecar_header(value, path.name):
            raise ValueError("Invalid format, version or weights filename.")
        metadata = ModelMetadata.from_dict(value)
    except (KeyError, TypeError, ValueError) as error:
        # Report every parse problem, a missing key included, as one ValueError.
        raise ValueError(f"Invalid model sidecar {sidecar} for {path}: {error}") from error

    # Hash the open stream, so that the checked bytes are the bytes the caller loads.
    if Sha256(stream) != value.get("weights_sha256"):
        raise ValueError(f"SHA-256 mismatch between weights {path} and sidecar {sidecar}.")
    return metadata
