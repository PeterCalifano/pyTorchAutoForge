"""Read and write PyTorch state dictionaries, exported programs and datasets."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.nn.parameter import is_lazy
from torch.utils.data import Dataset, TensorDataset

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.model_metadata import ModelMetadata


class AutoForgeModuleSaveMode(Enum):
    """Choose the format of a model file explicitly on both save and load.

    Attributes:
        STATE_DICT_WITH_METADATA: State dictionary with a SHA-256 and metadata in JSON.
        MODEL_STATE_DICT: Plain PyTorch state dictionary without a sidecar.
        TORCHSCRIPT: TorchScript graph produced by `torch.jit.trace`.
        EXPORTED_PROGRAM: Graph produced by `torch.export.export`.
    """

    STATE_DICT_WITH_METADATA = "state_dict_with_metadata"
    MODEL_STATE_DICT = "model_state_dict"
    TORCHSCRIPT = "torchscript"
    EXPORTED_PROGRAM = "exported_program"


_STATE_DICT_MODES = (
    AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA,
    AutoForgeModuleSaveMode.MODEL_STATE_DICT,
)


def _Check_save_mode(save_mode: AutoForgeModuleSaveMode) -> None:
    """Require the same format type for writing, loading and comparing files."""
    if not isinstance(save_mode, AutoForgeModuleSaveMode):
        raise TypeError("save_mode must be an AutoForgeModuleSaveMode.")


def _Set_evaluation_mode(model: nn.Module) -> None:
    """Use evaluation mode unless torch.export has fixed it in the captured graph."""
    try:
        model.eval()
    except NotImplementedError:
        # ExportedProgram.module() is a GraphModule with an immutable train/eval choice.
        # Propagate failures from ordinary modules that need a custom mode change.
        if not isinstance(model, torch.fx.GraphModule) or not hasattr(model, "range_constraints"):
            raise


def SaveModel(
    model: nn.Module,
    model_filename: str | os.PathLike[str],
    save_mode: AutoForgeModuleSaveMode = AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA,
    example_input: Tensor | tuple[Tensor, ...] | None = None,
    target_device: str | torch.device = "cpu",
    *,
    metadata: ModelMetadata | None = None,
) -> Path:
    """Save a model without changing its device or training mode.

    Args:
        model: Model whose current parameters and buffers should be saved.
        model_filename: Exact path. Use `.pth` for weights with a JSON sidecar.
        save_mode: File format selected by the caller.
        example_input: One tensor or positional tensors for a graph export.
        target_device: Device for tracing or exporting the evaluation copy.
        metadata: Optional model description for `STATE_DICT_WITH_METADATA`.

    Returns:
        The actual model file path. The sidecar appends `.json` to this path.

    Raises:
        ValueError: If the mode, filename, weights, metadata or graph inputs are incompatible.
        TypeError: If the mode is not an enum member or graph inputs are not tensors.

    Example:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as run:
        ...     path = SaveModel(nn.Linear(2, 1), Path(run) / "linear.pth")
        ...     restored = LoadModel(nn.Linear(2, 1), path)
        ...     print(tuple(restored.weight.shape))
        (1, 2)
    """
    from pyTorchAutoForge._file_io import Atomic_write
    from pyTorchAutoForge.optimization.training._detail.model_state_files import (
        has_model_sidecar,
        save_model_state,
    )
    from pyTorchAutoForge.optimization.training.model_metadata import ModelMetadata

    _Check_save_mode(save_mode)
    path_ = Path(model_filename)
    if save_mode is AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA:
        if metadata is None:
            metadata = ModelMetadata()
    elif metadata is not None:
        raise ValueError(f"{save_mode.value} cannot store metadata. Use STATE_DICT_WITH_METADATA.")
    elif has_model_sidecar(path_) or (
        path_.suffix == ".json" and has_model_sidecar(path_.with_suffix(""))
    ):
        # Refuse to overwrite the weights or sidecar of a STATE_DICT_WITH_METADATA file.
        # Replacing one would leave the other stale.
        raise ValueError(
            f"{path_} belongs to a model with a metadata sidecar. Choose another filename."
        )

    # Use the same state writer for live models and earlier epochs selected by the runner.
    if save_mode in _STATE_DICT_MODES:
        return save_model_state(path_, model, model.state_dict(), metadata)

    # Export an evaluation copy so tracing cannot move or freeze the caller's model.
    if example_input is None or (isinstance(example_input, tuple) and not example_input):
        raise ValueError(f"{save_mode.value} requires example_input.")
    inputs_ = example_input if isinstance(example_input, tuple) else (example_input,)
    if not all(isinstance(item_, Tensor) for item_ in inputs_):
        raise TypeError("Graph inputs must be a tensor or a tuple of tensors.")
    device_ = torch.device(target_device)
    samples_ = tuple(item_.detach().to(device_) for item_ in inputs_)
    if save_mode is AutoForgeModuleSaveMode.EXPORTED_PROGRAM and isinstance(model, torch.jit.ScriptModule):
        raise ValueError("torch.export requires an eager model. Load its .pth weights first.")
    exported_ = copy.deepcopy(model).to(device_)
    _Set_evaluation_mode(exported_)

    # Publish only a complete graph and leave an earlier file intact on a tracing error.
    with Atomic_write(path_) as stream_:
        if save_mode is AutoForgeModuleSaveMode.TORCHSCRIPT:
            torch.jit.save(torch.jit.trace(exported_, samples_), stream_)
        else:
            torch.export.save(torch.export.export(exported_, samples_), stream_)
    return path_


def ReadStateDict(
    model_filename: str | os.PathLike[str],
    save_mode: AutoForgeModuleSaveMode = AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA,
    *,
    map_location: str | torch.device = "cpu",
    expected_metadata: ModelMetadata | None = None,
    expected_sha256: str | None = None,
) -> Mapping[str, object]:
    """Read verified model weights without constructing or changing a module.

    Use this operation to inspect weights or remove a known training-only head
    before loading. For a model of the same architecture use `LoadModel`.

    Args:
        model_filename: Exact path of the weights file.
        save_mode: State dictionary with metadata or bare PyTorch state dictionary.
        map_location: Storage device for the tensors.
        expected_metadata: Optional model description. Training history may differ.
        expected_sha256: Optional expected SHA-256 of bare weights.

    Returns:
        The original PyTorch state dictionary, including module version information.

    Raises:
        FileNotFoundError: If the weights or a required sidecar are absent.
        TypeError: If the mode is not an enum member.
        ValueError: If the format, metadata, digest or state dictionary is invalid.
    """
    from pyTorchAutoForge._file_io import Verify_file
    from pyTorchAutoForge.optimization.training._detail.model_state_files import (
        check_weight_entries,
        read_sidecar,
    )

    # Check format-specific options before opening a file or deserializing tensors.
    _Check_save_mode(save_mode)
    if save_mode not in _STATE_DICT_MODES:
        raise ValueError("Choose a state dictionary format to read weights.")
    if save_mode is AutoForgeModuleSaveMode.MODEL_STATE_DICT:
        if expected_metadata is not None:
            raise ValueError("A bare state dictionary cannot verify expected model metadata.")
    elif expected_sha256 is not None:
        raise ValueError("expected_sha256 requires MODEL_STATE_DICT.")

    # Verify and load through one descriptor so a rename cannot substitute a different file.
    path_ = Path(model_filename)
    with path_.open("rb") as stream_:
        if save_mode is AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA:
            metadata_ = read_sidecar(path_, stream_)
            if expected_metadata is not None and (
                replace(metadata_, training={}) != replace(expected_metadata, training={})
            ):
                raise ValueError(f"Declared model metadata differs in {path_}.")
            stream_.seek(0)
        elif expected_sha256 is not None:
            Verify_file(stream_, expected_sha256)
        state_ = torch.load(stream_, weights_only=True, map_location=map_location)

    # Reject nested training payloads even when the caller allows missing weights.
    return check_weight_entries(state_, path_)


def CheckStateDict(
    model: nn.Module,
    state_dict: Mapping[str, object],
    path: Path | None = None,
    *,
    strict: bool = True,
) -> None:
    """Check weight keys, shapes and dtypes without copying or comparing tensor values.

    Args:
        model: Destination model, unchanged by the checks.
        state_dict: Candidate weights, possibly extracted from a third-party checkpoint.
        path: Optional filename to identify in error messages.
        strict: Require an exact key set.

    Raises:
        ValueError: If keys, shapes or dtypes are incompatible.
    """
    source_ = f" in {path}" if path is not None else ""
    target_ = model.state_dict()
    if strict and target_.keys() != state_dict.keys():
        missing_ = sorted(target_.keys() - state_dict.keys())
        unexpected_ = sorted(state_dict.keys() - target_.keys())
        raise ValueError(f"Model state keys differ. Missing: {missing_}. Unexpected: {unexpected_}.")

    # Defer shape checks on lazy parameters until their first forward pass.
    # Check dtype even then because load_state_dict would silently cast the input.
    for name_ in target_.keys() & state_dict.keys():
        expected_, saved_ = target_[name_], state_dict[name_]
        if not isinstance(expected_, Tensor):
            continue
        if not isinstance(saved_, Tensor):
            raise ValueError(f"Model state {name_!r} must be a tensor{source_}.")
        if not is_lazy(expected_) and not is_lazy(saved_) and expected_.shape != saved_.shape:
            raise ValueError(
                f"Model state {name_!r} has shape {tuple(saved_.shape)}{source_}, "
                f"but the target has shape {tuple(expected_.shape)}."
            )
        if expected_.dtype != saved_.dtype:
            raise ValueError(
                f"Model state {name_!r} has dtype {saved_.dtype}{source_}, "
                f"but the target has dtype {expected_.dtype}."
            )


def LoadModel(
    model: nn.Module | None,
    model_filename: str | os.PathLike[str],
    save_mode: AutoForgeModuleSaveMode = AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA,
    *,
    strict: bool = True,
    map_location: str | torch.device = "cpu",
    expected_metadata: ModelMetadata | None = None,
    expected_sha256: str | None = None,
) -> nn.Module:
    """Restore weights into a caller-built model or load a trusted inference graph.

    A weights file never chooses a Python class to import. For files with metadata
    the loader verifies and deserializes the same open weights file. Graph formats
    can execute code and must come from a trusted source.

    Args:
        model: Destination model for weights, or `None` for a graph.
        model_filename: Exact path used to save the model.
        save_mode: Format of the file. No format is inferred from its name.
        strict: Require an exact key set. Shared tensor shapes and dtypes must
            still match when missing and extra keys are permitted.
        map_location: Storage device for weights or target device for a graph.
        expected_metadata: Model description required for a warm start. Its
            training history can differ from the history in the file.
        expected_sha256: Expected SHA-256 of bare ``MODEL_STATE_DICT`` weights. Files
            with metadata already record the required digest in the sidecar.

    Returns:
        The supplied module, preserving its mode, or an inference module. A
        `torch.export` module does not support switching training mode.

    Raises:
        FileNotFoundError: If a file or required metadata sidecar is missing.
        TypeError: If the mode is not an enum member.
        ValueError: If the arguments, weights or metadata are incompatible.
    """
    _Check_save_mode(save_mode)
    path_ = Path(model_filename)

    # Use only the requested graph reader. A damaged archive must fail in that reader.
    if save_mode not in _STATE_DICT_MODES:
        if expected_sha256 is not None:
            raise ValueError("expected_sha256 requires MODEL_STATE_DICT.")
        if model is not None or expected_metadata is not None:
            raise ValueError("Graph loading requires model=None and no model metadata.")
        if save_mode is AutoForgeModuleSaveMode.TORCHSCRIPT:
            graph_: nn.Module = torch.jit.load(str(path_), map_location=map_location)
            return graph_.eval()
        return torch.export.load(path_).module().to(map_location)

    # Validate all weights before load_state_dict can update matching parameters.
    if model is None:
        raise ValueError("Supply the model architecture before loading a state dictionary.")
    state_ = ReadStateDict(
        path_,
        save_mode,
        map_location=map_location,
        expected_metadata=expected_metadata,
        expected_sha256=expected_sha256,
    )
    CheckStateDict(model, state_, path_, strict=strict)
    model.load_state_dict(state_, strict=strict)
    return model


def CompareStateDict(
    model: nn.Module,
    model_filename: str | os.PathLike[str],
    *,
    save_mode: AutoForgeModuleSaveMode = AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA,
) -> None:
    """Compare each model parameter and buffer to a saved state dictionary.

    Args:
        model: Module to check without changing it.
        model_filename: Exact weights file path.
        save_mode: Either state dictionary format.

    Raises:
        TypeError: If the mode is not an enum member.
        ValueError: If the format, keys, tensor metadata or values differ.
    """
    # Compare against the verified bytes without loading them into the live model.
    path_ = Path(model_filename)
    state_ = ReadStateDict(path_, save_mode)
    CheckStateDict(model, state_, path_, strict=True)
    for name_, current_ in model.state_dict().items():
        saved_ = state_[name_]
        if isinstance(current_, Tensor):
            equal_ = isinstance(saved_, Tensor) and torch.equal(current_.cpu(), saved_)
        else:
            # get_extra_state can return containers of tensors. Dictionary
            # equality would treat a whole tensor as a single boolean.
            from pyTorchAutoForge.optimization.training._detail.state_digests import (
                state_digest,
            )

            equal_ = state_digest(current_) == state_digest(saved_)
        if not equal_:
            raise ValueError(f"Mismatch in model state {name_!r}.")


def SaveDataset(
    datasetObj: Dataset, datasetFilePath: str = "", datasetName: str = "dataset"
) -> None:
    """Save a PyTorch dataset and preserve the previous file if writing fails.

    Args:
        datasetObj: Dataset to save. Custom classes must be allowed explicitly on load.
        datasetFilePath: Destination directory. An empty path uses the current directory.
        datasetName: Basename without the .pt extension.

    Raises:
        TypeError: If the supplied value is not a dataset.
        OSError: If the destination cannot be written.
    """
    from pyTorchAutoForge._file_io import Atomic_write

    # Report errors to the caller instead of leaving a truncated dataset behind.
    if not isinstance(datasetObj, Dataset):
        raise TypeError("SaveDataset requires a PyTorch Dataset.")
    with Atomic_write(Path(datasetFilePath) / f"{datasetName}.pt") as stream_:
        torch.save(datasetObj, stream_)


def LoadDataset(datasetFilePath: str, datasetName: str = "dataset") -> Dataset:
    """Load a trusted TensorDataset or a dataset explicitly allowed by the caller.

    For a custom dataset, review its class and use ``torch.serialization.safe_globals``
    around the call. Only load trusted files.

    Args:
        datasetFilePath: Directory containing the saved dataset.
        datasetName: Basename without the .pt extension.

    Returns:
        The saved PyTorch dataset.

    Raises:
        TypeError: If the file contains a different object.
        FileNotFoundError: If the file does not exist.
    """
    # Keep restricted loading enabled and leave existing caller permissions in place.
    with torch.serialization.safe_globals(
        [] if TensorDataset in torch.serialization.get_safe_globals() else [TensorDataset]
    ):
        dataset_ = torch.load(Path(datasetFilePath) / f"{datasetName}.pt", weights_only=True)
    if not isinstance(dataset_, Dataset):
        raise TypeError("LoadDataset expected a PyTorch Dataset.")
    return dataset_
