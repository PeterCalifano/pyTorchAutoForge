"""Describe the contents of a model file without constructing the model.

``pyTorchAutoForge.api.torch.SaveModel`` writes the state dictionary and its
metadata. Use ``read_model_metadata`` to inspect a file and ``LoadModel`` to
load it into a model you construct. A factory in the metadata is descriptive.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import torch

from ._detail import model_state_files


def to_json_dict(value: object) -> dict[str, object]:
    """Return a detached JSON-compatible copy of a mapping.

    Args:
        value: Mapping to copy. Enums become their values and tuples become lists.

    Returns:
        The copied mapping.

    Raises:
        TypeError: If a key is not a string or the input is not a JSON-compatible mapping.
        ValueError: If a float is NaN or infinite.

    Example:
        >>> to_json_dict({"shape": (2, 3)})
        {'shape': [2, 3]}
    """
    # Reject an array or scalar before serializing metadata fields.
    if not isinstance(value, Mapping):
        raise TypeError("Expected a mapping of JSON-compatible values.")

    # to_json_value returns a dict for a mapping. The cast states that for mypy.
    return cast(dict[str, object], model_state_files.to_json_value(value))


@dataclass(frozen=True)
class ModelFactory:
    """Describe a model factory by its Python import path and JSON arguments.

    Reading metadata never imports or calls the target. For ONNX export,
    the caller can explicitly authorize a matching factory by name.

    Attributes:
        target: Factory path in the form ``"package.module:function"``.
        kwargs: JSON-compatible keyword arguments for the factory.

    Example:
        >>> ModelFactory("my_project.models:build", {"width": 2}).kwargs
        {'width': 2}
    """

    target: str
    kwargs: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the target and copy the declared arguments.

        Raises:
            TypeError: If ``target`` is not a string or ``kwargs`` is not JSON-compatible.
            ValueError: If ``target`` does not have the form ``"package.module:function"``.
        """
        # Check the name only. Reading metadata never imports the target.
        model_state_files.validate_import_path(self.target)

        # The dataclass is frozen, so set the field through object.__setattr__. The copy keeps
        # later changes to the caller's dict out of the metadata.
        object.__setattr__(self, "kwargs", to_json_dict(self.kwargs))


def _is_axis(axis: object) -> bool:
    """Return whether ``axis`` is a nonnegative ``int`` size or a nonempty name.

    Args:
        axis: Declared axis.

    Returns:
        ``True`` for a valid axis.
    """
    # Compare the axis type with "is" so that True and False do not pass as sizes.
    if type(axis) is int:
        return axis >= 0
    return isinstance(axis, str) and bool(axis)


@dataclass(frozen=True)
class TensorSpec:
    """Declare one input by name, torch dtype name and shape with optional symbolic axes.

    Attributes:
        name: Input name.
        dtype: Name of a ``torch`` dtype, for example ``"float32"``.
        shape: Axis sizes. An axis is a nonnegative ``int`` or a nonempty name, such as
            ``"batch"``, for a size that varies.

    Example:
        >>> TensorSpec("features", "float32", ["batch", 2]).shape
        ('batch', 2)
    """

    name: str
    dtype: str
    shape: tuple[int | str, ...]

    def __post_init__(self) -> None:
        """Check the tensor declaration and normalize its shape.

        Raises:
            ValueError: If the name is empty, the dtype is not a torch dtype name, or an
                axis is neither a nonnegative ``int`` nor a nonempty string.
        """
        # The dtype must name an attribute of torch that is a torch.dtype, such as
        # torch.float32. A name like "Tensor" exists but is not a dtype.
        has_name = isinstance(self.name, str) and bool(self.name)
        if not has_name or not isinstance(getattr(torch, self.dtype, None), torch.dtype):
            raise ValueError("TensorSpec requires a name and a torch dtype name such as 'float32'.")

        # Accept a list too, because JSON stores the shape as an array.
        is_sequence = isinstance(self.shape, (tuple, list))
        if not is_sequence or not all(_is_axis(axis) for axis in self.shape):
            raise ValueError("TensorSpec axes must be nonnegative sizes or nonempty names.")

        # Store a tuple, so a list from JSON compares equal to the declared tuple.
        object.__setattr__(self, "shape", tuple(self.shape))


@dataclass(frozen=True)
class ModelMetadata:
    """Describe a trained model's factory, inputs, outputs and JSON metadata.

    Attributes:
        factory: Factory that builds the model, or ``None``.
        inputs: One ``TensorSpec`` per model input.
        outputs: Output names.
        preprocessing: JSON-compatible preprocessing settings.
        extra: JSON-compatible application data.
        training: JSON-compatible record of the training run. ``LoadModel`` does not
            compare it when it checks declared metadata.

    Example:
        >>> metadata = ModelMetadata(outputs=["scores"], extra={"version": 1})
        >>> ModelMetadata.from_dict(metadata.to_dict()) == metadata
        True
    """

    factory: ModelFactory | None = None
    inputs: tuple[TensorSpec, ...] = ()
    outputs: tuple[str, ...] = ()
    preprocessing: Mapping[str, object] = field(default_factory=dict)
    extra: Mapping[str, object] = field(default_factory=dict)
    training: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate declarations and detach metadata from the input containers.

        Raises:
            TypeError: If the factory, an input or a mapping value has the wrong type.
            ValueError: If an output name is empty or a mapping holds a non-finite float.
        """
        # Check the declared types. The factory and input classes validate their own fields.
        if self.factory is not None and not isinstance(self.factory, ModelFactory):
            raise TypeError("ModelMetadata.factory requires ModelFactory or None.")
        if any(not isinstance(spec, TensorSpec) for spec in self.inputs):
            raise TypeError("ModelMetadata.inputs requires TensorSpec entries.")
        if any(not isinstance(name, str) or not name for name in self.outputs):
            raise ValueError("ModelMetadata.outputs requires nonempty output names.")

        # Store tuples and JSON copies, so equal declarations compare equal and later
        # changes to the caller's containers do not reach the metadata.
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        for name in ("preprocessing", "extra", "training"):
            object.__setattr__(self, name, to_json_dict(getattr(self, name)))

    def to_dict(self) -> dict[str, object]:
        """Return the JSON fields shared by the sidecar and recovery metadata.

        Returns:
            A JSON-compatible dict that ``from_dict`` reads back.
        """
        # Write the factory and the inputs as plain JSON records.
        factory = None
        if self.factory is not None:
            factory = {"target": self.factory.target, "kwargs": to_json_dict(self.factory.kwargs)}
        inputs = [
            {"name": spec.name, "dtype": spec.dtype, "shape": list(spec.shape)}
            for spec in self.inputs
        ]

        # Copy each mapping, so that the caller cannot change the stored metadata.
        return {
            "factory": factory,
            "inputs": inputs,
            "outputs": list(self.outputs),
            "preprocessing": to_json_dict(self.preprocessing),
            "extra": to_json_dict(self.extra),
            "training": to_json_dict(self.training),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ModelMetadata:
        """Parse declared JSON fields without resolving the factory target.

        Args:
            value: Mapping with the keys written by ``to_dict``. Other keys are ignored.

        Returns:
            The parsed metadata.

        Raises:
            KeyError: If a field is missing.
            TypeError: If ``inputs`` or ``outputs`` is not a list, or a field has the
                wrong type.
            ValueError: If a field value is invalid.
        """
        # Read every field by key, so that a missing field raises KeyError.
        factory = value["factory"]
        inputs, outputs = value["inputs"], value["outputs"]
        if not isinstance(inputs, list) or not isinstance(outputs, list):
            raise TypeError("Model metadata inputs and outputs must be JSON arrays.")

        # Leave field names and heterogeneous JSON values to each validating constructor.
        def fields(record: object) -> dict[str, Any]:
            return cast(dict[str, Any], to_json_dict(record))

        # Build each part through its constructor, which validates the values.
        return cls(
            factory=ModelFactory(**fields(factory)) if factory is not None else None,
            inputs=tuple(TensorSpec(**fields(spec)) for spec in inputs),
            outputs=tuple(outputs),
            preprocessing=to_json_dict(value["preprocessing"]),
            extra=to_json_dict(value["extra"]),
            training=to_json_dict(value["training"]),
        )


def read_model_metadata(path: str | Path) -> ModelMetadata:
    """Read model metadata and verify the sidecar's weights digest.

    The digest check reads the whole weights file.

    Args:
        path: The .pth weights file with an adjacent .pth.json sidecar.

    Returns:
        The declared model metadata.

    Raises:
        ValueError: The sidecar or digest is invalid.
    """
    path = Path(path)

    # Open the weights once, so that the digest covers the bytes on disk now.
    with path.open("rb") as stream:
        return model_state_files.read_sidecar(path, stream)
