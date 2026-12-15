"""Describe training steps, stage transitions and loader settings for recovery.

The helpers here turn declarations into stable text or hashes, so that a restore can check
that it runs against the same model graph, stage plan, input files and loader settings.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from functools import partial
from pathlib import Path
from types import BuiltinFunctionType, FunctionType, MemberDescriptorType, MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn

from .model_state_files import to_json_value

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.training_plan import TrainingStage


def named_module_types(module: nn.Module) -> list[tuple[str, str]]:
    """List ``(name, qualified class)`` for every submodule in ``named_modules()`` order.

    Recovery checkpoints require this graph when reconstructing training state.

    Args:
        module: Module whose structure is listed (the root has the empty name).

    Returns:
        Ordered ``(qualified name, "<class module>.<class qualname>")`` pairs.

    Example:
        >>> import torch
        >>> named_module_types(torch.nn.Sequential(torch.nn.Linear(2, 1)))
        [('', 'torch.nn.modules.container.Sequential'), ('0', 'torch.nn.modules.linear.Linear')]
    """
    return [(name, callable_key(type(child))) for name, child in module.named_modules()]


def sha256_json(value: object) -> str:
    """Hash the canonical JSON text of an encoded value.

    ``json_digest`` and ``state_digest`` encode their inputs differently and share this last
    step. Sorted keys give the same text for equal mappings, and NaN or infinity is rejected.

    Args:
        value: Value made of ``dict``, ``list``, ``str``, ``bool``, ``int``, finite ``float``
            and ``None``.

    Returns:
        The hexadecimal SHA-256 digest.

    Raises:
        ValueError: If the value holds a NaN or infinite float.
    """
    # Sorted keys give the same text for equal mappings. allow_nan=False rejects NaN.
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def json_digest(value: object) -> str:
    """Hash a declaration made of JSON-compatible values.

    Args:
        value: Declaration to hash.

    Returns:
        The hexadecimal SHA-256 digest of the canonical JSON text, with sorted keys.

    Raises:
        TypeError: If the declaration holds a value that is not JSON-compatible.
        ValueError: If the declaration holds a NaN or infinite float.
    """
    return sha256_json(to_json_value(value))


def stage_digest(stage: TrainingStage) -> str:
    """Hash the stage's declared fields and caller-supplied version.

    Args:
        stage: Stage of a training plan.

    Returns:
        The hexadecimal SHA-256 digest of the stage declaration.
    """
    # Hash only the fields that the stage declares as its identity.
    return json_digest(stage._identity_fields())


def transition_digest(
    prefix: list[str], source_sha256: str, *, extra_sources: Mapping[str, str] | None = None
) -> str:
    """Key a transition by the plan prefix and the supplied input digests.

    Args:
        prefix: Digests that identify the plan up to the transition.
        source_sha256: Digest of the checkpoint that starts this stage.
        extra_sources: Digests of other input files, by name.

    Returns:
        The hexadecimal SHA-256 digest of the prefix and the input digests.
    """
    # Copy the extra digests into a plain dict, so that any mapping type hashes the same.
    payload = {
        "prefix": prefix,
        "source": source_sha256,
        "extra_sources": dict(extra_sources or {}),
    }
    return json_digest(payload)


def callable_key(value: object) -> str:
    """Return ``"<module>.<qualname>"`` of a class or function.

    Args:
        value: Class, function or other object. An object without ``__qualname__`` is
            named by its type.

    Returns:
        The qualified name.
    """
    # Fall back to the type's names for an object that has no names of its own.
    module = getattr(value, "__module__", type(value).__module__)
    name = getattr(value, "__qualname__", type(value).__qualname__)
    return f"{module}.{name}"


def _setting_value(value: object) -> object:
    """Convert a training or loader setting to a value that compares by content.

    Args:
        value: A declared option or a callback used during training.

    Returns:
        A JSON-compatible value. Callables are named, dataclasses become a field mapping,
        and other values that JSON cannot hold become their class name.

    Raises:
        ValueError: If the setting holds a NaN or infinite float.
    """
    # Mapping keys need not be strings, so store the items as a list of pairs. Sorting
    # by the JSON text of each key makes the result independent of insertion order.
    if isinstance(value, Mapping):
        entries = [
            (_setting_value(key), _setting_value(item)) for key, item in value.items()
        ]

        def key_text(entry: tuple[object, object]) -> str:
            return json.dumps(entry[0], sort_keys=True)

        return {"mapping": sorted(entries, key=key_text)}

    # Convert sequences item by item, and store paths, dtypes and devices as text.
    if isinstance(value, (tuple, list)):
        return [_setting_value(item) for item in value]
    if isinstance(value, (Path, torch.dtype, torch.device)):
        return str(value)

    # Name callables instead of reading their code. This check comes before the dataclass
    # check, so a callable dataclass instance is named too.
    if callable(value):
        return {"callable": callable_key(value)}

    # Describe a dataclass instance by its fields. A dataclass type is callable and was
    # named above.
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _setting_value(getattr(value, field.name)) for field in fields(value)
        }

    # Store any other JSON-compatible value as it is.
    try:
        return to_json_value(value)
    except TypeError:
        # The caller's data_version covers settings that cannot be compared.
        return {"opaque": callable_key(type(value))}


def training_step_config(step: object) -> dict[str, object]:
    """Describe the declared step settings that affect exact epoch continuation.

    Args:
        step: The step attached to the engine.

    Returns:
        Names of callbacks and the settings of built-in losses, transforms and
        sequence operations. The caller versions custom code and captured values.
    """
    # Avoid importing the engine when reading loader settings or model metadata.
    from pyTorchAutoForge.optimization.training.loss_terms import (
        DistillationLoss,
        MeanLoss,
        NTXentLoss,
    )
    from pyTorchAutoForge.optimization.training.training_step import TrainingStep

    # Identify custom steps by type. Their mutable state uses the component registry.
    settings: dict[str, object] = {"class": callable_key(type(step))}
    if not isinstance(step, TrainingStep):
        return settings

    # Compare named callbacks without inspecting source code or serializing closures.
    for name in ("forward", "objective", "reduce_window", "metrics", "sequence"):
        settings[name] = _setting_value(getattr(step, name, None))

    # Capture coefficients, temperatures and field selectors in forward order.
    terms: list[dict[str, object]] = []
    for loss in step.losses:
        term: dict[str, object] = {"callable": callable_key(loss)}
        if isinstance(loss, (MeanLoss, DistillationLoss, NTXentLoss)):
            for field in fields(loss):
                term[field.name] = _setting_value(getattr(loss, field.name))

        # PyTorch stores reduction options outside the criterion's state_dict.
        if isinstance(loss, MeanLoss):
            term["criterion"] = loss.criterion_settings()

        terms.append(term)

    settings["losses"] = terms

    # Compare target units even when no transform module has buffers to restore.
    pair = step.paired_batch
    if pair is not None:
        settings["paired"] = {
            "augmentation": _setting_value(pair.augmentation),
            "augment_validation": pair.augment_validation,
            "augmentation_grad_enabled": pair.augmentation_grad_enabled,
            "augmentation_stages": _setting_value(pair.augmentation_stages),
            "target_scale": pair.target_scale.tolist() if pair.target_scale is not None else None,
        }

    return settings


def describe_loader_callable(value: object) -> dict[str, object]:
    """Describe a collate or worker-init callable by its name and settings.

    Args:
        value: Function, bound method, ``functools.partial``, class or callable object.

    Returns:
        ``{"callable": name}``, with a ``"configuration"`` entry when the callable has
        settings. A ``partial`` gives the description of its function plus its arguments.

    Raises:
        ValueError: If a setting holds a NaN or infinite float.
    """
    # A partial adds bound arguments to another callable, so describe both.
    if isinstance(value, partial):
        return {
            "callable": describe_loader_callable(value.func),
            "args": _setting_value(value.args),
            "kwargs": _setting_value(value.keywords),
        }

    # An object that describes its own configuration takes precedence over inspection.
    description: dict[str, object] = {"callable": callable_key(value)}
    identity_payload = getattr(value, "identity_payload", None)
    if callable(identity_payload):
        description["configuration"] = _setting_value(identity_payload())
        return description

    # Compare loader settings without reading source or captures.
    # Functions and methods contribute their default argument values. Callable objects
    # contribute their instance attributes, from __dict__ and from __slots__ of every
    # class in the MRO. A class contributes nothing beyond its name.
    configuration: dict[str, object] = {}
    if isinstance(value, (FunctionType, BuiltinFunctionType, MethodType)):
        for name in ("__defaults__", "__kwdefaults__"):
            defaults = getattr(value, name, None)
            if defaults is not None:
                configuration[name] = defaults

    elif not isinstance(value, type):
        # Read the instance attributes stored in __dict__.
        namespace = getattr(value, "__dict__", None)
        if isinstance(namespace, dict):
            configuration.update(namespace)

        # Read the attributes stored in __slots__ of each class that declares them.
        for owner in type(value).__mro__:
            if "__slots__" not in vars(owner):
                continue

            # Key each slot by the class that declares it, so that equal slot names in
            # different classes stay apart. hasattr skips slots that hold no value.
            for name, descriptor in vars(owner).items():
                is_filled_slot = isinstance(descriptor, MemberDescriptorType) and hasattr(
                    value, name
                )
                if is_filled_slot:
                    key = f"{owner.__module__}.{owner.__qualname__}.{name}"
                    configuration[key] = getattr(value, name)

    # Leave out the configuration entry when there are no settings.
    if configuration:
        description["configuration"] = _setting_value(configuration)
    return description
