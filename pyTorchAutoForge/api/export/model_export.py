"""Export trusted PyTorch checkpoints as single-file ONNX models."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import platform
import stat
import tempfile
from typing import Any

from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import Message
import numpy as np
import onnx
import torch

from pyTorchAutoForge._file_io import Sha256


_SUPPORTED_DTYPE_NAMES = frozenset(
    {"bool", "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8"}
)
_SINGLE_FILE_ERROR = (
    "ptaf exports single-file ONNX models only. "
    "Export a model under 2 GiB with all weights stored in the ONNX file."
)


class OnnxOpsetMismatchError(RuntimeError):
    """Report a missing, ambiguous or different ONNX default-domain opset."""


@dataclass(frozen=True)
class ModelInputSpec:
    """Describe one sample input used to export an ONNX graph.

    Args:
        name: ONNX graph input name.
        dtype: PyTorch scalar type name.
        shape: Positive dimensions of the sample tensor.
    """

    name: str
    dtype: str
    shape: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.name or self.name != self.name.strip():
            raise _ModelExportConfigurationError("Input names must be nonempty and trimmed.")
        if self.dtype not in _SUPPORTED_DTYPE_NAMES:
            supported_ = ", ".join(sorted(_SUPPORTED_DTYPE_NAMES))
            raise _ModelExportConfigurationError(
                f"Unsupported input dtype '{self.dtype}'. Supported dtypes are {supported_}."
            )
        if not self.shape or any(
            isinstance(size_, bool) or not isinstance(size_, int) or size_ <= 0
            for size_ in self.shape
        ):
            raise _ModelExportConfigurationError(f"Input '{self.name}' needs positive dimensions.")


@dataclass(frozen=True)
class ModelExportRequest:
    """Describe an ONNX export from a trusted checkpoint.

    Args:
        checkpoint_path: TorchScript ``.pt`` or state-dictionary ``.pth`` file.
        output_path: Destination ONNX file.
        input_specs: Sample inputs in model call order.
        device: PyTorch device for model loading and export.
        opset_version: ONNX operator-set version for the TorchScript exporter.
        loader: Trusted ``module:function`` returning an export bundle for a .pth file.
        factory: Trusted constructor for a .pth file with metadata. Provide this or
            ``loader``. Constructor arguments come from the matching .pth.json file.
        output_names: ONNX output names in return order.
        run_onnx_check: Run the ONNX checker before publication.
        run_onnxruntime_check: Compare every ONNX Runtime CPU output against the
            PyTorch model for the sample inputs before publication.
        overwrite: Replace existing output and report files.
        report_path: Optional JSON path. Defaults to ``<output>.json``.
    """

    checkpoint_path: Path
    output_path: Path
    input_specs: tuple[ModelInputSpec, ...]
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    opset_version: int = 17
    loader: str | None = None
    output_names: tuple[str, ...] = ("output",)
    run_onnx_check: bool = True
    run_onnxruntime_check: bool = True
    overwrite: bool = False
    report_path: Path | None = None
    factory: str | None = None

    def __post_init__(self) -> None:
        suffix_ = self.checkpoint_path.suffix.lower()
        if suffix_ not in {".pt", ".pth"}:
            raise _ModelExportConfigurationError("Checkpoint path must end with .pt or .pth.")
        if self.output_path.suffix.lower() != ".onnx":
            raise _ModelExportConfigurationError("Output path must end with .onnx.")
        if self.report_path is not None and self.report_path.suffix.lower() != ".json":
            raise _ModelExportConfigurationError("Report path must end with .json.")
        # Only the caller can authorize a module import. Never infer one from a file.
        if suffix_ == ".pth":
            from pyTorchAutoForge.optimization.training._detail.model_state_files import (
                validate_import_path,
            )

            if (self.factory is None) == (self.loader is None):
                raise _ModelExportConfigurationError(
                    "For .pth choose either --loader module:function or --factory module:callable."
                )
            target_ = self.factory if self.factory is not None else self.loader
            try:
                validate_import_path(target_ or "")
            except (TypeError, ValueError) as error_:
                raise _ModelExportConfigurationError(
                    f"Invalid loader or factory. {error_}"
                ) from error_
        elif self.loader is not None or self.factory is not None:
            raise _ModelExportConfigurationError("--loader and --factory require a .pth file.")

        # Assign names unambiguously when tracing positional model inputs.
        input_names_ = tuple(spec_.name for spec_ in self.input_specs)
        for kind_, names_ in (("input", input_names_), ("output", self.output_names)):
            if not names_ or len(set(names_)) != len(names_):
                raise _ModelExportConfigurationError(f"Provide unique model {kind_} names.")
        if any(not name_ or name_ != name_.strip() for name_ in self.output_names):
            raise _ModelExportConfigurationError("Output names must be nonempty and trimmed.")

        # Use the opset range supported by the installed TorchScript exporter.
        from torch.onnx import _constants

        minimum_ = _constants.ONNX_MIN_OPSET
        maximum_ = _constants.ONNX_TORCHSCRIPT_EXPORTER_MAX_OPSET
        opset_ = self.opset_version
        if isinstance(opset_, bool) or not isinstance(opset_, int) or not minimum_ <= opset_ <= maximum_:
            raise _ModelExportConfigurationError(
                f"ONNX opset {opset_} is outside the supported range {minimum_} to {maximum_}."
            )

        if not isinstance(self.device, torch.device):
            raise _ModelExportConfigurationError("Export device must be a torch.device.")


@dataclass(frozen=True)
class ModelExportBundle:
    """Hold the model, sample tensors and dynamic axes returned by a loader.

    Args:
        model: Reconstructed PyTorch module.
        sample_inputs: Sample tensors in model call order.
        dynamic_axes: Symbolic dimension names keyed by graph value and axis.
    """

    model: torch.nn.Module
    sample_inputs: tuple[torch.Tensor, ...]
    dynamic_axes: dict[str, dict[int, str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.model, torch.nn.Module):
            raise ValueError("The export bundle needs a torch.nn.Module.")
        if any(not isinstance(sample_, torch.Tensor) for sample_ in self.sample_inputs):
            raise ValueError("Every sample input must be a torch.Tensor.")


#: Callable that reconstructs a trusted state-dictionary checkpoint.
ModelExportLoader = Callable[[ModelExportRequest], ModelExportBundle]


def Parse_model_input_spec(value: str) -> ModelInputSpec:
    """Parse a sample input declaration.

    Args:
        value: Input written as ``name:dtype:dim,dim,...``.

    Returns:
        The validated sample input specification.

    Raises:
        ValueError: If the input declaration is invalid.

    Example:
        >>> print(Parse_model_input_spec("image:float32:1,1,32,32"))
        ModelInputSpec(name='image', dtype='float32', shape=(1, 1, 32, 32))
    """
    try:
        name_, dtype_, shape_text_ = value.split(":")
        shape_ = tuple(int(size_) for size_ in shape_text_.split(","))
    except ValueError as error_:
        raise _ModelExportConfigurationError(
            "Input specifications must use name:dtype:dim,dim,... format."
        ) from error_
    return ModelInputSpec(name_, dtype_, shape_)


def Export_model_to_onnx(request: ModelExportRequest) -> Path:
    """Export a trusted checkpoint and publish its ONNX file and JSON report.

    Args:
        request: Checkpoint, export settings and graph declaration.

    Returns:
        Path to the published ONNX file.

    Raises:
        ValueError: If a destination, loader result or graph declaration is invalid.
        RuntimeError: If the checkpoint changes or export fails.
        ImportError: If the ONNX Runtime smoke check needs a missing dependency.
        OSError: If an artifact cannot be read or written.

    Example:
        See the Python API example in :ref:`export-from-the-command-line`.
    """
    report_path_ = request.report_path or Path(f"{request.output_path}.json")
    _Check_destinations(request, report_path_)
    with ExitStack() as staging_:
        try:
            staged_onnx_, staged_report_ = _Stage_export(request, report_path_, staging_)
        except _ModelExportConfigurationError as error_:
            # Request validation triggered by model code is an export failure.
            raise RuntimeError(str(error_)) from error_

        # Trusted model code can change paths before publication.
        _Check_destinations(request, report_path_)
        publish_ = os.replace if request.overwrite else os.link
        for staged_, destination_ in (
            (staged_onnx_, request.output_path), (staged_report_, report_path_)
        ):
            try:
                publish_(staged_, destination_)
            except FileExistsError as error_:
                if request.overwrite:
                    raise
                raise _ModelExportConfigurationError(
                    f"Refusing to overwrite '{destination_}'."
                ) from error_

    return request.output_path


class _ModelExportConfigurationError(ValueError):
    """Identify invalid request settings and destinations."""


def _Check_destinations(request: ModelExportRequest, report_path: Path) -> None:
    checkpoint_ = request.checkpoint_path
    if not checkpoint_.is_file():
        raise _ModelExportConfigurationError(f"Checkpoint file not found: {checkpoint_}")
    # Reserve both parts of the input even when the caller permits overwriting outputs.
    sources_ = [checkpoint_]
    if checkpoint_.suffix.lower() == ".pth":
        from pyTorchAutoForge.optimization.training._detail.model_state_files import sidecar_path

        sources_.append(sidecar_path(checkpoint_))
    resolved_paths_: list[Path] = []
    for path_ in (request.output_path, report_path):
        for parent_ in path_.parents:
            if os.path.lexists(parent_) and not parent_.is_dir():
                raise _ModelExportConfigurationError(f"Expected a directory at '{parent_}'.")
        try:
            resolved_ = path_.resolve()
            aliases_checkpoint_ = any(
                resolved_ == source_.resolve()
                or (path_.exists() and source_.exists() and path_.samefile(source_))
                for source_ in sources_
            )
        except (OSError, RuntimeError) as error_:
            raise _ModelExportConfigurationError(
                f"Could not resolve destination '{path_}': {error_}"
            ) from error_
        if aliases_checkpoint_:
            raise _ModelExportConfigurationError(
                f"Destination '{path_}' is the checkpoint or its metadata sidecar."
            )
        resolved_paths_.append(resolved_)

        if os.path.lexists(path_):
            if not request.overwrite:
                raise _ModelExportConfigurationError(f"Refusing to overwrite '{path_}'.")
            if not path_.is_file():
                raise _ModelExportConfigurationError(f"Destination '{path_}' must be a file.")

    output_resolved_, report_resolved_ = resolved_paths_
    if output_resolved_ == report_resolved_:
        raise _ModelExportConfigurationError("Choose different model and report destinations.")
    if output_resolved_ in report_resolved_.parents or report_resolved_ in output_resolved_.parents:
        raise _ModelExportConfigurationError("One destination is an ancestor of the other.")


def _Stage_export(request: ModelExportRequest, report_path: Path, staging: ExitStack) -> tuple[Path, Path]:
    checkpoint_ = request.checkpoint_path
    source_ = _Describe_file(checkpoint_)
    inputs_ = {checkpoint_: source_}
    if request.factory is not None:
        from pyTorchAutoForge.optimization.training._detail.model_state_files import sidecar_path

        # A change in the constructor arguments can alter a model without changing its weights.
        sidecar_ = sidecar_path(checkpoint_)
        inputs_[sidecar_] = _Describe_file(sidecar_)
        source_["metadata"] = inputs_[sidecar_]
    bundle_ = Load_model_export_bundle(request)
    names_ = tuple(spec_.name for spec_ in request.input_specs)
    samples_ = tuple(sample_.to(request.device) for sample_ in bundle_.sample_inputs)
    model_ = bundle_.model.to(request.device)
    from pyTorchAutoForge.api.torch.torchModulesIO import _Set_evaluation_mode

    _Set_evaluation_mode(model_)

    # Trace the model with positional arguments, including for TorchScript checkpoints.
    with torch.inference_mode():
        staged_onnx_, exported_, _ = _Stage_onnx(
            staging, request.output_path, model_, samples_,
            opset_version=request.opset_version, dynamo=False,
            input_names=list(names_), output_names=list(request.output_names),
            dynamic_axes=bundle_.dynamic_axes,
        )
    model_dir_ = staged_onnx_.parent

    # Measure the mode a new file gets under the umask and inherited ACL.
    probe_ = model_dir_ / ".mode"
    probe_.touch(exist_ok=False)
    mode_ = stat.S_IMODE(probe_.stat().st_mode)
    probe_.unlink()

    # Check the exported signature and any requested inference before publication.
    contract_ = _Describe_graph(exported_.graph, request, names_, bundle_.dynamic_axes)
    if request.run_onnx_check:
        onnx.checker.check_model(str(staged_onnx_), full_check=True)
    runtime_version_: str | None = None
    if request.run_onnxruntime_check:
        from pyTorchAutoForge.api.onnx import OnnxRuntimeApi

        runtime_ = OnnxRuntimeApi(onnx_filepath=str(staged_onnx_))
        outputs_ = runtime_.forward(dict(zip(names_, samples_)), providers=["CPUExecutionProvider"])
        with torch.inference_mode():
            _Check_onnx_outputs(model_(*samples_), outputs_)
        import onnxruntime

        runtime_version_ = onnxruntime.__version__

    report_dir_ = model_dir_
    if report_path.parent.resolve() != request.output_path.parent.resolve():
        report_dir_ = _Stage_directory(staging, report_path.parent)
    staged_report_ = report_dir_ / report_path.name
    output_ = _Describe_file(staged_onnx_, request.output_path)
    report_ = _Build_report(request, source_, output_, contract_, runtime_version_)
    staged_report_.write_text(json.dumps(report_, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for path_, description_ in inputs_.items():
        if Sha256(path_) != description_["sha256"]:
            raise RuntimeError(f"Checkpoint changed during export: {path_}")
    staged_onnx_.chmod(mode_)
    staged_report_.chmod(mode_)
    return staged_onnx_, staged_report_


def _Check_onnx_outputs(reference: object, outputs: Mapping[str, np.ndarray]) -> None:
    """Check all runtime results against PyTorch in graph return order.

    Args:
        reference: Tensor, array or nested model output from the same input.
        outputs: ONNX Runtime arrays in graph order, keyed by output name.

    Raises:
        ValueError: If the number of outputs differs or a reference is not a tensor or array.
        RuntimeError: If a name's shape, dtype or values disagree with the reference.
    """
    from torch.utils._pytree import tree_leaves

    # Both exporters flatten structured returns and omit absent optional tensors.
    expected_ = [item_ for item_ in tree_leaves(reference) if item_ is not None]
    if not expected_ or len(expected_) != len(outputs):
        raise ValueError(f"Expected {len(expected_)} outputs, ONNX Runtime returned {len(outputs)}.")
    for (name_, actual_), sample_ in zip(outputs.items(), expected_, strict=True):
        if not isinstance(sample_, (torch.Tensor, np.ndarray)):
            raise ValueError(f"Expected a tensor or array for ONNX output {name_!r}.")
        tensor_ = torch.as_tensor(sample_).detach().cpu()

        # Keep labels and masks exact. Permit floating-point roundoff from fused kernels.
        rtol_, atol_ = (1e-4, 1e-5) if tensor_.dtype == torch.float32 else (None, None)
        try:
            torch.testing.assert_close(torch.from_numpy(actual_), tensor_, rtol=rtol_, atol=atol_)
        except AssertionError as error_:
            raise RuntimeError(f"ONNX output {name_!r} differs from PyTorch. {error_}") from error_


def _Stage_onnx(
    staging: ExitStack,
    destination: Path,
    model: torch.nn.Module,
    args: tuple[object, ...],
    *,
    opset_version: int,
    dynamo: bool,
    **options: Any,
) -> tuple[Path, onnx.ModelProto, int]:
    """Export a graph next to its destination without replacing the current model.

    Args:
        staging: Caller context that removes temporary files after validation or failure.
        destination: Final path, used to select the filesystem and filename.
        model: Model on the requested device.
        args: Positional arguments to the model. Wrap a tuple input in a one-item tuple.
        opset_version: Required version of the default ONNX operator set.
        dynamo: Use the torch.export backend when true.
        **options: Additional PyTorch exporter settings specific to the calling API.

    Returns:
        The staged path, loaded graph and verified opset read from the file.

    Raises:
        OnnxOpsetMismatchError: If the serialized default-domain opset differs.
        RuntimeError: If the exporter fails or requires external tensor data.
        ValueError: If a requested symbolic dimension is missing or changed.
    """
    # Give each attempt its own directory so a failed Dynamo export cannot supply
    # the file or external weights for a later TorchScript attempt.
    path_ = _Stage_directory(staging, destination.parent) / destination.name
    options.setdefault("external_data", False)
    # Dynamo infers names like s0 from dynamic_axes. Supply named dimensions
    # to torch.export so the graph keeps the caller's symbols on derived outputs.
    axes_ = options.get("dynamic_axes")
    if not axes_:
        # Keep static graphs out of Dynamo's dynamic-axis conversion.
        options.pop("dynamic_axes", None)
    elif dynamo and "dynamic_shapes" not in options and all(
        isinstance(value_, Mapping) for value_ in axes_.values()
    ):
        shapes_ = tuple(
            {axis_: torch.export.Dim(symbol_) for axis_, symbol_ in axes_.get(name_, {}).items()}
            for name_ in options["input_names"]
        )
        # The handler passes a pair of tensors as one positional argument.
        options["dynamic_shapes"] = (shapes_,) if len(args) == 1 and isinstance(args[0], tuple) else shapes_
        del options["dynamic_axes"]

    # Let the exporter handle its own optimize and save options exactly once.
    torch.onnx.export(
        model, args, str(path_), opset_version=opset_version, dynamo=dynamo, **options
    )

    # Read the file itself so a backend cannot silently change the requested opset.
    graph_, version_ = _Load_and_check_onnx(path_, opset_version, axes_)
    return path_, graph_, version_


def _Load_and_check_onnx(
    path: Path,
    opset_version: int,
    dynamic_axes: Mapping[str, Mapping[int, str] | Sequence[int]] | None = None,
) -> tuple[onnx.ModelProto, int]:
    """Check a staged graph after serialization or post-processing.

    Args:
        path: Graph in a private staging directory.
        opset_version: Required default-domain opset.
        dynamic_axes: Dimensions that must stay symbolic, by graph input or output name.

    Returns:
        The graph and the version that the file declares.

    Raises:
        OnnxOpsetMismatchError: If the file omits or changes the requested version.
        RuntimeError: If the exporter produced sidecars or an oversized graph.
        ValueError: If a requested dimension is missing, fixed or renamed.
    """
    # Reject both physical sidecars and references to other paths before loading data.
    if path.stat().st_size >= onnx.checker.MAXIMUM_PROTOBUF or any(
        entry_ != path for entry_ in path.parent.iterdir()
    ):
        raise RuntimeError(_SINGLE_FILE_ERROR)
    mode_ = stat.S_IMODE(path.stat().st_mode)
    if not mode_ & stat.S_IRUSR:
        path.chmod(mode_ | stat.S_IRUSR)
    graph_ = onnx.load(path, load_external_data=False)
    if _Contains_external_data(graph_):
        raise RuntimeError(_SINGLE_FILE_ERROR)

    # Ignore extension domains. ONNX uses the empty string for its default domain.
    versions_ = sorted({
        entry_.version for entry_ in graph_.opset_import if entry_.domain in ("", "ai.onnx")
    })
    if versions_ != [opset_version]:
        raise OnnxOpsetMismatchError(
            f"Requested ONNX opset {opset_version}, but {path.name!r} declares "
            f"default-domain opset(s) {versions_}. Choose an exporter that supports the request."
        )

    # Check the final on-disk contract even when the optional checker is off.
    # Relabeling a fixed dimension cannot undo specialization inside the graph.
    if dynamic_axes:
        values_ = {value_.name: value_ for value_ in (*graph_.graph.input, *graph_.graph.output)}
        for name_, axes_ in dynamic_axes.items():
            if name_ not in values_:
                raise ValueError(f"Unknown ONNX input or output in dynamic_axes: {name_!r}.")
            dims_ = values_[name_].type.tensor_type.shape.dim
            for axis_ in axes_:
                if not 0 <= axis_ < len(dims_):
                    raise ValueError(
                        f"Cannot assign a symbol to axis {axis_} of {name_!r} with rank {len(dims_)}."
                    )
                symbol_ = dims_[axis_].dim_param
                if not symbol_:
                    raise ValueError(
                        f"ONNX {name_!r} axis {axis_} needs a symbol. Use a sample size "
                        "greater than one on dynamic axes or choose static axes."
                    )
                if isinstance(axes_, Mapping) and symbol_ != axes_[axis_]:
                    raise ValueError(
                        f"ONNX {name_!r} axis {axis_} has symbol {symbol_!r}. Expected {axes_[axis_]!r}."
                    )
    return graph_, versions_[0]


def _Describe_file(path: Path, destination: Path | None = None) -> dict[str, object]:
    return {"path": str(destination or path), "sha256": Sha256(path), "size_bytes": path.stat().st_size}


def _Load_from_factory(
    request: ModelExportRequest, factory: str,
) -> tuple[torch.nn.Module, dict[str, dict[int, str]]]:
    """Check the saved signature before invoking a caller-selected constructor.

    Args:
        request: Export declarations, including the concrete sample sizes.
        factory: Trusted import path supplied in the request.

    Returns:
        The restored module and symbolic input axes from the sidecar.

    Raises:
        ValueError: If reconstruction or the requested graph disagrees with the model.
    """
    from pyTorchAutoForge.api.torch import LoadModel
    from pyTorchAutoForge.optimization.training import read_model_metadata

    metadata_ = read_model_metadata(request.checkpoint_path)
    if metadata_.factory is None:
        raise ValueError("Save the model with ModelMetadata(factory=...) or provide --loader.")
    if metadata_.factory.target != factory:
        raise ValueError("The requested factory does not match the model metadata.")
    if metadata_.outputs and metadata_.outputs != request.output_names:
        raise ValueError(f"Expected output names {metadata_.outputs} from the model metadata.")

    # Use concrete sizes for tracing and keep each repeated symbol consistent across inputs.
    axes_: dict[str, dict[int, str]] = {}
    sizes_: dict[str, int] = {}
    if metadata_.inputs:
        names_ = tuple(spec_.name for spec_ in metadata_.inputs)
        if names_ != tuple(spec_.name for spec_ in request.input_specs):
            raise ValueError(f"Expected input names {names_} from the model metadata.")
        for spec_, sample_ in zip(metadata_.inputs, request.input_specs):
            if spec_.dtype != sample_.dtype or len(spec_.shape) != len(sample_.shape):
                raise ValueError(f"Input '{spec_.name}' needs {spec_.dtype} and shape {spec_.shape}.")
            for axis_, (dim_, size_) in enumerate(zip(spec_.shape, sample_.shape)):
                if isinstance(dim_, str):
                    axes_.setdefault(spec_.name, {})[axis_] = dim_
                    if sizes_.setdefault(dim_, size_) != size_:
                        raise ValueError(f"Use one sample size for dimension '{dim_}'.")
                elif dim_ != size_:
                    raise ValueError(f"Input '{spec_.name}' axis {axis_} requires size {dim_}.")

    # Import the explicit request only after agreement. LoadModel checks the same
    # description again before copying any weights, even if a file was replaced.
    module_, name_ = factory.split(":")
    model_ = getattr(importlib.import_module(module_), name_)(**metadata_.factory.kwargs)
    if not isinstance(model_, torch.nn.Module):
        raise ValueError(f"Factory '{factory}' must return a torch.nn.Module.")
    LoadModel(model_, request.checkpoint_path, expected_metadata=metadata_)
    return model_, axes_


def Load_model_export_bundle(request: ModelExportRequest) -> ModelExportBundle:
    """Load the model and sample inputs that an export request describes.

    A ``loader`` returns the bundle itself. Otherwise the model comes from the TorchScript
    file, or from the request's ``factory`` and the metadata sidecar, and each sample is a
    zero tensor with the declared shape and dtype.

    Args:
        request: Checkpoint, trusted loader or factory, and the declared graph inputs.

    Returns:
        The model, one sample tensor per declared input and the dynamic axes.

    Raises:
        FileNotFoundError: If the checkpoint or its metadata sidecar is missing.
        ValueError: If the loader result, factory metadata, a sample or a dynamic axis
            disagrees with the request.
    """
    if request.loader is not None:
        module_, function_ = request.loader.split(":")
        loader_ = getattr(importlib.import_module(module_), function_)
        bundle_ = loader_(request)
    else:
        from pyTorchAutoForge.api.torch import AutoForgeModuleSaveMode, LoadModel

        # Use the same typed zero inputs for a saved graph and a metadata-backed model.
        dynamic_axes_: dict[str, dict[int, str]] = {}
        if request.factory is None:
            model_ = LoadModel(
                None, request.checkpoint_path, AutoForgeModuleSaveMode.TORCHSCRIPT,
                map_location=request.device,
            )
        else:
            model_, dynamic_axes_ = _Load_from_factory(request, request.factory)
        samples_ = tuple(
            torch.zeros(spec_.shape, dtype=getattr(torch, spec_.dtype), device=request.device)
            for spec_ in request.input_specs
        )
        bundle_ = ModelExportBundle(model_, samples_, dynamic_axes_)

    # Check every bundle before tracing, including the dynamic axes reconstructed above.
    if not isinstance(bundle_, ModelExportBundle):
        raise ValueError(f"Loader '{request.loader}' must return ModelExportBundle.")
    if len(bundle_.sample_inputs) != len(request.input_specs):
        raise ValueError("Provide one sample tensor per input name.")
    for spec_, sample_ in zip(request.input_specs, bundle_.sample_inputs):
        if tuple(sample_.shape) != spec_.shape or sample_.dtype != getattr(torch, spec_.dtype):
            raise ValueError(f"Sample '{spec_.name}' needs shape {spec_.shape} and dtype {spec_.dtype}.")

    # Check declarations before tracing. Output ranks are only known after export.
    input_ranks_ = {spec_.name: len(spec_.shape) for spec_ in request.input_specs}
    for name_, axes_ in bundle_.dynamic_axes.items():
        rank_ = input_ranks_.get(name_)
        if rank_ is None and name_ not in request.output_names:
            raise ValueError(f"Dynamic axes name unknown graph value '{name_}'.")
        for axis_, symbol_ in axes_.items():
            if isinstance(axis_, bool) or not isinstance(axis_, int) or axis_ < 0:
                raise ValueError(f"Invalid axis for '{name_}'. Use a nonnegative integer.")
            if rank_ is not None and axis_ >= rank_:
                raise ValueError(f"Dynamic axis {axis_} is outside input '{name_}' rank {rank_}.")
            if not isinstance(symbol_, str) or not symbol_ or symbol_ != symbol_.strip():
                raise ValueError(f"Axis {axis_} for '{name_}' needs a nonempty, trimmed symbol.")
    return bundle_


def _Stage_directory(stack: ExitStack, parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    directory_ = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".ptaf-", dir=parent)))
    # Keep staging accessible even when the umask removes owner access.
    directory_.chmod(0o700)
    return directory_


def _Contains_external_data(message: Message) -> bool:
    # Visit tensors in initializers, attributes and nested graphs alike.
    if isinstance(message, onnx.TensorProto):
        return message.data_location == onnx.TensorProto.EXTERNAL or bool(message.external_data)
    for field_, value_ in message.ListFields():
        if field_.type != FieldDescriptor.TYPE_MESSAGE:
            continue
        children_ = (value_,) if isinstance(value_, Message) else value_
        if any(_Contains_external_data(child_) for child_ in children_):
            return True
    return False


def _Describe_graph(
    graph: onnx.GraphProto, request: ModelExportRequest, input_names: tuple[str, ...],
    dynamic_axes: dict[str, dict[int, str]],
) -> dict[str, object]:
    # Exclude embedded weights that older opsets list as graph inputs.
    initializers_ = {tensor_.name for tensor_ in graph.initializer}
    initializers_.update(tensor_.values.name for tensor_ in graph.sparse_initializer)
    inputs_ = [value_ for value_ in graph.input if value_.name not in initializers_]
    declared_inputs_ = {spec_.name: spec_ for spec_ in request.input_specs}
    contract_: dict[str, object] = {"dynamic_axes": dynamic_axes}
    for kind_, values_, names_ in (
        ("input", inputs_, input_names), ("output", graph.output, request.output_names)
    ):
        actual_ = tuple(value_.name for value_ in values_)
        if actual_ != names_:
            raise ValueError(f"ONNX {kind_} names {actual_} do not match requested names {names_}.")
        metadata_: list[dict[str, object]] = []
        for value_ in values_:
            name_ = value_.name
            if not value_.type.HasField("tensor_type"):
                raise RuntimeError(f"Only tensor {kind_}s are supported. '{name_}' is not a tensor.")
            tensor_ = value_.type.tensor_type
            shape_ = [
                dim_.dim_value if dim_.HasField("dim_value") else dim_.dim_param or None
                for dim_ in tensor_.shape.dim
            ]
            axes_ = dynamic_axes.get(name_, {})
            spec_ = declared_inputs_.get(name_) if kind_ == "input" else None
            declared_ = spec_.shape if spec_ is not None else None
            if declared_ is not None and (
                len(shape_) != len(declared_) or any(
                    size_ != expected_ for axis_, (size_, expected_) in enumerate(zip(shape_, declared_))
                    if axis_ not in axes_
                )
            ):
                raise ValueError(f"Input '{name_}' has shape {shape_}. Expected {declared_} on static axes.")
            dtype_ = onnx.helper.tensor_dtype_to_np_dtype(tensor_.elem_type)
            if spec_ is not None and str(dtype_) != spec_.dtype:
                raise ValueError(f"Input '{name_}' has dtype {dtype_}. Expected {spec_.dtype}.")
            metadata_.append({"name": name_, "shape": shape_, "dtype": str(dtype_)})
        contract_[f"{kind_}s"] = metadata_
    return contract_


def _Build_report(
    request: ModelExportRequest, source: dict[str, object], output: dict[str, object],
    contract: dict[str, object],
    runtime_version: str | None,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "output": output,
        "loader": {
            "checkpoint_kind": "state_dict" if request.loader or request.factory else "torchscript",
            "identifier": request.loader or request.factory or "torchscript",
        },
        "contract": contract,
        "export": {"device": str(request.device), "opset_version": request.opset_version},
        "tool_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": runtime_version,
        },
        "validation": {
            "onnx_checker": "passed" if request.run_onnx_check else "skipped",
            "onnxruntime_smoke": "passed" if request.run_onnxruntime_check else "skipped",
        },
    }
