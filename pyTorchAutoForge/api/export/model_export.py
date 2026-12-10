"""Export trusted PyTorch checkpoints as single-file ONNX models."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import stat
import tempfile

from google.protobuf.descriptor import FieldDescriptor
from google.protobuf.message import Message
import onnx
import torch


_SUPPORTED_DTYPE_NAMES = frozenset(
    {"bool", "float16", "float32", "float64", "int8", "int16", "int32", "int64", "uint8"}
)
_SINGLE_FILE_ERROR = (
    "ptaf exports single-file ONNX models only. "
    "Export a model under 2 GiB with all weights stored in the ONNX file."
)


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
        loader: Absolute ``module:function`` for a state-dictionary checkpoint.
        output_names: ONNX output names in return order.
        run_onnx_check: Run the ONNX checker before publication.
        run_onnxruntime_smoke: Run one ONNX Runtime CPU inference before publication.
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
    run_onnxruntime_smoke: bool = True
    overwrite: bool = False
    report_path: Path | None = None

    def __post_init__(self) -> None:
        suffix_ = self.checkpoint_path.suffix.lower()
        if suffix_ not in {".pt", ".pth"}:
            raise _ModelExportConfigurationError("Checkpoint path must end with .pt or .pth.")
        if self.output_path.suffix.lower() != ".onnx":
            raise _ModelExportConfigurationError("Output path must end with .onnx.")
        if self.report_path is not None and self.report_path.suffix.lower() != ".json":
            raise _ModelExportConfigurationError("Report path must end with .json.")
        if suffix_ == ".pth" and self.loader is None:
            raise _ModelExportConfigurationError(".pth checkpoints require --loader module:function.")
        if suffix_ == ".pt" and self.loader is not None:
            raise _ModelExportConfigurationError("--loader is only valid for .pth files.")
        if self.loader is not None:
            module_, _, function_ = self.loader.partition(":")
            if not function_.isidentifier() or not all(
                part_.isidentifier() for part_ in module_.split(".")
            ):
                raise _ModelExportConfigurationError("Use an absolute module:function loader name.")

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
        try:
            for staged_, destination_ in (
                (staged_onnx_, request.output_path), (staged_report_, report_path_)
            ):
                publish_(staged_, destination_)
        except FileExistsError as error_:
            if request.overwrite:
                raise
            raise _ModelExportConfigurationError(f"Refusing to overwrite '{destination_}'.") from error_

    return request.output_path


class _ModelExportConfigurationError(ValueError):
    """Identify invalid request settings and destinations."""


def _Check_destinations(request: ModelExportRequest, report_path: Path) -> None:
    checkpoint_ = request.checkpoint_path
    if not checkpoint_.is_file():
        raise _ModelExportConfigurationError(f"Checkpoint file not found: {checkpoint_}")
    checkpoint_resolved_ = checkpoint_.resolve()
    resolved_paths_: list[Path] = []
    for path_ in (request.output_path, report_path):
        for parent_ in path_.parents:
            if os.path.lexists(parent_) and not parent_.is_dir():
                raise _ModelExportConfigurationError(f"Expected a directory at '{parent_}'.")
        try:
            resolved_ = path_.resolve()
            aliases_checkpoint_ = resolved_ == checkpoint_resolved_ or (
                path_.exists() and checkpoint_.exists() and path_.samefile(checkpoint_)
            )
        except (OSError, RuntimeError) as error_:
            raise _ModelExportConfigurationError(
                f"Could not resolve destination '{path_}': {error_}"
            ) from error_
        if aliases_checkpoint_:
            raise _ModelExportConfigurationError(f"Destination '{path_}' is the checkpoint.")
        resolved_paths_.append(resolved_)

        if os.path.lexists(path_):
            if not request.overwrite:
                raise _ModelExportConfigurationError(f"Refusing to overwrite '{path_}'.")
            if not path_.is_file():
                raise _ModelExportConfigurationError(f"Destination '{path_}' must be a file.")

    output_resolved_, report_resolved_ = resolved_paths_
    if output_resolved_ in report_resolved_.parents or report_resolved_ in output_resolved_.parents:
        raise _ModelExportConfigurationError("One destination is an ancestor of the other.")


def _Stage_export(request: ModelExportRequest, report_path: Path, staging: ExitStack) -> tuple[Path, Path]:
    checkpoint_ = request.checkpoint_path
    source_ = _Describe_file(checkpoint_)
    bundle_ = _Load_bundle(request)
    names_ = tuple(spec_.name for spec_ in request.input_specs)
    samples_ = tuple(sample_.to(request.device) for sample_ in bundle_.sample_inputs)
    model_ = bundle_.model.to(request.device)
    model_.eval()

    # Keep both staged files on the filesystems where they will be published.
    model_dir_ = _Stage_directory(staging, request.output_path.parent)
    staged_onnx_ = model_dir_ / request.output_path.name

    # Measure the mode a new file gets under the umask and inherited ACL.
    probe_ = model_dir_ / ".mode"
    probe_.touch(exist_ok=False)
    mode_ = stat.S_IMODE(probe_.stat().st_mode)
    probe_.unlink()

    # TorchScript checkpoints require the legacy exporter.
    with torch.inference_mode():
        torch.onnx.export(
            model_, samples_, str(staged_onnx_),
            input_names=list(names_), output_names=list(request.output_names),
            dynamic_axes=bundle_.dynamic_axes or None, opset_version=request.opset_version,
            dynamo=False,
        )

    # Reject sidecars and external references before validation can read weights.
    if staged_onnx_.stat().st_size >= onnx.checker.MAXIMUM_PROTOBUF or any(
        entry_ != staged_onnx_ for entry_ in model_dir_.iterdir()
    ):
        raise RuntimeError(_SINGLE_FILE_ERROR)
    # Allow validation to read the graph even under a restrictive umask.
    staged_onnx_.chmod(0o600)
    exported_ = onnx.load(staged_onnx_, load_external_data=False)
    if _Contains_external_data(exported_):
        raise RuntimeError(_SINGLE_FILE_ERROR)
    contract_ = _Describe_graph(exported_.graph, request, names_, bundle_.dynamic_axes)
    if request.run_onnx_check:
        onnx.checker.check_model(str(staged_onnx_), full_check=True)
    runtime_version_: str | None = None
    if request.run_onnxruntime_smoke:
        from pyTorchAutoForge.api.onnx import OnnxRuntimeApi

        runtime_ = OnnxRuntimeApi(onnx_filepath=str(staged_onnx_))
        runtime_.forward(dict(zip(names_, samples_)), providers=["CPUExecutionProvider"])
        from onnxruntime import __version__ as runtime_version_

    report_dir_ = model_dir_
    if report_path.parent.resolve() != request.output_path.parent.resolve():
        report_dir_ = _Stage_directory(staging, report_path.parent)
    staged_report_ = report_dir_ / report_path.name
    output_ = _Describe_file(staged_onnx_, request.output_path)
    report_ = _Build_report(request, source_, output_, contract_, runtime_version_)
    staged_report_.write_text(json.dumps(report_, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if _Sha256(checkpoint_) != source_["sha256"]:
        raise RuntimeError(f"Checkpoint changed during export: {checkpoint_}")
    staged_onnx_.chmod(mode_)
    staged_report_.chmod(mode_)
    return staged_onnx_, staged_report_


def _Describe_file(path: Path, destination: Path | None = None) -> dict[str, object]:
    return {"path": str(destination or path), "sha256": _Sha256(path), "size_bytes": path.stat().st_size}


def _Sha256(path: Path) -> str:
    # Stream the artifact to avoid allocating another copy of the model.
    digest_ = hashlib.sha256()
    with path.open("rb") as file_:
        for chunk_ in iter(lambda: file_.read(1024 * 1024), b""):
            digest_.update(chunk_)
    return digest_.hexdigest()


def _Load_bundle(request: ModelExportRequest) -> ModelExportBundle:
    if request.loader is None:
        # Supply the samples that a TorchScript checkpoint does not contain.
        model_ = torch.jit.load(str(request.checkpoint_path), map_location=request.device)
        samples_ = tuple(
            torch.zeros(spec_.shape, dtype=getattr(torch, spec_.dtype), device=request.device)
            for spec_ in request.input_specs
        )
        return ModelExportBundle(model_, samples_)

    module_, function_ = request.loader.split(":")
    loader_ = getattr(importlib.import_module(module_), function_)
    bundle_ = loader_(request)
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
    shapes_ = {spec_.name: spec_.shape for spec_ in request.input_specs}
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
            symbolic_ = {axis_ for axis_, size_ in enumerate(shape_) if isinstance(size_, str)}
            if missing_ := axes_.keys() - symbolic_:
                raise ValueError(f"Dynamic axes {sorted(missing_)} for {kind_} '{name_}' need symbols.")
            declared_ = shapes_.get(name_) if kind_ == "input" else None
            if declared_ is not None and (
                len(shape_) != len(declared_) or any(
                    size_ != expected_ for axis_, (size_, expected_) in enumerate(zip(shape_, declared_))
                    if axis_ not in axes_
                )
            ):
                raise ValueError(f"Input '{name_}' has shape {shape_}. Expected {declared_} on static axes.")
            dtype_ = onnx.helper.tensor_dtype_to_np_dtype(tensor_.elem_type)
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
            "checkpoint_kind": "state_dict" if request.loader else "torchscript",
            "identifier": request.loader or "torchscript",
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
            "onnxruntime_smoke": "passed" if request.run_onnxruntime_smoke else "skipped",
        },
    }
