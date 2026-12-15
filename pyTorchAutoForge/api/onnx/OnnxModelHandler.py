"""Export PyTorch models and validate ONNX graphs with the requested backend."""

import os
import warnings
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy
import onnx
import torch

from pyTorchAutoForge.api.export.model_export import (
    OnnxOpsetMismatchError,
    _Check_onnx_outputs,
    _Load_and_check_onnx,
    _Stage_onnx,
)
from pyTorchAutoForge.api.runtime._inputs import ModelInputs
from pyTorchAutoForge.model_building.modelBuildingBlocks import AutoForgeModule
from pyTorchAutoForge.utils import numpy_to_torch, timeit_averaged_

if TYPE_CHECKING:
    from pyTorchAutoForge.api.runtime import ModelRuntimeApi


def _Batch_axes(names: dict[str, list[str]]) -> dict[str, dict[int, str]]:
    """Use one dynamic batch dimension for the selected input and output names."""
    return {name_: {0: "batch_size"} for group_ in names.values() for name_ in group_}


class OnnxModelHandler:
    """Utility class to export, validate, and post-process ONNX models.

    Use ``export_onnx`` to select the exporter and ``onnx_forward`` for inference.
    After a successful export, ``saved_opset`` records the version read from disk.

    Notes:
        Export path resolution follows these rules:
            1. If `onnx_export_path` ends with `.onnx`, it is treated as a full
               output file path.
            2. If `onnx_model_name` contains a directory component, it is treated
               as a full output path override.
            3. If `onnx_model_name` is a bare name, it is written into
               `onnx_export_path`.
            4. If no model name is provided and directory mode is used, filename is
               auto-generated as `<base>_<YYYYMMDD_HHMM>.onnx`.
        Existing files are overwritten.

        The requested `opset_version` is enforced on the serialized file: after a
        backend writes the model and again after optional post-processing, the
        default-domain (`""`/`"ai.onnx"`) opset import read from disk must equal
        the request, otherwise `OnnxOpsetMismatchError` is raised. This check runs
        even when `run_export_validation=False`. A mismatch is always raised: it
        does not trigger the legacy fallback (which still handles ordinary dynamo
        export failures), and no automatic version conversion is performed.

        A failed export keeps the previous file and in-memory model. After success
        the handler discards cached ONNX Runtime sessions even if the filename,
        timestamp and file size are unchanged.
    """

    def __init__(self,
                 model: torch.nn.Module | AutoForgeModule | onnx.ModelProto,
                 dummy_input_sample: torch.Tensor | numpy.ndarray | tuple[torch.Tensor, ...],
                 onnx_export_path: str = ".",
                 opset_version: int = 13,
                 run_export_validation: bool = True,
                 generate_report: bool = False,
                 run_onnx_simplify: bool = False,
                 ) -> None:
        """Initialize ONNX handler configuration and model references.

        Args:
            model: Source model, either a torch module or an ONNX proto.
            dummy_input_sample: Default sample used for export and validation when
                no call-time input is provided.
            onnx_export_path: Export directory or explicit `.onnx` file path.
            opset_version: Target ONNX opset for export.
            run_export_validation: Check the graph and compare every runtime output
                with PyTorch on the export sample before publication.
            generate_report: Whether to enable torch exporter report generation.
            run_onnx_simplify: Whether to simplify the exported ONNX model.

        Raises:
            ValueError: If `model` is not torch or ONNX type.
        """
        self.torch_model: torch.nn.Module | None = None
        self.onnx_model: onnx.ModelProto | None = None

        # Allocate model to the correct attribute based on type
        if isinstance(model, torch.nn.Module):
            self.torch_model = model

        elif isinstance(model, onnx.ModelProto):
            self.onnx_model = model

        else:
            raise ValueError(
                "Model must be of base type torch.nn.Module or onnx.ModelProto")

        # Initialize configuration variables
        self.run_export_validation = run_export_validation
        self.onnx_filepath = ""
        self.dummy_input_sample = dummy_input_sample
        self.onnx_export_path = onnx_export_path
        if type(opset_version) is not int or opset_version < 1:
            raise ValueError("opset_version must be a positive integer.")
        self.opset_version = opset_version
        self.saved_opset: int | None = None
        self.IO_names = {"input": ["input"], "output": ["output"]}
        self.dynamic_axes: dict[str, dict[int, str]] | None = None
        self.generate_report = generate_report
        self.torch_version = torch.__version__
        self.run_onnx_simplify = run_onnx_simplify
        self._runtime_api: ModelRuntimeApi | None = None

    def _resolve_model_inputs(self,
                              model_inputs: torch.Tensor | numpy.ndarray | tuple[torch.Tensor, ...] | list[torch.Tensor | numpy.ndarray] | None,
                              ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Resolve model forward inputs and normalize tensor-like values.

        Args:
            model_inputs: Optional model inputs supplied at export call time.

        Returns:
            A normalized tensor or tuple of tensors for exporter consumption.

        Raises:
            ValueError: If no model inputs are available from call-time args or defaults.
        """
        resolved_inputs = model_inputs if model_inputs is not None else self.dummy_input_sample
        if resolved_inputs is None:
            raise ValueError(
                "Model inputs must be provided or dummy input sample must be provided when constructing this class."
            )

        if isinstance(resolved_inputs, (tuple, list)):
            return tuple(numpy_to_torch(sample) for sample in resolved_inputs)
        return numpy_to_torch(resolved_inputs)

    def _resolve_additional_export_kwargs(self,
                                          additional_export_kwargs: dict[str, Any] | None,
                                          ) -> dict[str, Any]:
        """Validate optional extra kwargs for `torch.onnx.export`.

        Args:
            additional_export_kwargs: Extra keyword arguments forwarded to
                `torch.onnx.export`.

        Returns:
            A validated kwargs dictionary.

        Raises:
            TypeError: If `additional_export_kwargs` is not a dictionary.
            ValueError: If unsupported/managed keys are provided.
        """
        if additional_export_kwargs is None:
            return {}

        if not isinstance(additional_export_kwargs, dict):
            raise TypeError(
                "additional_export_kwargs must be a dictionary when provided.")

        forbidden_keys = {
            "model",
            "args",
            "f",
            "dynamo",
            "input_names",
            "output_names",
            "dynamic_axes",
            "verbose",
            "report",
            "opset_version",
        }

        forbidden = sorted(
            set(additional_export_kwargs).intersection(forbidden_keys))

        # Refuse keys that the handler sets itself, so a caller cannot override them silently.
        if forbidden:
            raise ValueError(
                f"Unsupported keys in additional_export_kwargs: {forbidden}. "
                "The handler sets them from the export_onnx arguments or its own attributes."
            )

        return dict(additional_export_kwargs)

    def _resolve_export_target(self, onnx_model_name: str | None = None) -> str:
        """Resolve the final ONNX path without changing the last successful export.

        Args:
            onnx_model_name: Optional name or path override for ONNX output.

        Returns:
            The resolved ONNX output filepath.
        """

        # Helper to ensure a given path ends with .onnx extension, adding it if missing
        def _with_onnx_extension(path_or_name: str) -> str:
            root, ext = os.path.splitext(path_or_name)
            if ext.lower() == ".onnx":
                return path_or_name
            return f"{root if ext else path_or_name}.onnx"

        export_path = str(self.onnx_export_path) if self.onnx_export_path not in (
            None, "") else "."
        export_path_is_file = export_path.lower().endswith(".onnx")

        if onnx_model_name is not None:
            # If a model name is provided, check if it contains a directory component. If it does, treat it as a full path override. If not, write it into the export path directory.
            model_name = str(onnx_model_name)
            model_name_has_dir = os.path.dirname(model_name) != ""

            if model_name_has_dir:
                final_path = _with_onnx_extension(model_name)
            else:
                # If model name is a bare name, write it into the export path directory
                target_dir = os.path.dirname(
                    export_path) if export_path_is_file else export_path
                target_dir = target_dir if target_dir != "" else "."
                final_path = os.path.join(
                    target_dir, _with_onnx_extension(model_name))

        else:
            # If no model name is provided, use export path directly (with extension if it's a file) or generate a timestamped name in the target directory.
            if export_path_is_file:
                final_path = _with_onnx_extension(export_path)
            else:
                target_dir = export_path
                target_dir = target_dir if target_dir != "" else "."
                dir_name = os.path.basename(os.path.normpath(target_dir))
                base_name = "onnx_export" if dir_name in (
                    "", ".", os.path.sep) else dir_name
                timestamp = datetime.now().strftime("%Y%m%d_%H%M")
                final_path = os.path.join(
                    target_dir, f"{base_name}_{timestamp}.onnx")

        return final_path

    def _get_runtime_api(self) -> "ModelRuntimeApi":
        """Return lazy-initialized runtime facade instance."""
        if self._runtime_api is None:
            from pyTorchAutoForge.api.runtime import ModelRuntimeApi

            self._runtime_api = ModelRuntimeApi()
        return self._runtime_api

    def _stage_export_attempts(self,
                               staging: ExitStack,
                               target: Path,
                               model: torch.nn.Module,
                               sample: torch.Tensor | tuple[torch.Tensor, ...],
                               attempts: tuple[bool, ...],
                               backend: str,
                               options: dict[str, Any],
                               ) -> tuple[Path, onnx.ModelProto, int]:
        """Stage one export, trying the exporters in order until one succeeds.

        Args:
            staging: Context that removes the staged files after validation or failure.
            target: Final ONNX path.
            model: Model to export.
            sample: Model input, passed as one positional argument.
            attempts: One entry per attempt, true for the Dynamo exporter. An entry runs
                only after an ordinary failure of the previous one.
            backend: Requested backend name, for the error message.
            options: Keyword arguments for `torch.onnx.export`.

        Returns:
            The staged path, loaded graph and verified opset.

        Raises:
            OnnxOpsetMismatchError: If the saved file declares another opset. It never
                starts the next attempt.
            RuntimeError: If the last attempt fails.
            ValueError: If `attempts` is empty.
        """
        for attempt_, dynamo_ in enumerate(attempts):
            try:
                return _Stage_onnx(
                    staging, target, model, (sample,),
                    opset_version=self.opset_version, dynamo=dynamo_, **options,
                )
            except OnnxOpsetMismatchError:
                raise
            except Exception as error_:
                if attempt_ == len(attempts) - 1:
                    raise RuntimeError(
                        f"ONNX export failed using backend '{backend}': {error_}"
                    ) from error_
                warnings.warn(
                    f"TorchDynamo export failed ({error_}). "
                    "Falling back to the TorchScript exporter.",
                    RuntimeWarning, stacklevel=3,
                )
        raise ValueError("Pass at least one export attempt.")

    def export_onnx(self,
                    model_inputs: torch.Tensor | numpy.ndarray | tuple[
                        torch.Tensor, ...] | list[torch.Tensor | numpy.ndarray] | None = None,
                    additional_export_kwargs: dict[str, Any] | None = None,
                    onnx_model_name: str | None = None,
                    dynamic_axes: dict | None = None,
                    IO_names: dict | None = None,
                    enable_verbose: bool = False,
                    backend: Literal["auto", "dynamo", "torchscript"] = "auto",
                    fallback_to_torchscript: bool | None = None, ) -> str:
        """Export torch model to ONNX using the selected backend.

        Args:
            model_inputs: Tensor or tuple passed as a single argument to the model.
                Use the configured sample when omitted.
            additional_export_kwargs: Optional extra kwargs forwarded to
                `torch.onnx.export` (for parameters not already exposed).
            onnx_model_name: Optional output name/path override.
            dynamic_axes: Symbolic dimensions by input or output name. Supply an empty
                mapping for static shapes. For Dynamo, use at least two rows to trace a
                dynamic batch. Renaming inputs and outputs keeps the batch axis.
            IO_names: ONNX input/output names. Defaults to class configuration.
            enable_verbose: Whether to enable verbose exporter logs.
            backend: Export backend selector: `auto`, `dynamo`, or `torchscript`.
            fallback_to_torchscript: Controls fallback after an ordinary dynamo export
                failure. A serialized opset mismatch is never a fallback trigger. If
                `None`, fallback is enabled for `auto` and `dynamo`, disabled for
                `torchscript`.

        Returns:
            The exported ONNX filepath.

        Raises:
            ValueError: If backend selection is invalid.
            OnnxOpsetMismatchError: If the saved file's default-domain opset differs
                from `opset_version` after any backend or post-processing step,
                regardless of `fallback_to_torchscript`. No version conversion is attempted.
            RuntimeError: If export fails with no successful fallback.
        """

        if self.torch_model is None:
            raise ValueError("Export requires a PyTorch model.")
        backend_ = backend.lower()
        if backend_ not in ("auto", "dynamo", "torchscript"):
            raise ValueError("Use the 'auto', 'dynamo' or 'torchscript' backend.")

        # Preserve the handler's forward signature. An input pair belongs to one
        # tuple argument even though the ONNX graph has two separate tensor inputs.
        sample_ = self._resolve_model_inputs(model_inputs)
        target_ = Path(self._resolve_export_target(onnx_model_name))
        names_ = self.IO_names if IO_names is None else IO_names
        options_ = self._resolve_additional_export_kwargs(additional_export_kwargs)

        # Follow renamed inputs and outputs unless the caller supplied a shape policy.
        if dynamic_axes is None and "dynamic_shapes" not in options_:
            dynamic_axes = self.dynamic_axes if IO_names is None else None
            if dynamic_axes is None:
                dynamic_axes = _Batch_axes(names_)
        options_.update(
            input_names=names_["input"],
            output_names=names_["output"],
            dynamic_axes=dynamic_axes,
            report=self.generate_report,
            verbose=enable_verbose,
        )

        # Retry an ordinary Dynamo failure once with the TorchScript exporter, unless the
        # caller disabled the fallback. _stage_export_attempts runs the attempts in order.
        if backend_ == "torchscript":
            attempts_: tuple[bool, ...] = (False,)
        elif fallback_to_torchscript is False:
            attempts_ = (True,)
        else:
            attempts_ = (True, False)

        with ExitStack() as staging_:
            # Restore the caller's training state before publishing any validated file.
            with ExitStack() as evaluation_:
                if self.run_export_validation:
                    from pyTorchAutoForge.api.torch.torchModulesIO import _Set_evaluation_mode
                    from pyTorchAutoForge.optimization.training.mode_setters import (
                        isolated_evaluation,
                    )

                    evaluation_.enter_context(isolated_evaluation(self.torch_model, {}, None))
                    training_ = options_.get("training", torch.onnx.TrainingMode.EVAL)
                    if training_ is torch.onnx.TrainingMode.EVAL:
                        _Set_evaluation_mode(self.torch_model)
                    elif training_ is torch.onnx.TrainingMode.TRAINING:
                        self.torch_model.train()

                staged_, graph_, opset_ = self._stage_export_attempts(
                    staging_, target_, self.torch_model, sample_, attempts_, backend_, options_,
                )

                # Validate the exact graph to be published, including any simplification.
                if self.run_onnx_simplify:
                    self.onnx_simplify(graph_, destination=staged_)
                    graph_, opset_ = _Load_and_check_onnx(staged_, self.opset_version, dynamic_axes)
                if self.run_export_validation:
                    with torch.no_grad():
                        reference_ = self.torch_model(sample_, **(options_.get("kwargs") or {}))
                    self.onnx_validate(graph_, test_sample=sample_, output_sample=reference_)
            os.replace(staged_, target_)

        # Invalidate file-keyed sessions only after the new model is available.
        if self._runtime_api is not None:
            self._runtime_api.clear_session_cache(backend="onnx")
        self.onnx_filepath = str(target_)
        self.onnx_model = graph_ if self.run_export_validation or self.run_onnx_simplify else None
        self.saved_opset = opset_
        return self.onnx_filepath

    def clear_onnx_session_cache(self) -> None:
        """Clear the ONNX Runtime sessions cached by this handler.

        Returns:
            ``None``.
        """
        runtime_api = self._get_runtime_api()
        runtime_api.clear_session_cache(backend="onnx")

    def onnx_forward(self,
                     model_inputs: ModelInputs | None = None,
                     providers: list[str] | tuple[str, ...] | None = None,
                     provider_options: dict[str, dict[str, Any]] | None = None,
                     force_new_session: bool = False,
                     session_options: Any | None = None,
                     ) -> dict[str, numpy.ndarray]:
        """Run ONNX Runtime inference through a cached runtime helper.

        Args:
            model_inputs: Runtime model inputs in tensor, tuple/list, or dict form.
            providers: Ordered execution providers preference list.
            provider_options: Optional provider-specific options.
            force_new_session: Whether to bypass and refresh session cache.
            session_options: Optional ORT session options object.

        Returns:
            ONNX output dictionary keyed by graph output names.

        Raises:
            ValueError: If no ONNX source is available or the inputs do not match.
            TypeError: If provider options or input value types are invalid.

        Notes:
            ONNX source selection order is:
            1. `self.onnx_model` (in-memory model).
            2. `self.onnx_filepath` (existing model file on disk).
            Provider selection is delegated to `ModelRuntimeApi` and
            `OnnxRuntimeApi`, which keep requested provider order, skip
            unavailable providers with warning, and raise only when no provider
            remains usable.
        """
        # Reuse the export sample when the caller provides no new inputs.
        if model_inputs is None and self.dummy_input_sample is not None:
            model_inputs = self.dummy_input_sample

        # Get runtime api model
        runtime_api = self._get_runtime_api()

        # Forward request
        return runtime_api.onnx_forward(model_inputs=model_inputs,
                                        providers=providers,
                                        provider_options=provider_options,
                                        force_new_session=force_new_session,
                                        session_options=session_options,
                                        onnx_model=self.onnx_model,
                                        onnx_filepath=self.onnx_filepath if self.onnx_filepath != "" else None,
                                        )

    # Conversion utility to convert ONNX model to a different opset version, with error handling
    def convert_to_onnx_opset(self,
                              onnx_model: onnx.ModelProto | None = None,
                              onnx_opset_version: int | None = None,
                              ) -> onnx.ModelProto | None:
        """Convert an ONNX model to a target opset version.

        Args:
            onnx_model: ONNX model to convert. Uses stored model when `None`.
            onnx_opset_version: Target opset version. Uses class default when `None`.

        Returns:
            Converted ONNX model proto, or `None` if conversion fails.

        Raises:
            ValueError: If no ONNX model is available.
        """
        if onnx_opset_version is None:
            onnx_opset_version = self.opset_version

        if onnx_model is None and self.onnx_model is None:
            raise ValueError(
                "No ONNx model provided for conversion and no model stored in onnx_model attribute.")
        if onnx_model is None:
            onnx_model = self.onnx_model

        try:
            return onnx.version_converter.convert_version(model=onnx_model, target_version=onnx_opset_version)
        except Exception as conversion_error:
            print(
                f"Error converting model to opset version {onnx_opset_version}: {conversion_error}")
            return None

    def onnx_validate(self,
                      onnx_model: onnx.ModelProto | str,
                      test_sample: torch.Tensor | numpy.ndarray | tuple[torch.Tensor, ...] | None = None,
                      output_sample: object | None = None,
                      ) -> None:
        """Validate an ONNX model with structural and optional inference checks.

        Args:
            onnx_model: ONNX model proto or file path.
            test_sample: Optional sample used to run ONNX Runtime inference.
            output_sample: Optional tensor, array or structured result in graph output order.

        Raises:
            FileNotFoundError: If `onnx_model` path does not exist.
            TypeError: If `onnx_model` has unsupported type.
            ValueError: If the sample is missing or the reference outputs are invalid.
            RuntimeError: If an output differs in shape, dtype or value.
        """
        if isinstance(onnx_model, str):
            if not os.path.isfile(onnx_model):
                raise FileNotFoundError(
                    f"ONNX model file not found: {onnx_model}")
            onnx_model = onnx.load(onnx_model)
        elif not isinstance(onnx_model, onnx.ModelProto):
            raise TypeError(f"Invalid ONNX model class: {type(onnx_model)}")

        # Check the final graph before opening a runtime session.
        onnx.checker.check_model(onnx_model, full_check=True)
        if test_sample is None:
            if output_sample is not None:
                raise ValueError("Provide test_sample with the reference output.")
            return

        # Run the supplied graph without replacing a previous successful export.
        outputs_ = self._get_runtime_api().onnx_forward(
            model_inputs=test_sample, onnx_model=onnx_model,
            providers=["CPUExecutionProvider"], force_new_session=True,
        )
        if output_sample is not None:
            _Check_onnx_outputs(output_sample, outputs_)

    def onnx_compare_timing(self,
                            torch_model: torch.nn.Module,
                            onnx_model: onnx.ModelProto,
                            test_sample: torch.Tensor | numpy.ndarray,
                            num_iterations: int = 100,
                            ) -> dict:
        """Compare average inference runtime between torch and ONNX Runtime.

        Args:
            torch_model: Torch model to benchmark.
            onnx_model: ONNX model to benchmark.
            test_sample: Sample used as input for both runtimes.
            num_iterations: Number of iterations used for average timings.

        Returns:
            Dictionary with average torch and ONNX inference times.
        """
        torch_model.to("cpu")
        self.onnx_model = onnx_model

        # TODO add multiple device selection if available

        # Utility function to perform forward using onnxruntime and measure time
        def ort_forward(sample: torch.Tensor | numpy.ndarray):
            return self.onnx_forward(
                model_inputs=sample,
                providers=["CPUExecutionProvider"],
            )

        return {
            "avg_time_torch": timeit_averaged_(torch_model, num_iterations, test_sample),
            "avg_time_onnx": timeit_averaged_(ort_forward, num_iterations, test_sample),
        }

    def onnx_load(self, onnx_filepath: str = "") -> onnx.ModelProto:
        """Load ONNX model from disk and store it in handler state.

        Args:
            onnx_filepath: Path to ONNX file. Uses last exported path when empty.

        Returns:
            Loaded ONNX model proto.
        """
        if onnx_filepath == "":
            onnx_filepath = self.onnx_filepath

        self.onnx_model = onnx.load(onnx_filepath)
        return self.onnx_model

    def onnx_load_to_torch(self) -> torch.nn.Module:
        """Load ONNX model and convert it to torch module.

        Raises:
            NotImplementedError: Conversion path is not implemented.
        """
        raise NotImplementedError(
            "ONNX-to-torch conversion is not implemented yet.")

    def onnx_simplify(
        self, onnx_model: onnx.ModelProto, *, destination: Path | None = None,
    ) -> tuple[str, onnx.ModelProto]:
        """Simplify and overwrite an ONNX model file.

        Args:
            onnx_model: ONNX model proto to simplify.
            destination: Write here or use the last exported path when omitted.

        Returns:
            Tuple with output filepath and simplified model proto.

        Raises:
            RuntimeError: If the simplifier reports a validation failure.
        """
        path_ = str(destination) if destination is not None else self.onnx_filepath

        try:
            from onnxsim import simplify

        except ImportError as import_err:
            print(
                "\033[38;5;208mONNX simplification requested but onnx-simplify package is not installed. "
                "Please install onnx-simplify to enable this feature. Skipping simplification.\033[0m")

            return path_, onnx_model

        # Keep the original file if the simplifier rejects its own result.
        model_simplified_, valid_ = simplify(onnx_model)
        if not valid_:
            raise RuntimeError("ONNX simplification failed validation.")
        onnx.save(model_simplified_, path_)
        return path_, model_simplified_
