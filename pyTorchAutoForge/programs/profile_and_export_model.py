"""Profile one input through a supplied PyTorch model or a converted ONNX graph."""

import argparse as argp
import logging
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity

from pyTorchAutoForge.api.torch import AutoForgeModuleSaveMode, LoadModel, SaveModel
from pyTorchAutoForge.api.torch.torchModulesIO import _Set_evaluation_mode
from pyTorchAutoForge.evaluation import ModelProfilerHelper
from pyTorchAutoForge.utils.argument_parsers import ParseShapeString

argparser = argp.ArgumentParser(description=__doc__)

argparser.add_argument(
    '-l', '--library_add',
    type=str,
    nargs='+',
    default=None,
    help="One or more paths to custom libraries to add to sys.path"
)

argparser.add_argument(
    "--loader",
    help="Trusted module:function to reconstruct .pth weights, as for ptaf model export-onnx.",
)

argparser.add_argument(
    "--factory",
    help="Trusted module:callable that builds the model for .pth weights with a metadata "
         "sidecar, as for ptaf model export-onnx.",
)

argparser.add_argument(
    "--model_path",
    "-p",
    type=str,
    required=True,
    help="TorchScript (.pt), state dictionary (.pth) or ONNX model (.onnx).")

argparser.add_argument(
    "--onnx_export",
    "-o",
    action='store_true',
    help="Export the model to ONNX format.")

argparser.add_argument(
    "--export_program",
    "-t",
    action='store_true',
    help="Write a torch.export program (.pt2) from the supplied model.")

argparser.add_argument(
    "--shape_input_sample",
    "-s",
    type=ParseShapeString,
    required=True,
    help="Input tensor shape, comma-separated, e.g. --shape_input_sample 1,3,224,224")

argparser.add_argument("--input_name", default="input", help="Name of the single float32 input.")
argparser.add_argument("--output_name", default="output", help="Name of the model output.")

argparser.add_argument(
    "--onnx_opset",
    type=int,
    default=11,
    help="ONNX opset to request (default: 11). The saved graph must declare exactly this "
         "default-domain opset; a different serialized version is an error, never an upgrade.")

argparser.add_argument(
    "--onnx_backend",
    type=str,
    choices=("torchscript", "dynamo"),
    default="torchscript",
    help="Explicit ONNX exporter backend (default: 'torchscript', the TorchScript exporter that "
         "honours opsets below 18). No fallback to another backend is attempted.")

argparser.add_argument("--device",
                    "-d",
                    type=str,
                    default="cpu",
                    help="Device to run the model on (default: 'cpu').")

argparser.add_argument(
    "--netron",
    "-n",
    action='store_true',
    help="Open the model in Netron for visualization after profiling and export.")

def Export_onnx_with_opset(model: "torch.nn.Module",
                                    input_sample: "torch.Tensor",
                                    onnx_output_path: str,
                                    opset_version: int,
                                    backend: str,
                                    *,
                                    io_names: dict[str, list[str]] | None = None,
                                    dynamic_axes: dict[str, dict[int, str]] | None = None) -> str:
    """Export with an explicit backend and requested opset; never upgrade silently.

    The shared handler raises ``OnnxOpsetMismatchError`` when the saved graph
    declares a different default-domain opset (for example the Torch 2.7 dynamo
    exporter, which writes opset 18, under an opset-11 request). Fallback to
    another backend is disabled so the selected exporter is the one recorded.

    Args:
        model: Module to trace.
        input_sample: One positional input on the model device.
        onnx_output_path: ONNX file or directory for the handler.
        opset_version: Required operator set.
        backend: Explicit exporter, torchscript or dynamo.
        io_names: Names of the input and output in the graph.
        dynamic_axes: Loader's symbolic dimensions. An empty mapping fixes all sizes.

    Returns:
        Path of the validated ONNX file.

    Raises:
        ValueError: If the backend is unknown.
        OnnxOpsetMismatchError: If the file declares a different opset.

    Example:
        >>> import contextlib, io, tempfile, onnx
        >>> with contextlib.redirect_stdout(io.StringIO()):
        ...     path = Export_onnx_with_opset(
        ...         torch.nn.Linear(2, 1).eval(), torch.zeros(1, 2), tempfile.mkdtemp(), 11, "torchscript")
        >>> path.endswith(".onnx"), onnx.load(path).opset_import[0].version
        (True, 11)
    """
    if backend not in ("torchscript", "dynamo"):
        raise ValueError(f"Unsupported ONNX backend selection: {backend!r}.")
    from pyTorchAutoForge.api.onnx import OnnxModelHandler

    onnx_handler = OnnxModelHandler(model=model,
                                    dummy_input_sample=input_sample,
                                    opset_version=opset_version,
                                    onnx_export_path=onnx_output_path)
    return onnx_handler.export_onnx(
        backend=backend, fallback_to_torchscript=False, IO_names=io_names, dynamic_axes=dynamic_axes,
    )


# %% Main program
def main() -> None:
    """Profile the model and run the requested exports on the specified device."""
    logging.basicConfig(level=logging.INFO)

    args = argparser.parse_args()

    # If a custom library is specified, add it to the system path
    if args.library_add:
        for lib_path in args.library_add:
            if lib_path not in sys.path:
                sys.path.insert(0, lib_path)
        logging.info(f"Added library paths: {args.library_add}")

    path_ = Path(args.model_path)
    if not path_.is_file():
        argparser.error(f"Model file does not exist: {path_}")
    if (args.loader is not None or args.factory is not None) and path_.suffix != ".pth":
        argparser.error("--loader and --factory are only valid for a .pth state dictionary.")
    if args.onnx_export and path_.suffix == ".onnx":
        argparser.error("--onnx_export needs a PyTorch model. The input is already ONNX.")
    if args.export_program and path_.suffix == ".pt":
        argparser.error("--export_program needs the original module. Use .pth with --loader for .pt2.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        argparser.error("CUDA is unavailable. Use --device cpu for CPU profiling.")

    # Replace only the original extension so epoch.v1 and epoch.v2 stay distinct.
    output_ = path_.parent / "exported_models" / path_.name
    axes_: dict[str, dict[int, str]] | None = None
    model_: torch.nn.Module
    input_: torch.Tensor
    if path_.suffix != ".pth":
        input_ = torch.randn(args.shape_input_sample, device=args.device)
    if path_.suffix == ".pt":
        model_ = LoadModel(
            None, path_, AutoForgeModuleSaveMode.TORCHSCRIPT, map_location=args.device,
        )
    elif path_.suffix == ".pth":
        if (args.loader is None) == (args.factory is None):
            argparser.error(
                "A state dictionary requires either --loader module:function "
                "or --factory module:callable."
            )
        from pyTorchAutoForge.api.export import (
            Load_model_export_bundle,
            ModelExportRequest,
            ModelInputSpec,
        )

        # Load .pth files with the same loader function as ptaf model export-onnx.
        request_ = ModelExportRequest(
            path_, output_.with_suffix(".onnx"),
            (ModelInputSpec(args.input_name, "float32", args.shape_input_sample),),
            output_names=(args.output_name,), device=torch.device(args.device),
            loader=args.loader, factory=args.factory, opset_version=args.onnx_opset,
        )
        bundle_ = Load_model_export_bundle(request_)
        model_, input_ = bundle_.model, bundle_.sample_inputs[0].to(args.device)
        axes_ = bundle_.dynamic_axes
    elif path_.suffix == ".onnx":
        import onnx
        from onnx2pytorch import ConvertModel

        model_ = ConvertModel(onnx.load(path_))
    else:
        argparser.error("Expected a .pt, .pth or .onnx model.")

    # Profile exactly the input shape and device used for export.
    _Set_evaluation_mode(model_)
    activities_ = [ProfilerActivity.CPU]
    if args.device.startswith("cuda"):
        activities_.append(ProfilerActivity.CUDA)
    profiler_ = ModelProfilerHelper(
        model=model_, input_shape_or_sample=input_, device=args.device, activities=tuple(activities_),
    )
    profiler_.run_prof()
    profiler_.make_summary()

    # Report the path that was actually written. Never guess a device or format suffix.
    visualization_ = path_
    try:
        if args.export_program:
            visualization_ = SaveModel(
                model_, output_.with_suffix(".pt2"), AutoForgeModuleSaveMode.EXPORTED_PROGRAM,
                example_input=input_, target_device=args.device,
            )
            logging.info("Saved torch.export program to %s", visualization_)
        if args.onnx_export:
            visualization_ = Path(Export_onnx_with_opset(
                model_, input_, str(output_.with_suffix("")), args.onnx_opset, args.onnx_backend,
                io_names={"input": [args.input_name], "output": [args.output_name]},
                dynamic_axes=axes_,
            ))
            logging.info("Saved ONNX graph to %s", visualization_)
    except Exception as error_:
        logging.error("Model export failed: %s", error_)
        raise SystemExit(1) from error_

    if args.netron:
        profiler_.make_netron_diagram(model_path=str(visualization_))


if __name__ == "__main__":
    main()
