"""Run the ``ptaf`` command-line interface."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the PTAF CLI and return its process exit status.

    Args:
        arguments: Arguments excluding the program name. Read from
            ``sys.argv`` when omitted.

    Returns:
        Process exit status.

    Raises:
        SystemExit: If argparse prints help or rejects the command line.
    """
    # Let argparse handle help and usage errors before importing Torch.
    args_ = _Build_parser().parse_args(arguments)
    try:
        import torch

        from pyTorchAutoForge.api.export import model_export as export_
    except Exception as error_:
        print(f"Export failed: {error_}", file=sys.stderr)
        return 1

    try:
        try:
            args_.device = torch.device(args_.device)
        except (RuntimeError, ValueError, TypeError) as error_:
            raise export_._ModelExportConfigurationError(str(error_)) from error_
        args_.input_specs = tuple(export_.Parse_model_input_spec(spec_) for spec_ in args_.input_specs)
        args_.output_names = tuple(args_.output_names or ("output",))
        request_ = export_.ModelExportRequest(**vars(args_))
        output_path_ = export_.Export_model_to_onnx(request_)
    except export_._ModelExportConfigurationError as error_:
        print(f"Invalid export configuration: {error_}", file=sys.stderr)
        return 2
    except Exception as error_:
        print(f"Export failed: {error_}", file=sys.stderr)
        return 1

    print(f"Exported ONNX model: {output_path_}")
    print(f"Wrote export report: {request_.report_path or Path(f'{output_path_}.json')}")
    return 0


def _Build_parser() -> argparse.ArgumentParser:
    parser_ = argparse.ArgumentParser(
        prog="ptaf", description="Trusted PyTorch model export and development tools."
    )
    model_ = parser_.add_subparsers(required=True).add_parser(
        "model", help="Export and inspect model artifacts."
    )
    export_ = model_.add_subparsers(required=True).add_parser(
        "export-onnx",
        help="Export a TorchScript artifact or trusted state dictionary to ONNX.",
        description=(
            "Export .pt TorchScript directly, or reconstruct a .pth state dictionary "
            "through an explicit loader or the factory you name for a PTAF model."
        ),
    )
    for option_, options_, help_ in (
        ("--checkpoint", {"dest": "checkpoint_path", "type": Path, "required": True, "metavar": "CHECKPOINT"},
         "Input .pt TorchScript or .pth state-dictionary checkpoint."),
        ("--output", {"dest": "output_path", "type": Path, "required": True, "metavar": "OUTPUT"},
         "Destination .onnx artifact."),
        ("--input", {"dest": "input_specs", "action": "append", "required": True,
                     "metavar": "NAME:DTYPE:DIM,DIM"},
         "Concrete model input; repeat for multiple inputs."),
        ("--output-name", {"dest": "output_names", "action": "append", "metavar": "NAME"},
         "ONNX output name; repeat for multiple outputs. Defaults to 'output'."),
        ("--loader", {"metavar": "MODULE:FUNCTION"},
         "Trusted loader for a .pth checkpoint with custom reconstruction or samples."),
        ("--factory", {"metavar": "MODULE:CALLABLE"},
         "Use this trusted constructor with the arguments in the matching .pth.json file."),
        ("--device", {"default": "cpu"},
         "PyTorch export device, such as cpu or cuda:0. Defaults to %(default)s."),
        ("--opset", {"dest": "opset_version", "type": int, "default": 17, "metavar": "OPSET"},
         "ONNX operator-set version. Defaults to %(default)s."),
        ("--report", {"dest": "report_path", "type": Path, "metavar": "REPORT"},
         "JSON report path. Defaults to <output>.json."),
        ("--overwrite", {"action": "store_true"}, "Replace an existing ONNX artifact and report."),
        ("--skip-onnx-check", {"dest": "run_onnx_check", "action": "store_false"},
         "Skip ONNX checker validation."),
        ("--skip-runtime-smoke", {"dest": "run_onnxruntime_check", "action": "store_false"},
         "Skip CPU inference and comparison with the PyTorch outputs."),
    ):
        export_.add_argument(option_, **options_, help=help_)
    return parser_


if __name__ == "__main__":
    raise SystemExit(main())
