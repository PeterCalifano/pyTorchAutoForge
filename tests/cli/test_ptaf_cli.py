"""Exercise the ptaf entry point with real checkpoints and exports."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import onnxruntime
import pytest
import torch

from pyTorchAutoForge.api.export import ModelExportBundle, ModelExportRequest
from pyTorchAutoForge.cli import main


class _AffineModel(torch.nn.Module):
    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return 2.0 * input_tensor + 1.0


class _PairModel(torch.nn.Module):
    def forward(self, input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return input_tensor + 1, input_tensor - 1


class _SequenceModel(torch.nn.Module):
    def forward(self, input_tensor: torch.Tensor) -> list[torch.Tensor]:
        # Preserve a sequence in the graph by appending once per input row.
        outputs_: list[torch.Tensor] = []
        for index_ in range(input_tensor.size(0)):
            outputs_.append(input_tensor[index_])
        return outputs_


def _Save_traced(model: torch.nn.Module, path: Path) -> None:
    traced_ = torch.jit.trace(model.eval(), torch.zeros(1, 2))
    torch.jit.save(traced_, path)


def _Load_invalid_output_axis(request: ModelExportRequest) -> ModelExportBundle:
    return ModelExportBundle(
        model=_AffineModel(),
        sample_inputs=(torch.zeros(1, 2),),
        dynamic_axes={"prediction": {2: "past_rank"}},
    )


@pytest.fixture
def affine_checkpoint(tmp_path: Path) -> Path:
    checkpoint_ = tmp_path / "affine.pt"
    _Save_traced(_AffineModel(), checkpoint_)
    return checkpoint_


@pytest.fixture
def empty_checkpoint(tmp_path: Path) -> Path:
    checkpoint_ = tmp_path / "model.pth"
    checkpoint_.touch()
    return checkpoint_


def _Export_command(checkpoint: Path, output: Path, *options: str) -> list[str]:
    return [
        "model", "export-onnx",
        "--checkpoint", str(checkpoint),
        "--output", str(output),
        "--input", "input:float32:1,2",
        *options,
    ]


def test_help_without_torch() -> None:
    # Start fresh so earlier imports cannot hide a dependency on Torch.
    script_ = """
import sys
sys.modules["torch"] = None
from pyTorchAutoForge.cli import main
raise SystemExit(main(sys.argv[1:]))
"""
    for arguments_, expected_ in (
        (("--help",), "model"),
        (("model", "--help"), "export-onnx"),
        (("model", "export-onnx", "--help"), "--checkpoint"),
    ):
        result_ = subprocess.run(
            [sys.executable, "-c", script_, *arguments_],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result_.returncode == 0, result_.stderr
        assert expected_ in result_.stdout


def test_torchscript_export_matches_torch(
    affine_checkpoint: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_ = affine_checkpoint.with_suffix(".onnx")
    report_path_ = affine_checkpoint.with_suffix(".json")
    arguments_ = _Export_command(
        affine_checkpoint, output_, "--output-name", "prediction", "--report", str(report_path_)
    )

    # Compare CLI output and ONNX inference with the Torch model.
    assert main(arguments_) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"Exported ONNX model: {output_}",
        f"Wrote export report: {report_path_}",
    ]
    report_ = json.loads(report_path_.read_text(encoding="utf-8"))
    assert report_["validation"] == {"onnx_checker": "passed", "onnxruntime_smoke": "passed"}

    sample_ = torch.tensor([[1.0, -3.0]])
    session_ = onnxruntime.InferenceSession(str(output_), providers=["CPUExecutionProvider"])
    (actual_,) = session_.run(["prediction"], {"input": sample_.numpy()})
    with torch.inference_mode():
        torch.testing.assert_close(torch.from_numpy(actual_), _AffineModel()(sample_))


@pytest.mark.parametrize("destination", ["output", "report"])
def test_checkpoint_alias_is_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], destination: str
) -> None:
    output_ = tmp_path / "model.onnx"
    report_ = tmp_path / "model.json"
    checkpoint_ = tmp_path / "model.pt"
    alias_path_ = output_ if destination == "output" else report_
    alias_path_.write_bytes(b"checkpoint")
    checkpoint_.symlink_to(alias_path_)
    original_bytes_ = checkpoint_.read_bytes()

    # Allow overwrite to verify that alias protection takes precedence over it.
    assert main(_Export_command(checkpoint_, output_, "--report", str(report_), "--overwrite")) == 2
    assert "checkpoint" in capsys.readouterr().err.lower()
    assert original_bytes_ == checkpoint_.read_bytes()
    assert set(tmp_path.iterdir()) == {checkpoint_, alias_path_}


def test_missing_checkpoint_is_a_configuration_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_Export_command(tmp_path / "missing.pt", tmp_path / "model.onnx")) == 2
    assert "checkpoint" in capsys.readouterr().err.lower()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("names", [("prediction",), ("prediction", "aux", "extra")])
def test_output_name_count_is_checked_without_optional_checks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], names: tuple[str, ...]
) -> None:
    checkpoint_ = tmp_path / "pair.pt"
    output_ = tmp_path / "pair.onnx"
    _Save_traced(_PairModel(), checkpoint_)
    options_ = ["--skip-runtime-smoke", "--skip-onnx-check"]
    for name_ in names:
        options_.extend(("--output-name", name_))

    assert main(_Export_command(checkpoint_, output_, *options_)) == 1
    assert "names" in capsys.readouterr().err
    assert not output_.exists()


def test_output_dynamic_axis_must_exist(
    empty_checkpoint: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_ = empty_checkpoint.with_suffix(".onnx")
    assert main(_Export_command(
        empty_checkpoint, output_,
        "--loader", f"{__name__}:_Load_invalid_output_axis",
        "--output-name", "prediction",
        "--skip-runtime-smoke",
    )) == 1
    assert "symbol" in capsys.readouterr().err.lower()
    assert not output_.exists()


@pytest.mark.parametrize(
    ("option", "value", "status", "keyword"),
    [("--opset", "999", 2, "opset"), ("--device", "bogus", 2, "device"),
     ("--device", "cuda:64", 1, "cuda")],
)
def test_invalid_or_unavailable_export_option(
    affine_checkpoint: Path, capsys: pytest.CaptureFixture[str],
    option: str, value: str, status: int, keyword: str,
) -> None:
    output_ = affine_checkpoint.with_suffix(".onnx")
    assert main(_Export_command(affine_checkpoint, output_, option, value)) == status
    assert keyword in capsys.readouterr().err.lower()
    assert not output_.exists()


def test_output_ancestor_must_be_a_directory(affine_checkpoint: Path) -> None:
    assert main(_Export_command(affine_checkpoint, affine_checkpoint / "model.onnx")) == 2


@pytest.mark.parametrize(
    ("loader", "status", "keyword"),
    [(None, 2, "loader"), (".owner:load", 2, "loader"),
     ("missing_ptaf_owner.export:load", 1, "missing_ptaf_owner"),
     ("xml.missing_ptaf_owner:load", 1, "missing_ptaf_owner"),
     (f"{__name__}:_Save_traced", 1, "_save_traced")],
)
def test_invalid_or_unusable_loader(
    empty_checkpoint: Path, capsys: pytest.CaptureFixture[str],
    loader: str | None, status: int, keyword: str,
) -> None:
    options_ = ("--loader", loader) if loader is not None else ()
    assert main(_Export_command(empty_checkpoint, empty_checkpoint.with_suffix(".onnx"), *options_)) == status
    assert keyword in capsys.readouterr().err.lower()


def test_import_error_inside_loader_is_an_export_failure(
    empty_checkpoint: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    directory_ = empty_checkpoint.parent
    (directory_ / "ptaf_test_owner.py").write_text("import missing_ptaf_dependency\n", encoding="utf-8")
    monkeypatch.syspath_prepend(os.fspath(directory_))

    assert main(_Export_command(
        empty_checkpoint, empty_checkpoint.with_suffix(".onnx"), "--loader", "ptaf_test_owner:Load_model"
    )) == 1
    assert "missing_ptaf_dependency" in capsys.readouterr().err


def test_sequence_output_has_a_tensor_only_diagnostic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    checkpoint_ = tmp_path / "sequence.pt"
    output_ = tmp_path / "sequence.onnx"
    torch.jit.save(torch.jit.script(_SequenceModel()), checkpoint_)

    assert main(_Export_command(checkpoint_, output_)) == 1
    assert "tensor" in capsys.readouterr().err
    assert not output_.exists()


def test_runtime_dependency_is_needed_only_for_the_smoke_check(
    affine_checkpoint: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output_ = affine_checkpoint.with_suffix(".onnx")
    arguments_ = _Export_command(affine_checkpoint, output_)

    # Make the real runtime import fail after the model has been exported.
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert main(arguments_) == 1
    assert "onnxruntime" in capsys.readouterr().err
    assert list(output_.parent.iterdir()) == [affine_checkpoint]

    assert main([*arguments_, "--skip-runtime-smoke"]) == 0
    report_ = json.loads(Path(f"{output_}.json").read_text(encoding="utf-8"))
    assert report_["tool_versions"]["onnxruntime"] is None
    assert report_["validation"]["onnxruntime_smoke"] == "skipped"
