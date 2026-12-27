"""Exercise the ONNX export API with small, deterministic models."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

import onnx
import pytest
import torch

from pyTorchAutoForge.api import (
    Export_model_to_onnx,
    ModelExportBundle,
    ModelExportRequest,
    ModelInputSpec,
)
from tests.onnx_helpers import Cpu_session


@pytest.fixture
def linear_model() -> torch.nn.Linear:
    # Set the linear map to twice the first coordinate minus the second.
    model_ = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model_.weight.copy_(torch.tensor([[2.0, -1.0]]))
    return model_


@pytest.fixture
def linear_request(tmp_path: Path, linear_model: torch.nn.Linear) -> ModelExportRequest:
    checkpoint_ = tmp_path / "linear.pth"
    torch.save(linear_model.state_dict(), checkpoint_)
    return ModelExportRequest(
        checkpoint_path=checkpoint_,
        output_path=tmp_path / "linear.onnx",
        input_specs=(ModelInputSpec("input", "float32", (1, 2)),),
        output_names=("prediction",),
        loader=f"{__name__}:_Load_linear",
    )


def _Load_linear(request: ModelExportRequest) -> ModelExportBundle:
    # Reconstruct the architecture and declare that the batch dimension can vary.
    model_ = torch.nn.Linear(2, 1, bias=False)
    model_.load_state_dict(torch.load(request.checkpoint_path, weights_only=True))
    return ModelExportBundle(
        model=model_,
        sample_inputs=(torch.zeros(1, 2),),
        dynamic_axes={"input": {0: "batch"}, "prediction": {0: "batch"}},
    )


def _Load_linear_then_change_checkpoint(request: ModelExportRequest) -> ModelExportBundle:
    bundle_ = _Load_linear(request)
    request.checkpoint_path.write_bytes(b"checkpoint was replaced")
    return bundle_


def test_state_dict_matches_torch(
    linear_request: ModelExportRequest,
) -> None:
    exported_ = Export_model_to_onnx(linear_request)

    # Exercise a larger batch than the loader used during tracing.
    samples_ = torch.tensor([[3.0, 4.0], [-1.0, 2.0]])
    session_ = Cpu_session(exported_)
    (actual_,) = session_.run(["prediction"], {"input": samples_.numpy()})
    assert actual_.tolist() == [[2.0], [-4.0]]

    # Verify the loader declaration is recorded with the actual graph contract.
    report_ = json.loads(Path(f"{exported_}.json").read_text(encoding="utf-8"))
    for label_, path_ in (("source", linear_request.checkpoint_path), ("output", exported_)):
        assert report_[label_]["sha256"] == hashlib.sha256(path_.read_bytes()).hexdigest()
    assert report_["loader"]["identifier"] == linear_request.loader
    assert report_["contract"]["outputs"] == [
        {"name": "prediction", "dtype": "float32", "shape": ["batch", 1]}
    ]


@pytest.mark.export
def test_export_trained_weights_with_an_explicit_factory(
    tmp_path: Path, linear_model: torch.nn.Linear,
) -> None:
    """Check training, explicit reconstruction, a dynamic batch and safe destinations."""
    from pyTorchAutoForge.optimization.training import (
        ModelFactory,
        ModelMetadata,
        TensorSpec,
        TrainingEngine,
        TrainingPlan,
        TrainingPlanRunner,
        TrainingStage,
        TrainingStep,
    )

    # The initial weights are (2, -1). Train on (1, 0) with target 0.
    # The gradient is (4, 0), so one step of size 1/4 gives (1, -1).
    engine_ = TrainingEngine(
        linear_model, torch.optim.SGD(linear_model.parameters(), lr=0.25),
        TrainingStep.paired(torch.nn.MSELoss()),
    )
    runner_ = TrainingPlanRunner(
        engine_, TrainingPlan("difference", (TrainingStage("fit", 1),)),
        run_dir=tmp_path / "run",
        model_metadata=ModelMetadata(
            factory=ModelFactory(
                "torch.nn:Linear", {"in_features": 2, "out_features": 1, "bias": False},
            ),
            inputs=(TensorSpec("features", "float32", ("batch", 2)),),
            outputs=("difference",),
        ),
    )
    result_ = runner_.run(lambda _: [(torch.tensor([[1.0, 0.0]]), torch.zeros(1, 1))])
    request_ = ModelExportRequest(
        result_.model_path, tmp_path / "difference.onnx",
        (ModelInputSpec("features", "float32", (1, 2)),),
        output_names=("difference",), factory="torch.nn:Linear", opset_version=17,
    )

    # Reject conflicting declarations before importing a factory or replacing a file.
    metadata_ = Path(f"{result_.model_path}.json")
    original_ = metadata_.read_bytes()
    with pytest.raises(ValueError, match="sidecar"):
        Export_model_to_onnx(replace(request_, report_path=metadata_, overwrite=True))
    with pytest.raises(ValueError, match="factory"):
        Export_model_to_onnx(replace(request_, factory="missing_project:build"))
    with pytest.raises(ValueError, match="axis 1"):
        Export_model_to_onnx(replace(
            request_, input_specs=(ModelInputSpec("features", "float32", (1, 3)),),
        ))
    assert not request_.output_path.exists()
    assert metadata_.read_bytes() == original_

    # Run a different batch size to exercise the axis declared in the sidecar.
    path_ = Export_model_to_onnx(request_)
    session_ = Cpu_session(path_)
    samples_ = torch.tensor([[3.0, 4.0], [-1.0, 2.0]])
    actual_, = session_.run(["difference"], {"features": samples_.numpy()})
    assert actual_.tolist() == [[-1.0], [-3.0]]


def test_checkpoint_change_aborts_publication(linear_request: ModelExportRequest) -> None:
    request_ = replace(linear_request, loader=f"{__name__}:_Load_linear_then_change_checkpoint")
    with pytest.raises(RuntimeError, match="Checkpoint changed"):
        Export_model_to_onnx(request_)
    assert list(request_.output_path.parent.iterdir()) == [request_.checkpoint_path]


@pytest.mark.parametrize("existing", [True, False], ids=["before-load", "at-publication"])
def test_export_preserves_another_writers_output(
    linear_request: ModelExportRequest, existing: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_ = linear_request.output_path
    original_ = b"another writer's model"
    link_ = os.link

    def _Race_to_link(source: Path, destination: Path) -> None:
        destination.write_bytes(original_)
        link_(source, destination)

    if existing:
        # Use an invalid checkpoint to prove the destination check happens first.
        linear_request.checkpoint_path.write_bytes(b"invalid state dictionary")
        output_.write_bytes(original_)
    else:
        # Create a competing artifact after the final destination check.
        monkeypatch.setattr(os, "link", _Race_to_link)

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        Export_model_to_onnx(linear_request)
    assert output_.read_bytes() == original_
    assert set(output_.parent.iterdir()) == {linear_request.checkpoint_path, output_}


@pytest.mark.parametrize(("umask", "mode"), [(0o222, 0o444), (0o022, 0o644)])
def test_published_files_use_the_umask(
    linear_request: ModelExportRequest, monkeypatch: pytest.MonkeyPatch, umask: int, mode: int,
) -> None:
    export_ = torch.onnx.export

    def _Write_private_model(
        model: torch.nn.Module, samples: tuple[torch.Tensor, ...], path: str, **options: Any,
    ) -> None:
        export_(model, samples, path, **options)
        Path(path).chmod(0o600)

    monkeypatch.setattr(torch.onnx, "export", _Write_private_model)
    output_ = linear_request.output_path
    report_ = output_.parent / "reports" / "linear.json"
    report_.parent.mkdir()
    output_.write_bytes(b"old model")
    output_.chmod(0o700)
    request_ = replace(linear_request, report_path=report_, overwrite=True)

    previous_umask_ = os.umask(umask)
    try:
        Export_model_to_onnx(request_)
    finally:
        os.umask(previous_umask_)

    assert output_.read_bytes() != b"old model"
    assert stat.S_IMODE(output_.stat().st_mode) == mode
    assert stat.S_IMODE(report_.stat().st_mode) == mode


def test_external_weight_reference_is_rejected_without_optional_checks(
    linear_request: ModelExportRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _Write_external_model(
        model: torch.nn.Module, samples: tuple[torch.Tensor, ...], path: str, **options: Any
    ) -> None:
        model_proto_ = onnx.ModelProto()
        weight_ = model_proto_.graph.initializer.add(data_location=onnx.TensorProto.EXTERNAL)
        weight_.external_data.add(key="location", value="outside.bin")
        Path(path).write_bytes(model_proto_.SerializeToString())

    # Reference a sidecar without writing it, so listing the staging folder cannot detect it.
    monkeypatch.setattr(torch.onnx, "export", _Write_external_model)
    request_ = replace(linear_request, run_onnx_check=False, run_onnxruntime_check=False)
    with pytest.raises(RuntimeError, match="single-file"):
        Export_model_to_onnx(request_)
    assert list(request_.output_path.parent.iterdir()) == [request_.checkpoint_path]


def test_wrong_opset_preserves_model_and_report(
    linear_request: ModelExportRequest, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse a different serialized opset even when optional checks are off."""
    from pyTorchAutoForge.api.onnx import OnnxOpsetMismatchError

    # Make the exporter produce a different version than the requested 17.
    export_ = torch.onnx.export

    def _Write_opset_16(
        model: torch.nn.Module, args: tuple[torch.Tensor, ...], path: str, **kwargs: Any,
    ) -> None:
        kwargs["opset_version"] = 16
        export_(model, args, path, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", _Write_opset_16)
    request_ = replace(
        linear_request, overwrite=True, opset_version=17, run_onnx_check=False,
        run_onnxruntime_check=False,
    )
    output_ = request_.output_path
    report_ = Path(f"{output_}.json")
    output_.write_bytes(b"previous")
    report_.write_text("{}", encoding="utf-8")

    # Preserve both destinations on rejection, including in overwrite mode.
    with pytest.raises(OnnxOpsetMismatchError, match="Requested ONNX opset 17"):
        Export_model_to_onnx(request_)
    assert output_.read_bytes() == b"previous"
    assert report_.read_text(encoding="utf-8") == "{}"
