from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import numpy
import pytest
import torch

from pyTorchAutoForge.api.tensorrt import TensorrtRuntimeApi


def _Runtime_with_fake_engine(
    monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...] = ("input",),
) -> tuple[TensorrtRuntimeApi, list[bytes | str]]:
    """Stub engine discovery and execution while exercising the public forward method."""
    runtime_ = TensorrtRuntimeApi(engine_bytes=b"stored_bytes")
    sources_: list[bytes | str] = []

    # Record session construction separately to exercise cache reuse and source order.
    def _Create_session(trt: object, source_kind: str, source_payload: bytes | str) -> dict[str, object]:
        sources_.append(source_payload)
        return {"input_names": names, "output_names": names}

    # Return the values passed to the TensorRT boundary without allocating a CUDA buffer.
    def _Run_engine(
        trt: object, session_entry: object, input_map: dict[str, numpy.ndarray], device: str,
    ) -> dict[str, numpy.ndarray]:
        return input_map

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(runtime_, "_import_tensorrt", lambda: object())
    monkeypatch.setattr(runtime_, "_create_session_entry", _Create_session)
    monkeypatch.setattr(runtime_, "_run_engine", _Run_engine)
    return runtime_, sources_


def test_tensorrt_forward_raises_import_error_when_tensorrt_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime_api = TensorrtRuntimeApi(engine_bytes=b"serialized_engine")

    def raise_import_error():
        raise ImportError("mock missing tensorrt")

    monkeypatch.setattr(runtime_api, "_import_tensorrt", raise_import_error)

    with pytest.raises(ImportError, match="mock missing tensorrt"):
        runtime_api.forward(model_inputs=torch.randn(1, 3))


def test_tensorrt_forward_raises_when_source_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime_api = TensorrtRuntimeApi()
    monkeypatch.setattr(runtime_api, "_import_tensorrt", lambda: object())

    with pytest.raises(ValueError, match="No TensorRT engine source available"):
        runtime_api.forward(model_inputs=torch.randn(1, 3))


def test_tensorrt_source_priority_and_session_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefer serialized engines and rebuild only when the source or cache changes."""
    runtime_, sources_ = _Runtime_with_fake_engine(monkeypatch)
    stored_, override_ = tmp_path / "stored.engine", tmp_path / "override.engine"
    stored_.write_bytes(b"old engine")
    override_.write_bytes(b"new engine")
    sample_ = numpy.array([2.0, -0.5], dtype=numpy.float32)

    # Exercise explicit bytes, stored bytes, and then a file override.
    runtime_.forward(sample_, engine_bytes=b"explicit", engine_filepath=str(override_))
    runtime_.forward(sample_, engine_filepath=str(override_))
    runtime_.set_engine_source(engine_bytes=None, engine_filepath=str(stored_))
    runtime_.forward(sample_, engine_filepath=str(override_))
    result_ = runtime_.forward(sample_, engine_filepath=str(override_))
    assert sources_ == [b"explicit", b"stored_bytes", str(override_)]
    assert result_["input"].tolist() == [2.0, -0.5]

    # Rebuild a previously cached session when requested and after cache clearing.
    runtime_.forward(sample_, engine_filepath=str(override_), force_new_session=True)
    runtime_.clear_session_cache()
    runtime_.forward(sample_, engine_filepath=str(override_))
    assert sources_[3:] == [str(override_), str(override_)]


def test_tensorrt_forward_binds_inputs_in_engine_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify names, arity, conversion and dtype before TensorRT device transfer."""
    runtime_, _ = _Runtime_with_fake_engine(monkeypatch, ("a", "b"))
    a_ = torch.tensor([2.5, 1.0], requires_grad=True)
    b_ = numpy.array([3, -1], dtype=numpy.int32)

    # A reversed mapping and positional tensors must yield the same ordered inputs.
    named_: dict[str, torch.Tensor | numpy.ndarray] = {"b": b_, "a": a_}
    for inputs_ in (named_, (a_, b_)):
        result_ = runtime_.forward(model_inputs=inputs_)
        assert list(result_) == ["a", "b"]
        assert result_["a"].tolist() == [2.5, 1.0]
        assert result_["a"].dtype == numpy.float32
        assert result_["b"].tolist() == [3, -1]
        assert result_["b"].dtype == numpy.int32

    with pytest.raises(ValueError, match="required"):
        runtime_.forward()
    with pytest.raises(ValueError, match="missing=.*a.*extra=.*c"):
        runtime_.forward(model_inputs={"c": a_, "b": b_})
    with pytest.raises(ValueError, match="Expected 2 inputs"):
        runtime_.forward(model_inputs=(a_,))
    with pytest.raises(TypeError, match="tensor|array"):
        runtime_.forward(model_inputs="ab")  # type: ignore[arg-type]


def test_tensorrt_sessions_follow_the_selected_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Create one session per GPU and reuse an explicit selection on the same GPU."""
    runtime_, sources_ = _Runtime_with_fake_engine(monkeypatch)
    sample_ = torch.tensor([3.0])
    devices_: list[str] = []

    # Record the context without requiring a driver or loading TensorRT.
    def _Select_device(device: torch.device) -> nullcontext[None]:
        devices_.append(str(device))
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "device", _Select_device)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    runtime_.forward(sample_, device="cuda")
    runtime_.forward(sample_, device="cuda:1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    runtime_.forward(sample_, device="cuda")
    assert devices_ == ["cuda:1", "cuda:1", "cuda:0"]
    assert sources_ == [b"stored_bytes", b"stored_bytes"]

    # A CPU request must fail before loading a third session.
    with pytest.raises(ValueError, match="CUDA"):
        runtime_.forward(sample_, device="cpu")
    assert len(sources_) == 2


def test_tensorrt_forward_requires_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject execution before allocating buffers on a host without CUDA."""
    runtime_ = TensorrtRuntimeApi(engine_bytes=b"serialized_engine")
    monkeypatch.setattr(runtime_, "_import_tensorrt", lambda: object())
    monkeypatch.setattr(
        runtime_, "_create_session_entry",
        lambda **kwargs: {"input_names": ["input"], "output_names": ["output"]},
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA is not available"):
        runtime_.forward(torch.ones(1, 3), device="cuda:0")
