import os
from pathlib import Path
from types import SimpleNamespace

import numpy
import onnx
import pytest
import torch

from pyTorchAutoForge.api.onnx import OnnxRuntimeApi


class FakeInferenceSession:
    init_calls = 0
    last_source = None
    last_kwargs = {}
    input_names = ["input"]
    output_names = ["output"]

    def __init__(self, source, **kwargs):
        FakeInferenceSession.init_calls += 1
        FakeInferenceSession.last_source = source
        FakeInferenceSession.last_kwargs = kwargs

    def get_inputs(self):
        return [SimpleNamespace(name=name) for name in FakeInferenceSession.input_names]

    def get_outputs(self):
        return [SimpleNamespace(name=name) for name in FakeInferenceSession.output_names]

    def run(self, output_names, input_feed):
        first_input_name = FakeInferenceSession.input_names[0]
        return [input_feed[first_input_name]]


def _reset_fake_session():
    FakeInferenceSession.init_calls = 0
    FakeInferenceSession.last_source = None
    FakeInferenceSession.last_kwargs = {}
    FakeInferenceSession.input_names = ["input"]
    FakeInferenceSession.output_names = ["output"]


def _patch_ort(monkeypatch, available_providers):
    import onnxruntime as ort

    monkeypatch.setattr(ort, "get_available_providers", lambda: list(available_providers))
    monkeypatch.setattr(ort, "InferenceSession", FakeInferenceSession)


def test_runtime_provider_ordered_fallback_warns_and_uses_available(monkeypatch):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    runtime_handler = OnnxRuntimeApi(onnx_model=onnx.ModelProto())

    with pytest.warns(RuntimeWarning, match="will be skipped"):
        output_dict = runtime_handler.forward(
            model_inputs=torch.randn(1, 3),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )

    assert "output" in output_dict
    assert FakeInferenceSession.last_kwargs["providers"] == ["CPUExecutionProvider"]


def test_runtime_provider_none_usable_raises(monkeypatch):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    runtime_handler = OnnxRuntimeApi(onnx_model=onnx.ModelProto())

    with pytest.raises(ValueError, match="No usable execution providers"):
        runtime_handler.forward(
            model_inputs=torch.randn(1, 3),
            providers=["CUDAExecutionProvider"],
        )


def test_runtime_source_resolution_prefers_proto_over_filepath(monkeypatch, tmp_path):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    filepath = tmp_path / "source.onnx"
    filepath.write_bytes(b"placeholder")

    runtime_handler = OnnxRuntimeApi(
        onnx_model=onnx.ModelProto(),
        onnx_filepath=str(filepath),
    )
    runtime_handler.forward(model_inputs=torch.randn(1, 3))

    assert isinstance(FakeInferenceSession.last_source, (bytes, bytearray))


def test_runtime_source_resolution_uses_filepath_when_model_missing(monkeypatch, tmp_path):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    filepath = tmp_path / "source_file_only.onnx"
    filepath.write_bytes(b"placeholder")

    runtime_handler = OnnxRuntimeApi(onnx_filepath=str(filepath))
    runtime_handler.forward(model_inputs=torch.randn(1, 3))

    assert FakeInferenceSession.last_source == os.path.abspath(str(filepath))


def test_runtime_session_cache_reuse_and_force_refresh(monkeypatch):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    runtime_handler = OnnxRuntimeApi(onnx_model=onnx.ModelProto())

    runtime_handler.forward(model_inputs=torch.randn(1, 3))
    runtime_handler.forward(model_inputs=torch.randn(1, 3))
    assert FakeInferenceSession.init_calls == 1

    runtime_handler.forward(model_inputs=torch.randn(1, 3), force_new_session=True)
    assert FakeInferenceSession.init_calls == 2


def test_runtime_clear_session_cache_recreates_session(monkeypatch):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    runtime_handler = OnnxRuntimeApi(onnx_model=onnx.ModelProto())
    runtime_handler.forward(model_inputs=torch.randn(1, 3))
    runtime_handler.forward(model_inputs=torch.randn(1, 3))
    assert FakeInferenceSession.init_calls == 1

    runtime_handler.clear_session_cache()
    runtime_handler.forward(model_inputs=torch.randn(1, 3))
    assert FakeInferenceSession.init_calls == 2


def test_runtime_binds_named_and_positional_inputs() -> None:
    """Subtract two int64 vectors by name and in positional order on the CPU."""
    from onnx import TensorProto, helper

    # Keep one value outside int32 range to catch casts during input binding.
    graph_ = helper.make_graph(
        [helper.make_node("Sub", ["a", "b"], ["y"])], "subtract",
        [helper.make_tensor_value_info(name_, TensorProto.INT64, [2]) for name_ in ("a", "b")],
        [helper.make_tensor_value_info("y", TensorProto.INT64, [2])],
    )
    model_ = helper.make_model(graph_, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    runtime_ = OnnxRuntimeApi(onnx_model=model_, default_providers=["CPUExecutionProvider"])
    a_, b_ = torch.tensor([5, 4294967297]), numpy.array([8, 1], dtype=numpy.int64)
    named_: dict[str, torch.Tensor | numpy.ndarray] = {"b": b_, "a": a_}
    positional_: list[torch.Tensor | numpy.ndarray] = [a_, b_]
    for inputs_ in (named_, (a_, b_), positional_):
        result_ = runtime_.forward(model_inputs=inputs_)["y"]
        assert result_.dtype == numpy.int64
        assert result_.tolist() == [-3, 4294967296]

    # Reject missing names, spare values and the wrong arity before dispatch.
    with pytest.raises(ValueError, match="required"):
        runtime_.forward()
    with pytest.raises(ValueError, match="missing=.*b.*extra=.*c"):
        runtime_.forward(model_inputs={"a": a_, "c": b_})
    with pytest.raises(ValueError, match="Expected 2 inputs"):
        runtime_.forward(model_inputs=(a_,))
    with pytest.raises(ValueError, match="model expects 2 inputs"):
        runtime_.forward(model_inputs=a_)


def test_runtime_returns_output_name_map(monkeypatch):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    FakeInferenceSession.output_names = ["y0"]
    runtime_handler = OnnxRuntimeApi(onnx_model=onnx.ModelProto())

    output_dict = runtime_handler.forward(model_inputs=torch.randn(1, 3))
    assert list(output_dict.keys()) == ["y0"]


def test_runtime_set_source_can_clear_model_and_use_filepath(monkeypatch, tmp_path):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    filepath = tmp_path / "clear_source.onnx"
    filepath.write_bytes(b"placeholder")

    runtime_handler = OnnxRuntimeApi(
        onnx_model=onnx.ModelProto(),
        onnx_filepath=str(filepath),
    )
    runtime_handler.set_onnx_source(onnx_model=None, onnx_filepath=str(filepath))
    runtime_handler.forward(model_inputs=torch.randn(1, 3))

    assert FakeInferenceSession.last_source == os.path.abspath(str(filepath))


def test_runtime_provider_options_aligned_with_selected_provider(monkeypatch):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    runtime_handler = OnnxRuntimeApi(onnx_model=onnx.ModelProto())
    runtime_handler.forward(
        model_inputs=torch.randn(1, 3),
        providers=["CPUExecutionProvider"],
        provider_options={"CPUExecutionProvider": {"intra_op_num_threads": "1"}},
    )

    assert FakeInferenceSession.last_kwargs["provider_options"] == [{"intra_op_num_threads": "1"}]


def test_runtime_forward_requires_source(monkeypatch):
    _reset_fake_session()
    _patch_ort(monkeypatch, available_providers=["CPUExecutionProvider"])

    runtime_handler = OnnxRuntimeApi()

    with pytest.raises(ValueError, match="No ONNX source available"):
        runtime_handler.forward(model_inputs=torch.randn(1, 3))


def test_runtime_session_providers_identify_the_file_and_proto(tmp_path: Path) -> None:
    """Read the actual provider list after running each source through the public API."""
    import hashlib

    import onnxruntime as ort
    from onnx import TensorProto, helper

    # Require CPU explicitly, including on machines with an installed CUDA provider.
    graph_ = helper.make_graph(
        [helper.make_node("Add", ["x", "x"], ["y"])], "double",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])],
    )
    model_ = helper.make_model(graph_, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path_ = tmp_path / "double.onnx"
    onnx.save(model_, path_)
    cpu_ = ["CPUExecutionProvider"]
    runtime_ = OnnxRuntimeApi(onnx_filepath=str(path_))
    sample_ = numpy.array([[1.0, -2.0, 3.0]], dtype=numpy.float32)

    # Reuse the file session, then add a separate in-memory session.
    assert runtime_.forward(sample_, providers=cpu_)["y"].tolist() == [[2.0, -4.0, 6.0]]
    runtime_.forward(sample_, providers=cpu_)
    runtime_.forward(sample_, onnx_model=model_, providers=cpu_)
    file_, proto_ = runtime_.session_providers()
    assert file_.source == str(path_)
    assert file_.source_kind == "file"
    assert proto_.source == hashlib.sha256(model_.SerializeToString()).hexdigest()
    for record_ in (file_, proto_):
        assert record_.requested_providers == ("CPUExecutionProvider",)
        assert record_.providers == ("CPUExecutionProvider",)

    # Reconfigure a live options object. A stale session would skip writing the graph.
    options_ = ort.SessionOptions()
    options_.intra_op_num_threads = 1
    options_.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    runtime_.forward(sample_, providers=cpu_, session_options=options_)
    optimized_ = tmp_path / "optimized.onnx"
    options_.optimized_model_filepath = str(optimized_)
    runtime_.forward(sample_, providers=cpu_, session_options=options_)
    onnx.checker.check_model(str(optimized_))
