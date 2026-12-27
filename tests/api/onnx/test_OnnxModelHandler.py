from datetime import datetime
import importlib
import os
from pathlib import Path
import warnings

import numpy
import onnx
import pytest
import torch
from onnx import TensorProto, helper

from pyTorchAutoForge.api.onnx import OnnxModelHandler, OnnxOpsetMismatchError
from tests.onnx_helpers import Cpu_session

model_handler_module = importlib.import_module("pyTorchAutoForge.api.onnx.OnnxModelHandler")


def _write_minimal_onnx(path, opset=13, producer="fake", extra_domains=(), default_domain=True):
    """Serialize a valid one-node graph so fakes exercise the real opset contract."""
    graph = helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "fake",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch_size", 10])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch_size", 10])],
    )
    imports = [helper.make_opsetid("", opset)] if default_domain else []
    imports += [helper.make_opsetid(domain, version) for domain, version in extra_domains]
    onnx.save(helper.make_model(graph, producer_name=producer, opset_imports=imports), str(path))


def _default_opsets(path):
    return sorted(entry.version for entry in onnx.load(str(path)).opset_import
                  if entry.domain in ("", "ai.onnx"))


class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(10, 5)

    def forward(self, x):
        return self.fc(x)


def _make_handler(tmp_path, onnx_export_path):
    return OnnxModelHandler(
        model=SimpleModel().eval(),
        dummy_input_sample=torch.randn(1, 10),
        onnx_export_path=str(onnx_export_path),
        opset_version=13,
        run_export_validation=False,
        generate_report=False,
        run_onnx_simplify=False,
    )


@pytest.mark.export
def test_export_target_and_tuple_argument_preserve_two_outputs(tmp_path: Path) -> None:
    """Pass the two values as one pair, then run a larger batch with known answers."""
    class Pair(torch.nn.Module):
        def forward(
            self, inputs: tuple[torch.Tensor, torch.Tensor]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            left_, right_ = inputs
            return left_ + right_, left_ - right_

    # Supply a tuple to a model whose forward accepts exactly one argument.
    handler_ = OnnxModelHandler(
        Pair().eval(), (torch.ones(1, 1), torch.ones(1, 1)),
        onnx_export_path=str(tmp_path / "pair.onnx"), opset_version=17,
        run_export_validation=True,
    )
    names_ = {"input": ["x", "y"], "output": ["sum", "difference"]}
    axes_ = {name_: {0: "batch"} for name_ in ("x", "y", "sum", "difference")}

    # Exercise an explicit path, a replacement filename and a new subdirectory.
    for override_, expected_ in (
        (None, "pair.onnx"), ("new", "new.onnx"),
        (str(tmp_path / "sub" / "other"), "sub/other.onnx"),
    ):
        exported_ = handler_.export_onnx(
            backend="torchscript", onnx_model_name=override_, IO_names=names_, dynamic_axes=axes_,
        )
        assert Path(exported_) == tmp_path / expected_
        assert handler_.saved_opset == 17

    # Verify both graph outputs by name with two independent sample rows.
    actual_ = handler_.onnx_forward(
        model_inputs=(torch.tensor([[2.0], [-4.0]]), torch.tensor([[3.0], [1.0]])),
        providers=["CPUExecutionProvider"],
    )
    assert actual_["sum"].tolist() == [[5.0], [-3.0]]
    assert actual_["difference"].tolist() == [[-1.0], [-5.0]]


def test_auto_name_uses_minute_timestamp_and_overwrites_same_path(tmp_path, monkeypatch):
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 3, 3, 12, 34)

    monkeypatch.setattr(model_handler_module, "datetime", FrozenDateTime)

    call_counter = {"count": 0}

    def fake_export(model, args, f, **kwargs):
        call_counter["count"] += 1
        _write_minimal_onnx(f, producer=f"call_{call_counter['count']}")
        return None

    monkeypatch.setattr(torch.onnx, "export", fake_export)

    export_dir = tmp_path / "exports"
    handler = _make_handler(tmp_path, export_dir)

    path_1 = handler.export_onnx(backend="torchscript")
    path_2 = handler.export_onnx(backend="torchscript")

    assert path_1 == path_2
    assert path_1.endswith("exports_20260303_1234.onnx")
    assert onnx.load(path_1).producer_name == "call_2"


def test_export_onnx_dynamo_fallbacks_to_torchscript(tmp_path, monkeypatch):
    def fake_export(model, args, f, **kwargs):
        if kwargs.get("dynamo", False):
            raise RuntimeError("dynamo failed")
        _write_minimal_onnx(f, producer="legacy_ok")
        return None

    monkeypatch.setattr(torch.onnx, "export", fake_export)

    handler = _make_handler(tmp_path, tmp_path / "fallback.onnx")

    with pytest.warns(RuntimeWarning):
        exported_path = handler.export_onnx(backend="dynamo", fallback_to_torchscript=True)

    assert exported_path == str(tmp_path / "fallback.onnx")
    assert os.path.isfile(exported_path)


def test_export_onnx_passes_additional_export_kwargs_to_torch_export(tmp_path, monkeypatch):
    captured = {}

    def fake_export(model, args, f, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        _write_minimal_onnx(f)
        return None

    monkeypatch.setattr(torch.onnx, "export", fake_export)

    handler = _make_handler(tmp_path, tmp_path / "with_extra_args.onnx")
    primary_input = torch.randn(1, 10)

    exported_path = handler.export_onnx(
        model_inputs=primary_input,
        additional_export_kwargs={"training": torch.onnx.TrainingMode.EVAL},
        backend="torchscript",
    )

    assert exported_path == str(tmp_path / "with_extra_args.onnx")
    assert os.path.isfile(exported_path)
    assert torch.equal(captured["args"][0], primary_input)
    assert captured["kwargs"]["training"] == torch.onnx.TrainingMode.EVAL


def test_onnx_forward_bridge_delegates_to_runtime_api(tmp_path):
    handler = _make_handler(tmp_path, tmp_path / "runtime_bridge.onnx")
    handler.onnx_model = model_handler_module.onnx.ModelProto()
    handler.onnx_filepath = str(tmp_path / "runtime_bridge.onnx")

    captured = {}

    class FakeRuntimeApi:
        def onnx_forward(self, **kwargs):
            captured["kwargs"] = kwargs
            return {"output": torch.randn(1, 5).numpy()}

        def clear_session_cache(self, backend):
            captured["cache_cleared_backend"] = backend

    fake_runtime_api = FakeRuntimeApi()
    handler._runtime_api = fake_runtime_api

    model_inputs = torch.randn(1, 10)
    result = handler.onnx_forward(model_inputs=model_inputs, providers=["CPUExecutionProvider"])

    assert "output" in result
    assert torch.equal(captured["kwargs"]["model_inputs"], model_inputs)
    assert captured["kwargs"]["providers"] == ["CPUExecutionProvider"]
    assert captured["kwargs"]["onnx_model"] is handler.onnx_model
    assert captured["kwargs"]["onnx_filepath"] == handler.onnx_filepath

    handler.clear_onnx_session_cache()
    assert captured.get("cache_cleared_backend") == "onnx"


def test_serialized_opset_mismatch_raises_even_without_validation(tmp_path, monkeypatch):
    def fake_export(model, args, f, **kwargs):
        _write_minimal_onnx(f, opset=18)

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    target_ = tmp_path / "mismatch.onnx"
    _write_minimal_onnx(target_, opset=13, producer="previous")
    handler = _make_handler(tmp_path, target_)

    with pytest.raises(OnnxOpsetMismatchError, match="Requested ONNX opset 13"):
        handler.export_onnx(backend="torchscript")
    # A rejected replacement must leave the previous working graph intact.
    assert onnx.load(target_).producer_name == "previous"
    assert list(tmp_path.iterdir()) == [target_]


def test_dynamo_opset_mismatch_raises_without_torchscript_fallback(tmp_path, monkeypatch):
    backends = []

    def fake_export(model, args, f, **kwargs):
        backends.append("dynamo" if kwargs["dynamo"] else "torchscript")
        if kwargs["dynamo"]:
            _write_minimal_onnx(f, opset=18)
        else:
            _write_minimal_onnx(f, opset=13)

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    for fallback in (True, False, None):
        backends.clear()
        handler = _make_handler(tmp_path, tmp_path / "dynamo.onnx")
        with pytest.raises(OnnxOpsetMismatchError, match="Requested ONNX opset 13"):
            handler.export_onnx(backend="dynamo", fallback_to_torchscript=fallback)
        assert backends == ["dynamo"]
    # Ordinary dynamo failures keep their warned fallback
    # (test_export_onnx_dynamo_fallbacks_to_torchscript).


def test_opset_check_preserves_custom_domains_and_requires_default_domain(tmp_path, monkeypatch):
    domains = {"default_domain": True}

    def fake_export(model, args, f, **kwargs):
        _write_minimal_onnx(f, extra_domains=[("com.microsoft", 1)], **domains)

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    handler = _make_handler(tmp_path, tmp_path / "domains.onnx")

    exported = handler.export_onnx(backend="torchscript")
    imports = {(entry.domain, entry.version) for entry in onnx.load(exported).opset_import}
    assert imports == {("", 13), ("com.microsoft", 1)}

    domains["default_domain"] = False
    with pytest.raises(OnnxOpsetMismatchError, match=r"opset\(s\) \[\]"):
        handler.export_onnx(backend="torchscript")


def test_opset_is_enforced_after_post_processing(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.onnx, "export", lambda model, args, f, **kwargs: _write_minimal_onnx(f))
    handler = OnnxModelHandler(
        model=SimpleModel().eval(),
        dummy_input_sample=torch.randn(1, 10),
        onnx_export_path=str(tmp_path / "post.onnx"),
        opset_version=13,
        run_export_validation=False,
        run_onnx_simplify=True,
    )

    def rewrite_with_other_opset(onnx_model, *, destination):
        _write_minimal_onnx(destination, opset=12)
        return str(destination), onnx.load(destination)

    monkeypatch.setattr(handler, "onnx_simplify", rewrite_with_other_opset)
    with pytest.raises(OnnxOpsetMismatchError, match="opset\\(s\\) \\[12\\]"):
        handler.export_onnx(backend="torchscript")


@pytest.mark.export
def test_real_exports_serialize_the_requested_opset(tmp_path: Path) -> None:
    """Preserve both the chosen opset and the named variable batch size."""
    sample = torch.ones(2, 2)

    def export(opset, backend, name, **kwargs):
        handler = OnnxModelHandler(
            model=_fixed_mlp(0.75),
            dummy_input_sample=sample,
            onnx_export_path=str(tmp_path / name),
            opset_version=opset,
            run_export_validation=False,
            run_onnx_simplify=False,
        )
        return handler.export_onnx(
            backend=backend, IO_names={"input": ["features"], "output": ["estimate"]}, **kwargs
        )

    # Vary the batch size after tracing. At the two inputs below the linear
    # layers and ReLU give 3 * 1.25 / 2 + 0.75 and 0 + 0.75.
    axes_ = {"features": {0: "samples"}, "estimate": {0: "samples"}}
    for opset_, backend_ in ((17, "torchscript"), (18, "dynamo")):
        path_ = export(opset_, backend_, f"{backend_}.onnx", fallback_to_torchscript=False,
                       dynamic_axes=axes_)
        assert _default_opsets(path_) == [opset_]
        graph_ = onnx.load(path_).graph
        for value_ in (graph_.input[0], graph_.output[0]):
            assert value_.type.tensor_type.shape.dim[0].dim_param == "samples"
        pytest.importorskip("onnxruntime")
        session_ = Cpu_session(path_)
        rows_ = torch.tensor([[1., 1.], [-1., -1.], [1., 1.]]).numpy()
        values_ = session_.run(["estimate"], {"features": rows_})
        assert values_[0].tolist() == [[2.625], [0.75], [2.625]]

    # An axis that names a missing input must never replace a working export.
    saved_ = tmp_path / "torchscript.onnx"
    previous_ = saved_.read_bytes()
    with pytest.raises(RuntimeError, match="missing_input"):
        export(17, "torchscript", saved_.name, dynamic_axes={"missing_input": {0: "samples"}})
    assert saved_.read_bytes() == previous_

    # "auto" never returns a mismatching artifact: it either serializes 17 or raises
    # (Torch 2.7.1's dynamo exporter writes 18 and the legacy fallback is not used).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            exported = export(17, "auto", "auto17.onnx")
        except OnnxOpsetMismatchError:
            assert not (tmp_path / "auto17.onnx").exists()
        else:
            assert _default_opsets(exported) == [17]


@pytest.mark.export
def test_export_protects_the_previous_graph_if_the_second_output_changes(tmp_path: Path) -> None:
    """Catch the wrong value even when the structure and first result are correct."""

    class Pair(torch.nn.Module):
        """Emulate an exporter that changes only the second branch."""

        def __init__(self) -> None:
            super().__init__()
            self.dropout = torch.nn.Dropout(0.5)
            self.change_branch = False

        def forward(self, sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Return two affine maps with an explicit export-only fault."""
            shift_ = 3 if self.change_branch and torch.onnx.is_in_onnx_export() else 1
            return self.dropout(sample) * 2, sample + shift_

    # Rename both outputs after construction and keep a valid export for comparison.
    model_ = Pair().train()
    model_.dropout.eval()
    sample_ = torch.tensor([[2.0], [-4.0]])
    path_ = tmp_path / "pair.onnx"
    handler_ = OnnxModelHandler(model_, sample_, str(path_), opset_version=17,
                                run_export_validation=True)
    handler_.IO_names = {"input": ["features"], "output": ["twice", "shifted"]}
    handler_.export_onnx(backend="torchscript")
    previous_ = path_.read_bytes()

    # Check the failed replacement through the file and the handler's inference API.
    model_.change_branch = True
    with pytest.raises(RuntimeError, match="shifted.*differs"):
        handler_.export_onnx(backend="torchscript")
    assert model_.training and not model_.dropout.training
    assert path_.read_bytes() == previous_
    result_ = handler_.onnx_forward(sample_, providers=["CPUExecutionProvider"])
    assert result_["twice"].tolist() == [[4.0], [-8.0]]
    assert result_["shifted"].tolist() == [[3.0], [-3.0]]


@pytest.mark.export
def test_export_accepts_export_params_and_constant_folding_options(tmp_path: Path) -> None:
    """Forward two torch.onnx.export options that the handler leaves to the caller."""

    class Affine(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([2.0]))
            self.offset = torch.nn.Parameter(torch.tensor([3.0]))

        def forward(self, sample: torch.Tensor) -> torch.Tensor:
            return self.weight * sample + self.offset

    handler_ = OnnxModelHandler(Affine().eval(), torch.ones(2, 1), str(tmp_path / "affine.onnx"),
                                opset_version=17, run_export_validation=True)
    handler_.export_onnx(
        backend="torchscript",
        additional_export_kwargs={"export_params": True, "do_constant_folding": False},
    )

    # 2 * 1 + 3 = 5 and 2 * -2 + 3 = -1.
    result_ = handler_.onnx_forward(
        torch.tensor([[1.0], [-2.0]]), providers=["CPUExecutionProvider"],
    )
    assert result_["output"].tolist() == [[5.0], [-1.0]]


@pytest.mark.export
def test_profile_program_exports_the_requested_opset(tmp_path, monkeypatch):
    from pyTorchAutoForge.api.onnx import OnnxOpsetMismatchError as PublicError

    program = importlib.import_module("pyTorchAutoForge.programs.profile_and_export_model")
    assert PublicError is OnnxOpsetMismatchError
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.ReLU()).eval()
    sample = torch.rand(1, 3, 8, 8)
    args_ = program.argparser.parse_args([
        "-p", "model.pt", "-s", "1,3,8,8", "--onnx_backend", "torchscript", "--onnx_opset", "11",
    ])
    saved = program.Export_onnx_with_opset(
        model, sample, str(tmp_path / "torchscript"), args_.onnx_opset, args_.onnx_backend
    )
    assert _default_opsets(saved) == [11]

    # Write opset 18 under the opset-11 request, as the dynamo exporter of Torch 2.7 does.
    # From onnx 1.24 a real export converts this graph to opset 11, so it cannot show the error.
    def write_opset_18(model, args, f, **kwargs):
        _write_minimal_onnx(f, opset=18)

    monkeypatch.setattr(torch.onnx, "export", write_opset_18)

    # Raise instead of publishing the other opset or falling back to TorchScript.
    with pytest.raises(PublicError, match="Requested ONNX opset 11"):
        program.Export_onnx_with_opset(model, sample, str(tmp_path / "dynamo"), 11, "dynamo")


@pytest.mark.export
def test_profile_program_exits_nonzero_without_publishing_wrong_opset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Reject the wrong serialized opset at the profiling CLI entry point."""
    program_ = importlib.import_module("pyTorchAutoForge.programs.profile_and_export_model")
    model_path_ = tmp_path / "model.pt"
    torch.jit.trace(torch.nn.Linear(10, 10), torch.ones(1, 10)).save(str(model_path_))
    monkeypatch.setattr("sys.argv", ["profile_and_export_model", "-p", str(model_path_),
                                    "-s", "1,10", "--onnx_export", "--onnx_opset", "11"])
    monkeypatch.setattr(program_.ModelProfilerHelper, "run_prof", lambda self: None)
    monkeypatch.setattr(program_.ModelProfilerHelper, "make_summary", lambda self: None)

    def write_opset_18(model: object, args: object, f: str, **kwargs: object) -> None:
        _write_minimal_onnx(f, opset=18)

    monkeypatch.setattr(torch.onnx, "export", write_opset_18)

    with pytest.raises(SystemExit) as exit_:
        program_.main()

    assert exit_.value.code == 1
    assert "Requested ONNX opset 11" in caplog.text
    assert not list((tmp_path / "exported_models").rglob("*.onnx"))


@pytest.mark.export
def test_profile_program_exports_weights_built_by_a_named_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rebuild .pth weights through --factory and run the exported graph on two rows."""
    from pyTorchAutoForge.api.torch import SaveModel
    from pyTorchAutoForge.optimization.training import ModelFactory, ModelMetadata, TensorSpec

    program_ = importlib.import_module("pyTorchAutoForge.programs.profile_and_export_model")
    model_ = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model_.weight.copy_(torch.tensor([[2.0, -1.0]]))
    factory_ = ModelFactory("torch.nn:Linear", {"in_features": 2, "out_features": 1, "bias": False})
    metadata_ = ModelMetadata(
        factory=factory_,
        inputs=(TensorSpec("features", "float32", ("batch", 2)),),
        outputs=("difference",),
    )
    weights_ = SaveModel(model_, tmp_path / "linear.pth", metadata=metadata_)

    # Skip the profiler itself: this test checks loading and export.
    monkeypatch.setattr("sys.argv", [
        "profile_and_export_model", "-p", str(weights_), "-s", "1,2",
        "--factory", "torch.nn:Linear", "--input_name", "features", "--output_name", "difference",
        "--onnx_export", "--onnx_opset", "17",
    ])
    monkeypatch.setattr(program_.ModelProfilerHelper, "run_prof", lambda self: None)
    monkeypatch.setattr(program_.ModelProfilerHelper, "make_summary", lambda self: None)
    program_.main()

    # The weights (2, -1) map (3, 4) to 2 and (-1, 2) to -4. The batch axis comes from metadata.
    exported_, = (tmp_path / "exported_models").rglob("*.onnx")
    actual_, = Cpu_session(exported_).run(
        ["difference"], {"features": numpy.array([[3.0, 4.0], [-1.0, 2.0]], dtype=numpy.float32)},
    )
    assert actual_.tolist() == [[2.0], [-4.0]]


def _fixed_mlp(output_bias):
    """Gemm/Relu/Gemm with exact dyadic weights: ones(1, 2) maps to 1.875 + output_bias."""
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 1))
    with torch.no_grad():
        model[0].weight.fill_(0.5)
        model[0].bias.fill_(0.25)
        model[2].weight.fill_(0.5)
        model[2].bias.fill_(output_bias)
    return model.eval()


@pytest.mark.export
def test_reused_handler_validates_and_runs_each_new_export(tmp_path):
    pytest.importorskip("onnxruntime")
    sample = torch.ones(1, 2)
    first = torch.nn.Linear(2, 1).eval()
    with torch.no_grad():
        first.weight.fill_(2.0)
        first.bias.fill_(1.0)
    handler = OnnxModelHandler(model=first, dummy_input_sample=sample,
                               onnx_export_path=str(tmp_path / "first.onnx"), opset_version=17,
                               run_export_validation=True, run_onnx_simplify=False)
    handler.export_onnx(
        backend="torchscript", fallback_to_torchscript=False,
        IO_names={"input": ["features"], "output": ["predictions"]},
    )
    # A renamed graph must accept a new batch and cache the session for the first artifact.
    initial_ = handler.onnx_forward(model_inputs=torch.tensor([[1., 1.], [2., 0.]]))
    assert initial_["predictions"].tolist() == [[5.0], [5.0]]
    second = tmp_path / "second.onnx"

    def export_and_check(model, expected, *, same_file_key=False):
        handler.torch_model = model
        previous = second.stat() if same_file_key else None
        exported = handler.export_onnx(backend="torchscript", fallback_to_torchscript=False,
                                       onnx_model_name=str(second))
        if previous is not None:
            # Restore the old mtime as a coarse-timestamp filesystem would: the cached
            # file-keyed session then has the same path/mtime/size key as the new file
            assert os.stat(exported).st_size == previous.st_size
            os.utime(exported, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        on_disk = onnx.load(exported)
        if handler.run_export_validation:
            # Validation loaded, checked and ran the artifact just written
            assert handler.onnx_model.SerializeToString() == on_disk.SerializeToString()
        else:
            assert handler.onnx_model is None
        assert [node.op_type for node in on_disk.graph.node] == ["Gemm", "Relu", "Gemm"]
        fresh = Cpu_session(exported)
        fresh_output = fresh.run(None, {"input": sample.numpy()})[0]
        reused_output = next(iter(handler.onnx_forward(model_inputs=sample).values()))
        eager_output = model(sample).detach().numpy()
        assert fresh_output.tolist() == reused_output.tolist() == eager_output.tolist() == [[expected]]

    # New path with validation: the in-memory proto source must be the new file
    export_and_check(_fixed_mlp(0.75), 2.625)
    # Same path without validation: the handler runs the file through a file-keyed session
    handler.run_export_validation = False
    export_and_check(_fixed_mlp(1.75), 3.625)
    export_and_check(_fixed_mlp(2.75), 4.625, same_file_key=True)
