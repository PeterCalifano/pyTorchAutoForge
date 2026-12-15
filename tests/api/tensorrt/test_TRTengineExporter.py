"""Exercise TensorRT exporter behavior without requiring a TensorRT installation."""

from __future__ import annotations

from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace
import importlib
import importlib.util
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TRT_EXPORTER_MODULE_PATH = REPO_ROOT / "pyTorchAutoForge/api/tensorrt/TRTengineExporter.py"
SPEC = importlib.util.spec_from_file_location(
    "ptaf_trt_exporter_module", TRT_EXPORTER_MODULE_PATH
)
assert SPEC is not None
assert SPEC.loader is not None
trt_exporter_module = importlib.util.module_from_spec(SPEC)
sys.modules["ptaf_trt_exporter_module"] = trt_exporter_module
SPEC.loader.exec_module(trt_exporter_module)

TRTengineExporter = trt_exporter_module.TRTengineExporter
TRTengineExporterConfig = trt_exporter_module.TRTengineExporterConfig
TRTengineExporterMode = trt_exporter_module.TRTengineExporterMode
TRTprecision = trt_exporter_module.TRTprecision
TRTDynamicShapeProfile = trt_exporter_module.TRTDynamicShapeProfile


def _Make_dummy_onnx_file(tmp_path: Path, filename: str = "model.onnx") -> Path:
    onnx_path_ = tmp_path / filename
    onnx_path_.write_bytes(b"dummy_onnx")
    return onnx_path_


def _Make_fake_trt_module(
    parse_success: bool = True,
    serialized_engine: bytes | None = b"serialized_engine",
    supports_builder_optimization_level: bool = False,
) -> SimpleNamespace:
    class Logger:
        WARNING = 1
        VERBOSE = 2

        def __init__(self, level: int) -> None:
            self.level = level

    class NetworkDefinitionCreationFlag:
        EXPLICIT_BATCH = 0

    class BuilderFlag:
        FP16 = 1
        INT8 = 2

    class MemoryPoolType:
        WORKSPACE = 1

    class FakeOptimizationProfile:
        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

        def set_shape(self, input_name: str, min_shape: tuple[int, ...], opt_shape: tuple[int, ...], max_shape: tuple[int, ...]) -> bool:
            self.calls.append((input_name, min_shape, opt_shape, max_shape))
            return True

    class FakeBuilderConfig:
        def __init__(self) -> None:
            self.flags: list[int] = []
            self.workspace_limit: int | None = None
            self.optimization_profiles: list[FakeOptimizationProfile] = []
            if supports_builder_optimization_level:
                self.builder_optimization_level: int | None = None

        def set_flag(self, flag: int) -> None:
            self.flags.append(flag)

        def set_memory_pool_limit(self, pool_type: int, workspace_limit: int) -> None:
            _ = pool_type
            self.workspace_limit = workspace_limit

        def add_optimization_profile(self, profile: FakeOptimizationProfile) -> None:
            self.optimization_profiles.append(profile)

    class FakeParser:
        def __init__(self, network: object, logger: Logger) -> None:
            _ = network
            _ = logger
            self.num_errors = 0 if parse_success else 1

        def parse(self, onnx_bytes: bytes) -> bool:
            _ = onnx_bytes
            return parse_success

        def get_error(self, index: int) -> str:
            _ = index
            return "mock parser error"

    class FakeBuilder:
        last_config: FakeBuilderConfig | None = None

        def __init__(self, logger: Logger) -> None:
            self.logger = logger
            self.config = FakeBuilderConfig()

        def create_network(self, flags: int) -> object:
            _ = flags
            return object()

        def create_builder_config(self) -> FakeBuilderConfig:
            FakeBuilder.last_config = self.config
            return self.config

        def create_optimization_profile(self) -> FakeOptimizationProfile:
            return FakeOptimizationProfile()

        def build_serialized_network(self, network: object, config: FakeBuilderConfig) -> bytes | None:
            _ = network
            _ = config
            return serialized_engine

    return SimpleNamespace(
        Logger=Logger,
        Builder=FakeBuilder,
        OnnxParser=FakeParser,
        NetworkDefinitionCreationFlag=NetworkDefinitionCreationFlag,
        BuilderFlag=BuilderFlag,
        MemoryPoolType=MemoryPoolType,
    )


def test_precision_enum_does_not_include_int16() -> None:
    assert not hasattr(TRTprecision, "INT16")
    assert {mode.name for mode in TRTprecision} == {"FP32", "FP16", "INT8"}


def test_constructor_is_side_effect_free_and_supports_kwargs_override() -> None:
    config_ = TRTengineExporterConfig(
        exporter_mode=TRTengineExporterMode.TRTEXEC,
        precision=TRTprecision.FP32,
        verbose=False,
    )

    exporter_ = TRTengineExporter(config=config_, precision=TRTprecision.INT8, verbose=True)

    assert exporter_.precision == TRTprecision.INT8
    assert exporter_.verbose is True
    assert exporter_.exporter_mode == TRTengineExporterMode.TRTEXEC


def test_constructor_supports_workspace_pool_size_new_name() -> None:
    exporter_new_ = TRTengineExporter(workspace_pool_size_bytes=2048)
    assert exporter_new_.workspace_pool_size_bytes == 2048


def test_config_preserves_existing_positional_field_order() -> None:
    profile_ = TRTDynamicShapeProfile(
        input_name="input",
        min_shape=(1, 2),
        opt_shape=(2, 2),
        max_shape=(4, 2),
    )
    config_ = TRTengineExporterConfig(
        TRTengineExporterMode.TRTEXEC,
        TRTprecision.FP16,
        "model.engine",
        True,
        2048,
        (profile_,),
        ("--profilingVerbosity=detailed",),
    )

    exporter_ = TRTengineExporter(config=config_)

    assert exporter_.dynamic_shape_profiles == (profile_,)
    assert exporter_.trtexec_extra_args == ("--profilingVerbosity=detailed",)


def test_constructor_rejects_legacy_workspace_size_alias() -> None:
    with pytest.raises(TypeError, match="workspace_size_bytes"):
        TRTengineExporter(workspace_size_bytes=1024)


@pytest.mark.parametrize("optimization_level", [-1, 6, True, 2.5])
def test_constructor_rejects_builder_optimization_out_of_range(
    optimization_level: object,
) -> None:
    with pytest.raises(ValueError, match="integer between 0 and 5"):
        TRTengineExporter(builder_optimization_level=optimization_level)


def test_validate_onnx_input_path_rejects_missing_file(tmp_path: Path) -> None:
    exporter_ = TRTengineExporter()
    missing_path_ = tmp_path / "missing.onnx"

    with pytest.raises(FileNotFoundError):
        exporter_._validate_onnx_input_path(str(missing_path_))


def test_validate_onnx_input_path_rejects_non_onnx_extension(tmp_path: Path) -> None:
    exporter_ = TRTengineExporter()
    invalid_path_ = tmp_path / "model.txt"
    invalid_path_.write_text("not_onnx", encoding="utf-8")

    with pytest.raises(ValueError, match="must end with '.onnx'"):
        exporter_._validate_onnx_input_path(str(invalid_path_))


def test_resolve_output_engine_path_covers_explicit_default_and_fallback(tmp_path: Path) -> None:
    explicit_path_ = tmp_path / "explicit.engine"
    exporter_ = TRTengineExporter()
    assert exporter_._resolve_output_engine_path(str(explicit_path_)) == str(explicit_path_)

    onnx_path_ = tmp_path / "model.onnx"
    assert exporter_._resolve_output_engine_path(None, str(onnx_path_)) == str(tmp_path / "model.engine")

    fallback_path_ = exporter_._resolve_output_engine_path(None, None)
    assert fallback_path_.endswith("trt_engine.engine")


def test_build_with_trtexec_raises_when_binary_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()
    onnx_path_ = _Make_dummy_onnx_file(tmp_path)
    output_path_ = tmp_path / "model.engine"

    monkeypatch.setattr(trt_exporter_module.shutil, "which", lambda _: None)

    with pytest.raises(FileNotFoundError, match="trtexec executable not found"):
        exporter_._build_with_trtexec(str(onnx_path_), str(output_path_))


def test_build_with_trtexec_uses_safe_arg_list_and_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile_ = TRTDynamicShapeProfile(
        input_name="input",
        min_shape=(1, 3, 224, 224),
        opt_shape=(2, 3, 224, 224),
        max_shape=(4, 3, 224, 224),
    )
    exporter_ = TRTengineExporter(
        precision=TRTprecision.FP16,
        workspace_pool_size_bytes=16 * 1024 * 1024,
        dynamic_shape_profiles=(profile_,),
        trtexec_extra_args=("--skipInference",),
    )

    onnx_path_ = _Make_dummy_onnx_file(tmp_path, "with space.onnx")
    output_path_ = tmp_path / "with space.engine"
    call_data_: dict[str, object] = {}

    def _Run_trtexec(
        command: list[str], check: bool, stdout: int, stderr: int, text: bool
    ) -> subprocess.CompletedProcess[str]:
        call_data_["command"] = command
        call_data_["check"] = check
        call_data_["text"] = text
        for arg_ in command:
            if arg_.startswith("--saveEngine="):
                engine_path_ = Path(arg_.split("=", maxsplit=1)[1])
                engine_path_.write_bytes(b"engine")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(trt_exporter_module.shutil, "which", lambda _: "/usr/bin/trtexec")
    monkeypatch.setattr(trt_exporter_module.subprocess, "run", _Run_trtexec)
    monkeypatch.setattr(exporter_, "_trtexec_supports_mem_pool_size", lambda _: True)

    built_engine_path_ = exporter_._build_with_trtexec(str(onnx_path_), str(output_path_))

    assert built_engine_path_ == str(output_path_)
    command_ = call_data_["command"]
    assert isinstance(command_, list)
    assert "--fp16" in command_
    assert "--memPoolSize=workspace:16" in command_
    assert "--skipInference" in command_
    assert "--minShapes=input:1x3x224x224" in command_
    assert "--optShapes=input:2x3x224x224" in command_
    assert "--maxShapes=input:4x3x224x224" in command_


def test_build_with_trtexec_falls_back_to_legacy_workspace_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(
        precision=TRTprecision.FP16,
        workspace_pool_size_bytes=8 * 1024 * 1024,
    )
    onnx_path_ = _Make_dummy_onnx_file(tmp_path)
    output_path_ = tmp_path / "legacy_workspace.engine"
    call_data_: dict[str, object] = {}

    def _Run_trtexec(
        command: list[str], check: bool, stdout: int, stderr: int, text: bool
    ) -> subprocess.CompletedProcess[str]:
        _ = check
        _ = stdout
        _ = stderr
        _ = text
        call_data_["command"] = command
        output_path_.write_bytes(b"engine")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(trt_exporter_module.shutil, "which", lambda _: "/usr/bin/trtexec")
    monkeypatch.setattr(trt_exporter_module.subprocess, "run", _Run_trtexec)
    monkeypatch.setattr(exporter_, "_trtexec_supports_mem_pool_size", lambda _: False)

    built_engine_path_ = exporter_._build_with_trtexec(str(onnx_path_), str(output_path_))

    assert built_engine_path_ == str(output_path_)
    command_ = call_data_["command"]
    assert isinstance(command_, list)
    assert "--workspace=8" in command_


def test_trtexec_mem_pool_support_probe_uses_help_output_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()
    run_calls_: list[list[str]] = []

    def _Run_trtexec(
        command: list[str], check: bool, stdout: int, stderr: int, text: bool
    ) -> subprocess.CompletedProcess[str]:
        _ = check
        _ = stdout
        _ = stderr
        _ = text
        run_calls_.append(command)
        return subprocess.CompletedProcess(
            command,
            0,
            stdout="Usage: trtexec --memPoolSize=workspace:1024",
            stderr="",
        )

    monkeypatch.setattr(trt_exporter_module.subprocess, "run", _Run_trtexec)

    assert exporter_._trtexec_supports_mem_pool_size("/usr/bin/trtexec") is True
    assert exporter_._trtexec_supports_mem_pool_size("/usr/bin/trtexec") is True
    assert len(run_calls_) == 1
    assert run_calls_[0] == ["/usr/bin/trtexec", "--help"]


def test_trtexec_mem_pool_support_probe_falls_back_false_on_probe_error(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(verbose=True)
    run_calls_: list[list[str]] = []

    def _Run_trtexec(
        command: list[str], check: bool, stdout: int, stderr: int, text: bool
    ) -> subprocess.CompletedProcess[str]:
        _ = check
        _ = stdout
        _ = stderr
        _ = text
        run_calls_.append(command)
        raise OSError("probe failed")

    monkeypatch.setattr(trt_exporter_module.subprocess, "run", _Run_trtexec)

    assert exporter_._trtexec_supports_mem_pool_size("/usr/bin/trtexec") is False
    assert exporter_._trtexec_supports_mem_pool_size("/usr/bin/trtexec") is False
    assert len(run_calls_) == 1
    assert run_calls_[0] == ["/usr/bin/trtexec", "--help"]


@pytest.mark.parametrize("optimization_level", [0, 5])
def test_trtexec_probes_builder_level_per_executable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    optimization_level: int,
) -> None:
    exporter_ = TRTengineExporter(
        config=TRTengineExporterConfig(builder_optimization_level=3),
        workspace_pool_size_bytes=8 * 1024 * 1024,
        builder_optimization_level=optimization_level,
    )
    onnx_path_ = _Make_dummy_onnx_file(tmp_path)
    output_path_ = tmp_path / "optimized.engine"
    modern_ = "/opt/new/bin/trtexec"
    legacy_ = "/opt/old/bin/trtexec"
    executable_paths_ = iter((modern_, legacy_, modern_))
    help_calls_: list[str] = []
    builds_: list[list[str]] = []

    def _Run_trtexec(command: list[str], **options: bool | int) -> subprocess.CompletedProcess[str]:
        if command[-1] == "--help":
            help_calls_.append(command[0])
            help_ = "--memPoolSize --builderOptimizationLevel" if command[0] == modern_ else ""
            return subprocess.CompletedProcess(command, 0, stdout=help_, stderr="")
        builds_.append(command)
        output_path_.write_bytes(b"engine")
        return subprocess.CompletedProcess(command, 0, stdout="ok", stderr="")

    monkeypatch.setattr(trt_exporter_module.shutil, "which", lambda _: next(executable_paths_))
    monkeypatch.setattr(trt_exporter_module.subprocess, "run", _Run_trtexec)

    # Switch binaries on the same exporter and revisit the first cached help text.
    exporter_.build_engine_from_onnx_path(str(onnx_path_), str(output_path_))
    with pytest.warns(RuntimeWarning, match="builder_optimization_level"):
        exporter_.build_engine_from_onnx_path(str(onnx_path_), str(output_path_))
    exporter_.build_engine_from_onnx_path(str(onnx_path_), str(output_path_))

    level_flag_ = f"--builderOptimizationLevel={optimization_level}"
    assert help_calls_ == [modern_, legacy_]
    assert level_flag_ in builds_[0] and level_flag_ in builds_[2]
    assert all(not flag_.startswith("--builderOptimizationLevel") for flag_ in builds_[1])
    assert "--memPoolSize=workspace:8" in builds_[0]
    assert "--workspace=8" in builds_[1]


def test_build_with_trtexec_surfaces_subprocess_error_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()
    onnx_path_ = _Make_dummy_onnx_file(tmp_path)
    output_path_ = tmp_path / "model.engine"

    monkeypatch.setattr(trt_exporter_module.shutil, "which", lambda _: "/usr/bin/trtexec")

    def _Run_trtexec(
        command: list[str], check: bool, stdout: int, stderr: int, text: bool
    ) -> subprocess.CompletedProcess[str]:
        _ = check
        _ = stdout
        _ = stderr
        _ = text
        return subprocess.CompletedProcess(command, 1, stdout="std_out", stderr="std_err")

    monkeypatch.setattr(trt_exporter_module.subprocess, "run", _Run_trtexec)

    with pytest.raises(RuntimeError, match="std_out"):
        exporter_._build_with_trtexec(str(onnx_path_), str(output_path_))


def test_python_builder_raises_when_tensorrt_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(exporter_mode=TRTengineExporterMode.PYTHON)
    import_module_original_ = importlib.import_module

    def _Import_module(module_name: str) -> ModuleType:
        if module_name == "tensorrt":
            raise ImportError("No module named 'tensorrt'")
        return import_module_original_(module_name)

    monkeypatch.setattr(trt_exporter_module.importlib, "import_module", _Import_module)

    with pytest.raises(ImportError, match="TensorRT Python API is not available"):
        exporter_._build_with_python_api_from_onnx_bytes(b"onnx", "/tmp/model.engine")


def test_python_builder_parser_failure_reports_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(exporter_mode=TRTengineExporterMode.PYTHON)
    fake_trt_ = _Make_fake_trt_module(parse_success=False)
    monkeypatch.setattr(exporter_, "_import_tensorrt", lambda: fake_trt_)

    output_path_ = tmp_path / "model.engine"

    with pytest.raises(RuntimeError, match="mock parser error"):
        exporter_._build_with_python_api_from_onnx_bytes(b"onnx_bytes", str(output_path_))


def test_python_builder_success_writes_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile_ = TRTDynamicShapeProfile(
        input_name="input",
        min_shape=(1, 3, 8, 8),
        opt_shape=(2, 3, 8, 8),
        max_shape=(4, 3, 8, 8),
    )

    exporter_ = TRTengineExporter(
        exporter_mode=TRTengineExporterMode.PYTHON,
        precision=TRTprecision.FP16,
        workspace_pool_size_bytes=1024,
        dynamic_shape_profiles=(profile_,),
    )
    fake_trt_ = _Make_fake_trt_module(parse_success=True, serialized_engine=b"engine_data")
    monkeypatch.setattr(exporter_, "_import_tensorrt", lambda: fake_trt_)

    output_path_ = tmp_path / "python_mode.engine"
    built_path_ = exporter_._build_with_python_api_from_onnx_bytes(b"onnx_bytes", str(output_path_))

    assert built_path_ == str(output_path_)
    assert output_path_.read_bytes() == b"engine_data"
    assert fake_trt_.Builder.last_config is not None
    assert fake_trt_.Builder.last_config.workspace_limit == 1024


@pytest.mark.parametrize("optimization_level,supported", [(0, True), (5, True), (3, False)])
def test_python_builder_uses_the_level_when_supported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, optimization_level: int, supported: bool
) -> None:
    config_ = TRTengineExporterConfig(
        exporter_mode=TRTengineExporterMode.PYTHON,
        builder_optimization_level=optimization_level,
    )
    exporter_ = TRTengineExporter(config=config_)
    fake_trt_ = _Make_fake_trt_module(supports_builder_optimization_level=supported)
    monkeypatch.setitem(sys.modules, "tensorrt", fake_trt_)
    onnx_path_ = str(_Make_dummy_onnx_file(tmp_path))
    output_path_ = tmp_path / "optimized.engine"

    if supported:
        exporter_.build_engine_from_onnx_path(onnx_path_, str(output_path_))
        assert fake_trt_.Builder.last_config.builder_optimization_level == optimization_level
    else:
        with pytest.warns(RuntimeWarning, match="builder_optimization_level"):
            exporter_.build_engine_from_onnx_path(onnx_path_, str(output_path_))

    assert output_path_.is_file()


def test_python_builder_workspace_falls_back_to_legacy_max_workspace_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(
        exporter_mode=TRTengineExporterMode.PYTHON,
        workspace_pool_size_bytes=2048,
    )

    class Logger:
        WARNING = 1
        VERBOSE = 2

        def __init__(self, level: int) -> None:
            self.level = level

    class NetworkDefinitionCreationFlag:
        EXPLICIT_BATCH = 0

    class BuilderFlag:
        FP16 = 1
        INT8 = 2

    class FakeBuilderConfig:
        def __init__(self) -> None:
            self.flags: list[int] = []
            self.max_workspace_size: int | None = None

        def set_flag(self, flag: int) -> None:
            self.flags.append(flag)

        def add_optimization_profile(self, profile: object) -> None:
            _ = profile

    class FakeParser:
        def __init__(self, network: object, logger: Logger) -> None:
            _ = network
            _ = logger
            self.num_errors = 0

        def parse(self, onnx_bytes: bytes) -> bool:
            _ = onnx_bytes
            return True

        def get_error(self, index: int) -> str:
            _ = index
            return "mock parser error"

    class FakeBuilder:
        last_config: FakeBuilderConfig | None = None

        def __init__(self, logger: Logger) -> None:
            _ = logger
            self.config = FakeBuilderConfig()

        def create_network(self, flags: int) -> object:
            _ = flags
            return object()

        def create_builder_config(self) -> FakeBuilderConfig:
            FakeBuilder.last_config = self.config
            return self.config

        def create_optimization_profile(self) -> object:
            return object()

        def build_serialized_network(self, network: object, config: FakeBuilderConfig) -> bytes | None:
            _ = network
            _ = config
            return b"engine_data"

    fake_trt_ = SimpleNamespace(
        Logger=Logger,
        Builder=FakeBuilder,
        OnnxParser=FakeParser,
        NetworkDefinitionCreationFlag=NetworkDefinitionCreationFlag,
        BuilderFlag=BuilderFlag,
    )
    monkeypatch.setattr(exporter_, "_import_tensorrt", lambda: fake_trt_)

    output_path_ = tmp_path / "legacy_workspace.engine"
    built_path_ = exporter_._build_with_python_api_from_onnx_bytes(b"onnx_bytes", str(output_path_))

    assert built_path_ == str(output_path_)
    assert output_path_.read_bytes() == b"engine_data"
    assert fake_trt_.Builder.last_config is not None
    assert fake_trt_.Builder.last_config.max_workspace_size == 2048


def test_python_builder_workspace_size_is_accepted_and_ignored_when_api_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(
        exporter_mode=TRTengineExporterMode.PYTHON,
        workspace_pool_size_bytes=4096,
    )

    class Logger:
        WARNING = 1
        VERBOSE = 2

        def __init__(self, level: int) -> None:
            self.level = level

    class NetworkDefinitionCreationFlag:
        EXPLICIT_BATCH = 0

    class BuilderFlag:
        FP16 = 1
        INT8 = 2

    class FakeBuilderConfig:
        def __init__(self) -> None:
            self.flags: list[int] = []
            self.set_memory_pool_limit_called = False

        def set_flag(self, flag: int) -> None:
            self.flags.append(flag)

        def set_memory_pool_limit(self, pool_type: int, workspace_limit: int) -> None:
            _ = pool_type
            _ = workspace_limit
            self.set_memory_pool_limit_called = True

        def add_optimization_profile(self, profile: object) -> None:
            _ = profile

    class FakeParser:
        def __init__(self, network: object, logger: Logger) -> None:
            _ = network
            _ = logger
            self.num_errors = 0

        def parse(self, onnx_bytes: bytes) -> bool:
            _ = onnx_bytes
            return True

        def get_error(self, index: int) -> str:
            _ = index
            return "mock parser error"

    class FakeBuilder:
        last_config: FakeBuilderConfig | None = None

        def __init__(self, logger: Logger) -> None:
            _ = logger
            self.config = FakeBuilderConfig()

        def create_network(self, flags: int) -> object:
            _ = flags
            return object()

        def create_builder_config(self) -> FakeBuilderConfig:
            FakeBuilder.last_config = self.config
            return self.config

        def create_optimization_profile(self) -> object:
            return object()

        def build_serialized_network(self, network: object, config: FakeBuilderConfig) -> bytes | None:
            _ = network
            _ = config
            return b"engine_data"

    # Purposefully omit MemoryPoolType to emulate newer/changed API variants.
    fake_trt_ = SimpleNamespace(
        Logger=Logger,
        Builder=FakeBuilder,
        OnnxParser=FakeParser,
        NetworkDefinitionCreationFlag=NetworkDefinitionCreationFlag,
        BuilderFlag=BuilderFlag,
    )
    monkeypatch.setattr(exporter_, "_import_tensorrt", lambda: fake_trt_)

    output_path_ = tmp_path / "workspace_ignored.engine"
    built_path_ = exporter_._build_with_python_api_from_onnx_bytes(b"onnx_bytes", str(output_path_))

    assert built_path_ == str(output_path_)
    assert output_path_.read_bytes() == b"engine_data"
    assert fake_trt_.Builder.last_config is not None
    assert fake_trt_.Builder.last_config.set_memory_pool_limit_called is False


def test_python_builder_workspace_uses_legacy_fallback_when_modern_api_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(
        exporter_mode=TRTengineExporterMode.PYTHON,
        workspace_pool_size_bytes=8192,
    )

    class Logger:
        WARNING = 1
        VERBOSE = 2

        def __init__(self, level: int) -> None:
            self.level = level

    class NetworkDefinitionCreationFlag:
        EXPLICIT_BATCH = 0

    class BuilderFlag:
        FP16 = 1
        INT8 = 2

    class MemoryPoolType:
        WORKSPACE = 1

    class FakeBuilderConfig:
        def __init__(self) -> None:
            self.flags: list[int] = []
            self.max_workspace_size: int | None = None
            self.pool_call_count: int = 0

        def set_flag(self, flag: int) -> None:
            self.flags.append(flag)

        def set_memory_pool_limit(self, pool_type: int, workspace_limit: int) -> None:
            _ = pool_type
            _ = workspace_limit
            self.pool_call_count += 1
            raise RuntimeError("workspace pool unsupported by runtime")

        def add_optimization_profile(self, profile: object) -> None:
            _ = profile

    class FakeParser:
        def __init__(self, network: object, logger: Logger) -> None:
            _ = network
            _ = logger
            self.num_errors = 0

        def parse(self, onnx_bytes: bytes) -> bool:
            _ = onnx_bytes
            return True

        def get_error(self, index: int) -> str:
            _ = index
            return "mock parser error"

    class FakeBuilder:
        last_config: FakeBuilderConfig | None = None

        def __init__(self, logger: Logger) -> None:
            _ = logger
            self.config = FakeBuilderConfig()

        def create_network(self, flags: int) -> object:
            _ = flags
            return object()

        def create_builder_config(self) -> FakeBuilderConfig:
            FakeBuilder.last_config = self.config
            return self.config

        def create_optimization_profile(self) -> object:
            return object()

        def build_serialized_network(self, network: object, config: FakeBuilderConfig) -> bytes | None:
            _ = network
            _ = config
            return b"engine_data"

    fake_trt_ = SimpleNamespace(
        Logger=Logger,
        Builder=FakeBuilder,
        OnnxParser=FakeParser,
        NetworkDefinitionCreationFlag=NetworkDefinitionCreationFlag,
        BuilderFlag=BuilderFlag,
        MemoryPoolType=MemoryPoolType,
    )
    monkeypatch.setattr(exporter_, "_import_tensorrt", lambda: fake_trt_)

    output_path_ = tmp_path / "workspace_pool_throws.engine"
    built_path_ = exporter_._build_with_python_api_from_onnx_bytes(b"onnx_bytes", str(output_path_))

    assert built_path_ == str(output_path_)
    assert output_path_.read_bytes() == b"engine_data"
    assert fake_trt_.Builder.last_config is not None
    assert fake_trt_.Builder.last_config.pool_call_count == 1
    assert fake_trt_.Builder.last_config.max_workspace_size == 8192


def test_trtexec_dispatch_does_not_trigger_tensorrt_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(exporter_mode=TRTengineExporterMode.TRTEXEC)
    onnx_path_ = _Make_dummy_onnx_file(tmp_path)
    output_path_ = tmp_path / "dispatch.engine"

    monkeypatch.setattr(exporter_, "_import_tensorrt", lambda: (_ for _ in ()).throw(AssertionError("unexpected import")))
    monkeypatch.setattr(exporter_, "_build_with_trtexec", lambda onnx_model_path, output_engine_path: output_engine_path)

    built_path_ = exporter_._dispatch_build_from_onnx_path(str(onnx_path_), str(output_path_))
    assert built_path_ == str(output_path_)


def test_dispatch_from_onnx_model_trtexec_uses_tempfile_and_cleans_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(exporter_mode=TRTengineExporterMode.TRTEXEC)
    observed_temp_path_: dict[str, str] = {}

    class FakeOnnxModel:
        pass

    def _Save_onnx_model_to_path(onnx_model: object, onnx_path: str) -> None:
        _ = onnx_model
        Path(onnx_path).write_bytes(b"serialized")

    def _Build_with_trtexec(onnx_model_path: str, output_engine_path: str) -> str:
        observed_temp_path_["path"] = onnx_model_path
        Path(output_engine_path).write_bytes(b"engine")
        return output_engine_path

    monkeypatch.setattr(exporter_, "_save_onnx_model_to_path", _Save_onnx_model_to_path)
    monkeypatch.setattr(exporter_, "_build_with_trtexec", _Build_with_trtexec)

    output_path_ = tmp_path / "model.engine"
    built_path_ = exporter_._dispatch_build_from_onnx_model(FakeOnnxModel(), str(output_path_), None)

    assert built_path_ == str(output_path_)
    assert "path" in observed_temp_path_
    assert not Path(observed_temp_path_["path"]).exists()


def test_export_torch_to_onnx_delegates_to_model_handler(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()
    exported_onnx_path_ = tmp_path / "exported.onnx"
    capture_: dict[str, dict[str, object]] = {}

    class FakeModelHandler:
        def __init__(self, **kwargs: object) -> None:
            capture_["init_kwargs"] = kwargs

        def export_onnx(self, **kwargs: object) -> str:
            capture_["export_kwargs"] = kwargs
            return str(exported_onnx_path_)

    monkeypatch.setattr(exporter_, "_import_model_handler_onnx", lambda: FakeModelHandler)

    result_path_ = exporter_.export_torch_to_onnx(
        torch_model=object(),
        input_sample=object(),
        onnx_export_path=str(tmp_path),
        backend="torchscript",
        fallback_to_torchscript=False,
        run_export_validation=True,
        opset_version=18,
        additional_export_kwargs={"custom_flag": True},
        onnx_model_name="model_name",
    )

    assert result_path_ == str(exported_onnx_path_)
    assert capture_["init_kwargs"]["onnx_export_path"] == str(tmp_path)
    assert capture_["export_kwargs"]["onnx_model_name"] == "model_name"


def test_export_engine_end_to_end_dispatches_to_torch_route(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()

    monkeypatch.setattr(
        exporter_,
        "export_torch_to_trt_engine",
        lambda **kwargs: "torch_route.engine",
    )

    result_ = exporter_.export_engine_end_to_end(
        torch_model=object(),
        input_sample=object(),
        onnx_export_path="/tmp/model.onnx",
    )

    assert result_ == "torch_route.engine"


def test_export_engine_end_to_end_dispatches_to_onnx_path_route(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()
    monkeypatch.setattr(exporter_, "build_engine_from_onnx_path", lambda **kwargs: "path_route.engine")

    result_ = exporter_.export_engine_end_to_end(onnx_model_path="/tmp/model.onnx")
    assert result_ == "path_route.engine"


def test_export_engine_end_to_end_dispatches_to_onnx_model_route(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()
    monkeypatch.setattr(exporter_, "build_engine_from_onnx_model", lambda **kwargs: "model_route.engine")

    result_ = exporter_.export_engine_end_to_end(onnx_model=object())
    assert result_ == "model_route.engine"


def test_export_engine_end_to_end_rejects_ambiguous_or_missing_inputs() -> None:
    exporter_ = TRTengineExporter()

    with pytest.raises(ValueError, match="No input source provided"):
        exporter_.export_engine_end_to_end()

    with pytest.raises(ValueError, match="Ambiguous input source"):
        exporter_.export_engine_end_to_end(
            torch_model=object(),
            input_sample=object(),
            onnx_export_path="/tmp/model.onnx",
            onnx_model_path="/tmp/model.onnx",
        )


def test_public_methods_use_shared_dispatchers(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()

    monkeypatch.setattr(
        exporter_,
        "_dispatch_build_from_onnx_path",
        lambda onnx_model_path, output_engine_path=None: "shared_path.engine",
    )
    monkeypatch.setattr(
        exporter_,
        "_dispatch_build_from_onnx_model",
        lambda onnx_model, output_engine_path=None, temporary_onnx_path=None: "shared_model.engine",
    )

    assert exporter_.build_engine_from_onnx_path("/tmp/model.onnx") == "shared_path.engine"
    assert exporter_.build_engine_from_onnx_model(object()) == "shared_model.engine"


def test_configuration_rejects_invalid_dynamic_profiles() -> None:
    with pytest.raises(ValueError, match="Expected min <= opt <= max"):
        TRTengineExporter(
            dynamic_shape_profiles=(
                TRTDynamicShapeProfile(
                    input_name="input",
                    min_shape=(2, 3, 8, 8),
                    opt_shape=(1, 3, 8, 8),
                    max_shape=(4, 3, 8, 8),
                ),
            )
        )


def test_package_path_import_exposes_tensorrt_symbols() -> None:
    tensorrt_api_module_ = importlib.import_module("pyTorchAutoForge.api.tensorrt")

    assert hasattr(tensorrt_api_module_, "TRTengineExporter")
    assert hasattr(tensorrt_api_module_, "TRTengineExporterMode")
    assert hasattr(tensorrt_api_module_, "TRTprecision")


def test_import_onnx_raises_clear_error_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter()
    import_module_original_ = importlib.import_module

    def _Import_module(module_name: str) -> ModuleType:
        if module_name == "onnx":
            raise ImportError("No module named 'onnx'")
        return import_module_original_(module_name)

    monkeypatch.setattr(trt_exporter_module.importlib, "import_module", _Import_module)

    with pytest.raises(ImportError, match="ONNX package is required"):
        exporter_._import_onnx()


def test_serialize_onnx_model_to_bytes_success() -> None:
    exporter_ = TRTengineExporter()

    class FakeOnnxModel:
        def SerializeToString(self) -> bytes:
            return b"serialized_onnx"

    out_bytes_ = exporter_._serialize_onnx_model_to_bytes(FakeOnnxModel())
    assert out_bytes_ == b"serialized_onnx"


def test_serialize_onnx_model_to_bytes_rejects_non_serializable_model() -> None:
    exporter_ = TRTengineExporter()

    with pytest.raises(TypeError, match="SerializeToString"):
        exporter_._serialize_onnx_model_to_bytes(object())


def test_build_dynamic_shapes_flag_rejects_invalid_shape_key() -> None:
    profile_ = TRTDynamicShapeProfile(
        input_name="input",
        min_shape=(1, 3, 8, 8),
        opt_shape=(2, 3, 8, 8),
        max_shape=(4, 3, 8, 8),
    )
    exporter_ = TRTengineExporter(dynamic_shape_profiles=(profile_,))

    with pytest.raises(AttributeError):
        exporter_._build_dynamic_shapes_flag("invalid_shape_key")


def test_dispatch_from_onnx_model_normalizes_non_onnx_temporary_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter_ = TRTengineExporter(exporter_mode=TRTengineExporterMode.TRTEXEC)
    observed_: dict[str, str] = {}

    class FakeOnnxModel:
        pass

    def _Save_onnx_model_to_path(onnx_model: object, onnx_path: str) -> None:
        _ = onnx_model
        observed_["save_path"] = onnx_path
        Path(onnx_path).write_bytes(b"serialized")

    def _Build_with_trtexec(onnx_model_path: str, output_engine_path: str) -> str:
        observed_["build_path"] = onnx_model_path
        Path(output_engine_path).write_bytes(b"engine")
        return output_engine_path

    monkeypatch.setattr(exporter_, "_save_onnx_model_to_path", _Save_onnx_model_to_path)
    monkeypatch.setattr(exporter_, "_build_with_trtexec", _Build_with_trtexec)

    output_path_ = tmp_path / "model.engine"
    temp_path_without_suffix_ = tmp_path / "nested" / "tmp_model"

    built_path_ = exporter_._dispatch_build_from_onnx_model(
        FakeOnnxModel(),
        str(output_path_),
        str(temp_path_without_suffix_),
    )

    assert built_path_ == str(output_path_)
    assert observed_["save_path"].endswith(".onnx")
    assert observed_["build_path"].endswith(".onnx")
    assert Path(observed_["save_path"]).exists()
