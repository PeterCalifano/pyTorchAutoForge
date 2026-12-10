from pathlib import Path

import pytest
import torch

from pyTorchAutoForge.api.torch import AutoForgeModuleSaveMode, LoadModel, SaveModel


def test_SaveModel_accepts_torch_device(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    model_path = tmp_path / "linear_model"

    SaveModel(
        model=model,
        model_filename=model_path,
        save_mode=AutoForgeModuleSaveMode.MODEL_STATE_DICT,
        target_device=torch.device("cpu"),
    )

    assert (tmp_path / "linear_model_statedict.pth").is_file()


@pytest.mark.parametrize(
    ("save_mode", "filename", "load_as_traced"),
    [
        (AutoForgeModuleSaveMode.MODEL_ARCH_STATE, "linear.pth", False),
        ("model_state_dict", "linear_statedict.pth", False),
        (AutoForgeModuleSaveMode.SCRIPTED_TORCHSCRIPT, "linear_cpu.pt", True),
        ("traced_dynamo", "linear_cpu.pt", True),
    ],
)
def test_save_and_load_model_round_trip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    save_mode: AutoForgeModuleSaveMode | str,
    filename: str,
    load_as_traced: bool,
) -> None:
    # Set the model to compute 2x - y + 3 for each row.
    model_ = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model_.weight.copy_(torch.tensor([[2.0, -1.0]]))
        model_.bias.fill_(3.0)
    inputs_ = torch.tensor([[4.0, 5.0], [-2.0, 1.0]])

    # Save traces in a device-suffixed directory and other checkpoints by bare filename.
    monkeypatch.chdir(tmp_path)
    directory_ = tmp_path / "run_cpu" if load_as_traced else tmp_path
    path_ = directory_ / filename
    SaveModel(
        model_, directory_ / "linear" if load_as_traced else "linear", save_mode=save_mode,
        example_input=inputs_ if load_as_traced else None, target_device="cpu",
    )

    # Use the format's native reader to catch incorrect serialization.
    mode_ = AutoForgeModuleSaveMode(save_mode)
    native_model_: torch.nn.Module
    if mode_ == AutoForgeModuleSaveMode.TRACED_DINAMO:
        native_model_ = torch.export.load(path_).module()
    elif mode_ == AutoForgeModuleSaveMode.SCRIPTED_TORCHSCRIPT:
        native_model_ = torch.jit.load(path_)
    elif mode_ == AutoForgeModuleSaveMode.MODEL_STATE_DICT:
        native_model_ = torch.nn.Linear(2, 1)
        native_model_.load_state_dict(torch.load(path_, weights_only=True))
    else:
        native_model_ = torch.load(path_, weights_only=False)
        assert isinstance(native_model_, torch.nn.Linear)

    # Check inference through both readers against the same known outputs.
    receiver_ = torch.nn.Linear(2, 1) if mode_ == AutoForgeModuleSaveMode.MODEL_STATE_DICT else None
    restored_ = LoadModel(receiver_, path_, load_as_traced=load_as_traced, load_strict=True)
    expected_ = torch.tensor([[6.0], [-2.0]])
    torch.testing.assert_close(native_model_(inputs_), expected_)
    torch.testing.assert_close(restored_(inputs_), expected_)


@pytest.mark.parametrize("save_mode", ["traced_dynamo", AutoForgeModuleSaveMode.SCRIPTED_TORCHSCRIPT])
def test_save_model_requires_a_trace_sample(tmp_path: Path, save_mode: AutoForgeModuleSaveMode | str) -> None:
    with pytest.raises(ValueError, match="requires example_input"):
        SaveModel(torch.nn.Linear(2, 1), tmp_path / "linear", save_mode=save_mode, example_input=None)


def test_save_model_rejects_unknown_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown_format"):
        SaveModel(torch.nn.Linear(2, 1), tmp_path / "linear", save_mode="unknown_format")
