"""Round-trip explicit PyTorch formats against a known two-input linear map."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from pyTorchAutoForge.api.matlab import MatlabWrapperConfig, TorchModelMATLABwrapper
from pyTorchAutoForge.api.torch import (
    AutoForgeModuleSaveMode,
    CheckStateDict,
    LoadDataset,
    LoadModel,
    ReadStateDict,
    SaveDataset,
    SaveModel,
    CompareStateDict,
)


@pytest.mark.parametrize(
    ("mode", "filename"),
    [
        (AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA, "linear.pth"),
        (AutoForgeModuleSaveMode.MODEL_STATE_DICT, "bare.weights"),
        (AutoForgeModuleSaveMode.TORCHSCRIPT, "traced.pt"),
        (AutoForgeModuleSaveMode.EXPORTED_PROGRAM, "exported.pt2"),
    ],
)
def test_model_formats_preserve_filename_and_linear_map(
    tmp_path: Path, mode: AutoForgeModuleSaveMode, filename: str,
) -> None:
    """Load each file through PyTorch and PTAF and evaluate 2x - y + 3."""
    model_ = nn.Linear(2, 1).train()
    with torch.no_grad():
        model_.weight.copy_(torch.tensor([[2.0, -1.0]]))
        model_.bias.fill_(3.0)
    inputs_ = torch.tensor([[4.0, 5.0], [-2.0, 1.0]])
    path_ = tmp_path / "run_cpu" / filename
    graph_ = mode in (AutoForgeModuleSaveMode.TORCHSCRIPT, AutoForgeModuleSaveMode.EXPORTED_PROGRAM)
    saved_ = SaveModel(
        model_, path_, save_mode=mode, example_input=inputs_ if graph_ else None,
        target_device=torch.device("cpu"),
    )
    assert saved_ == path_
    assert model_.training

    # Cross-check interoperability without using either reader as the oracle.
    native_: nn.Module
    if mode is AutoForgeModuleSaveMode.EXPORTED_PROGRAM:
        native_ = torch.export.load(path_).module()
    elif mode is AutoForgeModuleSaveMode.TORCHSCRIPT:
        native_ = torch.jit.load(path_)
    else:
        native_ = nn.Linear(2, 1)
        native_.load_state_dict(torch.load(path_, weights_only=True))
        CompareStateDict(model_, path_, save_mode=mode)

        # Inspect the coefficients without loading a model. A dtype mismatch must
        # fail before PyTorch can silently cast into the caller's parameters.
        weights_ = ReadStateDict(path_, save_mode=mode)
        weight_ = weights_["weight"]
        assert isinstance(weight_, torch.Tensor)
        assert weight_.tolist() == [[2.0, -1.0]]
        with pytest.raises(ValueError, match="dtype"):
            CheckStateDict(nn.Linear(2, 1).double(), weights_, path_)
    receiver_ = None if graph_ else nn.Linear(2, 1)
    restored_ = LoadModel(receiver_, path_, save_mode=mode, strict=True)
    expected_ = torch.tensor([[6.0], [-2.0]])
    torch.testing.assert_close(native_(inputs_), expected_)
    torch.testing.assert_close(restored_(inputs_), expected_)

    # Exercise the MATLAB boundary with float32 arrays and the same known answer.
    wrapper_ = TorchModelMATLABwrapper(
        path_, MatlabWrapperConfig(device="cpu", save_mode=mode), model_architecture=receiver_,
    )
    np.testing.assert_array_equal(wrapper_.forward(inputs_.numpy()), expected_.numpy())

    # A live exported module already has a fixed mode. An identity can return
    # a caller's original tensor even inside inference_mode.
    if mode is AutoForgeModuleSaveMode.EXPORTED_PROGRAM:
        live_ = TorchModelMATLABwrapper(native_, MatlabWrapperConfig(device="cpu"))
        np.testing.assert_array_equal(live_.forward(inputs_), expected_.numpy())
        identity_ = TorchModelMATLABwrapper(nn.Identity(), MatlabWrapperConfig(device="cpu"))
        result_ = identity_.forward(inputs_.requires_grad_())
        np.testing.assert_array_equal(result_, [[4.0, 5.0], [-2.0, 1.0]])


def test_weight_comparison_includes_nested_module_state(tmp_path: Path) -> None:
    """Compare a restored offset with a tensor stored by get_extra_state."""
    class Offset(nn.Module):
        """Add two offsets kept in versioned extra state."""

        def __init__(self) -> None:
            super().__init__()
            self.offset = torch.zeros(2)
            self.labels: dict[int | str, str] = {1: "index", "1": "text"}

        def get_extra_state(self) -> dict[str, object]:
            return {
                "offset": self.offset, "version": b"v1",
                "dtype": self.offset.dtype, "labels": self.labels,
            }

        def set_extra_state(self, state: dict[str, object]) -> None:
            offset_ = state["offset"]
            assert isinstance(offset_, torch.Tensor)
            self.offset = offset_

            # Index 1 and label "1" are distinct keys even in reverse insertion order.
            labels_ = state["labels"]
            assert isinstance(labels_, dict)
            self.labels = dict(reversed(labels_.items()))

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return inputs + self.offset

    # Both offsets must survive loading. A change to just one must be reported.
    model_ = Offset()
    model_.offset.copy_(torch.tensor([1., -2.]))
    path_ = SaveModel(model_, tmp_path / "offset.pth")
    restored_ = Offset()
    LoadModel(restored_, path_)
    torch.testing.assert_close(restored_(torch.tensor([2., 3.])), torch.tensor([3., 1.]))
    CompareStateDict(restored_, path_)
    restored_.offset[0] = 4
    with pytest.raises(ValueError, match="_extra_state"):
        CompareStateDict(restored_, path_)


def test_weight_reader_requires_its_declared_format(tmp_path: Path) -> None:
    """A missing sidecar or nested training payload must never silently load."""
    model_ = nn.Linear(2, 1)
    path_ = tmp_path / "model.pth"
    bare_ = AutoForgeModuleSaveMode.MODEL_STATE_DICT
    SaveModel(model_, path_, save_mode=bare_)
    with pytest.raises(FileNotFoundError, match="model.pth.json"):
        LoadModel(model_, path_, save_mode=AutoForgeModuleSaveMode.STATE_DICT_WITH_METADATA)
    # A publisher's digest must be checked before copying any weights.
    with pytest.raises(ValueError, match="SHA-256"):
        LoadModel(model_, path_, save_mode=bare_, expected_sha256="0" * 64)
    torch.save({"state_dict": model_.state_dict()}, path_)
    with pytest.raises(ValueError, match="state dictionary"):
        LoadModel(model_, path_, save_mode=bare_, strict=False)
    for mode_ in (AutoForgeModuleSaveMode.TORCHSCRIPT, AutoForgeModuleSaveMode.EXPORTED_PROGRAM):
        with pytest.raises(ValueError, match="requires example_input"):
            SaveModel(model_, path_, save_mode=mode_, example_input=None)
    with pytest.raises(TypeError, match="AutoForgeModuleSaveMode"):
        SaveModel(model_, path_, save_mode="unknown_format")  # type: ignore[arg-type]


def test_save_refuses_weights_or_sidecar_of_a_metadata_file(tmp_path: Path) -> None:
    """Preserve the previous scalar map after an invalid destination or format."""
    mode_ = AutoForgeModuleSaveMode
    model_ = nn.Linear(1, 1, bias=False)
    weights_ = tmp_path / "weights.pth"
    sidecar_ = tmp_path / "weights.pth.json"
    with torch.no_grad():
        model_.weight.fill_(1)
    SaveModel(model_, weights_, mode_.MODEL_STATE_DICT)

    # A failed metadata write must not change the earlier bare weights.
    with torch.no_grad():
        model_.weight.fill_(2)
    sidecar_.mkdir()
    with pytest.raises(IsADirectoryError):
        SaveModel(model_, weights_, mode_.STATE_DICT_WITH_METADATA)
    original_ = LoadModel(nn.Linear(1, 1, bias=False), weights_, mode_.MODEL_STATE_DICT)
    assert original_(torch.tensor([[3.]])).item() == 3

    # Neither a graph nor a bare weight file may orphan the other half of the pair.
    sidecar_.rmdir()
    SaveModel(original_, weights_, mode_.STATE_DICT_WITH_METADATA)
    for path_ in (weights_, sidecar_):
        for other_ in (mode_.MODEL_STATE_DICT, mode_.TORCHSCRIPT, mode_.EXPORTED_PROGRAM):
            with pytest.raises(ValueError, match="metadata sidecar"):
                SaveModel(model_, path_, other_, torch.ones(1, 1))

    # Reject a hook that puts a nested record outside PyTorch's extra state.
    def Add_table(
        module: nn.Module, state: dict[str, object], prefix: str, metadata: dict[str, object],
    ) -> None:
        state["table"] = {"x": 1}

    model_.register_state_dict_post_hook(Add_table)
    with pytest.raises(ValueError, match="get_extra_state"):
        SaveModel(model_, weights_, mode_.STATE_DICT_WITH_METADATA)
    restored_ = LoadModel(nn.Linear(1, 1, bias=False), weights_, mode_.STATE_DICT_WITH_METADATA)
    assert restored_(torch.tensor([[4.]])).item() == 4


def test_dataset_round_trip_keeps_features_and_labels_together(tmp_path: Path) -> None:
    """Read the second feature row and label from a restricted PyTorch load."""
    dataset_ = torch.utils.data.TensorDataset(
        torch.tensor([[2, 1], [-3, 5]]), torch.tensor([7, 11])
    )
    folder_ = str(tmp_path / "inputs")
    SaveDataset(dataset_, folder_, "pairs")
    features_, label_ = LoadDataset(folder_, "pairs")[1]
    assert features_.tolist() == [-3, 5]
    assert label_.item() == 11
