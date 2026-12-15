"""Exercise an assembled model through the trainer and both Torch file formats."""

from collections import OrderedDict
from pathlib import Path

import pytest
import torch
from torch import nn

from pyTorchAutoForge.api.torch import AutoForgeModuleSaveMode, LoadModel, SaveModel
from pyTorchAutoForge.model_building import ModelAssembler
from pyTorchAutoForge.optimization import ModelTrainingManager, ModelTrainingManagerConfig, TaskType


def test_assembly_rejects_a_module_list_without_a_forward_method() -> None:
    """Catch unusable layer groups before training or tracing either assembly form."""
    group_ = nn.ModuleList([nn.ReLU()])
    with pytest.raises(TypeError, match="device"):
        ModelAssembler(nn.Linear(2, 1), nn.ReLU())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="forward"):
        ModelAssembler("cpu", group_)
    with pytest.raises(TypeError, match="forward"):
        ModelAssembler(OrderedDict([("encoder", group_)]))


def test_edited_assembly_keeps_selectable_layer_names() -> None:
    """Check execution order and the weight a stage would select after edits."""
    model_ = ModelAssembler("cpu", nn.Identity())
    head_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        head_.weight.fill_(-2.0)
    model_.append(head_)
    assert model_.get_submodule("Linear_1") is head_
    model_.insert(1, nn.ReLU())
    del model_[0]
    assert model_.get_submodule("Linear_1") is head_
    assert model_(torch.tensor([[-2.0], [3.0]])).tolist() == [[0.0], [-6.0]]

    # Reject an invalid replacement before removing the existing activation.
    with pytest.raises(TypeError, match="forward"):
        model_[0] = nn.ModuleList()
    assert model_(torch.tensor([[-1.0]])).item() == 0.0


def test_train_trace_and_extract_an_assembled_head(tmp_path: Path) -> None:
    """Train just the last weight of a sequence and reload it independently."""
    encoder_ = nn.Linear(1, 1).requires_grad_(False)
    head_ = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        encoder_.weight.fill_(2.0)
        encoder_.bias.fill_(-1.0)
        head_.weight.fill_(1.0)

    # Move every registered parameter, including the frozen encoder, in one call.
    model_ = ModelAssembler("cpu", encoder_, nn.ReLU(), head_).to(dtype=torch.float64)
    inputs_ = torch.tensor([[-1.0], [2.0]], dtype=torch.float64)
    targets_ = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    torch.testing.assert_close(model_[:2](inputs_), torch.tensor([[0.0], [3.0]]).double())
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION,
        epochs=1,
        optimizer=torch.optim.SGD,
        learning_rate=0.125,
        momentum=0.0,
        load_best_model_at_end=False,
        max_grad_norm=None,
        gradient_accumulation_steps=1,
        lr_scheduler=None,
        enable_lr_reduction_on_plateau=False,
        checkpoint_dir=tmp_path,
        mlflow_logging=False,
        device="cpu",
    )
    trainer_ = ModelTrainingManager(model_, nn.MSELoss(), config_)
    trainer_.fit([(inputs_, targets_)])

    # The two features are 0 and 3. The mean squared error gradient is 6,
    # so the head weight changes from 1 to 1 - 6/8 = 1/4.
    expected_ = torch.tensor([[0.0], [0.75]], dtype=torch.float64)
    torch.testing.assert_close(model_(inputs_), expected_)
    head_path_ = SaveModel(model_.get_submodule("Linear_2"), tmp_path / "head.pth")
    restored_ = LoadModel(nn.Linear(1, 1, bias=False).double(), head_path_)
    torch.testing.assert_close(restored_(inputs_), torch.tensor([[-0.25], [0.5]]).double())

    # Trace the complete stack and check the same values through the stored graph.
    mode_ = AutoForgeModuleSaveMode.TORCHSCRIPT
    path_ = SaveModel(model_, tmp_path / "model.pt", mode_, example_input=inputs_)
    torch.testing.assert_close(LoadModel(None, path_, mode_)(inputs_), expected_)
