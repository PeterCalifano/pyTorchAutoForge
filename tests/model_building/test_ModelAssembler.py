import torch

from pyTorchAutoForge.model_building import ModelAssembler


def test_model_assembler_registers_supplied_module() -> None:
    # Retrieve the supplied module through registration and run it on a fixed input.
    assembler_ = ModelAssembler("cpu", torch.nn.ReLU())
    activation_ = assembler_.get_submodule("ReLU_0")

    torch.testing.assert_close(activation_(torch.tensor([-4.0, 2.0])), torch.tensor([0.0, 2.0]))
