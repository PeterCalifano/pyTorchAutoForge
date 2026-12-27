import torch
import pytest
from pyTorchAutoForge.model_building.fullyConnectedBlocks import (
    FullyConnectedBlock,
    FullyConnectedBlockConfig,
    FullyConnectedStack,
    FullyConnectedResidualStack,
)

# Tests for FullyConnectedBlock construction
def test_forward_default():
    block = FullyConnectedBlock(10, 5)
    x = torch.randn(2, 10)
    out = block(x)
    assert out.shape == (2, 5)


def test_activation_relu():
    block = FullyConnectedBlock(10, 5, activ_type="relu")
    x = torch.randn(3, 10)
    out = block(x)
    assert torch.all(
        out >= 0), "ReLU activation should output non-negative values."


def test_activation_prelu_unique():
    block = FullyConnectedBlock(
        10, 5, activ_type="prelu", prelu_params="unique")
    x = torch.randn(3, 10)
    out = block(x)
    assert out.shape == (3, 5)


def test_activation_sigmoid():
    block = FullyConnectedBlock(10, 5, activ_type="sigmoid")
    x = torch.randn(3, 10)
    out = block(x)
    assert torch.all((out >= 0) & (out <= 1)
                     ), "Sigmoid activation should output values in [0, 1]."


def test_activation_tanh():
    block = FullyConnectedBlock(10, 5, activ_type="tanh")
    x = torch.randn(3, 10)
    out = block(x)
    assert torch.all((out >= -1) & (out <= 1)
                     ), "Tanh activation should output values in [-1, 1]."


def test_regularizer_dropout():
    block = FullyConnectedBlock(
        10, 5, regularizer_type="dropout", regularizer_param=0.5)
    block.train()
    x = torch.ones(4, 10)
    out = block(x)
    assert (out == 0).any(), "Dropout should zero out some elements."


def test_regularizer_batchnorm():
    block = FullyConnectedBlock(10, 4, regularizer_type="batchnorm")
    x = torch.randn(3, 10)
    out = block(x)
    assert out.shape == (3, 4)


def test_regularizer_groupnorm():
    block = FullyConnectedBlock(
        10, 6, regularizer_type="groupnorm", regularizer_param=2)
    x = torch.randn(3, 10)
    out = block(x)
    assert out.shape == (3, 6)

def test_invalid_activation():
    with pytest.raises(ValueError):
        FullyConnectedBlock(10, 5, activ_type="invalid")  # type: ignore

def test_invalid_regularizer():
    with pytest.raises(ValueError):
        FullyConnectedBlock(10, 5, regularizer_type="invalid")  # type: ignore


# Test initialization methods
@pytest.mark.parametrize("init_method", ["xavier_uniform", "kaiming_uniform", "xavier_normal", "kaiming_normal", "orthogonal"])
def test_init_methods(init_method):
    block = FullyConnectedBlock(10, 5, init_method=init_method)
    x = torch.randn(3, 10)
    out = block(x)
    assert out.shape == (3, 5)

def test_zero_init_outputs_zero():
    block = FullyConnectedBlock(
        4, 4, activ_type="none", regularizer_type="none", init_method="zero"
    )
    x = torch.randn(2, 4)
    out = block(x)
    assert torch.allclose(out, torch.zeros_like(out))

def test_identity_init_passthrough():
    block = FullyConnectedBlock(
        5, 5, activ_type="none", regularizer_type="none", init_method="identity"
    )
    x = torch.randn(3, 5)
    out = block(x)
    assert torch.allclose(out, x)

# Test FullyConnectedStack with multiple blocks
def test_blocks_stack_add_and_forward():
    cfgs = [FullyConnectedBlockConfig(
        in_features=4, out_features=4) for _ in range(2)]
    stack = FullyConnectedStack(cfgs)
    assert len(stack.blocks) == 2
    x = torch.randn(3, 4)
    out = stack(x)
    assert out.shape == (3, 4)


def test_blocks_stack_add_block_method():
    cfg = FullyConnectedBlockConfig(in_features=2, out_features=2)
    stack = FullyConnectedStack()
    stack.add_block(cfg)
    assert len(stack.blocks) == 1
    x = torch.randn(5, 2)
    out = stack(x)
    assert out.shape == (5, 2)


def test_residual_skips_connect_endpoints_across_a_bottleneck() -> None:
    """Add two features to different columns after a one-unit hidden layer."""
    stack_ = FullyConnectedResidualStack(
        input_skip_indices=[0, 2],
        output_skip_indices=[1, 0],
        block_configs=[
            FullyConnectedBlockConfig(3, 1, activ_type="none", init_method="zero"),
            FullyConnectedBlockConfig(1, 3, activ_type="none", init_method="zero"),
        ],
    )

    # The main branch contributes zero. The first and last inputs reach columns 1 and 0.
    inputs_ = torch.tensor([[2., 4., 6.], [1., 3., 5.]])
    torch.testing.assert_close(stack_(inputs_), torch.tensor([[6., 2., 0.], [5., 1., 0.]]))


def test_residual_skips_require_one_destination_per_source() -> None:
    """Report malformed index pairs before PyTorch broadcasts or overwrites them."""
    with pytest.raises(TypeError, match="integers"):
        FullyConnectedResidualStack([True], [0])
    with pytest.raises(ValueError, match="one output"):
        FullyConnectedResidualStack([1], [0, 2])
    with pytest.raises(ValueError, match="distinct"):
        FullyConnectedResidualStack([0, 2], [1, 1])
    with pytest.raises(ValueError, match="spatial"):
        FullyConnectedBlock(2, 2, regularizer_type="instancenorm")

    # A two-column output is too narrow until a final projection supplies column 2.
    stack_ = FullyConnectedResidualStack([1], [2])
    stack_.add_block(FullyConnectedBlockConfig(3, 2, activ_type="none", init_method="zero"))
    inputs_ = torch.tensor([[2.0, -3.0, 4.0]])
    with pytest.raises(ValueError, match="output width"):
        stack_(inputs_)
    stack_.add_block(FullyConnectedBlockConfig(2, 3, activ_type="none", init_method="zero"))
    torch.testing.assert_close(stack_(inputs_), torch.tensor([[0.0, 0.0, -3.0]]))
