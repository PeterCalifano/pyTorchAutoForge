"""Public model weights and sidecar contracts."""

import json

import pytest
import torch
from torch import nn

from pyTorchAutoForge.api.torch import LoadModel, SaveModel
from pyTorchAutoForge.optimization.training import (
    ModelFactory,
    ModelMetadata,
    TensorSpec,
    read_model_metadata,
)


# A class that claims another module path. Loading into it shows that the saved module paths
# are informational and never imported.
class RelocatedNetwork(nn.Sequential):
    __module__ = "third_party.relocated_network"


def test_model_round_trip_preserves_parameters_buffers_and_outputs(tmp_path):
    model = nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 1))
    inputs = torch.tensor([[2.0, 3.0], [4.0, 5.0]])

    # Set a buffer and a weight away from their defaults, so the round trip must carry
    # buffers as well as parameters. Eval mode makes BatchNorm use the saved running mean.
    with torch.no_grad():
        model[0].running_mean.copy_(torch.tensor([1.0, -2.0]))
        model[1].weight.copy_(torch.tensor([[2.0, -1.0]]))
    model.eval()

    # The factory module does not exist. Saving and loading must not import it.
    metadata = ModelMetadata(
        factory=ModelFactory("uninstalled_project.models:build", {"width": 2}),
        inputs=(TensorSpec("features", "float32", ("batch", 2)),),
        outputs=("scores",),
        preprocessing={"scale": 0.5},
        extra={"camera": {"rectified": False}},
        training={"stage": "fit", "epoch": 3},
    )

    path = SaveModel(model, tmp_path / "weights.pth", metadata=metadata)
    assert path == tmp_path / "weights.pth"
    assert read_model_metadata(path) == metadata
    state = torch.load(path, weights_only=True)
    assert state.keys() == model.state_dict().keys()
    torch.testing.assert_close(state["0.running_mean"], torch.tensor([1.0, -2.0]))

    # Load into a fresh model of another class and compare outputs and state exactly.
    restored = RelocatedNetwork(nn.BatchNorm1d(2), nn.Linear(2, 1)).eval()
    assert LoadModel(restored, path) is restored
    torch.testing.assert_close(restored(inputs), model(inputs), rtol=0, atol=0)
    for name, value in state.items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)


# The saved model is nn.Linear(2, 1) without bias: one tensor "weight" of shape (1, 2) and
# dtype float32. Each target differs from it in one way only: shape, dtype or key name.
@pytest.mark.parametrize(
    ("target", "error"),
    [
        (lambda: nn.Linear(2, 3), r"weight.*\(1, 2\).*\(3, 2\)"),
        (lambda: nn.Linear(2, 1).double(), r"weight.*float32.*float64"),
        (
            lambda: nn.Sequential(nn.Linear(2, 1)),
            r"Missing.*0.weight.*Unexpected.*weight",
        ),
    ],
)
def test_incompatible_state_is_rejected_before_weights_are_changed(
    tmp_path, target, error
):
    short_model = nn.Linear(2, 1, bias=False)
    path = SaveModel(short_model, tmp_path / "weights.pth")
    model = target()

    # Drop the targets' biases, so a missing "bias" key is not the reported difference.
    for module in model.modules():
        if isinstance(module, nn.Linear):
            module.register_parameter("bias", None)

    # A rejected load must leave every tensor of the target unchanged.
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with pytest.raises(ValueError, match=error):
        LoadModel(model, path)
    for name, value in before.items():
        torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)


def test_nonstrict_load_can_leave_unmatched_keys(tmp_path):
    source = nn.Linear(1, 1, bias=False)
    path = SaveModel(source, tmp_path / "weights.pth")

    # The file has no bias. A non-strict load sets the weight and keeps the target's bias.
    model = nn.Linear(1, 1)
    bias = model.bias.detach().clone()
    LoadModel(model, path, strict=False)
    torch.testing.assert_close(model.weight, source.weight)
    torch.testing.assert_close(model.bias, bias)


def test_sidecar_digest_mismatch_refuses_reads_and_loads(tmp_path):
    model = nn.Linear(1, 1)
    path = SaveModel(model, tmp_path / "weights.pth")
    sidecar = tmp_path / "weights.pth.json"

    # Replace the digest with a well-formed SHA-256 hex string that matches no file.
    payload = json.loads(sidecar.read_text())
    payload["weights_sha256"] = "0" * 64
    sidecar.write_text(json.dumps(payload))
    message = r"SHA-256 mismatch.*weights\.pth.*weights\.pth\.json"
    with pytest.raises(ValueError, match=message):
        read_model_metadata(path)
    with pytest.raises(ValueError, match=message):
        LoadModel(model, path)


def test_failed_weights_write_leaves_previous_model_pair_readable(
    tmp_path, monkeypatch
):
    metadata = ModelMetadata(extra={"version": 1})
    model = nn.Linear(1, 1)
    path = SaveModel(model, tmp_path / "weights.pth", metadata=metadata)

    # Replace torch.save with a function that writes part of a file and then fails, as a
    # full disk would.
    def fail_write(state, stream):
        stream.write(b"incomplete weights")
        raise OSError("disk write failed")

    # Overwrite the pair with version 2 metadata. The failed write must keep version 1.
    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail_write)
        with pytest.raises(OSError, match="disk write failed"):
            SaveModel(model, path, metadata=ModelMetadata(extra={"version": 2}))
    assert read_model_metadata(path) == metadata
    restored = LoadModel(nn.Linear(1, 1), path)
    torch.testing.assert_close(restored.weight, model.weight)

    # The partial temporary file is removed: only the original pair is left.
    assert sorted(item.name for item in tmp_path.iterdir()) == [
        "weights.pth",
        "weights.pth.json",
    ]
