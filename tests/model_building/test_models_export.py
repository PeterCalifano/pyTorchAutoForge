"""Verify the EfficientNet output layer through both ONNX export backends."""

from pathlib import Path
from typing import Literal

import pytest
import torch

from pyTorchAutoForge.api.onnx import OnnxModelHandler
from pyTorchAutoForge.model_building import (
    EfficientNetConfig,
    FeatureExtractorFactory,
)


@pytest.mark.export
@pytest.mark.parametrize("backend", ["torchscript", "dynamo"])
def test_efficientnet_backbone_export(tmp_path: Path, backend: Literal["torchscript", "dynamo"]) -> None:
    """Check that the two output biases survive export and runtime inference."""
    # Keep a real backbone and make the result independent of random initialization.
    config_ = EfficientNetConfig(
        model_name="b0", input_resolution=(224, 224), pretrained=False, output_size=2,
        remove_classifier=True, device="cpu", input_channels=3, output_type="last",
    )
    model_ = FeatureExtractorFactory(config_).eval()
    assert isinstance(model_.output_layer, torch.nn.Linear)
    with torch.no_grad():
        model_.output_layer.weight.zero_()
        model_.output_layer.bias.copy_(torch.tensor([7.0, -3.0]))

    # Require the selected backend so a failed Dynamo conversion cannot pass by fallback.
    sample_ = torch.ones(1, 3, 224, 224)
    handler_ = OnnxModelHandler(
        model_, sample_, opset_version=18, onnx_export_path=str(tmp_path / "efficientnet.onnx"),
        run_export_validation=True,
    )
    handler_.export_onnx(backend=backend, fallback_to_torchscript=False, dynamic_axes={})
    result_ = handler_.onnx_forward(model_inputs=sample_, providers=["CPUExecutionProvider"])
    assert result_["output"].tolist() == [[7.0, -3.0]]
