"""Evaluate a PyTorch model from MATLAB using a NumPy array for each call."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from pyTorchAutoForge.api.torch import AutoForgeModuleSaveMode, LoadModel
from pyTorchAutoForge.api.torch.torchModulesIO import _Set_evaluation_mode
from pyTorchAutoForge.utils.conversion_utils import numpy_to_torch, numpy_types
from pyTorchAutoForge.utils.utils import GetDevice


@dataclass
class MatlabWrapperConfig:
    """Choose the model format and device for a MATLAB inference session.

    Attributes:
        verbose: Print input dimensions and predictions.
        device: PyTorch device for inference.
        input_shape: Optional complete input shape, including batch.
        save_mode: Explicit file format. Leave unset for a live module.
        trained_model_path: Path to weights when passing an architecture as the first argument.
    """

    verbose: bool = False
    device: torch.device | str | None = None
    input_shape: list[int] | None = None
    save_mode: AutoForgeModuleSaveMode | str | None = None
    trained_model_path: str | Path | None = None


class TorchModelMATLABwrapper:
    """Load a single-input model once and run inference on successive arrays."""

    def __init__(
        self,
        model: str | Path | nn.Module,
        config: MatlabWrapperConfig | None = None,
        model_architecture: nn.Module | None = None,
    ) -> None:
        """Bind a live model, a graph, or an architecture and a weights file.

        Args:
            model: Module or explicit file path.
            config: Format, device and optional shape check.
            model_architecture: Architecture to receive weights when passing a file path.

        Raises:
            ValueError: If the model or format is missing or specified twice.
        """
        config_ = config or MatlabWrapperConfig()
        self.verbose = config_.verbose
        self.device = config_.device if config_.device is not None else GetDevice()
        self.input_shape = config_.input_shape
        self.save_mode = (
            None if config_.save_mode is None else AutoForgeModuleSaveMode(config_.save_mode)
        )

        # Accept the path in either the MATLAB call or its configuration, only once.
        model_: nn.Module | None
        if isinstance(model, nn.Module):
            if model_architecture is not None:
                raise ValueError("Pass the architecture as model or model_architecture only once.")
            model_ = model
            self.trained_model_path = config_.trained_model_path
        else:
            if config_.trained_model_path is not None:
                raise ValueError("Pass the model path either directly or in the configuration.")
            model_ = model_architecture
            self.trained_model_path = model

        # Use the same verified file reader as training and profiling.
        if self.save_mode is None:
            if self.trained_model_path is not None or model_ is None:
                raise ValueError("Specify save_mode for a model file.")
        else:
            if self.trained_model_path is None:
                raise ValueError("Specify the path of the model file.")
            model_ = LoadModel(
                model_, self.trained_model_path, self.save_mode, map_location=self.device,
            )

        # Exported programs keep the evaluation mode selected at export time.
        self.trainedModel = model_.to(self.device)
        _Set_evaluation_mode(self.trainedModel)

    def forward(
        self,
        input_sample: NDArray[numpy_types] | torch.Tensor,
        batch_size: int | None = None,
        input_shape: list[int] | None = None,
    ) -> NDArray[numpy_types]:
        """Run one float32 input through the model.

        Args:
            input_sample: Tensor or numeric array in the model's input order.
            batch_size: Optional expected first dimension.
            input_shape: Optional expected shape for this call.

        Returns:
            The output tensor as a CPU NumPy array.

        Raises:
            ValueError: If a declared batch size or input shape differs.
            TypeError: If the model returns multiple outputs or a non-tensor value.
        """
        # Validate dimensions before transferring the input to the inference device.
        for shape_ in (self.input_shape, input_shape):
            if shape_ is not None and tuple(input_sample.shape) != tuple(shape_):
                raise ValueError(f"Expected shape {shape_}, got {tuple(input_sample.shape)}.")
        if batch_size is not None and (not input_sample.ndim or input_sample.shape[0] != batch_size):
            raise ValueError(f"Expected batch size {batch_size}, got shape {tuple(input_sample.shape)}.")

        # Convert float32 arrays too. They do not have a PyTorch .to() method.
        tensor_ = numpy_to_torch(input_sample, dtype=torch.float32).to(self.device)
        with torch.inference_mode():
            output_ = self.trainedModel(tensor_)
        if not isinstance(output_, torch.Tensor):
            raise TypeError("The MATLAB wrapper requires a single tensor output.")
        if self.verbose:
            print(f"Input {tuple(tensor_.shape)} on {self.device}, prediction {output_}")
        result_: NDArray[numpy_types] = output_.detach().cpu().numpy()
        return result_
