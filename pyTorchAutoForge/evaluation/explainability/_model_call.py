"""Give every attribution method the same view of a model: tensors in, one number per sample out.

Models differ in how they are called (Torch module, ``predict`` method, function), in what they take
(one array, several arrays, a data frame) and in what they return. ModelCall hides these differences, so
the SHAP and Captum code does not depend on them.
"""

import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, TypeAlias, TypeVar

import numpy as np
import pandas as pd
import torch
from torch import nn

Array: TypeAlias = torch.Tensor | np.ndarray | pd.DataFrame
Inputs: TypeAlias = Array | tuple[Array, ...]
Target: TypeAlias = int | Callable[[Any], Any] | None
_Batch = TypeVar("_Batch")


def Run_batched(num_rows: int,
                batch_size: int,
                compute: Callable[[slice, int], _Batch]) -> Iterator[_Batch]:
    """Compute consecutive batches of rows, and halve the batch size if the GPU runs out of memory.

    Args:
        num_rows: Number of rows to process.
        batch_size: Maximum number of rows per batch.
        compute: Function of the rows of one batch and of the current batch size.

    Yields:
        The result of each batch, in order.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least one.")

    start_ = 0
    while start_ < num_rows:
        stop_ = min(start_ + batch_size, num_rows)
        try:
            batch_ = compute(slice(start_, stop_), batch_size)
        except torch.cuda.OutOfMemoryError:
            # Give up only if a single row does not fit. Otherwise repeat the same rows with a smaller batch.
            if batch_size == 1:
                raise
            batch_size //= 2
            continue

        yield batch_
        start_ = stop_


class ModelCall:
    """A model bound to the batch to explain and to the output to explain.

    Calling the object with tensors returns one number per sample. Attribution backends use
    only this call and the attributes below, so they do not depend on the kind of model.

    Attributes:
        inputs: The batch as tensors, one per model input, on the device of the model.
        is_tuple: True if the caller passed a tuple of inputs.
        columns: Columns of the batch, if it is a data frame.
        column_names: Column names as text, if the batch is a data frame.
    """

    def __init__(self, model: Any,
                 inputs: Inputs,
                 *,
                 target: Target = None,
                 unpack_inputs: bool = False) -> None:
        """Convert the batch to tensors and choose how to call the model.

        Args:
            model: Torch module, object with a ``predict`` method, or function. The last two
                receive NumPy arrays, or a data frame if the batch is one.
            inputs: Batch to explain. A tuple holds several inputs with the same batch size.
            target: Output to explain. See ModelExplainer.
            unpack_inputs: Call ``model(*inputs)`` instead of ``model(inputs)`` for a tuple.

        Raises:
            TypeError: If the model cannot be called.
            ValueError: If the batch is empty, has different batch sizes or is not finite.
        """
        self.model = model
        self.is_module = isinstance(model, nn.Module)
        self.is_tuple = isinstance(inputs, tuple)
        self._target = target
        self._unpack_inputs = unpack_inputs

        # Regressors such as XGBoost and scikit-learn models are called through predict.
        self._function: Callable[..., Any] = model
        if not self.is_module and callable(getattr(model, "predict", None)):
            self._function = model.predict
        elif not callable(model):
            raise TypeError(f"The model must be callable or have a predict method, got {type(model).__name__}.")

        # Read the device and data type of the module, and keep those of the batch if it has none. Other models
        # receive NumPy arrays, so keep their data on the CPU.
        self._device: torch.device | None = None if self.is_module else torch.device("cpu")
        self._dtype: torch.dtype | None = None
        if isinstance(model, nn.Module):
            model_tensors_ = [*model.parameters(), *model.buffers()]
            self._device = next((tensor_.device for tensor_ in model_tensors_), None)
            self._dtype = next((tensor_.dtype for tensor_ in model_tensors_ if tensor_.is_floating_point()), None)

        # Keep the columns of a data frame, to rebuild it for each model call and to match the background by name.
        self.columns: pd.Index | None = None
        self.column_names: tuple[str, ...] | None = None
        if isinstance(inputs, pd.DataFrame):
            if not inputs.columns.is_unique:
                raise ValueError("The columns of the inputs must be unique.")
            self.columns = inputs.columns
            self.column_names = tuple(str(column_) for column_ in inputs.columns)

        self.inputs = self._to_tensors(inputs, name="inputs")

    @property
    def num_samples(self) -> int:
        """Number of samples in the batch."""
        return self.inputs[0].shape[0]

    def match(self, reference: Inputs | float, *, name: str) -> tuple[torch.Tensor, ...]:
        """Convert reference data, such as a background or a baseline, to the layout of the inputs.

        Args:
            reference: A number, or data with the same structure and sample shape as the inputs.
                Data frame columns are matched by name.
            name: Name of the argument, for error messages.

        Returns:
            One tensor per model input. A number gives one reference sample.

        Raises:
            ValueError: If columns are missing, the structure or sample shape is different, or the
                inputs are integers of a type that cannot hold the reference.
        """
        # Fill one sample with the number. Use float64 first, so that _match_dtype sees the exact value.
        # Build it on the CPU, since MPS does not support float64.
        if isinstance(reference, (int, float)):
            tensors_ = tuple(torch.full_like(input_[:1], reference, dtype=torch.float64, device="cpu") for input_ in self.inputs)
            return self._match_dtype(tensors_, name=name)

        # Put the columns in the order of the inputs. Extra columns are ignored.
        if self.columns is not None and isinstance(reference, pd.DataFrame):
            missing_ = [str(column_) for column_ in self.columns if column_ not in reference.columns]
            if missing_ or not reference.columns.is_unique:
                raise ValueError(f"The columns of {name} must be unique and include {missing_ or 'every input column'}.")
            reference = pd.DataFrame(reference.loc[:, list(self.columns)])

        # Compare the sample shapes only, because the number of reference samples is free.
        tensors_ = self._to_tensors(reference, name=name)
        shapes_ = [tuple(tensor_.shape[1:]) for tensor_ in tensors_]
        expected_ = [tuple(input_.shape[1:]) for input_ in self.inputs]
        if isinstance(reference, tuple) != self.is_tuple or shapes_ != expected_:
            raise ValueError(f"Each sample of {name} must have shape {expected_}, got {shapes_}.")

        return self._match_dtype(tensors_, name=name)

    def __call__(self, *tensors: torch.Tensor) -> torch.Tensor:
        """Return the explained output, one number per sample. Gradients are kept for Torch modules."""
        # Pass a copy, because some models change their inputs in place.
        arguments_: tuple[Any, ...] = tuple(tensor_.clone() for tensor_ in tensors)

        # Convert back to the type the caller used: NumPy arrays or a data frame.
        if not self.is_module:
            arguments_ = tuple(argument_.detach().cpu().numpy() for argument_ in arguments_)
            if self.columns is not None:
                arguments_ = (pd.DataFrame(arguments_[0], columns=self.columns),)

        # Pass a tuple of inputs as one argument, as PTAF models with priors expect, unless the caller asks to unpack it.
        if self.is_tuple and not self._unpack_inputs:
            outputs_ = self._function(arguments_)
        else:
            outputs_ = self._function(*arguments_)

        return self._select_target(outputs_, num_samples=tensors[0].shape[0])

    @torch.no_grad()
    def predict(self, tensors: tuple[torch.Tensor, ...], *, batch_size: int) -> torch.Tensor:
        """Return the explained output of many samples, calling the model on small batches."""
        def predict_(rows: slice, _limit: int) -> torch.Tensor:
            return self(*(tensor_[rows] for tensor_ in tensors))

        return torch.cat(tuple(Run_batched(len(tensors[0]), batch_size, predict_)))

    def check_repeatable(self, *, batch_size: int) -> None:
        """Raise ValueError if the model gives different outputs for the same samples.

        Attribution methods compare the outputs of many calls. State from an earlier call, such as the
        membrane voltage of a spiking network, would change the values without any other sign. The state
        can need a few calls to change the output, so the model is called five times.
        """
        # Use a few samples, because the output of a single one may not react to the state.
        samples_ = tuple(input_[:8] for input_ in self.inputs)
        first_, *others_ = (self.predict(samples_, batch_size=batch_size) for _ in range(5))

        # Allow for the rounding differences of GPU kernels. NaN outputs are reported later with a better message.
        tolerance_ = 1e-3 * float(first_.abs().max())
        if not all(torch.allclose(first_, other_, rtol=0, atol=tolerance_, equal_nan=True) for other_ in others_):
            raise ValueError("The model gives different outputs for the same input, so it keeps state between calls or uses "
                             "random numbers. Reset the state, or fix the seed, at the start of its forward method.")

    @contextmanager
    def isolated(self, *, seed: int = 0, gradients: bool = False) -> Iterator[None]:
        """Run the model in evaluation mode with a fixed seed, then restore what changed.

        The training flag of every submodule and the Python, NumPy and Torch random states are restored,
        also after an error.

        Args:
            seed: Seed for Python, NumPy and Torch inside the context.
            gradients: Set if the context computes gradients. Recurrent layers then run without
                cuDNN, which has no backward pass in evaluation mode.
        """
        # Save what the context changes. Submodules can have different training flags, for example frozen layers.
        modules_ = list(self.model.modules()) if self.is_module else []
        training_flags_ = [module_.training for module_ in modules_]
        python_state_ = random.getstate()
        numpy_state_ = np.random.get_state()
        cudnn_enabled_ = torch.backends.cudnn.enabled
        cuda_devices_ = sorted({input_.device.index for input_ in self.inputs
                                if input_.is_cuda and input_.device.index is not None})

        try:
            with torch.random.fork_rng(devices=cuda_devices_):
                # Seed only the generators that fork_rng will restore.
                torch.default_generator.manual_seed(seed)
                for device_ in cuda_devices_:
                    with torch.cuda.device(device_):
                        torch.cuda.manual_seed(seed)
                random.seed(seed)
                np.random.seed(seed)

                # Switch off dropout and the update of batch statistics.
                if self.is_module:
                    self.model.eval()
                if gradients and any(isinstance(module_, nn.RNNBase) for module_ in modules_):
                    torch.backends.cudnn.enabled = False
                yield
        finally:
            torch.backends.cudnn.enabled = cudnn_enabled_
            np.random.set_state(numpy_state_)
            random.setstate(python_state_)
            for module_, is_training_ in zip(modules_, training_flags_):
                module_.training = is_training_

    def _match_dtype(self, tensors: tuple[torch.Tensor, ...], *, name: str) -> tuple[torch.Tensor, ...]:
        """Convert reference tensors to the data type and device of the inputs, without changing integer values."""
        matched_ = tuple(tensor_.to(input_) for tensor_, input_ in zip(tensors, self.inputs))

        # Compare before and after. Torch cuts off fractions and wraps large numbers without an error: 256 becomes 0 in uint8.
        for tensor_, converted_ in zip(tensors, matched_):
            is_same_ = torch.equal(converted_.cpu().double(), tensor_.cpu().double())
            if not converted_.is_floating_point() and not is_same_:
                raise ValueError(f"The inputs have type {converted_.dtype}, which cannot hold the values of {name}. "
                                 "Convert the inputs to floating point.")

        return matched_

    def _to_tensors(self, data: Inputs, *, name: str) -> tuple[torch.Tensor, ...]:
        """Convert data to one detached tensor per model input and check it."""
        # Convert each model input and move it to the device of the model.
        tensors_: list[torch.Tensor] = []
        for array_ in data if isinstance(data, tuple) else (data,):
            if isinstance(array_, pd.DataFrame):
                array_ = array_.to_numpy()
            if isinstance(array_, torch.Tensor):
                tensor_ = array_.detach()
            else:
                # Arrays take the data type of a Torch module. Other models get the original values.
                tensor_ = torch.as_tensor(np.asarray(array_), dtype=self._dtype)
            tensors_.append(tensor_ if self._device is None else tensor_.to(self._device))

        # Check the layout. The first dimension is the batch, and all inputs of a sample must be present.
        if not tensors_ or any(tensor_.ndim < 2 or tensor_.shape[0] == 0 for tensor_ in tensors_):
            raise ValueError(f"Each array in {name} must have a batch dimension, a feature dimension and at least one sample.")
        if len({tensor_.shape[0] for tensor_ in tensors_}) != 1:
            raise ValueError(f"All arrays in {name} must have the same number of samples.")

        # Tree models accept NaN as a missing value, so check only the inputs of Torch modules.
        if self.is_module and not all(torch.isfinite(tensor_).all() for tensor_ in tensors_):
            raise ValueError(f"The values in {name} must be finite.")

        return tuple(tensors_)

    def _select_target(self, outputs: Any, *, num_samples: int) -> torch.Tensor:
        """Select one number per sample from the model outputs."""
        # Let the function of the caller choose first, for example one head of a model that returns a tuple.
        if callable(self._target):
            outputs = self._target(outputs)
        if isinstance(outputs, pd.Series):
            outputs = outputs.to_numpy()
        if not isinstance(outputs, (torch.Tensor, np.ndarray)):
            raise TypeError(f"The explained output must be a tensor or a NumPy array, got a {type(outputs).__name__}. "
                            "Pass a function as target that selects one number per sample.")

        # Reduce [B, K] to [B]: take the requested column, or the only one.
        selected_ = torch.as_tensor(outputs)
        if isinstance(self._target, int):
            if selected_.ndim != 2 or not 0 <= self._target < selected_.shape[1]:
                raise ValueError(f"The output of shape {tuple(selected_.shape)} has no column {self._target} to use as target.")
            selected_ = selected_[:, self._target]
        elif selected_.ndim == 2 and selected_.shape[1] == 1:
            selected_ = selected_[:, 0]

        if selected_.shape != (num_samples,):
            raise ValueError(f"The target must give one number per sample, shape ({num_samples},), got {tuple(selected_.shape)}. "
                             "Pass the index of an output column, or a function that selects one number.")

        return selected_
