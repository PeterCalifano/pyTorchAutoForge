# Utilities

{py:mod}`pyTorchAutoForge.utils` contains small helpers that the rest of PTAF uses: device selection, conversion
between tensors and NumPy arrays, model size, timing, and a command-line parser for training scripts.

## Example

```python
import numpy as np
import torch

from pyTorchAutoForge.utils import (
    ComputeModelParamsStorageSize,
    GetDeviceMulti,
    getNumOfTrainParams,
    numpy_to_torch,
    timeit_averaged_,
    torch_to_numpy,
)

device_ = GetDeviceMulti()
model_ = torch.nn.Linear(256, 128).to(device_)

inputs_ = numpy_to_torch(np.ones((8, 256), dtype=np.float32)).to(device_)
outputs_ = torch_to_numpy(model_(inputs_))

print(device_)
print(type(outputs_).__name__, outputs_.shape)
print(
    getNumOfTrainParams(model_),
    round(ComputeModelParamsStorageSize(model_), 3),
)
print(timeit_averaged_(model_, 10, inputs_) > 0.0)
```

Output on a machine without a GPU:

```text
cpu
ndarray (8, 128)
32896 0.125
True
```

## Device selection

{py:func}`~pyTorchAutoForge.utils.DeviceManager.GetDeviceMulti` returns the device to use, as a `torch.device` or a
string. Both work with `.to()`.

- Pass a `torch.device` or a device string to select the device explicitly. The accepted strings are
  `"cpu"`, `"mps"`, `"xpu"` and CUDA device names such as `"cuda:0"`.
- Without an argument, on a machine with CUDA and `pynvml` (extra `cuda_all`), it returns the GPU with the most free
  memory among those with at least 30 % of their memory free and more than 3 GB free. `expected_max_vram_gb`
  replaces the 3 GB.
- If no GPU meets these limits, it returns `"mps"` on Apple Silicon. Otherwise it asks on the terminal whether to run
  on the CPU, and it ends the program if you answer no. Pass a device in scripts that run without a terminal.
- Without `pynvml`, it prints a warning when first imported and selects `"cuda"` or `"cpu"` by availability.
  On a Jetson it also selects by availability. Both cases accept `expected_max_vram_gb`, but only the NVML check
  uses it.

`GetDeviceMulti` caches its result: later calls with the same arguments return the same device without a new
memory check.

`GetDevice()` is the older selector. It returns `"cuda:0"`, `"mps"` or `"cpu"`, in this order of preference, and
does not check memory.

## Conversions

- `torch_to_numpy(tensor)` detaches the tensor, moves it to the CPU and returns a NumPy array. A NumPy array is
  returned unchanged.
- `numpy_to_torch(array)` returns a tensor that shares memory with the array. A tensor is returned unchanged.
- Both take an optional `dtype` to convert the result.
- `json2numpy()` converts lists of numbers in JSON text, a JSON file, a dictionary or a list into NumPy arrays.
  It returns a dictionary and stores other top-level values under the key `"data"`.

```python
from pyTorchAutoForge.utils import json2numpy

print(json2numpy()('{"position": [1.0, 2.0, 3.0], "name": "probe"}'))
```

Output:

```text
{'position': array([1., 2., 3.]), 'name': 'probe'}
```

## Model size and timing

- `getNumOfTrainParams(model)` returns the number of parameters with `requires_grad=True`.
- `ComputeModelParamsStorageSize(model)` returns the size of all parameters in MiB (bytes / 1024²). Buffers are not
  counted.
- `timeit_averaged_(function, num_trials, *args, **kwargs)` calls the function `num_trials` times and returns the
  mean time in seconds.
- `@timeit_averaged(num_trials=10)` decorates a function. Each call of the decorated function runs it `num_trials`
  times, prints every time and the mean, and returns the result of the last run.

## Timeouts

`TimeoutException` and `_timeout_handler` stop a call that takes too long, with the `SIGALRM` signal. This works on
Linux and macOS, not on Windows.

```python
import signal
import time

from pyTorchAutoForge.utils import TimeoutException, _timeout_handler

signal.signal(signal.SIGALRM, _timeout_handler)
signal.alarm(1)  # raise TimeoutException after 1 second
try:
    time.sleep(5)
    print("finished")
except TimeoutException:
    print("timed out")
finally:
    signal.alarm(0)  # cancel the alarm
```

Output:

```text
timed out
```

## Other helpers

- `AddZerosPadding(7, "3")` returns `"007"`.
- `GetSamplesFromDataset(dataloader, numOfSamples=10)` returns a list of `(input, label)` pairs from the first
  batches of a loader.
- `Align_batch_dim(images, labels)` moves the dimension of `labels` whose length equals the batch size of `images` to
  dimension 0.
- `Plot2DlossLandscape(model, dataloader, lossFcn)` plots the loss along two random directions in parameter space.
  It evaluates the loss on the whole loader at every grid point (400 points with the default range and step), so it
  is slow.
- `PTAF_training_parser` is an `argparse` parser with training options such as `--batch_size`,
  `--initial_lr`, `--device` and the MLflow and Optuna settings. It stores `--config_file` as a path
  for the caller to load. `--num_epochs` remains required. `--keep_best` and
  `--save_sample_predictions` accept `true`/`false`, `1`/`0` and `yes`/`no`, regardless of case.

## API reference

- {py:mod}`pyTorchAutoForge.utils.DeviceManager`: device selection.
- {py:mod}`pyTorchAutoForge.utils.conversion_utils`: conversions between tensors, arrays, JSON, YAML and HDF5.
- {py:mod}`pyTorchAutoForge.utils.timing_utils`: timing.
- {py:mod}`pyTorchAutoForge.utils.utils`: model size, padding, sample extraction and `GetDevice`.
- {py:mod}`pyTorchAutoForge.utils.argument_parsers`: command-line parsers.
- {py:mod}`pyTorchAutoForge.utils.context_management`: timeouts.
- {py:mod}`pyTorchAutoForge.utils.LossLandscapeVisualizer`: loss landscape plot.
