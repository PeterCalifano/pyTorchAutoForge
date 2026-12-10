# Runtime and export

{mod}`pyTorchAutoForge.api` saves and loads Torch models, exports them to ONNX, and runs the exported
files with ONNX Runtime or TensorRT. `onnx` and `onnxruntime` are base dependencies. TensorRT is not
installed by PTAF.

## Example

Save the weights, load them into a new model, export the model to ONNX, and run the ONNX file with
ONNX Runtime.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pyTorchAutoForge.api.onnx import ModelHandlerONNx, OnnxRuntimeApi
from pyTorchAutoForge.api.torch import (
    AutoForgeModuleSaveMode,
    LoadModel,
    SaveModel,
)


def Make_model() -> torch.nn.Module:
    """Build a small network with 3 inputs and 2 outputs."""
    return torch.nn.Sequential(
        torch.nn.Linear(3, 8),
        torch.nn.ReLU(),
        torch.nn.Linear(8, 2),
    )


torch.manual_seed(0)
model_ = Make_model().eval()
inputs_ = torch.randn(4, 3)

with TemporaryDirectory() as tmp_dir_:
    # Save only the weights. SaveModel adds "_statedict.pth" to the name.
    SaveModel(
        model_,
        Path(tmp_dir_) / "mlp",
        save_mode=AutoForgeModuleSaveMode.MODEL_STATE_DICT,
    )
    restored_ = LoadModel(
        Make_model(),
        Path(tmp_dir_) / "mlp_statedict.pth",
        load_strict=True,
    )

    # Export with one sample.
    # The legacy exporter keeps the batch dimension dynamic.
    handler_ = ModelHandlerONNx(
        restored_,
        dummy_input_sample=inputs_[:1],
        onnx_export_path=str(Path(tmp_dir_) / "mlp.onnx"),
    )
    onnx_path_ = handler_.export_onnx(backend="legacy")

    # Run a batch of 4 samples and compare with the Torch model.
    outputs_ = OnnxRuntimeApi(onnx_filepath=onnx_path_).forward(inputs_)
    print(Path(onnx_path_).name, list(outputs_), outputs_["output"].shape)
    print(
        np.allclose(
            outputs_["output"],
            model_(inputs_).detach().numpy(),
            atol=1e-6,
        )
    )
```

Output, without the save, load and validation logs:

```text
mlp.onnx ['output'] (4, 2)
True
```

## Save and load Torch models

{func}`~pyTorchAutoForge.api.torch.torchModulesIO.SaveModel` removes any extension from
`model_filename`, then adds a suffix that depends on `save_mode`. Pass a member of
{class}`~pyTorchAutoForge.api.torch.torchModulesIO.AutoForgeModuleSaveMode` or its string value,
such as `"model_state_dict"`. An unknown mode raises `ValueError`.

| `save_mode` | File for `model_filename="mlp"` | Content | Load with |
|---|---|---|---|
| `MODEL_ARCH_STATE` (default) | `mlp.pth` | Whole module, pickled by `torch.save` | `LoadModel(None, "mlp.pth")` |
| `MODEL_STATE_DICT` | `mlp_statedict.pth` | `model.state_dict()` | `LoadModel(model, "mlp_statedict.pth")` |
| `SCRIPTED_TORCHSCRIPT` | `mlp_cpu.pt` | TorchScript from `torch.jit.trace` | `LoadModel(None, "mlp_cpu.pt", load_as_traced=True)` |
| `TRACED_DINAMO` | `mlp_cpu.pt` | `torch.export` program | `LoadModel(None, "mlp_cpu.pt", load_as_traced=True)` |

Both trace modes add the name of `target_device` (`cpu`, `cuda0`) to the file name within the
requested directory. They raise `ValueError` when `example_input` is missing.

{func}`~pyTorchAutoForge.api.torch.torchModulesIO.LoadModel` takes a string or a path-like object and
returns a module ready for inference. A name without extension gets `.pth`, or `.pt` with
`load_as_traced=True`. A Dynamo export loads as an inference-only module. Call it directly for
inference because `.train()` and `.eval()` raise `NotImplementedError`.

To load weights, pass a model with the same architecture. With
`load_strict=True`, missing or unexpected keys raise an error. With the default
`load_strict=False`, `LoadModel` prints the keys and asks on the terminal whether to continue, so
use `load_strict=True` in scripts.

## Export to ONNX

{class}`~pyTorchAutoForge.api.onnx.ModelHandlerONNx.ModelHandlerONNx` wraps `torch.onnx.export`.
Create it with the model and a sample input, then call `export_onnx`. It returns the path of the
ONNX file.

The `backend` argument selects the exporter:

- `"legacy"` uses the TorchScript exporter. It writes the `opset_version` given to the constructor
  (default 13) and applies `dynamic_axes`.
- `"dynamo"` uses the `torch.export` exporter. If it fails, the handler warns and uses the legacy
  exporter, unless `fallback_to_legacy=False`.
- `"auto"`, the default, does the same as `"dynamo"`.

With torch 2.7, the dynamo exporter writes opset 18 when `opset_version` is lower. It also fixes
every dimension that has size 1 in the sample. A sample with batch size 1 then gives a model that
accepts only batch size 1. Use the legacy exporter, or a sample with at least 2 rows, to keep the
batch dimension dynamic.

By default the graph has one input named `input` and one output named `output`, with a dynamic
axis 0 named `batch_size`. Pass `IO_names` and `dynamic_axes` to `export_onnx` to change them, for
example `IO_names={"input": ["image"], "output": ["pose"]}`. `additional_export_kwargs` passes
other keyword arguments to `torch.onnx.export`. A tuple sample is passed to `forward` as a single
argument.

`onnx_export_path` sets where the file goes:

- A path ending in `.onnx` is the output file.
- Any other path is a folder. The file name comes from the `onnx_model_name` argument of
  `export_onnx`, or is `<folder name>_<YYYYMMDD_HHMM>.onnx` without it. The default folder is `.`.

Existing files are overwritten.

With `run_export_validation=True` (the default), the handler runs `onnx.checker.check_model` and
one ONNX Runtime inference on the sample. This check does not compare outputs with the Torch
model. Call `handler.onnx_validate(onnx_model, test_sample, output_sample)` for that comparison,
with `rtol=1e-3` and `atol=1e-6`. `run_onnx_simplify=True` simplifies the file with `onnxsim` if
that package is installed. Otherwise the handler prints a message and skips the step.

(export-from-the-command-line)=
## Export from the command line

Use trusted checkpoints. The command loads TorchScript `.pt` files directly.
For a `.pth` state dictionary, pass `--loader package.module:Load_model`.
Importing the loader executes its module and parent packages. It takes a
`ModelExportRequest` and returns a `ModelExportBundle` with the model, sample
tensors, and optional dynamic axes. Graph names come from the request.

```bash
demo_dir=$(mktemp -d)
cd "$demo_dir"

python - <<'PYTHON'
import torch

traced_ = torch.jit.trace(torch.nn.ReLU(), torch.zeros(1, 2))
torch.jit.save(traced_, "relu.pt")
PYTHON

ptaf model export-onnx \
  --checkpoint relu.pt --output relu.onnx \
  --input input:float32:1,2 --output-name prediction
```

```text
Exported ONNX model: relu.onnx
Wrote export report: relu.onnx.json
```

Every export checks ordered graph names, static input dimensions, and declared
symbolic axes. The ONNX checker and a CPU inference with ONNX Runtime run by
default. `--skip-onnx-check` skips the checker and `--skip-runtime-smoke`
skips the inference and ONNX Runtime import.

The command returns 0 after publishing both files, 2 for invalid requests or
destinations, and 1 for loading, export, validation, or other write failures.

Schema-1 reports record the UTC timestamp, checkpoint kind and loader, paths,
sizes and SHA-256 hashes, graph contract, device, opset, tool versions, and
check results. The ONNX Runtime version is `null` when its check is skipped.

Export accepts one ONNX file below the protobuf size limit with all weights
embedded. PTAF stages both files beside their destinations and removes staging
on success or failure. It checks for checkpoint aliases and compares the
checkpoint hashes from before loading and before publication.

Without `--overwrite`, PTAF refuses existing destinations before loading and
protects files created during export. It publishes the ONNX file first, so an
interruption can leave the report missing or older than the model. After
validation, both files get the mode a new file receives in the model staging
folder under the current umask and inherited default ACL.

From the same directory, export the checkpoint with the Python API.

```python
from pathlib import Path

from pyTorchAutoForge.api.export import (
    Export_model_to_onnx,
    ModelExportRequest,
    ModelInputSpec,
)

request_ = ModelExportRequest(
    checkpoint_path=Path("relu.pt"),
    output_path=Path("relu_api.onnx"),
    input_specs=(ModelInputSpec("input", "float32", (1, 2)),),
    output_names=("prediction",),
)
print(Export_model_to_onnx(request_))
```

```text
relu_api.onnx
```

## Run ONNX models

{class}`~pyTorchAutoForge.api.onnx.OnnxRuntimeApi.OnnxRuntimeApi` runs an ONNX model from a file
(`onnx_filepath`) or from memory (`onnx_model`). `forward` returns a dictionary of NumPy arrays
keyed by output name. It accepts inputs in three forms:

- one tensor or array for a model with one input;
- a tuple or list in the order of the graph inputs;
- a dictionary keyed by input name.

The default execution provider is `CPUExecutionProvider`. Pass `providers`, for example
`["CUDAExecutionProvider", "CPUExecutionProvider"]`, to choose others in order of preference.
Providers that ONNX Runtime does not offer are skipped with a `RuntimeWarning`. Sessions are cached
for each model and provider set. Use `force_new_session=True` or `clear_session_cache()` to rebuild
them.

`ModelHandlerONNx.onnx_forward(inputs)` runs the exported model with ONNX Runtime.
`handler.onnx_compare_timing(torch_model, onnx_model, sample)` returns the mean time per call, in
seconds, of Torch and ONNX Runtime on the CPU. Use a new handler for each export. After a second
`export_onnx` call with validation on, the handler still validates and runs the first model.

{class}`~pyTorchAutoForge.api.runtime.ModelRuntimeApi.ModelRuntimeApi` gives one object for both
runtimes. `forward(backend="onnx", ...)` passes the keyword arguments to `OnnxRuntimeApi.forward`,
and `forward(backend="tensorrt", ...)` to `TensorrtRuntimeApi.forward`. Import it from
`pyTorchAutoForge.api`.

## TensorRT

The TensorRT classes are in `pyTorchAutoForge.api.tensorrt`. The code below was not run for this
guide: it needs TensorRT and a CUDA GPU.

```python
from pyTorchAutoForge.api.tensorrt import (
    TRTengineExporter,
    TRTprecision,
    TensorrtRuntimeApi,
)

# Build an FP16 engine with trtexec, then run it on the first GPU.
exporter_ = TRTengineExporter(precision=TRTprecision.FP16)
engine_path_ = exporter_.build_engine_from_onnx_path("mlp.onnx", "mlp.engine")
outputs_ = TensorrtRuntimeApi(engine_filepath=engine_path_).forward(inputs_)
```

{class}`~pyTorchAutoForge.api.tensorrt.TRTengineExporter.TRTengineExporter` builds engines in one
of two modes, set by `exporter_mode`:

- `TRTengineExporterMode.TRTEXEC` (default) calls the `trtexec` program, which must be on `PATH`.
- `TRTengineExporterMode.PYTHON` uses the `tensorrt` Python package.

`precision` is `TRTprecision.FP32` (default), `FP16` or `INT8`. `INT8` only sets the builder flag;
PTAF passes no calibration data. For inputs with a variable size, pass one
`TRTDynamicShapeProfile(input_name, min_shape, opt_shape, max_shape)` per input in
`dynamic_shape_profiles`. `workspace_pool_size_bytes` limits the builder memory.

The exporter builds an engine from an ONNX file (`build_engine_from_onnx_path`), an ONNX
`ModelProto` (`build_engine_from_onnx_model`) or a Torch model (`export_torch_to_trt_engine`,
which exports to ONNX with `ModelHandlerONNx` first). Without an output path or a
`default_output_engine_path`, the engine goes next to the ONNX file with the `.engine` extension.

{class}`~pyTorchAutoForge.api.tensorrt.TensorrtRuntimeApi.TensorrtRuntimeApi` loads a serialized
engine from a file or from bytes and runs it on `device` (default `"cuda:0"`). Its `forward`
accepts the same input forms as `OnnxRuntimeApi.forward` and returns NumPy arrays keyed by output
name.

## API reference

- {mod}`pyTorchAutoForge.api.export`: `Export_model_to_onnx`, `ModelExportRequest`,
  `ModelInputSpec`, `ModelExportBundle`.
- {mod}`pyTorchAutoForge.api.torch`: `SaveModel`, `LoadModel`, `AutoForgeModuleSaveMode`.
- {mod}`pyTorchAutoForge.api.onnx`: `ModelHandlerONNx`, `OnnxRuntimeApi`.
- {mod}`pyTorchAutoForge.api.runtime`: `ModelRuntimeApi`, `RuntimeBackend`.
- {mod}`pyTorchAutoForge.api.tensorrt`: `TRTengineExporter`, its config and enums, and
  `TensorrtRuntimeApi`.

{mod}`pyTorchAutoForge.api` also holds a MATLAB wrapper, a TCP server and MLflow helpers. This guide
does not cover the MATLAB wrapper and the TCP server. The
[training guide](training_monitoring.md) covers the MLflow helpers.
