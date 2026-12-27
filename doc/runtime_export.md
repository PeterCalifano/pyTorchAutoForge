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

from pyTorchAutoForge.api.onnx import OnnxModelHandler, OnnxRuntimeApi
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
    # Use one explicit filename and the same format in both calls.
    mode_ = AutoForgeModuleSaveMode.MODEL_STATE_DICT
    weights_ = SaveModel(model_, Path(tmp_dir_) / "mlp.pth", save_mode=mode_)
    restored_ = LoadModel(Make_model(), weights_, save_mode=mode_, strict=True).eval()

    # Export with one sample.
    # The TorchScript exporter keeps the batch dimension dynamic.
    handler_ = OnnxModelHandler(
        restored_,
        dummy_input_sample=inputs_[:1],
        onnx_export_path=str(Path(tmp_dir_) / "mlp.onnx"),
    )
    onnx_path_ = handler_.export_onnx(backend="torchscript")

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

(torch-model-files)=
## Save and load Torch models

`SaveModel` returns the exact path it wrote. Choose one member of
`AutoForgeModuleSaveMode` and pass it to both functions. Saving keeps the
training mode and device of the live model. Graph export uses an evaluation
copy and requires `example_input`, a tensor or a tuple of positional tensors.

| Mode | Files | Example load with `mode` set to the chosen member |
|---|---|---|
| `STATE_DICT_WITH_METADATA` | `mlp.pth` and `mlp.pth.json` | `LoadModel(model, "mlp.pth", mode)` |
| `MODEL_STATE_DICT` | Bare state dictionary, for example `bare.pth` | `LoadModel(model, "bare.pth", mode)` |
| `TORCHSCRIPT` | A graph traced with `torch.jit.trace` | `LoadModel(None, "traced.pt", mode)` |
| `EXPORTED_PROGRAM` | A graph exported with `torch.export` | `LoadModel(None, "exported.pt2", mode)` |

For weights, build the model yourself. `LoadModel` verifies the sidecar in
`STATE_DICT_WITH_METADATA` mode, reads with `weights_only=True`, checks the keys,
shapes and dtypes and copies into your module. Use `strict=False` if you intend
to keep unmatched parameters. The module retains its mode. Call `eval()` for
inference. See [training files](training_engine.md#model-weights) for the metadata fields.

The weights can hold named tensors, PyTorch's packed weight and bias tuples with
their dtype, and an absent bias. Store other module data, such as a label mapping,
with PyTorch's `get_extra_state()` and `set_extra_state()`. PyTorch saves it under
`_extra_state`. If a state dictionary hook writes a nested record under another
key, `SaveModel` rejects it before it changes either file. `LoadModel` never
imports the factory named in the metadata. The digest only shows that the weights
and the sidecar belong together, so load files from sources you trust.

Choose another filename for a graph or bare weights if the path already
belongs to a model and its sidecar. PTAF writes both temporary files before
replacing either destination. Each rename is atomic. If a reader sees the
two files between renames, it rejects the mismatched digest. On POSIX the new
files get private permissions. Set the permissions of both files when you deploy
them for another account.

To convert a checkpoint, `ReadStateDict(path, save_mode)` reads the same
verified weights, so that you can select keys. `CheckStateDict(model, state, path)`
checks the keys, shapes and dtypes of a mapping in memory without changing the
model. `CompareStateDict(model, path)` also compares the values. All three come
from `pyTorchAutoForge.api.torch`. `to_json_dict` from `pyTorchAutoForge.optimization.training`
converts metadata mappings that contain enums and tuples into JSON values and
rejects nonfinite numbers.

Only load graphs from a source you trust. TorchScript graphs load in evaluation
mode. Call an exported program directly. PyTorch fixes the mode when exporting
it and does not support `train()` or `eval()` on the resulting graph.

## Export to ONNX

{class}`~pyTorchAutoForge.api.onnx.OnnxModelHandler.OnnxModelHandler` wraps `torch.onnx.export`.
Create it with the model and a sample input, then call `export_onnx`. It returns
the path of the ONNX file. Read `handler.saved_opset` for the version on disk.

Use `handler.export_onnx(model_inputs=(x, y))` for a model that takes one tuple
argument. For a model called as `model(x, y)`, return
`ModelExportBundle(model, (x, y))` from the loader for `Export_model_to_onnx`.

The handler and checkpoint exporter use a temporary directory beside the
target. Each checks that the graph embeds its weights, that the saved default
opset matches the requested value and that any requested validation succeeds.
A failed attempt leaves an existing model in place. Successful replacement
invalidates cached runtime sessions for the handler.

The `backend` argument selects the exporter:

- `"torchscript"` uses the TorchScript exporter. It writes the `opset_version` given to the constructor
  (default 13) and applies `dynamic_axes`.
- `"dynamo"` uses the `torch.export` exporter. Ordinary export failures trigger a warning
  and a retry with the TorchScript exporter unless `fallback_to_torchscript=False`.
- `"auto"`, the default, does the same as `"dynamo"`.

With PyTorch 2.7, Dynamo always writes opset 18 and can freeze a dimension of size 1.
For opset 17 or lower, or for a sample of one row, use `backend="torchscript"`. The handler
checks the saved default-domain opset after export and again after post-processing, also
when `run_export_validation=False`. It raises `OnnxOpsetMismatchError` (from
`pyTorchAutoForge.api.export` or `pyTorchAutoForge.api.onnx`) when the saved opset differs from the request, even when
fallback is enabled. Repeat the runtime comparison after upgrading PyTorch.

To export a reloaded `torch.export` program, use `backend="dynamo"` at opset 18. The
TorchScript exporter tries to switch the module's training mode, which such a module rejects.
Use the original PyTorch module for a TorchScript export.

The `profile_and_export_model.py` program accepts a TorchScript `.pt` file, a
`.pth` file with exactly one of `--loader module:function` and `--factory module:callable`,
or an ONNX file with `onnx2pytorch` installed. The two options work as in
{ref}`export-from-the-command-line`. An ONNX input with `--onnx_export` is a usage
error and exits with status 2. The program takes one float32 input. Set `--input_name` and
`--output_name` to match the loader. A loader's `dynamic_axes` also applies to the
profiled export. An empty mapping requests static axes. Use `--export_program`
on the reconstructed module to save a `.pt2` graph. For example, `epoch.v2.pth`
writes `exported_models/epoch.v2.pt2`. PyTorch cannot export a loaded TorchScript
module to `.pt2`. The profiler rejects that combination before it runs.
For ONNX it takes `--onnx_opset` (default 11) and
`--onnx_backend` (default `torchscript`) and disables exporter fallback. A failed export exits with
status 1 and leaves the previous export intact.

By default the graph has one input named `input` and one output named `output`, with a dynamic
axis 0 named `batch_size`. Changing `IO_names` to `{"input": ["image"], "output": ["pose"]}`
keeps the dynamic batch axis. Use `dynamic_axes={"image": {0: "samples"}, "pose": {0: "samples"}}`
to name that dimension `samples` or `dynamic_axes={}` for static shapes.

PTAF checks the requested axis names in the saved graph, also after simplification. If
Dynamo freezes or renames an axis, the handler warns and retries with the TorchScript exporter
when fallback is enabled. Otherwise the export fails and keeps the earlier file.
`additional_export_kwargs` passes other arguments to `torch.onnx.export`. A
`dynamic_shapes` entry there replaces the automatic batch axis.

`onnx_export_path` sets where the file goes:

- A path ending in `.onnx` is the output file.
- Any other path is a folder. The file name comes from the `onnx_model_name` argument of
  `export_onnx`, or is `<folder name>_<YYYYMMDD_HHMM>.onnx` without it. The default folder is `.`.

Existing files are overwritten.

With `run_export_validation=True` the handler checks the final graph and compares
every ONNX Runtime CPU output against PyTorch on the supplied sample. Shapes and
dtypes must match. Integer and Boolean values must agree exactly. For float32
the tolerances are `rtol=1e-4` and `atol=1e-5`. Other floating types follow
`torch.testing.assert_close`. A mismatch prevents publication. This checks only
the supplied input. Test additional sizes and representative data before deployment.

For an existing graph call `handler.onnx_validate(onnx_model, test_sample, output_sample)`.
Supply one tensor, an array or a structured return in graph order. Without a reference,
the method runs the checker and optional sample inference only. With `run_onnx_simplify=True`
the handler uses `onnxsim` when installed, then validates the resulting graph.

## ONNX export checks for sampling and convolution blocks

Wrap a multi-input module in an adapter whose `forward(inputs)` unpacks the tuple.
The example exports `BilinearPointSampler2d` at opset 17 and compares ONNX Runtime with
PyTorch for 3 queries and for 0 queries.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime
import torch

from pyTorchAutoForge.api.onnx import OnnxModelHandler
from pyTorchAutoForge.model_building import BilinearPointSampler2d


class TupleInputs(torch.nn.Module):
    """OnnxModelHandler passes tuple samples as one forward argument."""

    def __init__(self, module: torch.nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return self.module(*inputs)


sampler_ = BilinearPointSampler2d()
image_ = torch.rand(1, 2, 5, 7)
points_ = torch.tensor([[[0.5, 0.5], [6.0, 4.0], [7.5, 0.0]]])
with TemporaryDirectory() as tmp_dir_:
    handler_ = OnnxModelHandler(
        model=TupleInputs(sampler_).eval(),
        dummy_input_sample=(image_, points_),
        onnx_export_path=str(Path(tmp_dir_) / "query.onnx"),
        opset_version=17,
        run_export_validation=False,
        run_onnx_simplify=False,
    )
    onnx_path_ = handler_.export_onnx(
        backend="torchscript",
        fallback_to_torchscript=False,
        IO_names={"input": ["image", "points_xy"], "output": ["values", "validity"]},
        dynamic_axes={
            "image": {0: "batch", 1: "channels", 2: "height", 3: "width"},
            "points_xy": {0: "batch", 1: "queries"},
            "values": {0: "batch", 1: "queries", 2: "channels"},
            "validity": {0: "batch", 1: "queries"},
        },
    )
    session_ = onnxruntime.InferenceSession(onnx_path_, providers=["CPUExecutionProvider"])
    for count_ in (3, 0):
        onnx_values_, onnx_mask_ = session_.run(
            None, {"image": image_.numpy(), "points_xy": points_[:, :count_].numpy()}
        )
        torch_values_, torch_mask_ = sampler_(image_, points_[:, :count_])
        print(
            onnx_values_.shape,
            onnx_mask_.tolist(),
            np.array_equal(onnx_mask_, torch_mask_.numpy()),
            np.allclose(onnx_values_, torch_values_.numpy(), rtol=1e-6, atol=1e-6),
        )
```

Expected output, ignoring the handler's export log line:

```text
(1, 3, 2) [[True, True, False]] True True
(1, 0, 2) [[]] True True
```

Tested with Torch 2.7.1 (TorchScript exporter), ONNX 1.19.1 and ONNX Runtime
1.24.4 `CPUExecutionProvider`, float32:

| Graph | Opset and exporter | Dynamic axes | Checked inputs | Result |
| --- | --- | --- | --- | --- |
| `BilinearPointSampler2d`, with and without `mask` | 17, TorchScript | batch, channels, height, width, queries | height or width of 1, non-finite image values and points, zero queries | values within 1e-6, identical masks |
| `BilinearResize2d` | 17, TorchScript | batch, channels, input height, input width | `1 x 1` inputs, outputs larger than the input | values within 1e-6, identical masks |
| `ConvolutionalBlock2d`, `InvertedResidual2d` in eval mode | 17, TorchScript | batch, height, width | rectangular, odd and `1 x 1` inputs | all outputs within 1e-5 |

Export the dense predictor and the query sampler as separate graphs. Run the
predictor once per image and feed its output to the sampler graph in order with
`Sample_in_chunks`. Each graph call checks all `B x C x H x W` input values
and masks invalid pixels. In eager mode `forward_chunked` checks the input once
for the whole request. Chunking limits temporary memory per inference call.

Known limitations:

- The checks assume that `B`, `C`, `H` and `W` are at least 1. Zero queries work.
  The output size of a `BilinearResize2d` graph is fixed when you export it.
- GroupNorm export emits a `TracerWarning` from `F.group_norm`. The outputs still match.
- The checks do not cover TensorRT, other runtimes, other model formats or 3D
  (trilinear) sampling.

(export-from-the-command-line)=
## Export from the command line

Use trusted checkpoints. The command loads TorchScript `.pt` files directly.
For a `.pth` state dictionary, choose one of the following options. Importing
the callable executes its module and parent packages.

- `--factory package.module:build` constructs a model from a PTAF file with
  metadata. Supply the factory name yourself. PTAF checks it against the saved
  name and uses the saved keyword arguments, so inspect the arguments too.
  Input and output names must match the saved order when declared. Provide
  concrete input shapes for tracing. A symbolic input size such as `batch`
  becomes a dynamic ONNX axis. Use the same sample size wherever a symbol repeats.
- `--loader package.module:Load_model` handles bare weights, custom reconstruction
  and models that require specific example inputs. The function takes a
  `ModelExportRequest` and returns a `ModelExportBundle` with the model, sample
  tensors and optional dynamic axes. Graph names come from the request.

For example, to export the linear model from {ref}`model-weights`, keep the
two files in `run/`. The exporter constructs `torch.nn.Linear(3, 2)` and uses
one row of zeros to trace a graph that accepts other batch sizes.

```bash
ptaf model export-onnx \
  --checkpoint run/model.pth --output linear.onnx --factory torch.nn:Linear \
  --input features:float32:1,3 --output-name prediction --opset 17
```

This creates `linear.onnx` and `linear.onnx.json`. In Python set
`factory="torch.nn:Linear"` in `ModelExportRequest`. For a self-contained
TorchScript example, create a small graph in a temporary directory.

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
symbolic axes. By default the ONNX checker runs and PTAF compares all CPU
ONNX Runtime outputs with PyTorch using the same sample and tolerances as the
handler. `--skip-onnx-check` skips the checker. `--skip-runtime-smoke` skips the
runtime import, inference and comparison.

The command returns 0 after publishing both files, 2 for invalid requests or
destinations, and 1 for loading, export, validation, or other write failures.

Schema-1 reports record the UTC timestamp, checkpoint kind and loader, paths,
sizes and SHA-256 hashes, graph contract, device, opset, tool versions, and
check results. The ONNX Runtime version is `null` when its check is skipped.

Export accepts one ONNX file below the protobuf size limit with all weights
embedded. PTAF stages both files beside their destinations and removes staging
on success or failure. Neither destination may replace the weights or their
metadata. Before publication the exporter checks the checkpoint digest again.
With `--factory` the report also records the metadata file and its digest,
and publication fails if either file changed during export.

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

`Load_model_export_bundle(request_)` returns the `ModelExportBundle` that the
export traces: the model, one sample tensor per input and the dynamic axes. It
writes no file. The profiling program uses it for `.pth` files.

## Run ONNX models

{class}`~pyTorchAutoForge.api.onnx.OnnxRuntimeApi.OnnxRuntimeApi` runs an ONNX model from a file
(`onnx_filepath`) or from memory (`onnx_model`). `forward` returns a dictionary of NumPy arrays
keyed by output name. Both ONNX Runtime and TensorRT accept `model_inputs=`.

- Pass a single PyTorch tensor or NumPy array to a model with one input.
- Pass a tuple or list in the order of the graph inputs.
- Pass a mapping with exactly the model input names in any order.

The type alias `ModelInputs` in `pyTorchAutoForge.api.runtime` covers these three forms.
Both backends bind the values to the graph's order and preserve the source
dtype during NumPy conversion. TensorRT then transfers each input to its
execution device using the dtype declared by the engine. TensorRT deserializes
and runs the engine on that GPU. `device="cuda"` selects the current GPU on
each call. Each GPU has a separate cached session.

The default execution provider is `CPUExecutionProvider`. Pass `providers`, for example
`["CUDAExecutionProvider", "CPUExecutionProvider"]`, to choose others in order of preference.
Providers that ONNX Runtime does not offer are skipped with a `RuntimeWarning`. Sessions are cached
for each model and provider set. A custom `session_options` object is mutable,
so each call with it opens a fresh session outside the cache. Use
`force_new_session=True` or `clear_session_cache()` to rebuild cached sessions.

`OnnxModelHandler.onnx_forward(inputs)` runs the exported model with ONNX Runtime.
`handler.onnx_compare_timing(torch_model, onnx_model, sample)` returns the mean time per call, in
seconds, of Torch and ONNX Runtime on the CPU. When a handler is reused, each successful export
clears the previous model and cached ONNX Runtime sessions so validation and inference use the
new artifact.

{class}`~pyTorchAutoForge.api.runtime.ModelRuntimeApi.ModelRuntimeApi` gives one object for both
runtimes. `forward(backend="onnx", ...)` passes the keyword arguments to `OnnxRuntimeApi.forward`,
and `forward(backend="tensorrt", ...)` to `TensorrtRuntimeApi.forward`. Import it from
`pyTorchAutoForge.api`.

## Check which execution providers a session uses

`OnnxRuntimeApi.session_providers()` lists the providers for each cached session
without changing the cache. Use the `relu.onnx` file from the command-line
example to see which providers were selected.

```python
import numpy as np
from pyTorchAutoForge.api.onnx import OnnxRuntimeApi

runtime_ = OnnxRuntimeApi(onnx_filepath="relu.onnx")
inputs_ = np.array([[-1.0, 2.0]], dtype=np.float32)
outputs_ = runtime_.forward(
    model_inputs=inputs_, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
print(outputs_["prediction"].tolist())  # [[0.0, 2.0]]
for info_ in runtime_.session_providers():
    print(info_.requested_providers, info_.providers)
```

`requested_providers` lists the requested providers that the installed ONNX Runtime
offers, in the requested order. A provider can be in this list and still fail to start,
for example `CUDAExecutionProvider` without a visible GPU. `providers` is the
result of `session.get_providers()`: the providers the session uses. A session can list
a GPU provider and still run some nodes on the CPU. Enable ONNX Runtime verbose logging
to see where each node runs.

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
which exports to ONNX with `OnnxModelHandler` first). Without an output path or a
`default_output_engine_path`, the engine goes next to the ONNX file with the `.engine` extension.

{class}`~pyTorchAutoForge.api.tensorrt.TensorrtRuntimeApi.TensorrtRuntimeApi` loads a serialized
engine from a file or from bytes and runs it on `device` (default `"cuda:0"`). Its `forward`
accepts the same input forms as `OnnxRuntimeApi.forward` and returns NumPy arrays keyed by output
name.

## API reference

- {mod}`pyTorchAutoForge.api.export`: `Export_model_to_onnx`, `ModelExportRequest`,
  `ModelInputSpec`, `ModelExportBundle`.
- {mod}`pyTorchAutoForge.api.torch`: `SaveModel`, `LoadModel`, `AutoForgeModuleSaveMode`.
- {mod}`pyTorchAutoForge.api.onnx`: `OnnxModelHandler`, `OnnxRuntimeApi`.
- {mod}`pyTorchAutoForge.api.runtime`: `ModelRuntimeApi`, `RuntimeBackend`.
- {mod}`pyTorchAutoForge.api.tensorrt`: `TRTengineExporter`, its config and enums, and
  `TensorrtRuntimeApi`.

{mod}`pyTorchAutoForge.api` also holds a MATLAB wrapper, a TCP server and MLflow helpers. This guide
does not cover the MATLAB wrapper and the TCP server. The
[training guide](training_monitoring.md) covers the MLflow helpers.
