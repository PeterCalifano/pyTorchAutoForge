# PTAF Model Bundle Design

## Status and scope

Status: proposal, not implemented. PTAF has no reader or writer for this format. Today
`ptaf model export-onnx` loads a TorchScript file, or a state dictionary through a trusted
loader. For registered architectures, a bundle would replace that loader.

The format packages model weights with a registered architecture description so a
trusted PTAF installation can reconstruct a model without importing code named by the
artifact.

Use `.ptafbundle` for training-to-export interchange. A deployment `.ptafmodel` file has
a different role: it selects a compiled artifact, runtime backend, and model-role
adapters for `torchAutoForge-deploy`. The extensions are intentionally different, and
neither format may be accepted where the other is expected.

## Container layout

Version 1 is a ZIP64 archive with this fixed logical layout:

```text
example.ptafbundle
├── manifest.json
└── weights/
    └── model.safetensors
```

Readers reject absolute member names, `..` traversal, duplicate names, links, encrypted
members, unknown required members, and archives that exceed configured compressed or
expanded size limits. Writers produce deterministic member ordering and normalized
timestamps when reproducible output is requested.

Weights use SafeTensors or a future equally constrained tensor-only encoding. Pickle,
TorchScript, Python bytecode, shared libraries, and arbitrary auxiliary executables are
forbidden.

## Manifest contract

`manifest.json` is UTF-8 JSON with a versioned schema. Unknown optional fields may be
retained by tooling, but unknown required fields or major format versions are rejected.

```json
{
  "format": {
    "name": "ptafbundle",
    "version": 1
  },
  "architecture": {
    "id": "ptaf.centroiding.plain_cnn",
    "factory_config": {
      "input_channels": 1,
      "feature_width": 32,
      "output_features": 2
    }
  },
  "weights": {
    "path": "weights/model.safetensors",
    "sha256": "0123456789abcdef...",
    "size_bytes": 123456
  },
  "contract": {
    "inputs": [
      {
        "name": "image",
        "dtype": "float32",
        "shape": [1, 1, 1536, 2048]
      }
    ],
    "outputs": [
      {
        "name": "centroid",
        "dtype": "float32",
        "shape": [1, 2]
      }
    ],
    "dynamic_axes": {}
  },
  "provenance": {
    "created_at_utc": "2026-09-06T12:00:00+00:00",
    "producer": "pyTorchAutoForge",
    "producer_version": "1.2.3",
    "torch_version": "2.11.0",
    "source_revision": "0123456789abcdef...",
    "training_run_id": "optional-owner-defined-id"
  }
}
```

The manifest stores no Python module, function, file-system path, shell command, URL to
execute, or environment activation instruction. `architecture.id` is an opaque
registered identifier, not an import string.

## Architecture registry

The consuming application supplies a registry that maps approved architecture IDs to
local factories and configuration schemas. A factory accepts validated JSON-compatible
configuration and returns the exact PyTorch module class owned by that installation.
Registry construction is explicit; installing or opening a bundle never discovers
modules or modifies the registry.

The reader performs these steps in order:

1. Validate the container limits and fixed member paths.
2. Parse and schema-check the manifest.
3. Resolve `architecture.id` in the caller-provided registry.
4. Validate `factory_config` against the registered architecture schema.
5. Verify the weight member size and SHA-256 before decoding tensors.
6. Instantiate the architecture and load the tensor-only state dictionary strictly.
7. Verify input/output names, dtypes, shapes, and dynamic-axis declarations.
8. Return a typed model/export contract; do not execute an export as a side effect of loading.

Missing architectures, unknown factory keys, missing or extra weights, shape mismatches,
and hash mismatches are hard failures. There is no fallback that infers an architecture
from parameter names.

## Versioning and migration

The integer format version describes the complete container and manifest contract.
Readers support an explicit set of versions and never guess how to reinterpret an
unknown version. Minor schema growth uses optional fields whose defaults preserve the
original meaning; incompatible changes require a new format version and a deliberate
migration command.

A migration reads a supported old version, validates it fully, and writes a new bundle
to a different path by default. It records the original bundle hash and migration tool
version in provenance. In-place migration requires an explicit overwrite option and
retains the same temporary-file and rollback-safe publication guarantees as model
export.

## Security boundaries

The bundle is data, not a plugin. Opening it must not:

- import a module selected by the manifest;
- call `torch.load` on pickle-backed data;
- execute TorchScript, Python, shell commands, or native code from the archive;
- fetch remote content;
- write outside a caller-selected extraction directory;
- trust declared sizes or hashes before checking the actual members.

Signatures and publisher trust are separate from structural safety. A later version may
add detached signatures or a signed manifest, but signature presence cannot relax
archive, schema, registry, or tensor validation.

## Open decisions before implementation

- Select and pin the SafeTensors dependency and define supported sparse, quantized,
  complex, and non-contiguous tensor behavior.
- Define registry ownership across the core package and model-owner packages without
  creating global mutable discovery.
- Set default archive member-count and compressed/expanded size limits for desktop and
  Jetson targets.
- Decide whether training optimizer state belongs in a separate format; it is excluded
  from the model bundle in version 1.
- Define canonical JSON serialization and archive timestamp rules for byte-for-byte
  reproducible bundles.
- Define optional signature metadata only after a concrete release/distribution trust model exists.

## Acceptance criteria for a future implementation

- A registered model round-trips through tensor-only weights and reproduces its
  reference outputs within declared tolerances.
- Unregistered architecture IDs and import-like identifiers are rejected without
  importing new modules.
- Pickle, executable members, path traversal, duplicate members, oversized archives,
  and hash mismatches are rejected before model construction.
- Strict state-dictionary loading reports missing, unexpected, and incompatible tensors clearly.
- Manifest input/output contracts convert directly into `ModelExportRequest` and
  `ModelExportBundle` without model-specific branches in generic export code.
- A migration preserves provenance and never overwrites its input unless explicitly requested.
- `.ptafbundle` and deployment `.ptafmodel` inputs fail clearly when supplied to the wrong consumer.
