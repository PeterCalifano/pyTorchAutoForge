# PTAF dataset loaders: ESA images + generic sequences (with DatasetGeneratorLib alignment)

Status, 2026-12-10:

- State: open. Design only.
- Done: the design and the locked decisions below. No code, test or example of this design exists yet.
- Depends on: the real datasets on the dataset archive (for the `slow` tests); the DatasetGeneratorLib
  repository (Part C); the training engine rework (`ptaf_training_engine_rework_plan.md`, on hold) for a
  trainer that consumes `SequenceBatch`. Stages 1 to 4 do not wait for the engine rework.

Scope note: design covers single-image datasets AND sequences of images (time-correlated
frames). Single image is the degenerate sequence (T=1). Sequence handling is a GENERAL PTAF
dataset capability, not ESA-specific: the sequence layer composes any per-frame
`(image, labels)` source (ESA parser in Part B, generic label-schema in Part A such as
OPERATIVE, legacy RefData, future formats). ESA is one consumer. Reference prototype:
the `event-based-centroiding` repository
(`python/event_based_centroiding/dataset/utils/{dataset.py,grouped_dataset.py,collate.py}`).

## Context

ESA defined a draft standard (Issue 1.0, 2023-11-09,
`DatasetGeneratorLib/doc/Images datasets metadata standard.pdf`) for image-dataset metadata
in vision-based space navigation: per-image YAML (raw scene: `image`, `time`,
`camera{attitude,position}`, `sun`, `objects[]` in world frame) plus a `camera.yml`
(detector/optics/calibration). We load such datasets in PTAF and harmonize the writer side in
DatasetGeneratorLib (MATLAB), then test against real datasets on the dataset archive
(`$ARCHIVE`).

Image datasets:
- StarNav (`StarNavDatasets/MOON15_{000_036,036_090,090_120}/`): true ESA-standard YAML.
  Layout `img/` + `meta/*.yml` + `camera.yml`. `time` is a list, single object (`moon`),
  multi-collection under one root.
- OPERATIVE (`OPERATIVE/DatasetCloseEncounters/`): NOT ESA. Tailored YAML (`ground_truth`:
  `q_CAM2IAU`, `bodyCenter` pixel centroid, `bodyConic`, `d_body2cam`/`d_body2star`;
  `inputs`: `phase_angle`, `rpy_*`, `tExp`) with pre-derived labels. Layout `images/` +
  `labels/*.yml` + `binary_masks/*.tif`, matched stems, no camera file.

Sequence datasets on disk:
- UniformlyScatteredSequencesDatasets
  (`<body>/Dataset_ScatteredSequences_<body>_<N>seqs_ID<k>/sequence_NNNNNN/`): per-sequence
  folder with `sequence_NNNNNN_XXXX.png` frames (e.g. 51) + `RefData_sequence_NNNNNN.{json,mat}`.
  LEGACY format. RefData holds only `objCameraIntrinsics` + endpoint kinematics
  `dFrame0/1Position_W`, `dFrame0/1Velocity_W`, `dDCM_Frame0/1FromW`, `dLightPosition_W`
  (maps 1:1 to MATLAB `SSequencesCloud.m`), NOT per-frame ESA metadata. This is the old
  generator flagged for rework: support via a thin legacy adapter, target ESA per-frame for
  new datasets.
- TrajectoriesDatasets (`<body>/TestCase_*/`): flat `NNNNNN.png` frames in one folder,
  metadata TBD.

Current PTAF state: production path `FetchDatasetPaths` + `ImagesLabelsDatasetBase` +
`ImagesLabelsCachedDataset` (`pyTorchAutoForge/datasets/DatasetClasses.py`) hardwires the PTAF
`LabelsContainer` YAML schema (`geometric/auxiliary/kpts`) at `DatasetClasses.py:1118`
(`LabelsContainer.load_from_yaml(...).get_labels(...)`). `ImagesDataset_StandardESA`
(`DatasetClasses.py:1358`) is a thin prototype: broken for StarNav (assumes image beside meta,
StarNav splits `img/`/`meta/`), no camera structuring, no label derivation. No recurrent/BPTT
support anywhere; `TaskType` is `{CLASSIFICATION, REGRESSION, SEGMENTATION, CUSTOM}`; `TypedDict`
unused.

## Locked design decisions

- [ ] OPERATIVE is a generic-loader case, NOT an ESA variant. ESA loader stays specialized for
   ESA-standard (StarNav).
- [ ] Generic loader gets flexible label parsing: declarative field-mapping (`PTAF_Datakey` to a
   YAML/JSON dotted-path) plus a callable escape hatch (raw dict to label dict) for computed
   fields (e.g. OPERATIVE `bodyConic`).
- [ ] ESA loader output: raw scene always exposed plus optional derived labels (project object COM
   through camera intrinsics to centroid/range/phase-angle).
- [ ] Scope: implement and test in PTAF; align MATLAB DatasetGeneratorLib and improve its tests.
- [ ] Sequences are a GENERAL PTAF capability, first-class, ESA-agnostic. Single image is T=1.
   Composition over frame sources. Harmonize toward `event-based-centroiding`, simplified for v1.
- [ ] Frame source: protocol plus base adapts. Define a lightweight `FrameSource` protocol (frame
   spec to `(image, labels[, raw])`); image/ESA/generic-schema loaders satisfy it. `SequenceDataset`
   composes any `FrameSource` plus a sequence-to-frame grouping.
- [ ] Sample/batch contract is a `TypedDict` (`SequenceSample`, `SequenceBatch`). Single-image path
   keeps its `(img, lbl)` tuple.
- [ ] v1 targets full variable-length sequences plus (T)BPTT. Padded collate plus `valid` /
   `sequence_length`. BPTT via a standalone helper iterator yielding `(chunk_dict, reset_flags)`;
   hidden-state carry / `detach` / model-step owned by the caller (decoupled).
- [ ] Sequence is NOT a `TaskType`. Orthogonal to classification/regression/segmentation.
- [ ] Trainer rework deferred. Current `ModelTrainingManager` is image-paradigm-bound
    (`for (X,Y) in loader; X,Y = X.to(device), Y.to(device)`, `ModelTrainingManager.py:694-705`).
    Do NOT refactor it now: only document the dict-batch + TBPTT-helper contract the future
    trainer consumes; trainer improved later, driven by this dataloader design.
- [ ] MATLAB sequence generator is legacy (being reworked): minimal alignment plus a round-trip
    test only.
- [ ] Defer: per-sample disk caching (prototype `.pt` fingerprint cache), fixed-length-clip
    sampler, stateful/continuous batch sampler, multi-object labels.

## Conventions and constraints (must follow PTAF, per AGENTS.md)

- [ ] Naming (authoritative, naming above all):
  - [ ] Module-level functions and static methods: PascalCase, matching nearest neighbors in the
    dataset package (`FetchDatasetPaths`, `NormalizeDataMatrix`). New: `ParseLabelsFromDict`,
    `ScanSequenceRecords`, `SequenceCollate`, `IterateTBPTT`, `ProjectObjectCentroid`.
    Note: `Parse_ptaf_datakeys` (Capital_snake) exists in `LabelsClasses.py`; do not copy that
    variant for new code, prefer PascalCase and flag the inconsistency to the user.
  - [ ] Classes: PascalCase: `LabelSchemaConfig`, `EnumLabelFileFormat`, `ESADatasetConfig`,
    `ESASceneMetadata`, `ESACameraParameters`, `FrameSource`, `SequenceRecord`,
    `SequenceDatasetConfig`, `SequenceDataset`, `SequenceSample`, `SequenceBatch`.
  - [ ] Instance methods: lowercase, matching repo practice (`load_labels`, `load_single`,
    `_load_image`). Internal/non-API methods prefixed `_`.
  - [ ] Local-scope variables end with `_` (e.g. `frame_paths_`).
- [ ] Type hints always required. Enum over Literal when more than two entries (so label file format
  is `EnumLabelFileFormat`, not a `Literal`). Dataclass over dict for configs.
- [ ] No AI-tell punctuation in code or docs: ASCII only (no em-dash, no unicode arrows, no `approx`
  glyphs). Use `-`, `->` only inside code.
- [ ] Lazy-import system: every new public symbol must be added to `datasets/__init__.py` `__all__`
  (and to the `Install_lazy_exports` map in the same file). Keep heavy/optional deps out of eager
  import paths. New module `SequenceDatasetClasses.py` must be registered.
- [ ] ONNX note: dataset code is host-side, ONNX-irrelevant; geometry helpers stay numpy/torch host
  code.
- [ ] Each new class/function ships a runnable example printing output (AGENTS.md).

## Staged execution roadmap

Work proceeds stage by stage. Do NOT start stage N+1 until stage N's gate passes. Each stage ends
with: (a) run that stage's tests plus `flake8`/`mypy` green, then (b) a consistency gate that
re-evaluates the remaining stages against what was just learned and updates this document before
continuing. Stages are dependency-ordered: generic parsing, then ESA, then MATLAB contract, then
sequences. Detailed steps live in Parts A-D below; this section is the execution slicing.

### Stage 1 - Generic loader pluggable label parsing (Part A)
- [ ] Scope: `LabelSchemaConfig`, `EnumLabelFileFormat`, `ParseLabelsFromDict`, `label_schema` on
  `ImagesDatasetConfig`, `__getitem__` branch, `MakeOperativeCloseEncountersSchema()`.
- [ ] Test plan: synthetic dotted-path + callable parse; backward-compat (existing
  `tests/datasets/test_DatasetClasses.py` stays green); real OPERATIVE `DatasetCloseEncounters`
  (skipif `DATASETS` unset, `slow`) label vector size matches datakeys and centroid close to
  `bodyCenter`.
- [ ] Consistency gate: backward-compat green and OPERATIVE labels correct. Re-evaluate whether ESA
  derived-label needs (Stage 2) require extra `PTAF_Datakey`s or schema features; update this doc.

### Stage 2 - ESA-standard loader plus geometry (Part B)
- [ ] Scope: `ESADatasetConfig`, ESA path builder (img/meta split, multi-collection),
  `ESASceneMetadata`/`ESACameraParameters`, `esa_geometry.py`, optional derived labels, pinned
  quaternion convention.
- [ ] Test plan: synthetic ESA tmp layout; `ProjectObjectCentroid` numeric round-trip; real StarNav
  `MOON15_036_090` (skipif/slow) raw fields plus image shape, derived centroid in image bounds when
  `derive_labels=True`.
- [ ] Consistency gate: projection/quaternion convention verified numerically. Re-evaluate Stage 4
  `FrameSource` wrapping of the ESA loader and the Stage 3 MATLAB field contract; update this doc.

### Stage 3 - DatasetGeneratorLib MATLAB alignment plus tests (Part C)
- [ ] Scope: field/key alignment, fix `exportSampleToDisk` bug, `fromYAML` round-trip, flesh out tests,
  decide DGL python reuse of the PTAF loader.
- [ ] Test plan: MATLAB write to YAML to `fromYAML` round-trip equality; cross-repo check that the
  Stage 2 PTAF ESA parser reads a DGL-exported sample.
- [ ] Consistency gate: round-trip equality of the exact fields PTAF consumes; reconcile Stage 2 parser
  contract on any mismatch; update this doc.

### Stage 4 - Generic sequence-of-images capability (Part D)
- [ ] Scope: extract per-frame primitives, `FrameSource` protocol, sequence TypedDicts,
  `SequenceRecord`/`ScanSequenceRecords`, `SequenceDatasetConfig`/`SequenceDataset`,
  `SequenceCollate`, `IterateTBPTT`, legacy RefData adapter, sequenced augs (optional), trainer
  contract doc-only.
- [ ] Test plan: synthetic collate padding/`valid`/`sequence_length` on mixed-T; `IterateTBPTT` chunk
  shapes, `reset_flags_`, and chunk-concat reconstruction; real `Dataset_ScatteredSequences_*`
  sequence (skipif/slow); `DataLoader(collate_fn=SequenceCollate)` mixed-T padding.
- [ ] Consistency gate: single-image path unaffected; FrameSource reuse works for ESA and generic.

## Part A. Generic loader: pluggable label parsing (OPERATIVE plus arbitrary schemas)

Goal: decouple `ImagesLabelsDatasetBase.__getitem__` from the hardcoded `LabelsContainer` schema
so any per-sample YAML/JSON label file maps to a `PTAF_Datakey` vector.

- [ ] New label-parser abstraction in `pyTorchAutoForge/datasets/LabelsClasses.py`:
  - [ ] `LabelSchemaConfig` dataclass: `field_map: dict[PTAF_Datakey, str]` (dotted-path into the
        raw dict, e.g. `"ground_truth.bodyCenter"`, `"inputs.phase_angle"`), optional
        `parser: Callable[[dict], dict[PTAF_Datakey, Any]]` escape hatch, and
        `file_format: EnumLabelFileFormat {YAML, JSON}` (Enum, more than two future entries).
  - [ ] `ParseLabelsFromDict(raw_, data_keys_, schema_) -> np.ndarray`: resolve each datakey via
        the callable if given else dotted-path lookup, then ravel and concatenate (mirror
        `LabelsContainer.get_labels`, `LabelsClasses.py:330`). Reuse `Parse_ptaf_datakeys` for
        string keys.
- [ ] Wire into config: add `label_schema: LabelSchemaConfig | None = None` to
      `ImagesDatasetConfig` (`DatasetClasses.py:163`). `None` preserves current `LabelsContainer`
      behavior (backward compatible; keep dataclass default-field ordering valid).
- [ ] Refactor `ImagesLabelsDatasetBase.__getitem__` (`DatasetClasses.py:1105-1141`): branch on
      `dset_cfg.label_schema`. `None` uses the existing `LabelsContainer.load_from_yaml` path;
      otherwise load raw (yaml or json) and call `ParseLabelsFromDict`. Keep label caching.
- [ ] OPERATIVE field map as a ready-to-use factory (`MakeOperativeCloseEncountersSchema()`):
      `CENTRE_OF_FIGURE` from `ground_truth.bodyCenter`, `PHASE_ANGLE` from `inputs.phase_angle`,
      `RANGE_TO_COM` from `ground_truth.d_body2cam`; `bodyConic`/attitude via the callable if
      needed. `binary_masks/`: the field `binary_masks_folder_name` exists, but no code reads it yet.

## Part B. PTAF ESA-standard loader (StarNav)

Rewrite `ImagesDataset_StandardESA` (`DatasetClasses.py:1358`) into a coherent class subclassing
`ImagesLabelsDatasetBase`, harmonized with the config-dataclass pattern.

- [ ] `ESADatasetConfig` dataclass (new, near `ImagesDatasetConfig`): folder-name fields with ESA
      defaults (`images_folder_name="img"`, `meta_folder_name="meta"`,
      `camera_filename="camera.yml"`), `collections: tuple[str, ...] | None` (None auto-lists
      subdirs such as `MOON15_*`), `derive_labels: bool = False`, `lbl_vector_data_keys`. Validate
      roots like `DatasetLoaderConfig.__post_init__`.
- [ ] Path fetching: ESA-specific builder (image filename from each meta YAML `image:` field,
      image found in sibling `img/`, not beside meta). Concatenate across collections (cf.
      multi-dataset handling in `FetchDatasetPaths`). Camera params loaded once per collection.
- [ ] Raw scene parsing: `ESASceneMetadata` dataclass (camera attitude quaternion `[w, x, y, z]`,
      camera/sun/object positions plus units, objects list, scalar `time` taken as `time[0]` if a
      list) and `ESACameraParameters` dataclass (detector/optics/calibration to intrinsics
      `u0, v0, fx, fy, st`). Mirror MATLAB `SImageMetadataFormatESA.m` /
      `SImagesDatasetFormatESA.m` field semantics.
- [ ] `__getitem__`: always return image plus raw `ESASceneMetadata` plus `ESACameraParameters`.
      When `derive_labels=True`, also produce a `LabelsContainer` or label vector via projection
      helpers.
- [ ] Geometry helpers (new `pyTorchAutoForge/datasets/esa_geometry.py`): `ProjectObjectCentroid`
      (pinhole projection of object world position to image centroid using intrinsics plus camera
      pose), range to COM as `norm(cam_pos_ - obj_pos_)`, sun-direction/phase angle from sun and
      object vectors. None exist today (grep confirmed). Pure numpy/torch host code. Start with
      centroid, range, phase; defer projected-conic and apparent-size.
- [ ] Pin the quaternion/frame convention up front: the MATLAB field is
      `dCameraAttitudeQuaternion_WfromC` (world-from-camera, scalar-first `[w, x, y, z]`).
      Document active/passive and rotation direction in the helper docstring; add a numeric
      round-trip assert in tests so projection sign errors fail loudly.

## Part C. DatasetGeneratorLib (MATLAB) alignment plus tests

- [ ] Align: confirm `SImageMetadataFormatESA.m` / `SImagesDatasetFormatESA.m` field names and
      YAML keys match the PTAF ESA parser (camera.attitude order, `position.value`/`units`,
      `objects` list, `time`).
- [ ] Fix bug `SImageMetadataFormatESA.m:218-221`: `exportSampleToDisk` calls
      `makeMetadataFormatStruct()` but writes an undefined `strYamlData` instead of its return
      value. Verify `fromYAML` round-trips.
- [ ] Python side: `DatasetGeneratorLib/python/.../dataset_loaders.py` is a stub. Recommend the
      parsing live in PTAF and DGL python import/reuse the PTAF ESA loader (avoid duplication).
      Confirm with user.
- [ ] Tests: flesh out the empty `test_SImagesDatasetFormatESA.m` (empty classdef) and extend
      `test_SImageMetadataFormatESA.m`: write to YAML, `fromYAML`, round-trip equality;
      struct-shape assertions against the spec.

## Part D. Generic sequence-of-images capability (ESA-agnostic)

New module `pyTorchAutoForge/datasets/SequenceDatasetClasses.py`. A sequence is an ordered list of
frames; each frame produced by a `FrameSource`. Composition pattern (decisions 5-6). Harmonize
toward `event-based-centroiding`, simplified for v1 (no event/v2e, no caching, no fixed-clip
sampler yet).

- [ ] Extract per-frame primitives first. Pull the pure per-frame logic out of
      `ImagesLabelsDatasetBase` into reusable functions (image load and scale via the existing
      `_load_image`/`_scale_image`; label parse via Part A). Reason: sequence frames live under
      `sequence_*/` folders, not `images/`+`labels/`, so instantiating a full
      `ImagesLabelsDatasetBase` (which runs `FetchDatasetPaths` over those dirs at init) does not
      fit. Both the image dataset and the `FrameSource` implementations call the extracted
      functions.
- [ ] `FrameSource` protocol (`typing.Protocol`): `get_frame(self, spec_) -> tuple[image, labels]`
      (plus optional raw scene). Provide adapters so the ESA loader (Part B) and the generic-schema
      loader (Part A) are `FrameSource`s.
- [ ] `TypedDict` schemas (decision 7), with documented shapes/dtypes:
  - `SequenceSample`: `frames` float32 `(T, C, H, W)`, `labels` float32 `(T, L)`, `times` float32
    `(T,)`, `valid` bool `(T,)`, `sequence_id` str, `metadata` dict.
  - `SequenceBatch`: above batched to a leading B with `T -> Tmax` padding, plus
    `sequence_length` int64 `(B,)`. Non-tensor fields (`sequence_id`, `metadata`) stay as lists.
- [ ] `SequenceRecord` frozen dataclass plus `ScanSequenceRecords(root_, layout_)`: discover
      sequences across layouts (`sequence_*/` folders, flat trajectory folder, ESA `meta/`-driven).
      Configurable, generic (cf. prototype `SequenceRecord` / `Scan_sequence_records`).
- [ ] `SequenceDatasetConfig` dataclass: `frame_source`, sequence layout/pattern,
      `clip_length: int | None` (None gives the full variable-length sequence, the v1 default),
      `frame_stride`, `min_frames`, `max_frames`. Reuse root/datakey validation from
      `DatasetLoaderConfig.__post_init__`. Assert per-sequence frame `dtype`/channel uniformity.
- [ ] `SequenceDataset(Dataset)`: one item is one variable-length sequence. `__getitem__` returns a
      `SequenceSample`. Stacks per-frame `FrameSource` outputs over the sequence frame group.
      `valid` is all-True at item level (padding only enters at collate).
- [ ] Variable-length collate `SequenceCollate(batch_) -> SequenceBatch`: pad `(T, ...)` tensors to
      Tmax (cf. prototype `_Pad_first_dim`), set `valid` False on padded steps, emit
      `sequence_length`. Add an optional `collate_fn` passthrough to `DataloaderIndex`
      (`DataloaderIndex.py`).
- [ ] TBPTT helper iterator (decision 8) `IterateTBPTT(batch_, chunk_len_)`: yields
      `(chunk_, reset_flags_)`, slicing a padded `SequenceBatch` along T into ordered chunks of
      `chunk_len_` (full BPTT when `chunk_len_ >= Tmax`). `reset_flags_` is a per-lane bool tensor,
      True at chunk 0 of each lane. State carry / `detach` / model-step owned by the caller. Pure
      data slicing, reusable outside the trainer. Lanes shorter than Tmax produce all-pad tail
      chunks masked by `valid`.
- [ ] Trainer contract, DOC ONLY (no code now, decision 10): document the future loop
      (consume `SequenceBatch`, drive `IterateTBPTT`, pass `state_` through the model
      `forward(x_, state_) -> (y_, state_)`, `detach` between chunks, reset on `reset_flags_`, mask
      loss with `valid`). Note the current `(X, Y)` assumption at
      `ModelTrainingManager.py:694-705` must be generalized then. v1 does NOT deliver a runnable
      end-to-end BPTT training loop; it delivers data plumbing plus a unit-tested helper.
- [ ] Legacy RefData adapter (minimal): a `FrameSource`/scan adapter for `RefData_sequence_*.json`.
      v1 exposes endpoints (`Frame0`/`Frame1`) plus intrinsics as sequence-level metadata and the
      frames tensor only; do not implement per-frame pose interpolation now (generator being
      reworked). Mark legacy.
- [ ] Sequenced augmentations: extend `AugmentationsManager` (already has `sequence_metadata` and a
      `# TODO implement sequenced/video augmentations`, `AugmentationsManager.py:3,52`) to apply one
      label-preserving transform across all T frames (cf. prototype
      `Apply_label_preserving_frame_augmentation`). Defer if time-boxed.
- [ ] Cleanup: retire/replace the broken prototypes in `pyTorchAutoForge/datasets/.experimental.py`
      (`DatasetIndex`, `DatasetsIndexTree`, `ImagesDatasetFormat_*`: non-dataclass `__post_init__`
      never fires, `from_string`/`DatasetIndex.load` missing).
- [ ] MATLAB (legacy, minimal): `SSequencesCloud.m` / `SSequencesCloudImagesDataset.m` stubs
      (`exportAsFormatESA` TODO). Target per-frame ESA YAML plus sequence-level YAML, but only
      minimal alignment plus a round-trip test now.

## Feasibility risks and mitigations

- Padded full-sequence memory: `SequenceCollate` materializes `(B, Tmax, C, H, W)`. Large for big
  images (StarNav 1024, trajectory 2048x1536) and long sequences (51 frames). Mitigation for v1:
  small batch size for full-sequence mode; document the deferred fixed-clip / chunk-yielding
  sampler as the scalability path. TBPTT chunking limits GPU memory but not the CPU-side collated
  batch.
- No runnable BPTT training in v1: trainer rework is deferred, so the helper is validated in
  isolation (synthetic batch), not in a real training loop. Set expectations accordingly.
- FrameSource reuse: requires the per-frame primitive extraction above; without it, reuse of
  `ImagesLabelsDatasetBase` is awkward (init-time `FetchDatasetPaths` mismatch).
- Quaternion/projection convention: a sign or frame error silently corrupts derived labels.
  Mitigation: pin `WfromC` scalar-first, document, and add a numeric round-trip assert.
- Real datasets live only on `$ARCHIVE`: CI has no access. Real-data tests must `skipif` when
  `DATASETS` is unset (do not raise), and carry the appropriate markers (`slow`, and `visual` for
  any plotting). Keep synthetic-data unit tests for CI.
- Backward compatibility: the new `label_schema` field defaults to `None`; existing
  `LabelsContainer` tests must stay green.

## Critical files

- PTAF: `pyTorchAutoForge/datasets/DatasetClasses.py` (configs around 92-197, base `__getitem__`
  1105-1141, ESA class 1358, extract per-frame primitives), `LabelsClasses.py` (label-parser; may
  host `FrameSource`/TypedDicts or place them in the sequence module), `DataloaderIndex.py`
  (`collate_fn` passthrough), `AugmentationsManager.py` (sequenced augs), `.experimental.py`
  (retire/replace prototypes), `__init__.py` (`__all__` plus lazy map registration), new
  `esa_geometry.py`, new `SequenceDatasetClasses.py` (FrameSource, SequenceRecord/ScanSequenceRecords,
  SequenceDataset, SequenceCollate, IterateTBPTT, TypedDicts).
- Reference (read-only): `event-based-centroiding/python/event_based_centroiding/dataset/utils/{dataset.py,grouped_dataset.py,collate.py}`.
- Tests: `tests/datasets/test_DatasetClasses.py` (extend `test_load_starnav_collections`, now in
  `pyTorchAutoForge/datasets/.experimental.py`, and add OPERATIVE plus ESA cases), new `tests/datasets/test_SequenceDatasetClasses.py`. New
  `examples/example_ESADatasetLoader.py` and `examples/example_SequenceLoader.py` (runnable,
  print output).
- MATLAB: `DatasetGeneratorLib/matlab/dataset_packaging/{SImageMetadataFormatESA.m, SImagesDatasetFormatESA.m, SSequencesCloud*.m, test_*.m}`.

## Verification

- [ ] `conda run -n autoforge python -m pytest tests/datasets/test_DatasetClasses.py -q`:
      existing generic-loader tests stay green (backward compatible).
- [ ] Synthetic (CI-safe) unit tests: `SequenceCollate` padding plus `valid`/`sequence_length` on
      mixed-T batches; `IterateTBPTT` chunk shapes, `reset_flags_` correctness, and that
      concatenating chunks reconstructs the input. `ParseLabelsFromDict` with a dotted-path map and
      with a callable. `ProjectObjectCentroid` numeric round-trip.
- [ ] Real-data tests (skipif `DATASETS` unset, marked `slow`): StarNav `MOON15_036_090` via the
      ESA loader (raw scene fields plus image shape; derived centroid in image bounds when
      `derive_labels=True`); OPERATIVE `DatasetCloseEncounters` via the generic loader plus the
      OPERATIVE schema (label vector size matches datakeys; centroid close to `bodyCenter`);
      one `Dataset_ScatteredSequences_Itokawa_50seqs_ID0/sequence_NNNNNN` via `SequenceDataset`
      (`frames` shape `(T, C, H, W)`, `labels` `(T, L)`, monotonic `times`); batch via
      `DataLoader(collate_fn=SequenceCollate)` with mixed T to assert padding plus
      `sequence_length`.
- [ ] Examples run: `examples/example_ESADatasetLoader.py` (one StarNav and one OPERATIVE sample),
      `examples/example_SequenceLoader.py` (one sequence sample: shapes plus one frame, and a tiny
      `IterateTBPTT` walkthrough printing chunk shapes and reset flags).
- [ ] `conda run -n autoforge flake8 pyTorchAutoForge` and `mypy`.
- [ ] MATLAB: run `test_SImageMetadataFormatESA` / `test_SImagesDatasetFormatESA` round-trip tests.

## Open and deferred

- Derived labels start minimal (centroid, range, phase); projected-conic and apparent-size later.
- DGL python reader vs importing PTAF: recommend reuse PTAF; confirm during implementation.
- Deferred to later iterations: per-sample disk caching, fixed-length-clip sampler,
  stateful/continuous batch sampler, multi-object labels, per-frame pose interpolation for legacy
  sequences, and the trainer refactor to consume `SequenceBatch` end-to-end.
- Naming inconsistency in the repo (`Parse_ptaf_datakeys` Capital_snake vs PascalCase elsewhere):
  flag to user; new code uses PascalCase.
