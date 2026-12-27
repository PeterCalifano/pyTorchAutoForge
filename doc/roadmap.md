# Development roadmap

This page lists what is in place and the open work. The plans in `doc/developments/`
record earlier designs and research proposals. For the current trainer, see
[training and monitoring](training_monitoring.md) and
[training steps, stages and recovery](training_engine.md).

## In place

- One training loop serves the manager, stage plans and standalone evaluation.
  The tests cover full and truncated BPTT and restart at an epoch boundary.
  `example_ClassificationCIFAR10.py --pretrained` shows fine-tuning.
- Image transforms accept NumPy and tensor inputs, with optional masks and
  keypoints. The model filters and soft binarization use the same RGB weights.
  Rotation and translation have separate probabilities. `random_apply_photometric`
  keeps intensity, optics and sensor effects in order.
- Sphinx documentation with the PyData theme and generated API pages, published on GitHub Pages. The site has one
  build of `main` (`stable`), one of `develop` (`dev`) and one per tagged release, with a version switcher.
- Test markers `slow`, `gpu`, `visual`, `integration` and `export`. The first three run only with their opt-in
  flags (see [Testing](testing.md)).
- Coverage settings in `pyproject.toml`, and `pytest-cov` in the `test` extra.
- The TCP server test binds to a free local port, shuts the server down and checks that its thread stops.
- The tests of dataset sample selection build their datasets in temporary folders.

## Open work on tests

- Replace the tests that read local datasets through the `DATASETS` variable with datasets built in temporary
  folders, where possible. Keep the remaining tests on external data under the `slow` and `integration` markers.
- Add seeded edge-case tests for augmentation geometry and dataset selection.
- Separate the runnable examples from the pytest modules.
- Add tests for the modules in the test coverage list below.
- Pass markers and coverage options to the CI test job. It now runs `python -m pytest` without options.
- Remove `--maxfail=10` and `--disable-warnings` from the default pytest options in `pyproject.toml`.
- Build the wheel in CI, install it in a clean environment and run the tests on it. Add a job with the lowest and
  the highest supported dependency versions.
- Run the CI workflow also when `pyproject.toml` changes, and remove its unused `run-tests` input.
- The autouse fixture in `tests/conftest.py` deletes output folders in every session. Make this cleanup explicit.

### Test coverage

These modules have no tests yet, or only a few:

- `api/mlflow/mlflow_api.py`: only `StartMLflowUI` has a test.
- `api/tcp/tcp_socket_server.py` and `api/tcp/tcp_torchModel_eval.py`.
- `datasets/AugmentationsBaseClasses.py` and the modules in `datasets/noise_models/`.
- `hparams_optim/OptunaStudyAnalyzer.py`, especially the optional Plotly figures.
- `model_building/backbones/spatial_features_operators.py`.
- `optimization/lossFunctionsClasses.py`.
- `programs/profile_and_export_model.py`.
- `setup/BaseConfigClass.py` and `tensorboard/tensorboard_fcns.py`.
- `utils/LossLandscapeVisualizer.py`, `utils/context_management.py` and `utils/rename_images.py`.
- `extra/data_analysis_tools_module.py`.

## Open work on the code

These items are marked as TODO or not implemented in the code, or were found in code reviews.

### Datasets and augmentations

- `DataloaderIndex` should also accept datasets, not only data loaders.
- `AugmentationsManager` should support augmentations of image sequences.
- `SamplesSelectionCriteria.is_valid_img_lbl` and loading `ImagesLabelsCachedDataset` from file paths are not
  implemented.
- `SamplesSelectionCriteria` accepts negative minimum box sizes.
- `ImagesLabelsCachedDataset` changes the container it receives. It applies the transform to the image and to the
  label separately, so random paired transforms do not match.
- `FetchDatasetPaths` ignores `images_folder_name` and `labels_folder_name`. No code reads
  `binary_masks_folder_name`.
- `BaseLabelsContainer.from_dict` without YAML aliases sets missing fields to `None` instead of their defaults.
- `LabelsContainer.get_labels` fails for string keys.
- `TupledImagesLabelsCachedDataset` returns a tuple element instead of one sample. Fix or remove it.
- `LoadDatasetToMem` fails when every sample is rejected.
- The separate camera component prototypes in `FrameCameraErrorModels` are incomplete.
  `ImagesAugsModule` uses the working image pipeline. `RandomConvertTextureToShadingLaw` returns `None`.
- Add a batched generator of bounding-box labels from binary masks.

### Model building

- `ModelAutoBuilder.build()` is not implemented.
- `ResNetConfig` has no registered builder.
- `EfficientNetBackbone` ignores `remove_classifier`.
  `EfficientNetConfig` lists the variants b1 to b6, but only b0 works.
- `OnnxAdaptiveMaxPool2d` resizes the input when the sizes do not divide, unlike `nn.AdaptiveMaxPool2d`.
  Decide whether it should reject such sizes.

### Losses, evaluation and monitoring

- Compare several models on the same samples in one plot. `ModelEvaluator` currently reports
  one regressor at a time. Support for scikit-learn and XGBoost is also open.
- `GetOptunaStudy` and Optuna's history, importance and timeline plots are available.
  Decide which further study comparisons belong in PTAF.
- The run loggers print warnings with ANSI color codes. Use `warnings` or `logging` instead.
- `KillTensorboard` stops every TensorBoard process, not only the one it started.
- `Plot2DlossLandscape` does not restore the weights after an error, divides by zero norms and blocks on
  `plt.show()`.
- `Setup_matplotlib_backend` changes the backend after importing pyplot and forces Agg under tmux.
  `AutoForgeInit` ignores `logging_level`.
- `Project_PCA` discards the fitted scaler and PCA.
- `OptimizationHelperPySR` builds the PySR model, and so starts Julia, in its constructor. Consider building it in
  `optimize`.

### Utilities

- `torch_to_numpy` and `numpy_to_torch` fail for dtypes of the other library.
- `hdf5_to_json_yml` keeps HDF5 strings as bytes, so writing the JSON file fails.
- `ConfigArgumentParser` ignores CLI values when a YAML file is given and skips the required-argument checks. It
  should apply the defaults, then the file, then the CLI values.
- The `utils/rename_images.py` script does not sort the files, fails on an empty folder, adds a second dot to the
  names, does not create the output folder and does not check for name collisions.
- `GetDeviceMulti` and `Wait_for_gpu_memory` prompt on stdin and call `sys.exit` when NVML is missing. They should
  raise or return.
- `Wait_for_gpu_memory` waits without a timeout, and does nothing on Jetson.
- `GetDeviceMulti` returns a string or a `torch.device`, depending on the branch. `GetCudaAvailability` uses
  another keyword name on Jetson.

### Export, runtimes and serving

- The TCP server reads partial frames, trusts the message length and tensor shape sent by the client, has no
  timeout and accepts an unauthenticated shutdown message. Define a framed protocol with size limits first.
- Support an explicit choice of argument unpacking in `OnnxModelHandler`. It currently treats a tuple
  as one argument. Use `ModelExportBundle` for separate positional arguments.
- Pin or test the compatible versions of torch and onnxscript.
- `TensorrtRuntimeApi` shares one execution context between calls without a lock, and sets the CUDA device after
  it creates the engine and the context.
- `TRTengineExporter` enables INT8 without calibration data or a Q/DQ model.
- `CTorchModelWrapper.m` contains local paths of one machine.

### Packaging and documentation

- The wheel contains the `.deprecated` folders, `datasets/.experimental.py`, the `TODO` files of the package and
  `utils/test_fixtures`. Exclude them and check the wheel contents against a list.
- Move the remaining test functions in `api/tcp/tcpServerPy.py` to `tests/`.
- Declare h5py, OpenCV, psutil and onnx2pytorch as dependencies or extras. Move pytest and mypy from the core
  dependencies to the `test` extra.
- `environment.yml` pins an older torch than `pyproject.toml` and has an absolute `prefix`. Align it.
  `requirements.txt` is a full environment freeze. Replace it with constraints derived from `pyproject.toml`, or
  remove it.
- Mark each documented feature as stable or experimental, and list the CPU, CUDA, Jetson, ONNX and TensorRT
  support.
- Reduce the mypy errors module by module, starting with the trainer, the TCP server, the augmentation and dataset
  classes and the results plotter. Keep the count from growing in CI.
- Complete the docstrings of the older modules.
