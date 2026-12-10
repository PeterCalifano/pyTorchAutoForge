# Development roadmap

This page lists what the development setup already provides and the work that is still open. The open items were
last checked against the code on 2026-12-10. The design notes in `doc/developments/` hold the larger plans: the
training engine rework (with the open items of the legacy trainer), the research extensions of the engine, and the
ESA and image sequence loaders.

## In place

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
- `hparams_optim/optuna_auxiliary.py` and `hparams_optim/seedNewOptunaStudy.py`.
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
- `DataloaderIndex` drops the collate function, the sampler and other loader options when it splits a dataset. It
  also drops a given test loader.
- `ImageAugmentationsHelper` should accept NumPy inputs and batches without keypoints.
- `ImageAugmentationsHelper` and `build_kornia_augs` apply shifts with the rotation probability. A shift-only
  setting does nothing.
- `AugmentationsManager` should support augmentations of image sequences.
- `SamplesSelectionCriteria.is_valid_img_lbl` and loading `ImagesLabelsCachedDataset` from file paths are not
  implemented.
- `SamplesSelectionCriteria` accepts negative minimum box sizes.
- `ImagesLabelsCachedDataset` changes the container it receives. It applies the transform to the image and to the
  label separately, so random paired transforms do not match.
- `FetchDatasetPaths` ignores `images_folder_name` and `labels_folder_name`. No code reads
  `binary_masks_folder_name`.
- Image loading does not handle RGBA images.
- `BaseLabelsContainer.from_dict` without YAML aliases sets missing fields to `None` instead of their defaults.
- `LabelsContainer.get_labels` fails for string keys.
- `TupledImagesLabelsCachedDataset` returns a tuple element instead of one sample. Fix or remove it.
- `LoadDatasetToMem` fails when every sample is rejected.
- `NormalizeDataMatrix` returns NumPy arrays for tensor inputs in two of its modes.
- `RandomSoftBinarizeImage` turns RGB images into one channel. `RandomGaussianNoiseVariableSigma` returns float32
  for half-precision inputs.
- The camera error models in `FrameCameraErrorModels` cannot be built, and `RandomConvertTextureToShadingLaw`
  returns `None`. Finish or remove them.
- Add a batched generator of bounding-box labels from binary masks.

### Model building

- `AutoForgeModule.save()` and `load()`, `ModelAssembler.forward()` and `ModelAutoBuilder.build()` are not implemented.
- `ResNetConfig` has no registered builder.
- `MultiHeadAdapter` sets attributes before `nn.Module.__init__` runs. Fix or remove it.
- `DropoutEnsemblingNetworkWrapper` leaves the model in train mode after ensembling.
- `EfficientNetBackbone` leaves its added layers on the default device and ignores `remove_classifier`.
  `EfficientNetConfig` lists the variants b1 to b6, but only b0 works.
- `ScalerAdapter` does not store its config, uses the variance as the z-score scale and passes positional arguments
  to `MinMaxScaler`.
- `ImageMaskFilterAdapter` ignores the absolute threshold mask. Without a mask, it writes the filter outputs to the
  wrong channels.
- `ResizeCopyChannelsAdapter` cannot reduce the number of channels. It should reject channel counts it cannot
  produce.
- `ConvertToLuminance` uses the tensor rank as the channel count. `LaplacianOfGaussian` ignores `sigma` when Kornia
  is installed.
- `CustomAdaptiveMaxPool2d` resizes the input when the sizes do not divide. Document this or rename the class.
- The layer-norm and 1-D instance-norm options of the block factory normalize the wrong axes.
- `FullyConnectedBlocksStack` ignores `init_method`. `FullyConnectedResidualBlockStack` does not check that both
  skip index lists have the same length.
- `ModelMutator` drops the device, dtype and affine settings when it replaces BatchNorm layers, and rejects prime
  channel counts.

### Losses, evaluation and monitoring

- `CustomLossFcn` uses attributes it never sets. Make it an abstract base class for losses, or remove it.
- `ModelEvaluator` rebuilds the loader it receives and loses its sampler and collate function.
- With an augmentation module, `ModelEvaluator` scales the targets and the residuals twice.
- `ModelEvaluator` should also evaluate scikit-learn and XGBoost models.
- `ModelHparamsOptimizer` is a stub and `HyperParamOptimManager` is partial. Finish them with a default search
  space, or remove them.
- `MlflowRunLogger` logs through the global MLflow state, not through its own tracking URI.
- The run loggers drop 0-dim tensor metrics.
- `monitoring/run_loggers.py` imports MLflow and TensorBoard when it loads, so using one logger loads both.
- `CompositeRunLogger` stops at the first backend that raises. It should call every backend and report the
  failures.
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
  should apply the defaults, then the file, then the CLI values. Remove the unused `StopParsingAction`.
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
- `ModelHandlerONNx` passes a tuple input to the exporter as one argument. It should pass the items as separate
  model arguments.
- Pin or test the compatible versions of torch and onnxscript.
- `LoadModel` loads with `weights_only=False`, and the default save mode writes a full pickle. Load state dicts with
  `weights_only=True`, and require an explicit option for full pickles.
- `LoadModel` prompts on stdin and calls `sys.exit(0)` when keys are missing or unexpected. It should raise.
- `TensorrtRuntimeApi` shares one execution context between calls without a lock, and sets the CUDA device after
  it creates the engine and the context.
- `TRTengineExporter` enables INT8 without calibration data or a Q/DQ model.
- `TorchModelMATLABwrapper` fails with the default `loading_mode=None`, passes `loadAsTraced` to `LoadModel`, does
  not accept a model path, does not convert float32 arrays and returns error text instead of raising.
- `CTorchModelWrapper.m` contains local paths of one machine.
- The profile program imports `onnx2pytorch` when it loads, so `--help` fails without that package.

### Packaging and documentation

- The wheel contains the `.deprecated` folders, `datasets/.experimental.py`, the `TODO` files of the package,
  `utils/pytest_test.py`, `utils/test_fixtures` and `optimization/sessionConfig.yaml`. Exclude them and check the
  wheel contents against a list.
- Some library modules contain test functions, for example `api/tcp/tcpServerPy.py` and `api/mlflow/mlflow_api.py`.
  Move them to `tests/`.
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
