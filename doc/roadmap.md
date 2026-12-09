# Development roadmap

This page lists what the development setup already provides and the work that is still open. The files `TODO` and
`TODO_TESTS.md` at the root of the repository hold the detailed lists.

## In place

- Sphinx documentation with the PyData theme and generated API pages, published on GitHub Pages. The site has one
  build of the current code (`stable`) and one per `v*` tag, with a version switcher.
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
- Add tests for the modules listed in `TODO_TESTS.md`.
- Pass markers and coverage options to the CI test job. It now runs `python -m pytest` without options.

## Open work on the code

These items are marked as TODO or not implemented in the code or in `TODO`:

- `DataloaderIndex` should also accept datasets, not only data loaders.
- `ImageAugmentationsHelper` should accept NumPy inputs and batches without keypoints.
- `AugmentationsManager` should support augmentations of image sequences.
- `SamplesSelectionCriteria.is_valid_img_lbl` and loading `ImagesLabelsCachedDataset` from file paths are not
  implemented.
- `AutoForgeModule.save()` and `load()`, `ModelAssembler.forward()` and `ModelAutoBuilder.build()` are not implemented.
- `ResNetConfig` has no registered builder.
- The training scripts need a working argument parser (see `PTAF_training_parser` in [Utilities](utilities.md)).
