"""Tests of the public names of the datasets package."""

import pyTorchAutoForge
from pyTorchAutoForge import datasets


def test_datasets_exports_are_available_from_top_level() -> None:
    for name in datasets.__all__:
        assert getattr(pyTorchAutoForge, name) is getattr(datasets, name), name


def test_vector_error_exports_match_their_subpackage() -> None:
    """Building a vector error model must need only names from the datasets package."""
    for name in datasets.vector_error_models.__all__:
        assert name in datasets.__all__, name
        assert getattr(datasets, name) is getattr(datasets.vector_error_models, name), name
