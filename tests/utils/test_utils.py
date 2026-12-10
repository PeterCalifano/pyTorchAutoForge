from pathlib import Path

import numpy as np
import pytest
import torch

from pyTorchAutoForge.utils import Align_batch_dim, PTAF_training_parser, json2numpy


def test_align_batch_dim_moves_the_batch_axis_to_the_front() -> None:
    images_ = torch.zeros(4, 3, 8, 8)

    # Labels with the batch of 4 samples in their second axis come back transposed
    labels_ = torch.arange(8.0).reshape(2, 4)
    assert torch.equal(Align_batch_dim(images_, labels_), labels_.T)

    # Labels with the batch axis first stay as they are
    assert torch.equal(Align_batch_dim(images_, labels_.T), labels_.T)


def test_json2numpy_parses_decimal_json_text_and_files(tmp_path: Path) -> None:
    # Check scalar and array JSON with decimal points from text and a file.
    convert_ = json2numpy()
    assert convert_("1.0") == {"data": 1.0}
    text_ = '{"position": [1.25, -2.5]}'
    file_ = tmp_path / "position.json"
    file_.write_text(text_)
    for source_ in (text_, file_):
        np.testing.assert_array_equal(convert_(source_)["position"], np.array([1.25, -2.5]))


@pytest.mark.parametrize(
    ("text", "expected"), [("TrUe", True), ("False", False), ("1", True), ("0", False),
                           ("YeS", True), ("NO", False)],
)
def test_training_parser_reads_config_path_and_boolean_options(text: str, expected: bool) -> None:
    # Put the config path first to verify parsing continues after it.
    args_ = PTAF_training_parser.parse_args([
        "--config_file", "training.yaml", "--num_epochs", "3",
        "--keep_best", text, "--save_sample_predictions", text,
    ])
    assert args_.config_file == "training.yaml"
    assert args_.num_epochs == 3
    assert args_.keep_best is expected
    assert args_.save_sample_predictions is expected
