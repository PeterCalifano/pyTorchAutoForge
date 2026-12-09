import torch

from pyTorchAutoForge.utils import Align_batch_dim


def test_align_batch_dim_moves_the_batch_axis_to_the_front() -> None:
    images_ = torch.zeros(4, 3, 8, 8)

    # Labels with the batch of 4 samples in their second axis come back transposed
    labels_ = torch.arange(8.0).reshape(2, 4)
    assert torch.equal(Align_batch_dim(images_, labels_), labels_.T)

    # Labels with the batch axis first stay as they are
    assert torch.equal(Align_batch_dim(images_, labels_.T), labels_.T)
