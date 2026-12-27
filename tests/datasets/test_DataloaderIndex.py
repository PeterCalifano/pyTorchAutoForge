"""Exercise ordinary PyTorch loaders through the public dataset split API."""

import pytest
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler, TensorDataset

from pyTorchAutoForge.datasets import DataloaderIndex


def _Collate_ids(samples: list[tuple[torch.Tensor]]) -> list[int]:
    """Mark each sample so a lost collate function changes the result."""
    return [int(sample_[0]) + 10 for sample_ in samples]


def test_split_keeps_all_ten_ids_and_the_collate_function() -> None:
    """Leave the remainder for validation and reproduce each partition from its seed."""
    dataset_ = TensorDataset(torch.arange(10))
    loader_ = DataLoader(dataset_, batch_size=3, shuffle=False, collate_fn=_Collate_ids)
    for ratio_, counts_ in ((0.8, (8, 2)), ((0.6, 0.3, 0.1), (6, 3, 1))):
        runs_: list[list[list[int]]] = []
        for _ in range(2):
            index_ = DataloaderIndex(loader_, split_ratio=ratio_, split_seed=33)
            loaders_ = [index_.getTrainLoader(), index_.getValidationLoader()]
            if index_.test_loader is not None:
                loaders_.append(index_.test_loader)

            # Read the actual batches. Lost samples, repeated IDs and missing collation
            # all produce a different list of values.
            partitions_ = [[item_ for batch_ in part_ for item_ in batch_] for part_ in loaders_]
            assert tuple(map(len, partitions_)) == counts_
            assert sorted(sum(partitions_, [])) == [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
            runs_.append(partitions_)
        assert runs_[0] == runs_[1]


def test_split_keeps_whole_decimal_percentages_out_of_the_remainder() -> None:
    """Split one hundred samples into exactly 57, 14 and 29 rows."""
    source_ = DataLoader(TensorDataset(torch.arange(100)), batch_size=10)
    loaders_ = DataloaderIndex(source_, split_ratio=(0.57, 0.14, 0.29), split_seed=21)
    assert loaders_.test_loader is not None
    parts_ = (loaders_.train_loader, loaders_.val_loader, loaders_.test_loader)
    assert [sum(len(rows_) for (rows_,) in part_) for part_ in parts_] == [57, 14, 29]


def test_explicit_validation_preserves_a_custom_training_sampler() -> None:
    """Keep the caller's indices and reject a silent change to their sampling policy."""
    dataset_ = TensorDataset(torch.arange(5))
    loader_ = DataLoader(dataset_, batch_size=2, sampler=SubsetRandomSampler([1, 4]))
    validation_ = DataLoader(dataset_, batch_size=1, sampler=[3])
    index_ = DataloaderIndex(loader_, validation_)
    assert sorted(next(iter(index_.getTrainLoader()))[0].tolist()) == [1, 4]
    assert next(iter(index_.getValidationLoader()))[0].tolist() == [3]
    with pytest.raises(ValueError, match="sampler"):
        DataloaderIndex(loader_, split_ratio=0.8)
