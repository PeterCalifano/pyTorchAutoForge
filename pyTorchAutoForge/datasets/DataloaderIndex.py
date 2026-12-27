"""Group supplied data loaders or split a map-style dataset reproducibly."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sized
from fractions import Fraction

import torch
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
    random_split,
)


class DataloaderIndex:
    """Hold the training, validation and optional test loaders of one run.

    Attributes:
        train_loader: Loader used for parameter updates.
        val_loader: Loader used for model selection.
        test_loader: Held-out loader when supplied or requested in a three-way split.
    """

    def __init__(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        split_ratio: float | tuple[float, float, float] = 0.8,
        split_seed: int = 42,
        test_loader: DataLoader | None = None,
    ) -> None:
        """Keep explicit loaders intact or build subsets with the training loader's settings.

        Args:
            train_loader: Training loader or source of the dataset to split.
            val_loader: Validation loader. Supply it to keep custom sampling or batching.
            split_ratio: Training fraction or fractions for training, validation and test.
                Round training and test sizes down and assign the remainder to validation.
            split_seed: Seed for the random split, independent of training shuffles.
            test_loader: Optional test loader outside the split.

        Raises:
            TypeError: If a loader or split argument has the wrong type.
            ValueError: If the split cannot preserve the caller's sampling rules.
        """
        # Keep caller-supplied loaders and their samplers, generators and collation intact.
        if not isinstance(train_loader, DataLoader):
            raise TypeError("train_loader must be a torch.utils.data.DataLoader.")
        for name_, loader_ in (("val_loader", val_loader), ("test_loader", test_loader)):
            if loader_ is not None and not isinstance(loader_, DataLoader):
                raise TypeError(f"{name_} must be a torch.utils.data.DataLoader.")
        self.test_loader = test_loader
        if val_loader is not None:
            self.train_loader = train_loader
            self.val_loader = val_loader
            return

        # Require a reproducible seed only when this call actually splits the data.
        if type(split_seed) is not int:
            raise TypeError("split_seed must be an integer.")

        # A sampler over the original indices cannot be applied to a shorter Subset.
        dataset_ = train_loader.dataset
        if isinstance(dataset_, IterableDataset) or not isinstance(dataset_, Sized):
            raise ValueError("Automatic splitting needs a map-style dataset with a length.")
        sampler_ = train_loader.sampler
        shuffle_ = isinstance(sampler_, RandomSampler)
        if (
            train_loader.batch_size is None
            or type(train_loader.batch_sampler) is not BatchSampler
            or type(sampler_) not in (SequentialSampler, RandomSampler)
            or (isinstance(sampler_, RandomSampler) and (
                sampler_.replacement or sampler_.num_samples != len(dataset_)
                or sampler_.generator is not train_loader.generator
            ))
        ):
            raise ValueError("Supply val_loader for a custom sampler or batch sampler.")

        # Treat training and test as fixed shares. Validation receives every leftover row.
        fractions_: tuple[float, ...]
        if isinstance(split_ratio, tuple):
            if len(split_ratio) != 3 or test_loader is not None:
                raise ValueError("Use three split fractions without a separate test_loader.")
            fractions_ = split_ratio
        else:
            fractions_ = (split_ratio,)
        three_way_ = len(fractions_) == 3
        if any(type(value_) not in (int, float) for value_ in fractions_):
            raise TypeError("Split fractions must be numbers.")
        if not all(0 <= value_ <= 1 for value_ in fractions_):
            raise ValueError("Split fractions must be in [0, 1].")
        test_fraction_ = fractions_[2] if three_way_ else 0
        if fractions_[0] + test_fraction_ > 1:
            raise ValueError("Training and test fractions exceed the dataset size.")
        if three_way_ and not math.isclose(sum(fractions_), 1.0):
            warnings.warn(
                "Split fractions do not sum to one. Validation takes the remainder.",
                UserWarning, stacklevel=2,
            )

        # Floor the decimal fraction supplied by the caller. Binary 0.29 times 100
        # can otherwise round just below 29 and put an extra row in validation.
        count_ = len(dataset_)
        training_ = math.floor(count_ * Fraction(str(fractions_[0])))
        test_ = math.floor(count_ * Fraction(str(test_fraction_)))
        sizes_ = [training_, count_ - training_ - test_]
        if three_way_:
            sizes_.append(test_)
        subsets_ = random_split(
            dataset_, sizes_, generator=torch.Generator().manual_seed(split_seed),
        )

        # Reuse the trainer's loader construction and keep validation independent of
        # the training RNG. Evaluate every sample, including the final partial batch.
        from pyTorchAutoForge.optimization.training import LoaderConfig, build_loader

        loaders_ = []
        for index_, subset_ in enumerate(subsets_):
            config_ = LoaderConfig(
                batch_size=train_loader.batch_size,
                num_workers=train_loader.num_workers,
                shuffle=index_ == 0 and shuffle_ and training_ > 0,
                drop_last=index_ == 0 and train_loader.drop_last,
                pin_memory=train_loader.pin_memory,
                persistent_workers=train_loader.persistent_workers,
                # With no worker processes PyTorch records no prefetch factor.
                prefetch_factor=train_loader.prefetch_factor or 2,
            )
            generator_ = train_loader.generator if index_ == 0 else torch.Generator().manual_seed(split_seed)
            loaders_.append(build_loader(
                subset_, config_, generator=generator_, collate_fn=train_loader.collate_fn,
                worker_init_fn=train_loader.worker_init_fn,
                multiprocessing_context=train_loader.multiprocessing_context,
            ))
        self.train_loader, self.val_loader = loaders_[:2]
        if len(loaders_) == 3:
            self.test_loader = loaders_[2]

    def getTrainLoader(self) -> DataLoader:
        """Return the training loader."""
        return self.train_loader

    def getValidationLoader(self) -> DataLoader:
        """Return the validation loader."""
        return self.val_loader
