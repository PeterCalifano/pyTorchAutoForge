"""Build bounded data loaders and move nested batches of tensors to a device.

``build_loader`` checks the loader limits before it creates a ``DataLoader``. It never
splits or copies the dataset. ``move_data_to_device`` moves every tensor in a nested batch
and keeps the container types and all values that are not tensors.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from multiprocessing.context import BaseContext
from typing import TypeVar, overload

import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler

from ._detail.argument_checks import require_bools, require_positive_ints
from ._detail.tensor_tree import map_tensors

SampleT = TypeVar("SampleT")
BatchT = TypeVar("BatchT")


class WorkerStartMethod(Enum):
    """Python start method for the loader worker processes.

    The value is the name that ``multiprocessing`` uses for the method.

    Attributes:
        SPAWN: Start each worker in a new interpreter.
        FORK: Copy the parent process. Not available on Windows.
        FORKSERVER: Fork each worker from a server process. Not available on Windows.

    Example:
        >>> WorkerStartMethod.SPAWN.value
        'spawn'
    """

    SPAWN = "spawn"
    FORK = "fork"
    FORKSERVER = "forkserver"


@dataclass(frozen=True)
class LoaderConfig:
    """Loader limits chosen by the caller.

    The loader does not split the dataset and does not load it into memory.

    Attributes:
        batch_size: Samples per batch. Must be at least 1.
        num_workers: Worker processes. 0 loads in the main process.
        shuffle: Reshuffle a map-style dataset at every epoch.
        drop_last: Drop the last batch when it is smaller than ``batch_size``.
        pin_memory: Copy batches to page-locked memory for faster transfer to the GPU.
        persistent_workers: Keep the workers alive between epochs. Needs workers.
        prefetch_factor: Batches loaded in advance by each worker. Used only with workers.

    Example:
        >>> LoaderConfig().num_workers
        0
    """

    batch_size: int = 1
    num_workers: int = 0
    shuffle: bool = False
    drop_last: bool = False
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int = 2


@overload
def build_loader(
    dataset: Dataset[SampleT],
    config: LoaderConfig | None = None,
    *,
    collate_fn: Callable[[list[SampleT]], BatchT],
    generator: torch.Generator | None = None,
    sampler: Sampler[int] | Iterable[int] | None = None,
    batch_sampler: Sampler[list[int]] | Iterable[list[int]] | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    multiprocessing_context: WorkerStartMethod | BaseContext | None = None,
) -> DataLoader[BatchT]: ...


@overload
def build_loader(
    dataset: Dataset[SampleT],
    config: LoaderConfig | None = None,
    *,
    collate_fn: None = None,
    generator: torch.Generator | None = None,
    sampler: Sampler[int] | Iterable[int] | None = None,
    batch_sampler: Sampler[list[int]] | Iterable[list[int]] | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    multiprocessing_context: WorkerStartMethod | BaseContext | None = None,
) -> DataLoader[SampleT]: ...


def build_loader(
    dataset: Dataset[SampleT],
    config: LoaderConfig | None = None,
    *,
    collate_fn: Callable[[list[SampleT]], BatchT] | None = None,
    generator: torch.Generator | None = None,
    sampler: Sampler[int] | Iterable[int] | None = None,
    batch_sampler: Sampler[list[int]] | Iterable[list[int]] | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    multiprocessing_context: WorkerStartMethod | BaseContext | None = None,
) -> DataLoader[SampleT] | DataLoader[BatchT]:
    """Build a ``DataLoader`` after checking the loader limits.

    The caller's ``collate_fn`` and the iteration rules of an ``IterableDataset`` are
    passed to PyTorch unchanged. With a ``collate_fn``, the loader yields the type that
    the function returns. Without one, the return type is the sample type, as in
    PyTorch. ``default_collate`` can change the container structure, so pass a typed
    ``collate_fn`` when the exact batch type matters.

    Args:
        dataset: Map-style or iterable dataset.
        config: Loader limits. ``None`` uses the defaults of ``LoaderConfig``.
        collate_fn: Function that merges a list of samples into a batch.
        generator: Random generator for shuffling and for the worker seeds.
        sampler: Order of the sample indices. Cannot be combined with shuffling.
        batch_sampler: Indices of each batch. It replaces ``batch_size``, ``shuffle``,
            ``drop_last`` and ``sampler``, so these must keep their defaults.
        worker_init_fn: Function called in each worker with the worker index.
        multiprocessing_context: Start method or context for the workers. Needs workers.

    Returns:
        The configured ``DataLoader``.

    Raises:
        TypeError: If ``multiprocessing_context`` is neither a ``WorkerStartMethod`` nor
            a ``BaseContext``.
        ValueError: If a limit is out of range, or two options conflict.

    Example:
        >>> from torch.utils.data import TensorDataset
        >>> len(build_loader(TensorDataset(torch.ones(2, 1))))
        2
    """
    # Use the default limits when the caller gives none.
    config = config or LoaderConfig()

    # Translate the start method to the name that DataLoader accepts. A context object
    # passes through unchanged.
    is_known_context = isinstance(multiprocessing_context, (WorkerStartMethod, BaseContext))
    if multiprocessing_context is not None and not is_known_context:
        raise TypeError("multiprocessing_context requires WorkerStartMethod or BaseContext.")
    context: str | BaseContext | None
    if isinstance(multiprocessing_context, WorkerStartMethod):
        context = multiprocessing_context.value
    else:
        context = multiprocessing_context

    # Check the limits and the worker options here, so that the errors name the option
    # at fault before PyTorch builds anything.
    require_positive_ints(batch_size=config.batch_size, prefetch_factor=config.prefetch_factor)
    require_bools(
        shuffle=config.shuffle,
        drop_last=config.drop_last,
        pin_memory=config.pin_memory,
        persistent_workers=config.persistent_workers,
    )

    # Zero workers is valid and loads in the main process. Options that need workers
    # are rejected without them.
    if type(config.num_workers) is not int or config.num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer.")
    if config.persistent_workers and config.num_workers == 0:
        raise ValueError("Persistent workers require num_workers > 0.")
    if multiprocessing_context is not None and config.num_workers == 0:
        raise ValueError("A multiprocessing context requires workers.")

    # Reject ordering options that conflict. An iterable dataset decides its own order
    # and its split across workers. A batch sampler decides the batch size, the order and
    # the last batch, so the other options must keep their defaults.
    if isinstance(dataset, IterableDataset) and config.shuffle:
        raise ValueError("Iterable sources own shuffling and sharding.")
    if sampler is not None and config.shuffle:
        raise ValueError("Caller sampler and shuffle are mutually exclusive.")
    changes_batching = (
        sampler is not None or config.shuffle or config.drop_last or config.batch_size != 1
    )
    if batch_sampler is not None and changes_batching:
        raise ValueError("A caller batch_sampler owns batching, shuffling and drop_last.")

    # PyTorch rejects a prefetch_factor without workers, so pass None in that case.
    prefetch_factor = config.prefetch_factor if config.num_workers else None
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=config.shuffle,
        drop_last=config.drop_last,
        pin_memory=config.pin_memory,
        persistent_workers=config.persistent_workers,
        prefetch_factor=prefetch_factor,
        collate_fn=collate_fn,
        generator=generator,
        sampler=sampler,
        batch_sampler=batch_sampler,
        worker_init_fn=worker_init_fn,
        multiprocessing_context=context,
    )


def move_data_to_device(value: object, device: torch.device | str) -> object:
    """Move every tensor in a nested value to a device and keep the dtypes.

    Mappings, named tuples, dataclasses, and plain lists and tuples are walked. Named
    tuples and dataclasses keep their type. A mapping is rebuilt with its own type when
    that type accepts the moved entries; otherwise it becomes a ``dict``. Subclasses of
    ``list`` and ``tuple`` other than named tuples, and all other values, are returned
    unchanged.

    Args:
        value: Tensor, container or any other value.
        device: Target device.

    Returns:
        A value with the same structure, with every tensor found on ``device``.

    Example:
        >>> result = move_data_to_device({"tokens": torch.tensor([1]), "id": "x"}, "cpu")
        >>> result["tokens"].dtype
        torch.int64
    """
    # Rebuild nested containers without changing metadata or tensor dtypes.
    return map_tensors(value, lambda tensor: tensor.to(device))
