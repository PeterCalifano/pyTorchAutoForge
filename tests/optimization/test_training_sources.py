"""Test request sources, loader state and epoch-policy delivery.

The tests cover the FIFO request source with its budgets and pending limits, the checks
that LoaderState runs on the loader settings and callbacks, the delivery of an epoch policy
to a receiver, and move_data_to_device on container subclasses.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from typing import cast

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    EngineConfig,
    LoaderConfig,
    LoaderState,
    RequestSource,
    SampleRequest,
    StepResult,
    TrainingEngine,
    build_loader,
    move_data_to_device,
)
from tests.training_helpers import EpochInfoDataset, SquareStep, WindowStep

pytestmark = pytest.mark.integration


def _collate(batch, *, shift):
    """Stack the first item of each sample and add shift."""
    return torch.stack([item[0] for item in batch]) + shift


def _worker_init(worker, *, offset):
    """Seed each worker with its index plus offset."""
    torch.manual_seed(worker + offset)


@dataclass(frozen=True)
class _Collate:
    """Callable form of _collate with a fixed shift."""

    shift: int

    def __call__(self, batch):
        return _collate(batch, shift=self.shift)


@dataclass(frozen=True)
class _WorkerInit:
    """Callable form of _worker_init with a fixed offset."""

    offset: int

    def __call__(self, worker):
        _worker_init(worker, offset=self.offset)


@pytest.mark.parametrize("kind", ["collate", "worker"])
@pytest.mark.parametrize("form", ["partial", "callable"])
def test_loader_state_rejects_changed_callback_configuration(kind, form):
    def state(setting):
        """Return a LoaderState whose collate or worker callback is bound to setting."""
        collate = partial(_collate, shift=setting) if form == "partial" else _Collate(setting)
        worker = (
            partial(_worker_init, offset=setting) if form == "partial" else _WorkerInit(setting)
        )
        loader = DataLoader(
            TensorDataset(torch.ones(4, 1)),
            batch_size=2,
            generator=torch.Generator().manual_seed(74),
            collate_fn=collate if kind == "collate" else None,
            worker_init_fn=worker if kind == "worker" else None,
        )
        return LoaderState(loader, data_version="loader-callback-v1")

    # The same callback setting loads; a different setting changes the loader
    # configuration, so the load fails.
    saved = state(1).state_dict()
    state(1).load_state_dict(saved)
    with pytest.raises(ValueError, match="differs from the checkpoint"):
        state(2).load_state_dict(saved)


@pytest.mark.parametrize("strategy", ["retain_graphs", "backward_per_microbatch"])
def test_fifo_online_accumulation_and_extended_budget_request_resume(strategy):
    # The source records each request and returns a 1x1 batch with the value index + 1.
    requests = []

    def generate(request):
        requests.append(request)
        return torch.tensor([[float(request.index + 1)]])

    source = RequestSource(generate, source_id="fifo", num_samples=4, max_uncommitted_batches=2)
    model = nn.Linear(1, 1)
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.01),
        SquareStep(),
        EngineConfig(gradient_accumulation_steps=2, accumulation_strategy=AccumulationStrategy(strategy)),
    )
    # 3 batches with 2 batches per update give one full update and one tail update.
    result = engine.train_epoch(source, max_batches=3)

    assert result.optimizer_steps == 2
    assert source.committed == 3
    assert [request.index for request in requests] == [0, 1, 2]

    # The next epoch uses the last request of the budget of 4. Then extend the budget by 3
    # to 7 and save the source state.
    engine.train_epoch(source)
    source.epoch_id = "later-policy"
    source.next_epoch(3)
    state = source.state_dict()
    json.dumps(state)  # Generated tensors are absent from serialized replay state.
    restored = RequestSource(generate, source_id="fifo", num_samples=4, max_uncommitted_batches=2)
    restored.load_state_dict(state)

    assert restored.committed == 4
    assert restored.num_samples == 7
    assert restored.epoch_id == "later-policy"

    # The restored source requests only the 3 new indices 4, 5 and 6.
    for sample in restored:
        restored.commit_batch(sample)
    assert [request.index for request in requests] == list(range(7))


def test_fifo_whole_objective_windows_and_pending_byte_budget():
    class Pair:
        """Pair two batches in one window and minimize the squared output difference."""

        def step(self, model, batch, state=None):
            return StepResult(outputs=model(batch))

        def reduce_window(self, results):
            return StepResult(objective=(results[0].outputs - results[1].outputs).square().mean())

    source = RequestSource(
        lambda request: torch.full((1, 1), float(request.index)),
        source_id="paired",
        num_samples=4,
        max_uncommitted_batches=2,
    )
    # 4 batches in windows of 2 batches give 2 updates.
    model = nn.Linear(1, 1)
    result = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.01),
        Pair(),
        EngineConfig(window_batches=2),
    ).train_epoch(source)
    assert result.optimizer_steps == 2
    assert source.committed == 4

    # One float32 sample of 2 elements has 8 bytes, more than the 4-byte pending limit.
    oversized = RequestSource(
        lambda request: torch.ones(2),
        source_id="bytes",
        num_samples=1,
        max_uncommitted_bytes=4,
        sample_size_bytes=lambda tensor: tensor.numel() * tensor.element_size(),
    )
    with pytest.raises(RuntimeError, match="byte budget"):
        next(iter(oversized))

    assert oversized.committed == 0


def test_exhausted_source_cannot_silently_complete_another_epoch():
    source = RequestSource(lambda request: torch.ones(1, 1), source_id="empty", num_samples=1)
    model = nn.Linear(1, 1)
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), SquareStep())
    # The first epoch uses the budget of 1. The second epoch gets no batch and fails.
    engine.train_epoch(source)
    with pytest.raises(ValueError, match="Empty phases"):
        engine.train_epoch(source)
    assert engine.epoch == 1

    # An empty epoch is allowed only when the configuration asks for it.
    explicit = TrainingEngine(
        model, engine.optimizer, SquareStep(), EngineConfig(allow_empty_phase=True)
    )
    assert explicit.train_epoch([]).batches == 0


def test_request_source_state_rejects_boolean_cursor():
    source = RequestSource(lambda request: torch.ones(1, 1), source_id="flag", num_samples=2)
    state = dict(source.state_dict())

    # Reject a Boolean even when it compares equal to a valid integer cursor.
    state["committed"] = False
    restored = RequestSource(lambda request: torch.ones(1, 1), source_id="flag", num_samples=2)
    with pytest.raises(ValueError, match="Invalid source counter committed"):
        restored.load_state_dict(state)


def test_finite_source_and_loader_limits_require_integer_counts() -> None:
    """Reject limits that would let a finite source run indefinitely."""

    def generate(request: SampleRequest) -> int:
        return request.index

    # Pass invalid external settings through the typed API without converting to int.
    with pytest.raises(ValueError, match="num_samples"):
        RequestSource(generate, source_id="finite", num_samples=True)
    with pytest.raises(ValueError, match="max_uncommitted_batches"):
        RequestSource(
            generate,
            source_id="finite",
            num_samples=2,
            max_uncommitted_batches=cast(int, float("nan")),
        )
    with pytest.raises(ValueError, match="max_uncommitted_bytes"):
        RequestSource(
            generate,
            source_id="finite",
            num_samples=2,
            max_uncommitted_bytes=cast(int, float("inf")),
            sample_size_bytes=lambda sample: 1,
        )
    with pytest.raises(ValueError, match="prefetch_factor"):
        build_loader(TensorDataset(torch.ones(1)), LoaderConfig(prefetch_factor=cast(int, 0.5)))

    # Extending the same source must obey the same limits as creating it.
    source = RequestSource(generate, source_id="finite", num_samples=1)
    for sample in source:
        source.commit_batch(sample)
    with pytest.raises(ValueError, match="epoch_length"):
        source.next_epoch(cast(int, 1.5))
    assert source.committed == source.num_samples == 1


def test_pending_request_requires_an_integer_index_and_a_prior_delivery() -> None:
    """Restore a pending sample only from a consistent request record."""
    # Exhaust a one-request source without committing its sample.
    source = RequestSource(lambda request: request.index, source_id="retry", num_samples=1)
    assert list(source) == [0]
    saved = dict(source.state_dict())
    pending_requests = saved["pending_requests"]
    assert isinstance(pending_requests, list)
    pending = pending_requests[0]

    # Boolean False must not identify request zero or make a zero seed appear valid.
    for change, message in (
        ({"pending_requests": [{**pending, "index": False}]}, "counter index"),
        ({"pending_requests": [{**pending, "epoch_id": "other"}]}, "different seed or epoch id"),
        ({"seed": False}, "differs at seed"),
        ({"max_uncommitted_batches": True}, "differs at max_uncommitted_batches"),
        ({"delivered": 0}, "pending request descriptors"),
    ):
        with pytest.raises(ValueError, match=message):
            source.load_state_dict({**saved, **change})
    # A missing optional limit is a malformed state even when the limit is None.
    with pytest.raises(ValueError, match="differs at max_uncommitted_bytes"):
        source.load_state_dict({k: v for k, v in saved.items() if k != "max_uncommitted_bytes"})
    assert source.state_dict() == saved


def test_loader_prefetch_and_start_method_are_checked_without_starting_workers():
    class UnavailableLoader(DataLoader):
        def __iter__(self):
            pytest.fail("Checking loader state must not start a worker")

    loader = UnavailableLoader(
        TensorDataset(torch.ones(8, 1)),
        batch_size=2,
        num_workers=2,
        prefetch_factor=2,
        multiprocessing_context="spawn",
        generator=torch.Generator().manual_seed(7),
    )
    registered = LoaderState(loader, data_version="loader-options-v1")
    saved = registered.state_dict()

    assert saved["prefetch_factor"] == 2
    assert saved["multiprocessing_context"] == "spawn"

    # Change one setting at a time; each change must fail the check.
    loader.prefetch_factor = 3
    with pytest.raises(ValueError, match="'prefetch_factor' differs"):
        registered.validate_state_dict(saved)
    loader.prefetch_factor = 2
    loader.multiprocessing_context = "fork"
    with pytest.raises(ValueError, match="'multiprocessing_context' differs"):
        registered.validate_state_dict(saved)


def test_collate_receiver_must_exclude_runtime_policy_from_identity():
    # The collate function receives a policy but has no identity_payload, so the loader
    # identity could include the runtime policy.
    class Unversioned:
        def set_epoch_info(self, epoch_info):
            self.policy = epoch_info

        def __call__(self, samples):
            return samples

    loader = DataLoader(EpochInfoDataset(), collate_fn=Unversioned(), generator=torch.Generator())
    with pytest.raises(ValueError, match="identity_payload"):
        LoaderState(loader, data_version="missing-policy-identity")


def test_tensor_tree_preserves_opaque_container_subclasses():
    class ListWithMetadata(list):
        pass

    mapping = defaultdict(list, {"data": torch.ones(1)})
    sequence = ListWithMetadata([torch.ones(1)])
    sequence.description = "keep"

    moved = move_data_to_device({"mapping": mapping, "sequence": sequence}, "cpu")

    # The defaultdict keeps its type and factory. The list subclass is opaque, so the same
    # object comes back with its attribute.
    assert isinstance(moved["mapping"], defaultdict)
    assert moved["mapping"].default_factory is list
    torch.testing.assert_close(moved["mapping"]["data"], mapping["data"])
    assert moved["sequence"] is sequence
    assert moved["sequence"].description == "keep"


def test_accumulation_tail_and_dropped_domain_commit_fifo_source():
    # Batch i has i + 1 rows, so the 5 batches have 1 to 5 rows.
    source = RequestSource(
        lambda request: torch.ones(request.index + 1, 1),
        source_id="tail",
        num_samples=5,
        max_uncommitted_batches=6,
    )
    model = nn.Linear(1, 1, bias=False)
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.1),
        WindowStep(),
        EngineConfig(window_batches=2, gradient_accumulation_steps=3),
    )
    result = engine.train_epoch(source)

    # Windows of 2 batches give (1, 2) and (3, 4). Batch 5 cannot fill a window, so its
    # rows are dropped but its request is still committed. The mass is 1 + 2 + 3 + 4 = 10,
    # and the 2 windows form one tail update of the 3 that accumulation asks for.
    assert source.committed == 5
    assert result.term_totals["mse"][1] == 10
    assert result.optimizer_steps == 1
