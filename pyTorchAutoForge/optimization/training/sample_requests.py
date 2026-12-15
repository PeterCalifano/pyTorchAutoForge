"""Replay finite sources from sample descriptors supplied by the caller.

A ``RequestSource`` asks a caller function, such as a renderer, for one sample per
``SampleRequest``. It keeps a bounded queue of samples that were delivered but not yet
committed. Its checkpoint state holds the request descriptors and counters, never the
generated samples.
"""

from __future__ import annotations

import copy
import hashlib
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar, runtime_checkable

from ._detail.argument_checks import read_counter, require_bools, require_positive_ints
from .epoch_info import EpochInfo

SampleT = TypeVar("SampleT")

# Version of the RequestSource state layout and of its replay protocol. Version 3 replaced
# the replay capability enum with the deterministic flag.
_STATE_VERSION = 3


@dataclass(frozen=True)
class SampleRequest:
    """Stable identity of one generated sample, independent of the sample layout.

    Attributes:
        split: Data split, for example ``"train"``.
        source_id: Name of the source.
        index: Position of the sample in the source.
        seed: Seed for the provider, derived from the source seed and the identity.
        epoch_id: Version of the epoch policy in force for this request.

    Example:
        >>> SampleRequest("train", "asteroids-v1", 0, 42).sample_id
        'train:asteroids-v1:0'
    """

    split: str
    source_id: str
    index: int
    seed: int
    epoch_id: str = "default"

    @property
    def sample_id(self) -> str:
        """Return the stable identity ``split:source_id:index``."""
        return f"{self.split}:{self.source_id}:{self.index}"


@runtime_checkable
class Stateful(Protocol):
    """Save component state as tensors and plain Python values."""

    def state_dict(self) -> Mapping[str, object]:
        """Return the state needed to rebuild the component, without generated images.

        Returns:
            The component state.
        """
        ...

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore the state, or reject a state that does not fit this component.

        Args:
            state: State returned by ``state_dict``.
        """
        ...


@runtime_checkable
class ExactReplaySource(Protocol):
    """Describe how a source replays data after a completed epoch.

    Implementing this protocol is the caller's statement that the source meets the
    documented replay guarantees. The library does not check arbitrary providers or
    transforms. A wrapper around a ``Stateful`` source must forward both methods
    explicitly.

    Example:
        >>> source = RequestSource(lambda request: request.index, source_id="tiny", num_samples=1)
        >>> isinstance(source, ExactReplaySource)
        True
    """

    def replay_version(self) -> str:
        """Return a stable, versioned name of the replay mechanism.

        Returns:
            The replay version.
        """
        ...

    def validate_exact_replay_state(self, state: Mapping[str, object]) -> None:
        """Reject saved replay state that is not supported, without changing live state.

        Args:
            state: Saved source state.
        """
        ...


@runtime_checkable
class CommittableSource(Protocol):
    """Loader or source that is told when a batch has been consumed."""

    def commit_batch(self, batch: object) -> None:
        """Commit a consumed batch. A batch that was only prefetched is not consumed.

        Args:
            batch: The batch as it was delivered.
        """
        ...


class RequestSource(Generic[SampleT]):
    """Finite serial provider with a bounded FIFO queue of uncommitted samples.

    ``generate`` owns the renderer resources and returns the samples. Building the
    source starts no renderer and no CUDA context. A failed call to ``generate`` does not
    advance ``committed``. The caller closes the provider.

    Each request index is generated in order. A sample stays pending until
    ``commit_batch`` commits it. A new iterator generates the pending requests again.

    Args:
        generate: Function that returns the sample for one request.
        source_id: Name of the source, part of each request identity.
        num_samples: Number of samples in the first epoch. Must be at least 1.
        split: Data split, part of each request identity.
        seed: Base seed. Each request seed is derived from it.
        epoch_id: Epoch policy version used until ``set_epoch_info`` changes it.
        deterministic: The caller states that ``generate`` returns the same sample for the
            same request. Request IDs alone do not prove it. Exact epoch recovery needs it.
        max_uncommitted_batches: Most samples that may wait for their commit.
        max_uncommitted_bytes: Most bytes that may wait for their commit. ``None`` sets no
            byte limit.
        sample_size_bytes: Function that returns the size of one sample in bytes. Required
            with ``max_uncommitted_bytes``.

    Raises:
        ValueError: If the source ID, seed or policy is invalid, a budget is not a
            positive integer, or a byte limit has no size function.
        TypeError: If ``deterministic`` is not a Boolean.

    Example:
        >>> source = RequestSource(lambda request: request.index, source_id="tiny", num_samples=2)
        >>> samples = []
        >>> for sample in source:
        ...     samples.append(sample)
        ...     source.commit_batch(sample)
        >>> samples
        [0, 1]
    """

    def __init__(
        self,
        generate: Callable[[SampleRequest], SampleT],
        *,
        source_id: str,
        num_samples: int,
        split: str = "train",
        seed: int = 0,
        epoch_id: str = "default",
        deterministic: bool = False,
        max_uncommitted_batches: int = 1,
        max_uncommitted_bytes: int | None = None,
        sample_size_bytes: Callable[[SampleT], int] | None = None,
    ) -> None:
        """Bind a finite serial provider without generating any sample."""
        # Keep request identities consistent with the values restored from a checkpoint.
        require_bools(deterministic=deterministic)
        if type(seed) is not int:
            raise ValueError("A request seed must be an integer.")
        names = (source_id, split, epoch_id)
        if not all(isinstance(value, str) and value for value in names):
            raise ValueError("source_id, split and epoch_id require nonempty strings.")

        # A nonfinite bound could silently disable the FIFO memory limit.
        require_positive_ints(
            num_samples=num_samples, max_uncommitted_batches=max_uncommitted_batches
        )
        if max_uncommitted_bytes is not None:
            require_positive_ints(max_uncommitted_bytes=max_uncommitted_bytes)
            if sample_size_bytes is None:
                raise ValueError("A byte budget requires a sample_size_bytes callback.")

        # Limits on the samples that wait for their commit.
        self.max_uncommitted_batches = max_uncommitted_batches
        self.max_uncommitted_bytes = max_uncommitted_bytes
        self.sample_size_bytes = sample_size_bytes
        self._pending_bytes = 0

        # Request identity. num_samples grows with next_epoch; epoch_length is the last step.
        self.generate = generate
        self.source_id = source_id
        self.num_samples = num_samples
        self.epoch_length = num_samples
        self.split = split
        self.seed = seed
        self.epoch_id = epoch_id
        self.deterministic = deterministic

        # Counters, with committed <= delivered <= generated <= attempts at all times. committed
        # counts committed samples, attempts counts calls to generate, generated counts
        # calls that returned, and delivered counts samples handed to the consumer.
        self.committed = 0
        self.attempts = 0
        self.generated = 0
        self.delivered = 0

        # Delivered samples waiting for their commit, in request order, and requests
        # to generate again before new ones.
        self._iterating = False
        self._pending: deque[tuple[SampleRequest, SampleT, int]] = deque()
        self._retry_requests: deque[SampleRequest] = deque()

    def set_epoch_info(self, epoch_info: EpochInfo) -> None:
        """Mark future requests with a new policy version, between epochs only.

        Args:
            epoch_info: Policy of the next epoch.

        Raises:
            TypeError: If ``epoch_info`` is not an ``EpochInfo``.
            RuntimeError: If an iterator is active or requests are still pending.

        Example:
            >>> from .step_protocols import TrainingPhase
            >>> source = RequestSource(lambda request: request, source_id="s", num_samples=1)
            >>> source.set_epoch_info(EpochInfo("v2", TrainingPhase.TRAIN, "s", 0, 0, 0))
            >>> source.epoch_id
            'v2'
        """
        if not isinstance(epoch_info, EpochInfo):
            raise TypeError("set_epoch_info requires EpochInfo.")

        # A request already made keeps its version, so change it only between epochs.
        if self._iterating or self._pending or self._retry_requests:
            raise RuntimeError("Finish pending source requests before changing epoch policy.")
        self.epoch_id = epoch_info.epoch_id

    def _request(self, index: int, epoch_id: str) -> SampleRequest:
        """Build the request for ``index``.

        Args:
            index: Position of the sample in the source.
            epoch_id: Epoch identifier recorded in the request.

        Returns:
            The request. Its seed is the first 8 bytes of SHA-256 over the seed, split,
            source ID and index.
        """
        # Unlike hash(), SHA-256 gives the same seed in every process and every run, and
        # the seed does not depend on the epoch identifier.
        descriptor = f"{self.seed}:{self.split}:{self.source_id}:{index}"
        digest = hashlib.sha256(descriptor.encode()).digest()
        seed = int.from_bytes(digest[:8], "little")
        return SampleRequest(self.split, self.source_id, index, seed, epoch_id)

    def __iter__(self) -> Iterator[SampleT]:
        """Generate the remaining samples in order, holding at most the pending limit.

        A new iterator generates the uncommitted requests of the previous one again.

        Yields:
            The generated samples, in request order.

        Raises:
            RuntimeError: If another iterator is active, the pending limit is reached
                before a commit, or a retried request is out of order.
        """
        # One consumer at a time keeps the commit order equal to the delivery order.
        if self._iterating:
            raise RuntimeError("RequestSource supports one consumer, not concurrent iterators.")

        # Turn the samples left pending by an earlier iterator back into requests, ahead of
        # the older retries. Their samples are dropped and generated again.
        if self._pending:
            pending_requests = [entry[0] for entry in self._pending]
            self._retry_requests = deque(pending_requests + list(self._retry_requests))
            self._pending.clear()
            self._pending_bytes = 0

        self._iterating = True
        try:
            # The next index follows the committed and the pending samples.
            while self.committed + len(self._pending) < self.num_samples:
                if len(self._pending) >= self.max_uncommitted_batches:
                    raise RuntimeError(
                        "Pending batch limit reached before the update could commit."
                    )

                # Take a retried request first. It must have the index that comes next.
                index = self.committed + len(self._pending)
                if self._retry_requests:
                    request = self._retry_requests[0]
                else:
                    request = self._request(index, self.epoch_id)
                if request.index != index:
                    raise RuntimeError(
                        f"The next retried request has index {request.index}; expected {index}."
                    )

                # Count the attempt before the call and the acceptance after it, so a
                # failed call shows up only in attempts.
                self.attempts += 1
                sample = self.generate(request)
                self.generated += 1

                # Check the size against the byte limit before the sample enters the queue.
                size = self.sample_size_bytes(sample) if self.sample_size_bytes is not None else 0
                if not self._fits_byte_budget(size):
                    raise RuntimeError("Source pending byte budget exceeded.")

                # Queue the sample. A retried request leaves the retry queue only now, so a
                # failure above keeps it for the next iterator.
                self._pending.append((request, sample, size))
                self._pending_bytes += size
                if self._retry_requests:
                    self._retry_requests.popleft()
                self.delivered += 1
                yield sample
        finally:
            self._iterating = False

    def _fits_byte_budget(self, size: object) -> bool:
        """Tell whether a sample of ``size`` bytes can join the pending queue."""
        # A size that is not a nonnegative int would corrupt the pending byte total.
        if type(size) is not int or size < 0:
            return False
        if self.max_uncommitted_bytes is None:
            return True
        return self._pending_bytes + size <= self.max_uncommitted_bytes

    def __len__(self) -> int:
        """Return the number of samples not yet committed, without generating any."""
        return self.num_samples - self.committed

    def commit_batch(self, batch: object) -> None:
        """Commit the oldest delivered sample without serializing it.

        Args:
            batch: The sample object as it was delivered.

        Raises:
            RuntimeError: If no sample is pending.
            ValueError: If ``batch`` is not the oldest pending sample.
        """
        if not self._pending:
            raise RuntimeError("No pending sample to commit.")

        # Compare by identity, not equality: the consumer must return the delivered object,
        # in delivery order.
        request, pending, size = self._pending[0]
        if batch is not pending or request.index != self.committed:
            raise ValueError("commit_batch must receive the oldest delivered sample object.")

        # Release the sample and its bytes, and advance the committed counter.
        self._pending.popleft()
        self._pending_bytes -= size
        self.committed += 1

    def state_dict(self) -> Mapping[str, object]:
        """Return the request descriptors and the consumed progress, never the samples.

        Pending and retried requests are saved as descriptors, so a restored source
        generates them again.

        Returns:
            The source state, schema version ``_STATE_VERSION``.
        """
        # Save the pending requests before the retries, in the order they run again.
        requests = [entry[0] for entry in self._pending] + list(self._retry_requests)
        pending_requests = [
            {"index": request.index, "seed": request.seed, "epoch_id": request.epoch_id}
            for request in requests
        ]
        return {
            "source_schema": _STATE_VERSION,
            "source_id": self.source_id,
            "split": self.split,
            "seed": self.seed,
            "num_samples": self.num_samples,
            "committed": self.committed,
            "attempts": self.attempts,
            "epoch_length": self.epoch_length,
            "generated": self.generated,
            "delivered": self.delivered,
            "epoch_id": self.epoch_id,
            "deterministic": self.deterministic,
            "max_uncommitted_batches": self.max_uncommitted_batches,
            "max_uncommitted_bytes": self.max_uncommitted_bytes,
            "pending_requests": pending_requests,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore descriptors and counters into a compatible source, never sample buffers.

        Args:
            state: State returned by ``state_dict``.

        Raises:
            RuntimeError: If an iterator is active.
            ValueError: If the schema, a source setting, a counter or a pending
                descriptor does not match this source.
        """
        if self._iterating:
            raise RuntimeError("Close the active source iterator before restoring it.")

        # A state saved by another layout version cannot be replayed.
        if read_counter(state, "source_schema") != _STATE_VERSION:
            raise ValueError(
                "Unsupported source state schema; use matching source code for exact replay."
            )

        # Compare types too. False and zero compare equal but produce different seeds.
        settings = self.state_dict()
        for key in (
            "source_id",
            "split",
            "seed",
            "deterministic",
            "max_uncommitted_batches",
            "max_uncommitted_bytes",
        ):
            if key not in state:
                raise ValueError(f"Source setting differs at {key}.")
            same_type = type(settings[key]) is type(state[key])
            if not same_type or settings[key] != state[key]:
                raise ValueError(f"Source setting differs at {key}.")

        # Read the counters and check the order that iteration keeps between them.
        names = ("committed", "attempts", "num_samples", "epoch_length", "generated", "delivered")
        committed, attempts, num_samples, epoch_length, generated, delivered = (
            read_counter(state, name) for name in names
        )
        counters_ordered = 0 <= committed <= delivered <= generated <= attempts
        epoch_fits = 1 <= epoch_length <= num_samples
        committed_in_last_epoch = num_samples - epoch_length <= committed <= num_samples
        if not (counters_ordered and epoch_fits and committed_in_last_epoch):
            raise ValueError("Inconsistent source production counters or budget.")

        # The pending requests must fit the queue limit and must have been delivered.
        policy = state.get("epoch_id")
        pending = state.get("pending_requests", [])
        if not isinstance(policy, str) or not policy:
            raise ValueError("Invalid source policy or pending request descriptors.")
        if not isinstance(pending, list):
            raise ValueError("Invalid source policy or pending request descriptors.")
        too_many_pending = len(pending) > self.max_uncommitted_batches
        undelivered_pending = committed + len(pending) > delivered
        if too_many_pending or undelivered_pending:
            raise ValueError("Invalid source policy or pending request descriptors.")

        # Pending descriptors must continue from the cursor without gaps. Recompute each
        # seed from this source to check that the descriptor belongs to it. Each request
        # keeps its saved policy version.
        requests: deque[SampleRequest] = deque()
        for index, descriptor in enumerate(pending, start=committed):
            if not isinstance(descriptor, dict):
                raise ValueError("Pending descriptors must be contiguous and inside the budget.")
            if read_counter(descriptor, "index") != index or index >= num_samples:
                raise ValueError("Pending descriptors must be contiguous and inside the budget.")

            # A source cannot change epoch policy while requests await replay.
            expected = self._request(index, policy)
            same_policy = descriptor.get("epoch_id") == policy
            if not same_policy or read_counter(descriptor, "seed") != expected.seed:
                raise ValueError(
                    "A saved pending request has a different seed or epoch id than this "
                    "source would generate."
                )
            requests.append(expected)

        # Change the source only after every check passed. The saved pending requests
        # become retries, so the next iterator generates them again.
        self.committed = committed
        self.attempts = attempts
        self.num_samples = num_samples
        self.epoch_length = epoch_length
        self.generated = generated
        self.delivered = delivered
        self.epoch_id = policy
        self._pending.clear()
        self._pending_bytes = 0
        self._retry_requests = requests

    def validate_state_dict(self, state: Mapping[str, object]) -> None:
        """Check a saved state without changing this source or calling the provider.

        Args:
            state: State returned by ``state_dict``.

        Raises:
            RuntimeError: If an iterator is active.
            ValueError: If the state does not match this source.
        """
        # Load into a shallow copy. The copy shares the queues with this source, and
        # load_state_dict clears them in place, so give the copy its own empty queues.
        candidate = copy.copy(self)
        candidate._pending = deque()
        candidate._retry_requests = deque()
        candidate.load_state_dict(state)

    def replay_version(self) -> str:
        """Return the name of the request-source replay protocol and its determinism.

        Returns:
            ``"ptaf.request-source.v3:deterministic"`` or
            ``"ptaf.request-source.v3:nondeterministic"``.
        """
        kind = "deterministic" if self.deterministic else "nondeterministic"
        return f"ptaf.request-source.v{_STATE_VERSION}:{kind}"

    def validate_exact_replay_state(self, state: Mapping[str, object]) -> None:
        """Check that a saved state supports exact replay, without generating samples.

        Args:
            state: Saved source state.

        Raises:
            ValueError: If the state does not match this source, the source is not
                deterministic, or the saved epoch still had pending requests.
        """
        self.validate_state_dict(state)

        # Exact replay needs the same samples again and a clean epoch boundary.
        if not self.deterministic or state.get("pending_requests"):
            raise ValueError(
                "EXACT_EPOCH needs a deterministic source and no uncommitted requests."
            )

    def next_epoch(self, epoch_length: int | None = None) -> None:
        """Extend a finished budget. New requests continue the index, so none repeats.

        Args:
            epoch_length: Number of samples to add. ``None`` repeats the last increment.

        Raises:
            RuntimeError: If an iterator is active or the current budget is not finished.
            ValueError: If the increment is not positive.
        """
        if self._iterating or self.committed != self.num_samples:
            raise RuntimeError("Finish the current source budget before extending it.")

        # Add the increment after the committed samples, so that indices never repeat.
        increment = epoch_length if epoch_length is not None else self.epoch_length
        require_positive_ints(epoch_length=increment)
        self.num_samples += increment
        self.epoch_length = increment
