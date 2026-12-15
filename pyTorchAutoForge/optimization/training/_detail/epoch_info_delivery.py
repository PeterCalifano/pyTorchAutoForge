"""Deliver the epoch policy to a loader before it starts producing data.

The stage runner calls ``deliver_epoch_info`` on each loader that a loader factory returns,
before it requests the first batch.
"""

from torch.utils.data import DataLoader

from pyTorchAutoForge.optimization.training.epoch_info import (
    EpochInfo,
    EpochInfoDelivery,
    EpochInfoListener,
)

from .argument_checks import require_enums


def _has_uncallable_receiver(target: object) -> bool:
    """Tell whether ``target`` has a ``set_epoch_info`` attribute that cannot be called."""
    if not hasattr(target, "set_epoch_info"):
        return False
    return not callable(getattr(target, "set_epoch_info", None))


def deliver_epoch_info(
    loader: object,
    epoch_info: EpochInfo,
    *,
    delivery: EpochInfoDelivery = EpochInfoDelivery.NONE,
) -> None:
    """Deliver an immutable policy version before the iterator and the workers start.

    Nonpersistent ``DataLoader`` workers copy the dataset and the collate function when
    their iterator starts, also with the spawn start method, so they see the policy set
    here. Persistent workers are not supported: they keep the copies made at their first
    start, and a change in the parent process does not reach them. A custom loader decides
    itself how its receiver passes the policy to other processes and to prefetched data.

    Args:
        loader: Loader of one epoch. It receives the policy if it implements
            ``EpochInfoListener``.
        epoch_info: Settings of the epoch.
        delivery: How the policy reaches the worker processes of a ``DataLoader``.

    Raises:
        TypeError: If ``epoch_info`` or ``delivery`` has the wrong type, or if a target has a
            ``set_epoch_info`` attribute that is not callable.
        ValueError: If a delivery other than ``NONE`` meets persistent workers, or if
            ``DATASET`` delivery finds no receiver.

    Example:
        >>> from pyTorchAutoForge.optimization.training import TrainingPhase
        >>> class Receiver:
        ...     def set_epoch_info(self, policy):
        ...         self.version = policy.epoch_id
        >>> receiver = Receiver()
        >>> deliver_epoch_info(receiver, EpochInfo("v1", TrainingPhase.TRAIN, "s", 0, 0, 0))
        >>> receiver.version
        'v1'
    """
    # Reject look-alike values, so that the identity checks on the enum below cannot fail
    # silently.
    if not isinstance(epoch_info, EpochInfo):
        raise TypeError("deliver_epoch_info requires EpochInfo.")
    require_enums(delivery=(delivery, EpochInfoDelivery))

    # The loader itself is always a target. The dataset and the collate function of a
    # DataLoader are the objects that its workers copy.
    targets: list[object] = [loader]
    if isinstance(loader, DataLoader):
        worker_targets = [loader.dataset, loader.collate_fn]
        receivers = [target for target in worker_targets if isinstance(target, EpochInfoListener)]

        # Check that the policy can reach the workers before anything receives it.
        if delivery is not EpochInfoDelivery.NONE:
            # Persistent workers never copy the dataset again, so a policy set now would
            # not reach them.
            if loader.num_workers and loader.persistent_workers:
                raise ValueError(
                    "Epoch policy delivery does not support persistent DataLoader workers; "
                    "recreate a nonpersistent loader or implement an explicit custom loader."
                )
            if delivery is EpochInfoDelivery.DATASET and not receivers:
                raise ValueError(
                    "Worker preprocessing needs an EpochInfoListener dataset/collate "
                    "before epoch policy changes."
                )

        # Only DATASET delivery sends the policy to the objects that the workers copy.
        if delivery is EpochInfoDelivery.DATASET:
            targets.extend(worker_targets)

    # A runtime-checkable Protocol only checks that the attribute exists. Check that every
    # set_epoch_info is callable before any target receives the policy. The set holds
    # the ids of the targets that already received it.
    seen: set[int] = set()
    if any(_has_uncallable_receiver(target) for target in targets):
        raise TypeError("Epoch policy receiver methods must be callable.")

    # Deliver at most once to each object, because one object can fill two roles, for
    # example a dataset that is also the collate function.
    for target in targets:
        if id(target) not in seen and isinstance(target, EpochInfoListener):
            target.set_epoch_info(epoch_info)
            seen.add(id(target))

    # DATASET delivery promises that some object received the policy.
    if delivery is EpochInfoDelivery.DATASET and not seen:
        raise ValueError("DATASET delivery requires an explicit loader/dataset/collate receiver.")
