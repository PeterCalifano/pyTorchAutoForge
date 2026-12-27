"""Audit frozen model state, fine-tuning and epoch-boundary recovery.

``FrozenParameterCheck`` is a runner observer. At ``stage_started`` it fingerprints the
parameters and the protected normalization buffers of the current model. After each
``epoch_finished`` it checks three things: no frozen parameter changed, no protected
buffer changed, and an epoch with optimizer updates changed at least one trainable
parameter. Pass a ``record`` callback to add task labels or group statistics to the
saved rows.

Example:
    >>> import torch
    >>> model = torch.nn.Linear(2, 1)
    >>> model.weight.requires_grad_(False)  # doctest: +ELLIPSIS
    Parameter containing:
    ...
    >>> audit = FrozenParameterCheck(lambda: model)
    >>> audit.emit({"kind": "stage_started", "payload": {"stage_name": "head"}})
    >>> with torch.no_grad():
    ...     _ = model.bias.add_(1.0)
    >>> audit.emit({"kind": "epoch_finished", "payload": {"optimizer_steps": 1}})
    >>> audit.records[0]["changed_trainable_tensors"], audit.records[0]["changed_frozen_tensors"]
    (1, 0)
    >>> with torch.no_grad():
    ...     _ = model.weight.add_(1.0)  # a frozen tensor changes: the audit refuses
    >>> audit.emit({"kind": "epoch_finished", "payload": {"optimizer_steps": 2}})
    Traceback (most recent call last):
        ...
    RuntimeError: Frozen state changed: parameters=['weight'] buffers=[]
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from torch import nn

from ._detail import state_digests as _digests
from ._detail.recovery_comparison import (
    RecoveryOptions,
    TrainingInterruption,
    check_fine_tuning,
    compare_recovery,
    interrupt_at_epoch,
    training_state_digests,
)
from ._detail.state_digests import FrozenNormRule, state_digest
from .run_observers import RunStatus

# Keep checkpoint capture and tensor encoding private while sharing the run checks.
__all__ = [
    "EpochParameterChanges",
    "FrozenNormRule",
    "FrozenParameterCheck",
    "RecoveryOptions",
    "TrainingInterruption",
    "check_fine_tuning",
    "compare_recovery",
    "count_changes_by_group",
    "interrupt_at_epoch",
    "state_digest",
    "summarize_changes",
    "training_state_digests",
]


@dataclass(frozen=True)
class EpochParameterChanges:
    """Describe one audited epoch. The caller's ``record`` callback receives it.

    Attributes:
        stage: Stage name from ``stage_started``.
        payload: The runner's ``epoch_finished`` payload (indices, metrics, steps).
        parameters: Every parameter name of the current model, in model order.
        trainable: Parameter names with ``requires_grad`` at stage start.
        changed: Parameters changed since the stage started (cumulative).
        changed_this_epoch: Parameters changed during this epoch.
        frozen_buffers_checked: Number of normalization buffers verified unchanged.

    Example:
        >>> epoch = EpochParameterChanges("s", {}, ("w", "b"), frozenset({"b"}), frozenset({"b"}),
        ...     frozenset({"b"}), 0)
        >>> count_changes_by_group(epoch, lambda name: "all")
        {'all': [2, 1, 1]}
    """

    stage: str
    payload: Mapping[str, object]
    parameters: tuple[str, ...]
    trainable: frozenset[str]
    changed: frozenset[str]
    changed_this_epoch: frozenset[str]
    frozen_buffers_checked: int


def count_changes_by_group(
    epoch: EpochParameterChanges, group_of: Callable[[str], str]
) -> dict[str, list[int]]:
    """Count the parameters, trainable parameters and changed parameters of each group.

    Args:
        epoch: The audited epoch.
        group_of: Maps a parameter name to its group name.

    Returns:
        ``group -> [tensors, trainable, changed]``, in order of first appearance.

    Example:
        See :class:`EpochParameterChanges`.
    """
    groups: dict[str, list[int]] = {}
    for name in epoch.parameters:
        # The counters are [tensors, trainable, changed]. Adding a bool adds 0 or 1.
        entry = groups.setdefault(group_of(name), [0, 0, 0])
        entry[0] += 1
        entry[1] += name in epoch.trainable
        entry[2] += name in epoch.changed
    return groups


def summarize_changes(epoch: EpochParameterChanges) -> dict[str, object]:
    """Build the generic row of one epoch: counts only, no task labels.

    Args:
        epoch: The audited epoch.

    Returns:
        The stage, the epoch indices and step count from the payload, and the tensor counts.

    Example:
        >>> epoch = EpochParameterChanges("s", {"optimizer_steps": 1}, ("w",), frozenset({"w"}),
        ...     frozenset({"w"}), frozenset({"w"}), 0)
        >>> summarize_changes(epoch)["unchanged_trainable_tensors"]
        0
    """
    payload = epoch.payload
    return {
        "stage": epoch.stage,
        "stage_epoch": payload.get("stage_epoch"),
        "global_epoch": payload.get("global_epoch"),
        "optimizer_steps": payload.get("optimizer_steps"),
        "trainable_tensors": len(epoch.trainable),
        "changed_trainable_tensors": len(epoch.changed),
        "changed_this_epoch": len(epoch.changed_this_epoch),
        "unchanged_trainable_tensors": len(epoch.trainable - epoch.changed),
        # The audit raises before it builds a row when a frozen tensor changed, so every
        # saved row has zero here.
        "changed_frozen_tensors": 0,
        "frozen_batchnorm_buffers_checked": epoch.frozen_buffers_checked,
    }


class FrozenParameterCheck:
    """Critical observer that audits frozen and trainable parameters and frozen norm buffers.

    Args:
        model: Returns the runner's CURRENT model (the runner may replace it while
            preparing a stage), e.g. ``lambda: runner.engine.model``.
        path: Optional JSON written at ``close`` (``{"status", "epochs"}``), also for
            failed/interrupted attempts.
        record: Maps an :class:`EpochParameterChanges` to the persisted row; it may raise for
            model-specific rules (e.g. "decoder-only stage changed the encoder").
        norm_rule: Normalization buffers that must stay unchanged within a stage.
        optimizer_steps: Returns the engine's cumulative update count at stage start
            (exact baseline, also for resumed stages). Without it the baseline is the
            last count observed by this audit (carried across stages); when no count was
            observed yet (first or resumed stage) an unchanged epoch with a positive
            count cannot be attributed and raises instead of guessing.
        indent: JSON indentation of ``path``.

    ``records`` holds the saved rows, one per audited epoch. ``emit`` raises when a check
    fails.

    Example:
        See the module example.
    """

    def __init__(
        self,
        model: Callable[[], nn.Module],
        path: Path | None = None,
        *,
        record: Callable[[EpochParameterChanges], Mapping[str, object]] = summarize_changes,
        norm_rule: FrozenNormRule = FrozenNormRule.FROZEN_BATCHNORM,
        optimizer_steps: Callable[[], int] | None = None,
        indent: int = 1,
    ) -> None:
        """Store the model provider and the rules. Nothing is read before ``stage_started``.

        Raises:
            TypeError: If ``norm_rule`` is not a ``FrozenNormRule``.
        """
        if not isinstance(norm_rule, FrozenNormRule):
            raise TypeError("norm_rule requires FrozenNormRule.")
        self.model, self.path, self.record = model, path, record
        self.norm_rule, self.optimizer_steps = norm_rule, optimizer_steps
        self.indent = indent
        self.records: list[dict[str, object]] = []
        self.stage = ""

        # Stage state, set at each stage_started. _start holds the parameter fingerprints
        # at stage start and _previous those after the last audited epoch.
        self._start: dict[str, str] = {}
        self._previous: dict[str, str] = {}
        self._trainable: frozenset[str] = frozenset()
        self._buffers: dict[str, str] = {}

        # Update counts. _previous_steps is the baseline of the next epoch. _last_steps is
        # the last count seen, and it carries over to the next stage.
        self._previous_steps: int | None = None
        self._last_steps: int | None = None

    def _digests(self, model: nn.Module) -> dict[str, str]:
        """Return the fingerprint of each named parameter of ``model``."""
        return _digests.named_tensor_digests(model.named_parameters())

    def emit(self, event: Mapping[str, object]) -> None:
        """Take a snapshot at ``stage_started`` and check every ``epoch_finished``.

        Other events, and events without a mapping payload, are ignored.

        Args:
            event: Runner event with ``kind`` and ``payload`` entries.

        Raises:
            ValueError: If ``stage_started`` has no string ``stage_name``.
            RuntimeError: If an epoch ends before any stage started, the parameter set
                changed, frozen state changed, or an epoch with updates changed nothing.
        """
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            return
        kind = event.get("kind")

        # Fingerprint the stage's starting state. Read the model through the provider,
        # because the runner may have replaced it during the stage transform.
        if kind == "stage_started":
            name = payload.get("stage_name")
            if not isinstance(name, str):
                raise ValueError("Stage audit needs an explicit stage name.")
            model = self.model()
            self.stage = name
            self._start = self._digests(model)
            self._previous = dict(self._start)
            self._trainable = frozenset(n for n, p in model.named_parameters() if p.requires_grad)
            self._buffers = _digests.named_tensor_digests(
                _digests.frozen_norm_buffers(model, self.norm_rule)
            )

            # Take the stage's starting update count from the provider when there is one.
            # Otherwise use the last count this audit saw, which is None before any epoch.
            self._previous_steps = (
                self.optimizer_steps() if self.optimizer_steps is not None else self._last_steps
            )

        elif kind == "epoch_finished":
            if not self._start:
                raise RuntimeError("epoch_finished arrived before stage_started.")
            self._check_epoch(payload)

    def _check_epoch(self, payload: Mapping[str, object]) -> None:
        """Check one finished epoch against the stage start and the previous epoch."""
        model = self.model()
        current = self._digests(model)
        if current.keys() != self._start.keys():
            raise RuntimeError("The audited model's parameter set changed within a stage.")

        # Compare with the stage start (cumulative changes) and with the previous epoch
        # (changes made in this epoch).
        changed = frozenset(name for name, digest in current.items() if digest != self._start[name])
        this_epoch = frozenset(n for n, digest in current.items() if digest != self._previous[n])

        # Keep the old baseline for the checks below, then make this epoch the baseline of
        # the next one. A payload without an integer step count gives None.
        steps = payload.get("optimizer_steps")
        count = steps if isinstance(steps, int) else None
        baseline = self._previous_steps
        self._previous = current
        self._previous_steps = self._last_steps = count

        # Frozen parameters are those changed but not trainable at stage start. Buffers
        # are compared with the stage start. The error lists at most five names of each.
        buffers = _digests.named_tensor_digests(
            _digests.frozen_norm_buffers(model, self.norm_rule)
        )
        frozen_changed = sorted(changed - self._trainable)
        buffers_changed = sorted(n for n, d in self._buffers.items() if buffers.get(n) != d)
        if frozen_changed or buffers_changed:
            raise RuntimeError(
                f"Frozen state changed: parameters={frozen_changed[:5]} "
                f"buffers={buffers_changed[:5]}"
            )

        # An epoch that changed no parameter is valid only if it made no update. A count
        # equal to the baseline means no update. Without a baseline the audit cannot
        # tell, so it raises instead of guessing.
        if not this_epoch and count:
            if baseline is None:
                raise RuntimeError(
                    "Unchanged epoch with an unknown stage-start update count; pass "
                    "optimizer_steps so per-epoch updates can be attributed."
                )
            if count > baseline:
                raise RuntimeError("Optimizer updates in this epoch changed no trainable tensor.")

        epoch = EpochParameterChanges(
            self.stage,
            payload,
            tuple(current),
            self._trainable,
            changed,
            this_epoch,
            len(self._buffers),
        )
        self.records.append(dict(self.record(epoch)))

    def close(self, status: RunStatus) -> None:
        """Save the audit when a path was given, also for failed attempts.

        Args:
            status: Terminal status of the run, saved next to the rows.
        """
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"status": status.value, "epochs": self.records}, indent=self.indent) + "\n",
            encoding="utf-8",
        )
