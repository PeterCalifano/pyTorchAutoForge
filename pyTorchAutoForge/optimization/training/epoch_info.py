"""Fixed per-epoch settings, delivered before the loaders start workers or prefetch inputs.

An ``EpochInfo`` names the settings of one epoch with a version string. A dataset, a
collate function or a sample provider that implements ``EpochInfoListener`` receives
the policy before the epoch starts and does not change it during the epoch.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from ._detail.argument_checks import require_enums
from .step_protocols import TrainingPhase


class EpochInfoDelivery(Enum):
    """How the worker processes get the settings of a new epoch.

    Attributes:
        NONE: The worker settings stay fixed. Use it for model or trainer-only policies.
        DATASET: The engine calls ``set_epoch_info`` on the loader, dataset or
            collate receiver before nonpersistent workers start.
        LOADER_FACTORY: The loader factory builds fixed worker settings from the epoch
            policy before it returns the loader.

    Example:
        >>> EpochInfoDelivery.LOADER_FACTORY.value
        'loader_factory'
    """

    NONE = "none"
    DATASET = "dataset"
    LOADER_FACTORY = "loader_factory"


@dataclass(frozen=True)
class EpochInfo:
    """Versioned preprocessing, batch-transform and provider settings of one epoch.

    Each receiver keeps its own preprocessing settings. The version names the same
    settings in the dataset workers, the collate functions and the requests sent to a
    provider. Random draws may still differ within these settings.

    Attributes:
        epoch_id: Nonempty name of the settings, for example ``"recipe-v2:0"``.
        phase: Training or evaluation phase that the policy applies to.
        stage_name: Name of the training stage.
        stage_index: Index of the stage in the schedule.
        stage_epoch: Epoch index inside the stage.
        global_epoch: Epoch index over all stages.

    Example:
        >>> EpochInfo("recipe-v2:0", TrainingPhase.TRAIN, "train", 0, 0, 0).epoch_id
        'recipe-v2:0'
    """

    epoch_id: str
    phase: TrainingPhase
    stage_name: str
    stage_index: int
    stage_epoch: int
    global_epoch: int

    def __post_init__(self) -> None:
        """Reject an empty version and a phase that is not a ``TrainingPhase``.

        Raises:
            ValueError: If ``version`` is empty.
            TypeError: If ``phase`` is not a ``TrainingPhase``, for example a plain string.
        """
        # An empty version cannot tell two epochs apart.
        if not self.epoch_id:
            raise ValueError("An epoch policy needs a nonempty immutable version.")

        # A plain string would fail the identity checks on the phase later.
        require_enums(phase=(self.phase, TrainingPhase))


@runtime_checkable
class EpochInfoListener(Protocol):
    """Object that receives the epoch settings before iteration starts.

    The receiver must not change the policy of an epoch that is running.
    """

    def set_epoch_info(self, epoch_info: EpochInfo) -> None:
        """Store the settings and mark each sample made or transformed with the version.

        Args:
            epoch_info: Settings of the next epoch.
        """
        ...
