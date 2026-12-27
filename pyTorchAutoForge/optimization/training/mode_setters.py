"""Model modes and isolated validation state.

The engine calls a mode policy at the start of each phase to put the model in training or
evaluation mode. The default policy calls ``model.train(training)``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Protocol

from torch import nn

from ._detail.phase_state import (
    DefaultModeSetter,
    EvaluationSnapshot,
    frozen_batchnorm_layers,
    restore_after_evaluation,
)

if TYPE_CHECKING:
    from .sample_requests import Stateful


class ModeSetter(Protocol):
    """Optional mode transition for exported graphs or frozen normalization modules."""

    def set_mode(self, model: nn.Module, training: bool) -> None:
        """Enter the requested phase while replaying the declared freeze policy.

        Args:
            model: Model whose mode to set.
            training: True for a training phase, False for evaluation.
        """
        ...


class FrozenBatchNormModeSetter(DefaultModeSetter):
    """Keep BatchNorm layers with frozen affine parameters in evaluation mode.

    Non-affine BatchNorm layers follow the model mode because they have no
    trainability signal.
    """

    def set_mode(self, model: nn.Module, training: bool) -> None:
        """Set the model mode and hold the running stats of frozen BatchNorm layers.

        Args:
            model: Model whose mode to set.
            training: True for a training phase, False for evaluation.
        """
        # Set every module first. Evaluation needs nothing more.
        super().set_mode(model, training)
        if not training:
            return

        # Leave other modules in train mode while protecting these running statistics.
        for _, module in frozen_batchnorm_layers(model):
            module.eval()


@contextmanager
def isolated_evaluation(
    model: nn.Module,
    auxiliary: Mapping[str, nn.Module],
    training_step: object,
    *,
    components: Mapping[str, Stateful] | None = None,
    on_restore_failure: Callable[[], None] | None = None,
) -> Iterator[Callable[[object], None]]:
    """Restore registered buffers, auxiliary state, step state and training RNG.

    Steps with queues/teachers expose state_dict/load_state_dict. Unregistered
    external side effects cannot be repaired by a training engine. The guard restores
    flags and statistics so validation cannot change subsequent training.

    Args:
        model: Model whose buffers and module modes are restored.
        auxiliary: Auxiliary modules whose state dicts and module modes are restored.
        training_step: Training step. Its state is restored when it has ``state_dict`` and
            ``load_state_dict``.
        components: Other stateful objects to restore.
        on_restore_failure: Called once when any restore step fails.

    Yields:
        A function to snapshot loader generators once the validation loader exists.

    Raises:
        RuntimeError: If validation changed buffer names, shapes, dtypes or devices.
        BaseException: The first restore error, when the evaluation itself succeeded.
            After a failed evaluation, its own error propagates instead.
    """
    # Include the validation policy and loader construction in the same interval.
    snapshot = EvaluationSnapshot.capture(model, auxiliary, training_step, components)

    # Record the error of the evaluation, so that a restore error does not replace it.
    primary_error: BaseException | None = None
    try:
        yield snapshot.save_generators
    except BaseException as error:
        primary_error = error
        raise
    finally:
        restore_after_evaluation(snapshot, primary_error, on_restore_failure)
