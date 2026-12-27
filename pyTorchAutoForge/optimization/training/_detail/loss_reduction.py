"""Reduce declared objectives without presuming large-batch forward equivalence.

The step results of one update are pooled into one scalar for backward. Additive loss terms are
pooled per name as ``coefficient * sum(total) / sum(count)``. The result is then the same
for any split of the update into microbatches. Scalar objectives are not split-invariant in
general, so the engine sums them only when the caller asks for it.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, cast

import torch
from torch import Tensor

from pyTorchAutoForge.optimization.training.loss_terms import (
    HALF_PRECISION_DTYPES,
    LossTerm,
    validate_loss_count,
)
from pyTorchAutoForge.optimization.training.step_protocols import (
    ScalarAccumulation,
    StepResult,
    SupportsLossCounts,
)

if TYPE_CHECKING:
    from pyTorchAutoForge.optimization.training.engine import TrainingEngine

BatchT = TypeVar("BatchT")

StateT = TypeVar("StateT")


@dataclass(frozen=True)
class ReducedObjective:
    """Scalar autograd graph and detached statistics for reporting.

    Attributes:
        value: Rank-0 objective for backward, or ``None`` when no term has a positive count.
        terms: Per loss name, the detached ``(total, count, coefficient)``. It is
            empty for scalar objectives.
    """

    value: Tensor | None
    terms: dict[str, tuple[float, float, float]]


def _sum_losses(losses: list[Tensor]) -> Tensor:
    """Sum scalar losses without overflowing finite half-precision contributions."""
    # Widen before adding. A batch total can fit in float16 even when the update total cannot.
    stacked = torch.stack(losses)
    if stacked.dtype in HALF_PRECISION_DTYPES:
        return stacked.sum(dtype=torch.float32)

    # Sum full-precision losses in their own dtype.
    return stacked.sum()


def reduce_objectives(
    results: Sequence[StepResult[StateT]],
    scalar_accumulation: ScalarAccumulation,
) -> ReducedObjective:
    """Pool additive losses or explicitly sum scalar objectives.

    Args:
        results: Step results of one update.
        scalar_accumulation: What to do when more than one result holds a scalar objective.

    Returns:
        The pooled objective and its detached per-term statistics.

    Raises:
        ValueError: If scalar and additive objectives are mixed, if several scalars arrive
            under ``ERROR``, or if a scalar, total, count, name or coefficient is
            invalid.

    Example:
        >>> from pyTorchAutoForge.optimization.training import LossTerm
        >>> result = StepResult(losses=(LossTerm("mse", torch.tensor(6.), 3),))
        >>> float(reduce_objectives([result], ScalarAccumulation.ERROR).value)
        2.0
    """
    # Split the results into scalar objectives and additive loss terms.
    scalars = [result.objective for result in results if result.objective is not None]
    terms = [term for result in results for term in result.losses]

    # One update uses one representation, so that its value has one meaning.
    if scalars and terms:
        raise ValueError("Cannot implicitly mix scalar and additive objectives in one update.")

    # Scalar path: sum rank-0 objectives, and only with an explicit policy when there are
    # several. The term statistics stay empty.
    if scalars:
        several_without_policy = (
            len(scalars) > 1 and scalar_accumulation is ScalarAccumulation.ERROR
        )
        if several_without_policy:
            raise ValueError(
                "Multiple scalars require an explicit accumulation policy. Return LossTerm "
                "values, choose a ScalarAccumulation mode such as SUM, or use a window reducer."
            )

        # Only rank-0 objectives have a single value to backpropagate.
        if any(scalar.ndim != 0 for scalar in scalars):
            raise ValueError("Scalar objectives must have rank zero.")

        return ReducedObjective(_sum_losses(scalars), {})

    # Give all contributions to an update the same coefficient per loss name.
    return _reduce_terms(terms, {})


def _reduce_terms(
    terms: Sequence[LossTerm],
    coefficients: dict[str, float],
    *,
    expected_counts: Mapping[str, float] | None = None,
    update_counts: Mapping[str, float] | None = None,
) -> ReducedObjective:
    """Pool an update or a single microbatch using the counts of the whole update."""
    # Read each count once, including counts on the device.
    parts: dict[str, list[Tensor]] = {}
    counts: dict[str, float] = {}
    for term in terms:
        # Check the name, the coefficient and the total of each term.
        if not isinstance(term.name, str) or not term.name.strip():
            raise ValueError("Loss names must be nonempty strings.")

        if not math.isfinite(term.coefficient):
            raise ValueError("Loss coefficients must be finite.")
        if not isinstance(term.total, Tensor) or term.total.ndim != 0:
            raise ValueError("Loss totals must be rank-zero tensors.")

        # The first term of a name fixes its coefficient for the whole update.
        update_coefficient = coefficients.setdefault(term.name, term.coefficient)
        if update_coefficient != term.coefficient:
            raise ValueError(f"Loss coefficient changed within update: {term.name}.")

        # Ignore absent terms even when the underlying mean was undefined.
        count = validate_loss_count(term.count)
        if count:
            parts.setdefault(term.name, []).append(term.total)
            counts[term.name] = counts.get(term.name, 0.0) + count

    # Abort the update if the step counted a different set of elements before forward.
    if expected_counts is not None:
        for name in counts.keys() | expected_counts.keys():
            # A name missing on either side counts as zero.
            observed = counts.get(name, 0.0)
            expected = expected_counts.get(name, 0.0)
            if not math.isclose(observed, expected, rel_tol=1e-7):
                raise ValueError(
                    f"Loss count for {name!r} differs from loss_counts(batch). Use "
                    "AccumulationStrategy.RETAIN_GRAPHS if the forward pass sets the count."
                )

    # Normalize gradients by the count of the whole update. Report the current batch's totals
    # just once.
    denominators = counts if update_counts is None else update_counts
    values: list[Tensor] = []
    statistics: dict[str, tuple[float, float, float]] = {}
    for name, contributions in parts.items():
        total = _sum_losses(contributions)
        coefficient = coefficients[name]
        values.append(coefficient * total / denominators[name])
        statistics[name] = (float(total.detach()), counts[name], coefficient)

    # An update where every term has a zero count has no objective.
    value = _sum_losses(values) if values else None
    return ReducedObjective(value, statistics)


def reduce_microbatches(
    engine: TrainingEngine[BatchT, StateT], update_batches: Sequence[BatchT]
) -> Iterator[ReducedObjective]:
    """Yield each microbatch's contribution to the mean of the whole update.

    Args:
        engine: Engine with a training step that can count valid inputs before the forward pass.
        update_batches: All input batches of the current optimizer update.

    Yields:
        The current microbatch's gradient contribution and unscaled reporting statistics.

    Raises:
        ValueError: A count is invalid, disagrees with the forward result, or the objective
            cannot be added across microbatches.
    """
    # Count valid inputs across the whole update before building the first graph.
    training_step = cast(SupportsLossCounts[BatchT], engine.training_step)
    batches: list[dict[str, float]] = []
    for batch in update_batches:
        raw_counts = training_step.loss_counts(batch)
        batches.append({name: validate_loss_count(value) for name, value in raw_counts.items()})

    # Add the counts of all microbatches per loss name.
    update_counts: dict[str, float] = {}
    for counts in batches:
        for name, count in counts.items():
            update_counts[name] = update_counts.get(name, 0.0) + count

    # Release each graph after backward while keeping one set of coefficients per update.
    coefficients: dict[str, float] = {}
    for batch, expected in zip(update_batches, batches, strict=True):
        result = engine._step(batch, None)

        # A scalar objective has no count, so it cannot be split across microbatches.
        if result.objective is not None:
            raise ValueError("BACKWARD_PER_MICROBATCH requires additive loss terms.")

        # Yield this microbatch's share, then drop the result so that its graph can be freed.
        yield _reduce_terms(
            result.losses, coefficients, expected_counts=expected, update_counts=update_counts
        )
        del result
