"""Build loss terms from a shared model output and the data that produced it."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import KW_ONLY, dataclass, field
from functools import cache, partial
from types import FunctionType
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional

from pyTorchAutoForge.optimization.lossFunctionsClasses import CustomLossFcn, LossOutput

# Accumulate losses from either half-precision format in float32.
HALF_PRECISION_DTYPES = (torch.float16, torch.bfloat16)

# Allow selectors to read any native batch or prediction structure.
_Selector = Callable[[Any], Tensor]


def _tensor(value: object) -> Tensor:
    """Require a tensor unless the caller selects one field of a structured value."""
    if not isinstance(value, Tensor):
        raise TypeError("Select a tensor from the model output or batch with a callable.")

    return value


@dataclass(frozen=True)
class LossTerm:
    """Describe an additive loss with a fixed denominator.

    The engine combines terms of the same name across an update as
    ``coefficient * sum(total) / sum(count)``. A zero count excludes the term.
    Use a scalar objective when the denominator needs gradients.

    Attributes:
        name: Name shared by contributions to the same loss.
        total: Rank-zero sum of the individual losses.
        count: Number of elements or sum of weights included in the mean.
            A tensor count must be rank zero and must not require a gradient.
        coefficient: Weight applied to this mean in the objective.
        metrics: Scalar measurements from this criterion. ``StepResult`` collects
            them with the other measurements of the same forward.
    """

    name: str
    total: Tensor
    count: float | Tensor
    coefficient: float = 1.0
    metrics: Mapping[str, float | Tensor] = field(default_factory=dict, kw_only=True)

    @classmethod
    def from_mean(
        cls,
        name: str,
        mean: Tensor,
        count: float | Tensor,
        coefficient: float = 1.0,
        *,
        metrics: Mapping[str, float | Tensor] | None = None,
    ) -> LossTerm:
        """Convert a batch mean to an additive contribution.

        Args:
            name: Name of the loss.
            mean: Rank-zero mean, such as a PyTorch loss with ``reduction="mean"``.
            count: The fixed divisor used to calculate that mean.
            coefficient: Weight to apply after pooling the batches.
            metrics: Optional scalar measurements from this loss.

        Returns:
            A term whose total retains the gradient of the batch loss.
        """
        # Form a wide sum before multiplying by the batch size. A finite half
        # precision mean can otherwise overflow before the update normalizes it.
        total = _upcast(mean) * count

        return cls(name, total, count, coefficient, metrics=metrics or {})


def validate_loss_count(value: float | Tensor) -> float:
    """Check a count or sum of weights before using it as a denominator.

    Args:
        value: Number of eligible elements or the sum of their weights.

    Returns:
        The count as a finite, nonnegative float.

    Raises:
        ValueError: A count is negative, nonfinite, nonscalar or needs gradients.
    """
    # A tensor count must be a fixed scalar. A count with gradients needs a scalar objective.
    if isinstance(value, Tensor):
        is_fixed_scalar = value.ndim == 0 and not value.requires_grad
        if not is_fixed_scalar:
            raise ValueError("Use a fixed scalar count or a scalar objective for a learned ratio.")

    # A denominator must be a finite, nonnegative number.
    count = float(value)
    if not math.isfinite(count) or count < 0:
        raise ValueError("A loss count must be finite and nonnegative.")

    return count


@cache
def _functional_loss_settings() -> dict[Callable[..., Tensor], nn.Module]:
    """Get PyTorch's reduction settings for equivalent two-argument functions."""
    # Consult only the attributes of these modules. The caller's function still computes
    # the loss. Construct the settings once so the batch loop allocates no new modules.
    return {
        nn.functional.cross_entropy: nn.CrossEntropyLoss(),
        nn.functional.nll_loss: nn.NLLLoss(),
        nn.functional.mse_loss: nn.MSELoss(),
        nn.functional.l1_loss: nn.L1Loss(),
        nn.functional.smooth_l1_loss: nn.SmoothL1Loss(),
        nn.functional.huber_loss: nn.HuberLoss(),
        nn.functional.poisson_nll_loss: nn.PoissonNLLLoss(),
        nn.functional.soft_margin_loss: nn.SoftMarginLoss(),
        nn.functional.hinge_embedding_loss: nn.HingeEmbeddingLoss(),
        nn.functional.kl_div: nn.KLDivLoss(),
        nn.functional.binary_cross_entropy: nn.BCELoss(),
        nn.functional.binary_cross_entropy_with_logits: nn.BCEWithLogitsLoss(),
    }


def _is_transparent_wrapper(
    loss_fn: Callable[..., LossOutput] | None, stop_at_count_fn: bool
) -> bool:
    """Tell whether ``loss_fn`` is a ``CustomLossFcn`` that only forwards its two arguments."""
    if not isinstance(loss_fn, CustomLossFcn):
        return False

    # An overridden forward can change both the reduction and the valid targets.
    if type(loss_fn).forward is not CustomLossFcn.forward:
        return False

    # A third argument supplies a custom objective whose denominator belongs to its author.
    if loss_fn.loss_params is not None:
        return False

    # A count function changes only the denominator. Stop at it only when asked.
    return not stop_at_count_fn or loss_fn.count_fn is None


def _unwrap_loss(
    loss_fn: Callable[..., LossOutput] | None, *, stop_at_count_fn: bool = False
) -> Callable[..., LossOutput] | None:
    """Find the criterion, or with ``stop_at_count_fn`` the first wrapper with a count function."""
    # Strip the wrappers that only change the call site, so that the reduction, the
    # ignored labels and the decision threshold of the inner criterion stay visible.
    while _is_transparent_wrapper(loss_fn, stop_at_count_fn):
        loss_fn = cast(CustomLossFcn, loss_fn).loss_fn

    # Resolve bound PyTorch options such as ignore_index before counting labels.
    # Construct the equivalent module so the manager can move and save class weights.
    if isinstance(loss_fn, partial) and isinstance(loss_fn.func, FunctionType):
        equivalent = _functional_loss_settings().get(loss_fn.func)
        if equivalent is not None:
            if loss_fn.args:
                raise ValueError("A loss must leave predictions and targets unbound.")

            try:
                return type(equivalent)(**loss_fn.keywords)
            except TypeError as error:
                raise ValueError(
                    f"Use nn.{type(equivalent).__name__} for supported options or "
                    "return a LossTerm with an explicit count."
                ) from error

    # Match only actual PyTorch functions. Other callables may be unhashable.
    if isinstance(loss_fn, FunctionType):
        return _functional_loss_settings().get(loss_fn, loss_fn)
    return loss_fn


def _binary_threshold(criterion: Callable[..., LossOutput] | None) -> float | None:
    """Identify the per-label reduction and decision threshold for binary cross entropy."""
    # A logit of zero is a probability of one half in both PyTorch APIs.
    if isinstance(criterion, nn.BCEWithLogitsLoss):
        return 0.0
    if isinstance(criterion, nn.BCELoss):
        return 0.5
    return None


def classification_metric_settings(
    loss_fn: Callable[[Tensor, Tensor], LossOutput],
) -> tuple[int | None, float | None]:
    """Use the criterion's ignore index and score units to configure accuracy.

    Args:
        loss_fn: Criterion comparing predictions with class labels.

    Returns:
        The excluded class index and the decision threshold for binary scores.
        A missing threshold selects multiclass accuracy.
    """
    # Inspect the same underlying criterion as the loss counter.
    criterion = _unwrap_loss(loss_fn)

    return getattr(criterion, "ignore_index", None), _binary_threshold(criterion)


# PyTorch losses whose mean divides by the number of elements after broadcasting.
_ELEMENTWISE_MEAN_LOSSES = (
    nn.MSELoss,
    nn.L1Loss,
    nn.SmoothL1Loss,
    nn.HuberLoss,
    nn.PoissonNLLLoss,
    nn.SoftMarginLoss,
    nn.HingeEmbeddingLoss,
    nn.KLDivLoss,
)


def _read_loss(
    result: LossOutput,
) -> tuple[Tensor, dict[str, Tensor | float], Tensor | float | None]:
    """Separate the mean, progress metrics and optional count returned by a criterion."""
    # Keep the caller's mapping intact and leave metric conversion to the step.
    metrics: dict[str, Tensor | float] = {}
    count: Tensor | float | None = None
    if isinstance(result, Mapping):
        metrics = dict(result)
        if "lossValue" not in metrics:
            raise ValueError("A mean loss mapping must contain 'lossValue'.")

        loss = metrics.pop("lossValue")
        count = metrics.pop("lossCount", None)
    else:
        loss = result

    # Require the scalar before the engine forms a differentiable sum.
    if not isinstance(loss, Tensor) or loss.ndim != 0:
        raise ValueError("A mean loss must return a scalar tensor or a 'lossValue' mapping.")

    return loss, metrics, count


def _is_mean_reduction(criterion: object) -> bool:
    """Tell whether a criterion averages, so that its count can weight the batch."""
    reduction = getattr(criterion, "reduction", "mean")
    if reduction == "mean":
        return True

    # KLDivLoss divides by the batch size with "batchmean", which is also a mean.
    return isinstance(criterion, nn.KLDivLoss) and reduction == "batchmean"


@dataclass(frozen=True)
class MeanLoss:
    """Apply a mean criterion to selected predictions and targets.

    Arguments to the selectors are the original model output and the batch on the
    engine device. A target can come from an annotation, an input or another view.
    Use ``CustomLossFcn(count_fn=...)`` to specify a mask known before forward.
    A mapping with ``lossValue`` and ``lossCount`` can instead report it afterwards.

    Args:
        name: Unique name within the step.
        loss_fn: Criterion returning a scalar mean or a loss mapping.
        target: Select or derive the reference tensor from the batch.
        prediction: Select the prediction tensor. Omit for a single tensor output.
        coefficient: Weight applied after pooling this term by its own count.
    """

    name: str
    loss_fn: Callable[[Tensor, Tensor], LossOutput]
    _: KW_ONLY
    target: _Selector = _tensor
    prediction: _Selector = _tensor
    coefficient: float = 1.0

    def __post_init__(self) -> None:
        """Reject criteria whose reduction cannot represent a mean."""
        # Reject a sum or a vector even when the caller supplied a count function.
        if not callable(self.loss_fn):
            raise TypeError("MeanLoss needs a callable criterion.")

        criterion = _unwrap_loss(self.loss_fn)
        if not _is_mean_reduction(criterion):
            raise ValueError("Use a mean loss or return a LossTerm for other reductions.")

        # Resolve a functional partial once and register any class weights as buffers.
        if isinstance(self.loss_fn, partial) and isinstance(criterion, nn.Module):
            object.__setattr__(self, "loss_fn", criterion)

    def __call__(self, predictions: object, batch: object) -> LossTerm:
        """Evaluate the mean on the selected prediction and target tensors."""
        # Count on the actual shapes, since broadcasting can expand an elementwise loss.
        prediction = self.prediction(predictions)
        target = self.target(batch)
        count = self.count(target, prediction)

        # Avoid an undefined mean when the whole batch is ignored.
        if count == 0:
            return LossTerm(self.name, prediction.new_zeros(()), 0, self.coefficient)

        # Use the reported denominator when eligibility depends on the prediction.
        mean, metrics, reported = _read_loss(self.loss_fn(prediction, target))
        denominator = count if reported is None else reported
        return LossTerm.from_mean(self.name, mean, denominator, self.coefficient, metrics=metrics)

    def criterion_settings(self) -> dict[str, object]:
        """Describe the mean and its denominator for exact epoch recovery."""
        from ._detail.config_digests import callable_key

        # Use the same criterion as the count rules. Parameter tensors and class
        # weights are already in the auxiliary state of a recovery checkpoint.
        criterion = _unwrap_loss(self.loss_fn)
        settings: dict[str, object] = {"callable": callable_key(criterion)}
        options = (
            "reduction",
            "ignore_index",
            "label_smoothing",
            "log_target",
            "beta",
            "delta",
            "margin",
            "log_input",
            "full",
            "eps",
        )
        for name in options:
            value = getattr(criterion, name, None)
            if isinstance(value, (str, bool, int, float)):
                settings[name] = value

        # Identify an explicitly supplied count function independently of the loss.
        counter = _unwrap_loss(self.loss_fn, stop_at_count_fn=True)
        if isinstance(counter, CustomLossFcn) and counter.count_fn is not None:
            settings["count_fn"] = callable_key(counter.count_fn)

        return settings

    def count(self, targets: Tensor, predictions: Tensor | None = None) -> float:
        """Count elements or class weights using the criterion's reduction.

        Args:
            targets: Selected target tensor.
            predictions: Selected model output after forward, if available.

        Returns:
            The divisor of the mean, including any class weights.
        """
        # Honor a custom counter before applying built-in reduction rules.
        loss = _unwrap_loss(self.loss_fn, stop_at_count_fn=True)
        if isinstance(loss, CustomLossFcn) and loss.count_fn is not None:
            return validate_loss_count(loss.count_fn(targets))

        # Class-index losses count the targets that are not ignored.
        if isinstance(loss, (nn.CrossEntropyLoss, nn.NLLLoss)):
            return self._class_target_count(loss, targets)

        # PyTorch divides by the input batch size even for a broadcast reference.
        # Check a precomputed target count against this value after the forward.
        if isinstance(loss, nn.KLDivLoss) and loss.reduction == "batchmean":
            inputs = predictions if predictions is not None else targets
            return inputs.shape[0] if inputs.ndim else 1

        # Elementwise means divide by the number of elements they compare.
        is_elementwise = isinstance(loss, _ELEMENTWISE_MEAN_LOSSES)
        if is_elementwise or _binary_threshold(loss) is not None:
            # A broadcast can change the count. The engine checks it against
            # the input count before committing a microbatch update.
            if predictions is not None and predictions.shape != targets.shape:
                # This PyTorch release does not annotate broadcast_shapes.
                broadcast = cast(
                    Callable[[torch.Size, torch.Size], torch.Size], torch.broadcast_shapes
                )
                return broadcast(predictions.shape, targets.shape).numel()
            return targets.numel()

        # Custom functions declare a mean over examples.
        return targets.shape[0]

    @staticmethod
    def _class_target_count(loss: nn.CrossEntropyLoss | nn.NLLLoss, targets: Tensor) -> float:
        """Count the class targets, or their weights, that enter the mean."""
        # PyTorch averages soft labels over positions, irrespective of class weights.
        if targets.is_floating_point():
            return targets.numel() // targets.shape[1] if targets.ndim > 1 else 1

        # Without class weights, each target that is not ignored counts once.
        indices = targets[targets != loss.ignore_index].long()
        if loss.weight is None:
            return indices.numel()

        # Reject negative non-ignored class IDs. Ordinary Python indexing would
        # wrap them to the last class and could silently skip a zero-weight row.
        weights = loss.weight.index_select(0, indices.to(loss.weight.device))
        count = float(_upcast(weights).sum())

        # A smoothed target can contribute through the other classes even
        # when every target class has weight zero. Its local mean is undefined.
        has_smoothing = isinstance(loss, nn.CrossEntropyLoss) and bool(loss.label_smoothing)
        if count == 0 and indices.numel() and has_smoothing:
            raise ValueError(
                "Label smoothing with zero total target weight has no batch mean. "
                "Use positive class weights, ignore_index, or a step that reduces "
                "the loss over the whole update."
            )
        return count


def _check_temperature(temperature: float) -> None:
    """Reject invalid temperatures before dividing logits or similarities."""
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")


def _upcast(value: Tensor) -> Tensor:
    """Widen half-precision inputs before normalizing or dividing by temperature."""
    if value.dtype in HALF_PRECISION_DTYPES:
        return value.float()

    return value


@dataclass(frozen=True)
class DistillationLoss:
    """Match the class distributions of a student and a fixed teacher.

    Use the temperature-scaled KL divergence from teacher to student. Count one
    distribution per example or spatial position, with at least two classes
    on dimension 1. The labelled loss, if any, is a separate term.

    Args:
        teacher: Frozen module in evaluation mode. The step registers it for
            device checks, evaluation and recovery.
        forward: Call the teacher on the batch and select its logits. Omit to use
            ``teacher(batch)``.
        prediction: Select student logits from the shared model output.
        temperature: Positive softmax temperature.
        coefficient: Weight applied to the mean KL after temperature correction.
        name: Unique term name.
    """

    teacher: nn.Module
    _: KW_ONLY
    forward: Callable[[nn.Module, Any], Tensor] | None = None
    prediction: _Selector = _tensor
    temperature: float = 1.0
    coefficient: float = 1.0
    name: str = "distillation"

    def __post_init__(self) -> None:
        """Require a fixed teacher without changing the caller's model."""
        # Reject trainable teachers before the manager assembles the optimizer.
        _check_temperature(self.temperature)
        if any(parameter.requires_grad for parameter in self.teacher.parameters()):
            raise ValueError("Freeze the teacher with teacher.requires_grad_(False).")

        # Keep dropout and running statistics fixed even when the student trains.
        if any(module.training for module in self.teacher.modules()):
            raise ValueError("Call teacher.eval() before using it for distillation.")

    def __call__(self, predictions: object, batch: object) -> LossTerm:
        """Compare logits of shape ``[batch, classes, ...]`` without teacher gradients."""
        # Refuse a teacher whose mode changed after construction. Dropout would
        # otherwise randomize its targets and BatchNorm would update its buffers.
        if self.teacher.training:
            raise ValueError("Call teacher.eval() before using it for distillation.")

        # Keep the student's graph even when both branches read the same inputs.
        student = self.prediction(predictions)
        with torch.no_grad():
            if self.forward is None:
                reference = self.teacher(batch)
            else:
                reference = self.forward(self.teacher, batch)

            # Refuse broadcasting between unrelated classes or spatial positions.
            if student.ndim < 2 or student.shape != reference.shape:
                raise ValueError(
                    "Teacher and student must have matching [batch, classes, ...] logits."
                )

            # A one-class softmax always gives probability one and zero gradient.
            if student.shape[1] < 2:
                raise ValueError(
                    "DistillationLoss needs at least two classes. For a binary logit z "
                    "use logits [0, z] for both the student and the teacher."
                )

            # Form the target here too. An identity teacher can return a tensor
            # that already required gradients before entering no_grad.
            target = functional.softmax(_upcast(reference) / self.temperature, dim=1)

        # Restore the gradient scale of the unsoftened logits (Hinton et al., 2015).
        log_probs = functional.log_softmax(_upcast(student) / self.temperature, dim=1)
        total = functional.kl_div(log_probs, target, reduction="sum") * self.temperature**2
        count = student.numel() // student.shape[1]

        return LossTerm(self.name, total, count, self.coefficient)


@dataclass(frozen=True)
class NTXentLoss:
    """Compute SimCLR's normalized temperature-scaled cross entropy over two views.

    Concatenate embeddings for the first view and then the second in matching
    sample order. Each of the 2N anchors has one positive and 2N - 2 negatives.
    Only embeddings in this forward participate in the comparison.

    Args:
        temperature: Positive divisor for cosine similarities.
        prediction: Select the matrix of shape ``[2N, features]`` from the model output.
        coefficient: Weight applied to the mean over anchors.
        name: Unique term name.
    """

    temperature: float
    _: KW_ONLY
    prediction: _Selector = _tensor
    coefficient: float = 1.0
    name: str = "nt_xent"

    def __post_init__(self) -> None:
        """Check the temperature before building the similarity matrix."""
        _check_temperature(self.temperature)

    def __call__(self, predictions: object, batch: object) -> LossTerm:
        """Compare each embedding with the other view and every negative in this batch."""
        # Require two equally sized groups with at least one negative pair.
        embeddings = self.prediction(predictions)
        if embeddings.ndim != 2 or not embeddings.shape[1]:
            raise ValueError("NT-Xent expects embeddings of shape [2N, features].")

        anchors = embeddings.shape[0]
        if anchors < 4 or anchors % 2:
            raise ValueError("NT-Xent needs two views of at least two samples, ordered by view.")

        # Remove self-comparisons before softmax. Each row still includes its positive.
        vectors = functional.normalize(_upcast(embeddings), dim=1)
        similarities = vectors @ vectors.T

        # Autocast can narrow the matrix product. Widen it again before dividing
        # by a small temperature, which can overflow a finite half-precision score.
        similarities = _upcast(similarities) / self.temperature
        similarities.fill_diagonal_(-torch.inf)

        # Offset each anchor by one view to find its positive in the opposite half.
        indices = torch.arange(anchors, device=embeddings.device)
        positives = (indices + anchors // 2) % anchors
        total = functional.cross_entropy(similarities, positives, reduction="sum")

        return LossTerm(self.name, total, anchors, self.coefficient)
