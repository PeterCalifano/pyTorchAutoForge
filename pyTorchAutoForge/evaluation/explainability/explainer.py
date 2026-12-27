"""Explain which inputs drive one output of a model."""

import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from pyTorchAutoForge.evaluation.explainability._group_masking import GroupMasking, Groups
from pyTorchAutoForge.evaluation.explainability._model_call import Inputs, ModelCall, Target
from pyTorchAutoForge.evaluation.explainability.result import DeletionTestResult, ExplainerResult
from pyTorchAutoForge.utils.conversion_utils import torch_to_numpy

# Warn if the values miss more than this fraction of the change in the prediction.
_MAX_RESIDUAL_FRACTION = 0.05

# Warn if the standard error of the interactions is larger than this fraction of the interactions.
_MAX_INTERACTION_ERROR = 0.3

# Rounding error of estimated interactions, as a fraction of the sum of the absolute values. The fit of shapiq has
# large weights, so this is more than the rounding error of the model. Tests measured up to 4e-7 with 49 groups on the CPU.
_INTERACTION_ROUNDING = 1e-6


class ModelExplainer:
    """Explain one output of a model with SHAP or with gradients.

    Each call explains one number per sample and returns an ExplainerResult. The model stays on its
    device, and its training flags and the random states are the same after the call.

    These cases raise an error:

    - Models that give different outputs for the same sample. A spiking network that keeps its membrane
      voltage must reset it at the start of ``forward``.
    - Gradient methods for an output that does not depend on every input.
    - XGBoost models that the tree explainer of SHAP does not support. Pass ``model.predict`` instead.

    Tensors are passed on with their own data type. NumPy arrays and data frames are converted to the
    type of a Torch module, so pass the indices of an embedding as a tensor.

    Choose the method by model:

    - ``shap`` works with any model. Use groups for images and sequences.
    - ``interactions`` also shows which pairs of groups act together, such as an image region and a prior.
    - ``integrated_gradients`` gives values per pixel for differentiable Torch modules.
    - ``gradient_shap`` is similar, with a set of background samples instead of one baseline.
    - ``saliency`` and ``grad_cam`` are fast, but their values do not add up to the prediction.

    Gradient methods do not work for spiking networks. A hard threshold has no gradient, and a surrogate gradient is
    the gradient of a smooth function used in place of the threshold. So the values of Integrated Gradients and
    GradientSHAP do not add up to the change in the output, even with more steps. Use ``shap`` with ``Time_groups``,
    which needs no gradients.

    Example:
        >>> model = lambda table: table[:, 0] * table[:, 1]
        >>> background = np.array([[0.0, 0.0], [2.0, 4.0]])
        >>> result = ModelExplainer(model).shap(np.array([[3.0, 5.0]]), background=background)
        >>> result.values.round(6).tolist(), result.base_values.tolist()
        ([[6.0, 5.0]], [4.0])
    """

    def __init__(self, model: Any,
                 *,
                 target: Target = None,
                 target_name: str = "output",
                 feature_names: tuple[str, ...] | None = None,
                 unpack_inputs: bool = False) -> None:
        """Choose the model and the output to explain.

        Args:
            model: Torch module, object with a ``predict`` method such as an XGBoost regressor, or
                function of NumPy arrays.
            target: Output to explain. None accepts a model with one output per sample. A number
                selects a column of a ``[B, K]`` output. A function receives the model output and
                returns one number per sample, for example ``lambda out: out[0][:, 1]``.
            target_name: Name of the output, used in plots.
            feature_names: Names of the SHAP groups or table columns. None uses the data frame columns.
            unpack_inputs: Call ``model(*inputs)`` for a tuple of inputs. By default the tuple is one
                argument, ``model(inputs)``.
        """
        self.model = model
        self.target = target
        self.target_name = target_name
        self.feature_names = feature_names
        self.unpack_inputs = unpack_inputs

    def shap(self, inputs: Inputs,
             *,
             background: Inputs | float,
             groups: Groups = None,
             permutations: int = 8,
             batch_size: int = 256,
             max_rows: int = 5_000_000,
             seed: int = 0) -> ExplainerResult:
        """Compute SHAP values: the average effect of showing each group to the model.

        Hidden groups take their values from the background samples. Scikit-learn and XGBoost tree regressors
        without groups use the tree explainer of SHAP. Other models use exact values if that is not more
        expensive than the permutations.

        The tree explainer does not support scikit-learn models with categorical columns, and XGBoost models with
        a ``missing`` value other than NaN, or with a gamma, Poisson or Tweedie objective. SHAP 0.49 cannot load
        models of XGBoost 3.1. Pass ``model.predict`` to ModelExplainer for these models.

        Args:
            inputs: Batch to explain.
            background: Samples that represent typical inputs, or a number such as 0.0 for black images.
            groups: Group number of each element of a sample, from ``Patch_groups``, ``Time_groups`` or
                your own integer tensor. For a tuple of inputs, a tuple with one entry per input. None
                makes each column of a ``[B, F]`` input a group.
            permutations: Number of random orders per sample. More orders give smaller errors.
            batch_size: Maximum number of rows per model call.
            max_rows: Maximum number of rows with hidden groups in total. A larger job raises an error before it
                starts. The tree explainer does not need these rows.
            seed: Seed of the random orders.

        Returns:
            Values of shape ``[B, G]`` that add up to ``predictions - base_values``.
        """
        from pyTorchAutoForge.evaluation.explainability import _shap_backend

        # Check the model, the background and the groups before the long computation.
        call_ = self._bind(inputs, batch_size=batch_size)
        background_ = call_.match(background, name="background")
        masking_ = GroupMasking(call_, background_, groups, feature_names=self.feature_names,
                                batch_size=batch_size, max_rows=max_rows)

        with call_.isolated(seed=seed):
            # Read tree regressors directly if possible. This is exact and much faster than calling them.
            shap_values_ = None
            if groups is None and not callable(self.target):
                shap_values_ = _shap_backend.Compute_tree_shap(call_, background_)
            if shap_values_ is None:
                shap_values_ = _shap_backend.Compute_shap(masking_, permutations=permutations, seed=seed)

        # Record only the settings that had an effect.
        settings_: dict[str, Any] = {"algorithm": shap_values_.algorithm, "background_samples": len(background_[0])}
        if shap_values_.algorithm == "permutation":
            settings_ |= {"permutations": permutations, "seed": seed}

        return self._build_result("shap", call_, shap_values_.values,
                                  base_values=shap_values_.base_values,
                                  standard_errors=shap_values_.standard_errors,
                                  groups=masking_.groups,
                                  feature_names=masking_.group_names,
                                  batch_size=masking_.batch_size,
                                  settings=settings_)

    def interactions(self, inputs: Inputs,
                     *,
                     background: Inputs | float,
                     groups: Groups = None,
                     max_evaluations: int = 4096,
                     batch_size: int = 256,
                     max_rows: int = 5_000_000,
                     seed: int = 0) -> ExplainerResult:
        """Split the SHAP values into the own effect of each group and the interactions of pairs.

        Args:
            inputs: Batch to explain. A few samples are enough, because the cost is high.
            background: Samples that represent typical inputs, or a number, as in ``shap``.
            groups: Group number of each element of a sample, as in ``shap``.
            max_evaluations: Maximum number of combinations of visible groups for each sample. The values are
                exact if this allows all ``2**G`` combinations, by default for up to 12 groups. Otherwise they are
                estimated, and more combinations give smaller errors. A warning appears if two independent
                estimates differ by more than 30% of the interactions. Both can miss an effect that needs a rare
                combination of many groups.
            batch_size: Maximum number of rows per model call.
            max_rows: Maximum number of rows with hidden groups in total. A larger job raises an error before it
                starts.
            seed: Seed of the random combinations.

        Returns:
            Values of shape ``[B, G, G]`` that add up to ``predictions - base_values``. Each pair has half of its
            interaction in both of its entries. The diagonal has the own effects: the SHAP value of the group minus
            these halves. So the sum of a row is the SHAP value, or an estimate of it if the values are
            estimated. An effect that needs three or more groups is spread over their pairs and own effects.
            ``pair_importance`` and ``plot_interactions`` summarize the values.
        """
        from pyTorchAutoForge.evaluation.explainability import _shapiq_backend

        # Check the model, the background and the groups before the long computation.
        call_ = self._bind(inputs, batch_size=batch_size)
        background_ = call_.match(background, name="background")
        masking_ = GroupMasking(call_, background_, groups, feature_names=self.feature_names,
                                batch_size=batch_size, max_rows=max_rows)

        with call_.isolated(seed=seed):
            interactions_ = _shapiq_backend.Compute_interactions(masking_, max_evaluations=max_evaluations, seed=seed)

        # Record only the settings that had an effect.
        settings_: dict[str, Any] = {"algorithm": interactions_.algorithm, "background_samples": len(background_[0])}
        if interactions_.algorithm == "regression":
            settings_ |= {"max_evaluations": max_evaluations, "seed": seed}

        return self._build_result("interactions", call_, interactions_.values,
                                  base_values=interactions_.base_values,
                                  standard_errors=interactions_.standard_errors,
                                  groups=masking_.groups,
                                  feature_names=masking_.group_names,
                                  batch_size=masking_.batch_size,
                                  settings=settings_)

    def integrated_gradients(self, inputs: Inputs,
                             *,
                             baseline: Inputs | float = 0.0,
                             steps: int = 50,
                             batch_size: int = 32) -> ExplainerResult:
        """Integrate the gradients along the straight line from a baseline to each sample.

        Args:
            inputs: Batch to explain, for a differentiable Torch module.
            baseline: Input without information, such as a dark image. A number, one sample, or one
                sample per input sample.
            steps: Number of points on the line. Use more if the residuals are large.
            batch_size: Maximum number of rows per model call.

        Returns:
            Values with the shape of the inputs that add up to ``predictions - base_values``.
        """
        from pyTorchAutoForge.evaluation.explainability import _captum_backend

        call_ = self._bind_for_gradients(inputs, batch_size=batch_size)
        baseline_ = call_.match(baseline, name="baseline")
        if len(baseline_[0]) not in (1, call_.num_samples):
            raise ValueError(f"The baseline must have 1 or {call_.num_samples} samples, got {len(baseline_[0])}.")

        # Compute the output of the baseline too. The values must add up to the difference from it.
        with call_.isolated(gradients=True):
            values_ = _captum_backend.Compute_integrated_gradients(call_, baseline_, steps=steps, batch_size=batch_size)
            base_values_ = call_.predict(baseline_, batch_size=batch_size).expand(call_.num_samples)

        return self._build_result("integrated_gradients", call_, values_,
                                  base_values=base_values_, batch_size=batch_size, settings={"steps": steps})

    def gradient_shap(self, inputs: Inputs,
                      *,
                      background: Inputs | float,
                      samples: int = 64,
                      batch_size: int = 32,
                      seed: int = 0) -> ExplainerResult:
        """Average the gradients at random points between each sample and random background samples.

        The method is known as GradientSHAP or expected gradients. Its values are close to SHAP values if
        the inputs interact little. Background entries of a tuple stay paired: an image is always used with
        its own prior.

        Args:
            inputs: Batch to explain, for a differentiable Torch module.
            background: Samples that represent typical inputs, or a number.
            samples: Number of random points per sample. More points reduce the random error and the residuals,
                but not the difference from SHAP values.
            batch_size: Maximum number of rows per model call.
            seed: Seed of the random points.

        Returns:
            Values with the shape of the inputs that add up to ``predictions - base_values`` on average.
        """
        from pyTorchAutoForge.evaluation.explainability import _captum_backend

        call_ = self._bind_for_gradients(inputs, batch_size=batch_size)
        background_ = call_.match(background, name="background")

        # Compute the mean output of the background too. The values add up to the difference from it on average.
        with call_.isolated(seed=seed, gradients=True):
            values_ = _captum_backend.Compute_gradient_shap(call_, background_, samples=samples, batch_size=batch_size)
            base_values_ = call_.predict(background_, batch_size=batch_size).cpu().double().mean().expand(call_.num_samples)

        return self._build_result("gradient_shap", call_, values_, base_values=base_values_, batch_size=batch_size,
                                  settings={"samples": samples, "seed": seed, "background_samples": len(background_[0])})

    def saliency(self, inputs: Inputs, *, absolute: bool = False, batch_size: int = 32) -> ExplainerResult:
        """Compute the gradient of the output with respect to each input element.

        Args:
            inputs: Batch to explain, for a differentiable Torch module.
            absolute: Return the absolute value of the gradient.
            batch_size: Maximum number of rows per model call.

        Returns:
            Gradients with the shape of the inputs. They do not add up to the prediction.
        """
        from pyTorchAutoForge.evaluation.explainability import _captum_backend

        call_ = self._bind_for_gradients(inputs, batch_size=batch_size)
        with call_.isolated(gradients=True):
            values_ = _captum_backend.Compute_saliency(call_, absolute=absolute, batch_size=batch_size)

        return self._build_result("saliency", call_, values_, batch_size=batch_size, settings={"absolute": absolute})

    def grad_cam(self, inputs: Inputs, *, layer: nn.Module, batch_size: int = 32) -> ExplainerResult:
        """Weight the feature maps of a convolutional layer by their gradients.

        The map is signed: positive regions increase the output and negative regions decrease it. It
        has the resolution of the layer and is interpolated to the image size.

        Args:
            inputs: Batch to explain. The first input with shape ``[B, C, H, W]`` is the image.
            layer: Layer of the model with output ``[B, C, h, w]``, usually the last convolution.
            batch_size: Maximum number of rows per model call.

        Returns:
            Values of shape ``[B, 1, H, W]``. They do not add up to the prediction.
        """
        from pyTorchAutoForge.evaluation.explainability import _captum_backend

        call_ = self._bind_for_gradients(inputs, batch_size=batch_size)
        with call_.isolated(gradients=True):
            values_ = _captum_backend.Compute_grad_cam(call_, layer, batch_size=batch_size)

        return self._build_result("grad_cam", call_, values_, batch_size=batch_size)

    def deletion_test(self, result: ExplainerResult,
                      *,
                      background: Inputs | float,
                      groups: Groups = None,
                      hidden_fraction: float = 0.1,
                      random_orders: int = 10,
                      batch_size: int = 256,
                      seed: int = 0) -> DeletionTestResult:
        """Check an explanation: hide the most important groups and compare with random groups.

        If a few groups drive the output and the explanation finds them, hiding them changes the output much
        more than hiding random groups.

        Args:
            result: Explanation from this explainer.
            background: Values of the hidden groups, as in ``shap``.
            groups: Groups to hide, as in ``shap``. None uses the groups of the result, or one group per
                column.
            hidden_fraction: Fraction of the groups to hide, at least one group.
            random_orders: Number of random choices to compare with.
            batch_size: Maximum number of rows per model call.
            seed: Seed of the random choices.

        Returns:
            Change of the output of each sample, for the top groups and for random groups. The outputs are
            averaged over the background samples before they are compared with the prediction.
        """
        from pyTorchAutoForge.evaluation.explainability import _deletion_test

        if result.method == "interactions":
            raise ValueError("The deletion test needs one value per group. Use the result of shap.")

        # Restore the data frame, because the model and the background can need the column names. Pass integer arrays as
        # tensors, because arrays take the floating-point type of a Torch module and an embedding needs integer indices.
        inputs_: Inputs
        if result.columns is not None:
            inputs_ = pd.DataFrame(result.inputs, columns=pd.Index(result.columns))
        else:
            arrays_ = result.inputs if isinstance(result.inputs, tuple) else (result.inputs,)
            restored_ = tuple(array_ if np.issubdtype(array_.dtype, np.floating) else torch.as_tensor(array_)
                              for array_ in arrays_)
            inputs_ = restored_ if isinstance(result.inputs, tuple) else restored_[0]
        call_ = self._bind(inputs_, batch_size=batch_size)

        # Hide the groups of the SHAP result, or the given groups for values per pixel or time step.
        masking_ = GroupMasking(call_, call_.match(background, name="background"),
                                result.groups if groups is None else groups,
                                feature_names=None, batch_size=batch_size, max_rows=None)

        with call_.isolated(seed=seed):
            return _deletion_test.Run_deletion_test(masking_, result, hidden_fraction=hidden_fraction,
                                                    random_orders=random_orders, seed=seed)

    def _bind(self, inputs: Inputs, *, batch_size: int) -> ModelCall:
        """Bind the model and target to the batch to explain, and check that the outputs are repeatable."""
        call_ = ModelCall(self.model, inputs, target=self.target, unpack_inputs=self.unpack_inputs)
        with call_.isolated():
            call_.check_repeatable(batch_size=batch_size)
        return call_

    def _bind_for_gradients(self, inputs: Inputs, *, batch_size: int) -> ModelCall:
        """Bind the model, and check that it can compute gradients with respect to the inputs."""
        # Torch records no gradients in inference mode, and enable_grad does not change that.
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Gradient methods do not work inside torch.inference_mode(). Call them outside of it.")

        call_ = self._bind(inputs, batch_size=batch_size)
        if not call_.is_module or not all(input_.is_floating_point() for input_ in call_.inputs):
            raise TypeError("Gradient methods need a Torch module and floating-point inputs. Use shap instead.")
        return call_

    def _build_result(self, method: str,
                      call: ModelCall,
                      values: np.ndarray | tuple[torch.Tensor, ...],
                      *,
                      batch_size: int,
                      base_values: np.ndarray | torch.Tensor | None = None,
                      standard_errors: np.ndarray | None = None,
                      groups: tuple[torch.Tensor, ...] | None = None,
                      feature_names: tuple[str, ...] | None = None,
                      settings: dict[str, Any] | None = None) -> ExplainerResult:
        """Add the predictions, convert everything to NumPy and check the result."""
        with call.isolated():
            predictions_ = call.predict(call.inputs, batch_size=batch_size)

        # Keep the structure the caller used: an array or a tuple. Grad-CAM has one map, also for a tuple of inputs.
        def to_numpy_(tensors: tuple[torch.Tensor, ...]) -> np.ndarray | tuple[np.ndarray, ...]:
            # Keep the exported arrays independent of tensors reused by the explainer.
            arrays_ = tuple(torch_to_numpy(tensor_).copy() for tensor_ in tensors)
            return arrays_ if call.is_tuple and len(arrays_) == len(call.inputs) else arrays_[0]

        # Name the columns of a table for the gradient methods. SHAP passes the names of its groups.
        if feature_names is None and call.inputs[0].ndim == 2 and not call.is_tuple:
            feature_names = self.feature_names or call.column_names or tuple(f"x{i_}" for i_ in range(call.inputs[0].shape[1]))

        # Move to the CPU before converting to float64, which MPS does not support.
        result_ = ExplainerResult(
            method=method,
            values=values if isinstance(values, np.ndarray) else to_numpy_(values),
            predictions=predictions_.cpu().double().numpy(),
            inputs=to_numpy_(call.inputs),
            base_values=None if base_values is None else torch.as_tensor(base_values).cpu().double().numpy().copy(),
            standard_errors=standard_errors,
            groups=None if groups is None else to_numpy_(groups),
            feature_names=feature_names,
            target_name=self.target_name,
            columns=None if call.columns is None else tuple(call.columns.tolist()),
            settings=settings or {},
        )

        # Networks and the tree explainer of SHAP compute in single precision. Functions of NumPy arrays often use double.
        dtypes_ = {tensor_.dtype for tensor_ in (*call.inputs, predictions_) if tensor_.is_floating_point()}
        is_double_ = dtypes_ == {torch.float64} and result_.settings.get("algorithm") != "tree"
        _Check_result(result_, precision=float(np.finfo(np.float64 if is_double_ else np.float32).eps))
        return result_


def _Check_result(result: ExplainerResult, *, precision: float) -> None:
    """Reject results that are not finite and warn about results that explain little.

    Args:
        result: Result to check.
        precision: Relative rounding error of the model, such as 1.2e-7 for single precision.
    """
    # A single NaN or infinity would make every statistic and plot useless.
    values_ = result.values if isinstance(result.values, tuple) else (result.values,)
    others_ = tuple(array_ for array_ in (result.base_values, result.standard_errors) if array_ is not None)
    if not all(np.isfinite(array_).all() for array_ in (*values_, *others_, result.predictions)):
        raise ValueError(f"The {result.method} values, or the model outputs for the inputs or the baseline, are not finite.")

    # Saliency and Grad-CAM have no base value, so their sum cannot be checked.
    if result.base_values is None or result.residuals is None:
        return

    # Compare with the rounding error of the prediction to find outputs that do not change.
    change_ = np.abs(result.predictions - result.base_values)
    scale_ = np.maximum(np.abs(result.predictions), np.abs(result.base_values))
    is_flat_ = change_ <= 1e-5 * scale_

    # Large values that cancel each other also give the same output, but they do describe the model.
    size_ = sum(np.abs(array_).reshape(len(array_), -1).sum(axis=1, dtype=np.float64) for array_ in values_)
    is_empty_ = is_flat_ & (size_ <= 1e-5 * scale_)
    if is_empty_.any():
        warnings.warn(f"The output of {is_empty_.sum()} of {len(is_empty_)} samples is the same as for the baseline or "
                      "background. Their values say little about the model.", stacklevel=4)

    # If the output does not change, allow for the rounding error of a float32 network. Values that cancel each other leave
    # a rounding error too. Tests measured up to 4 times the precision times their absolute sum, and the limit is 10 times.
    # A larger limit would hide wrong values.
    allowed_ = np.where(is_flat_, 1e-3 * scale_, _MAX_RESIDUAL_FRACTION * change_)
    rounding_ = size_ * (_INTERACTION_ROUNDING if result.method == "interactions" else 10 * precision)
    is_unexplained_ = np.abs(result.residuals) > np.maximum(allowed_, rounding_)

    # SHAP values add up by construction. If they do not, the tree explainer explained another output than predict.
    if is_unexplained_.any() and result.method == "shap":
        raise ValueError("The SHAP values do not add up to the prediction, because SHAP does not support this model. "
                         "Pass model.predict to ModelExplainer instead of the model.")

    if is_unexplained_.any():
        advice_ = ("Use more steps or samples. If that does not help, the gradients do not describe the model: use shap."
                   if result.method != "interactions" else "Check that the model gives the same output for the same input.")
        warnings.warn(f"The values of {is_unexplained_.sum()} of {len(is_unexplained_)} samples miss more than "
                      f"{_MAX_RESIDUAL_FRACTION:.0%} of the change in the output. {advice_}", stacklevel=4)

    # Estimated interactions always add up to the prediction, even if they are wrong. Compare them with their errors, for
    # each sample, because a sample with large interactions would hide the others.
    if result.method == "interactions" and result.standard_errors is not None:
        is_pair_ = ~np.eye(values_[0].shape[1], dtype=bool)
        errors_ = np.linalg.norm(result.standard_errors[:, is_pair_], axis=1)
        pairs_ = np.linalg.norm(values_[0][:, is_pair_], axis=1)

        # Ignore the rounding errors of a model without interactions. They grow with the values and with the output.
        is_poor_ = errors_ > np.maximum(_MAX_INTERACTION_ERROR * pairs_, np.maximum(rounding_, 16 * precision * scale_))
        if is_poor_.any():
            worst_ = (errors_[is_poor_] / pairs_[is_poor_]).max()
            warnings.warn(f"The interactions of {is_poor_.sum()} of {len(is_poor_)} samples are poor estimates, with errors of "
                          f"up to {worst_:.0%} of their size. The order of the pairs can be wrong. Increase max_evaluations, or "
                          "use fewer and larger groups.", stacklevel=4)
