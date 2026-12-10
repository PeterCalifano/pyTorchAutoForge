"""Hide groups of input elements and call the model on its device.

A group is a set of input elements that are hidden together: a table column, an image patch or a time
interval. To hide a group, its elements are replaced with those of a background sample. SHAP and the
deletion test both measure how the output changes when groups are hidden.
"""

from typing import TypeAlias

import numpy as np
import torch

from pyTorchAutoForge.evaluation.explainability._model_call import ModelCall, Run_batched

Groups: TypeAlias = torch.Tensor | np.ndarray | tuple[torch.Tensor | np.ndarray | None, ...] | None


class GroupMasking:
    """Output of the model when only some groups of a sample are visible.

    Hidden groups take their values from each background sample in turn, and the outputs are
    averaged. The masked batches are built on the device of the model.

    Attributes:
        groups: Group number of each element of one sample, one tensor per model input. The numbers
            of an input continue after those of the previous input.
        group_names: Name of each group.
        num_groups: Number of groups of all inputs together.
        num_samples: Number of samples to explain.
        batch_size: Maximum number of rows per model call. It decreases if the GPU runs out of memory.
    """

    def __init__(self, call: ModelCall,
                 background: tuple[torch.Tensor, ...],
                 groups: Groups,
                 *,
                 feature_names: tuple[str, ...] | None,
                 batch_size: int,
                 max_rows: int | None) -> None:
        """Check the groups and number them over all inputs.

        Args:
            call: Model bound to the batch to explain.
            background: Background samples from ``call.match``. A tuple of inputs stays paired: an
                image is always used with the prior of the same background sample.
            groups: Group numbers as in ``ModelExplainer.shap``.
            feature_names: Name of each group. None uses the data frame columns or default names.
            batch_size: Maximum number of rows per model call.
            max_rows: Maximum number of rows for ``check_cost``. None sets no limit.

        Raises:
            ValueError: If the groups or names do not fit the inputs, or ``batch_size`` is not positive.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}.")

        self.batch_size = batch_size
        self.num_samples = call.num_samples
        self._call = call
        self._background = background
        self._max_rows = max_rows

        # Use one entry per model input. None stands for one group per column.
        entries_ = groups if isinstance(groups, tuple) else (groups,)
        if groups is None:
            entries_ = (None,) * len(call.inputs)
        if len(entries_) != len(call.inputs):
            raise ValueError(f"Pass groups as a tuple with one entry for each of the {len(call.inputs)} inputs.")

        # Number the groups one input after the other, so that a group is also a column of the SHAP values.
        numbered_: list[torch.Tensor] = []
        names_: list[str] = []
        for index_, (input_, entry_) in enumerate(zip(call.inputs, entries_)):
            numbered_.append(_Number_groups(input_, entry_, first_number=len(names_)))
            num_new_ = int(numbered_[-1].max()) + 1 - len(names_)
            prefix_ = (f"input {index_} " if len(entries_) > 1 else "") + ("x" if entry_ is None else "group ")
            names_ += [f"{prefix_}{i_}" for i_ in range(num_new_)]

        self.groups = tuple(numbered_)
        self.num_groups = len(names_)

        # Prefer the names of the caller, then the data frame columns, then the default names.
        if feature_names is None and groups is None:
            feature_names = call.column_names
        self.group_names = tuple(feature_names or names_)
        if len(self.group_names) != self.num_groups:
            raise ValueError(f"Expected {self.num_groups} feature names, one per group, got {len(self.group_names)}.")

    def check_cost(self, evaluations_per_sample: int) -> None:
        """Raise ValueError if explaining the batch needs more than max_rows rows.

        Args:
            evaluations_per_sample: Number of combinations of visible groups for each sample.
        """
        num_background_ = len(self._background[0])
        num_rows_ = self.num_samples * evaluations_per_sample * num_background_
        if self._max_rows is not None and num_rows_ > self._max_rows:
            raise ValueError(f"This job needs {num_rows_:,} model rows, more than max_rows={self._max_rows:,}: "
                             f"{self.num_samples} samples x {evaluations_per_sample} combinations of {self.num_groups} groups "
                             f"x {num_background_} background samples. Use fewer of them, or increase max_rows.")

    @torch.no_grad()
    def __call__(self, visible: np.ndarray, sample_index: np.ndarray) -> np.ndarray:
        """Compute the output for combinations of visible groups, averaged over the background.

        Args:
            visible: True for each visible group, shape ``[N, G]``.
            sample_index: Sample of the batch that each row of ``visible`` belongs to, shape ``[N]``.

        Returns:
            Mean output of each combination in double precision, shape ``[N]``.
        """
        # Move the small masks to the device once. The masked inputs are built there.
        device_ = self._call.inputs[0].device
        visible_ = torch.as_tensor(visible, dtype=torch.bool, device=device_)
        sample_index_ = torch.as_tensor(sample_index, dtype=torch.long, device=device_)

        # Each combination needs one row per background sample. A batch can end within a combination.
        num_background_ = len(self._background[0])

        def evaluate_(rows: slice, limit: int) -> torch.Tensor:
            self.batch_size = limit  # Keep a limit that was reduced, so that later calls start with it.

            # Row r belongs to combination r // num_background_ and uses background sample r % num_background_.
            rows_ = torch.arange(rows.start, rows.stop, device=device_)
            combination_ = rows_ // num_background_
            masked_ = self._mask(visible_[combination_], sample_index_[combination_], rows_ % num_background_)
            # Average on the CPU, since MPS does not support float64.
            return self._call(*masked_).cpu().double()

        # Average over the background in double precision.
        outputs_ = torch.cat(tuple(Run_batched(len(visible_) * num_background_, self.batch_size, evaluate_)))
        return outputs_.reshape(-1, num_background_).mean(dim=1).numpy()

    def _mask(self, visible: torch.Tensor,
              sample_index: torch.Tensor,
              background_index: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Build one row per entry of the arguments: visible groups of the sample, the rest from the background."""
        return tuple(torch.where(visible[:, groups_], input_[sample_index], background_[background_index])
                     for input_, background_, groups_ in zip(self._call.inputs, self._background, self.groups))


def _Number_groups(input_batch: torch.Tensor,
                   groups: torch.Tensor | np.ndarray | None,
                   *,
                   first_number: int) -> torch.Tensor:
    """Check the groups of one model input and number them from ``first_number``.

    Args:
        input_batch: Model input, shape ``[B, ...]``.
        groups: Group numbers that broadcast to the shape of one sample. They start at 0, or at
            ``first_number`` if they come from an earlier result. None makes each column a group.
        first_number: Number of groups in the previous inputs.

    Returns:
        Group numbers with the shape of one sample, on the device of the input.
    """
    # Without groups, number the columns of a table. Single pixels or time steps would be too many groups.
    sample_shape_ = input_batch.shape[1:]
    if groups is None:
        if len(sample_shape_) != 1:
            raise ValueError(f"Samples of shape {tuple(sample_shape_)} need groups. Use Patch_groups for images and Time_groups "
                             "for sequences.")
        return torch.arange(sample_shape_[0], device=input_batch.device) + first_number

    # Accept numbers that start at 0, and those of an earlier result, which continue after the previous inputs.
    groups_ = torch.as_tensor(groups, device=input_batch.device)
    numbers_ = groups_.unique().tolist()
    start_ = first_number if numbers_[0] == first_number else 0
    if groups_.is_floating_point() or numbers_ != list(range(start_, start_ + len(numbers_))):
        raise ValueError("Group numbers must be the integers from 0 to G - 1 without gaps.")

    # Expand smaller groups, for example a map [H, W] that holds for all channels of an image [C, H, W].
    try:
        return (groups_.long() - start_ + first_number).broadcast_to(sample_shape_)
    except RuntimeError as error_:
        raise ValueError(f"Groups of shape {tuple(groups_.shape)} do not fit sample shape {tuple(sample_shape_)}.") from error_
