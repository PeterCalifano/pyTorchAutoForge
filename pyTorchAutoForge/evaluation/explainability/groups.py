"""Split images and sequences into groups for SHAP."""

import torch


def Patch_groups(image_shape: tuple[int, int, int], patch_size: int) -> torch.Tensor:
    """Number the square patches of an image, row by row from the top left.

    All channels of a patch share a group. If the patch size does not divide the image size, the
    patches at the right and bottom edges are smaller.

    Args:
        image_shape: Shape ``(C, H, W)`` of one image.
        patch_size: Height and width of a patch in pixels.

    Returns:
        Group number of each image element, shape ``(C, H, W)``.

    Raises:
        ValueError: If the shape does not have three dimensions or the patch size is not positive.

    Example:
        >>> Patch_groups((1, 3, 4), patch_size=2)[0].tolist()
        [[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3]]
    """
    if len(image_shape) != 3 or patch_size < 1:
        raise ValueError(f"Expected a shape (C, H, W) and a positive patch size, got {tuple(image_shape)} and {patch_size}.")

    # Find the patch row and column of each pixel, then combine them into one number.
    _, height_, width_ = image_shape
    patch_rows_ = torch.arange(height_) // patch_size
    patch_columns_ = torch.arange(width_) // patch_size
    patches_per_row_ = int(patch_columns_[-1]) + 1
    patches_: torch.Tensor = patch_rows_[:, None] * patches_per_row_ + patch_columns_
    return patches_.expand(image_shape).clone()


def Time_groups(sequence_shape: tuple[int, ...], frames_per_group: int = 1) -> torch.Tensor:
    """Number the time intervals of a sequence.

    All elements of a frame share a group. The last interval is shorter if the number of frames is
    not a multiple of ``frames_per_group``.

    Args:
        sequence_shape: Shape ``(T, ...)`` of one sequence, such as ``(T, F)`` or ``(T, C, H, W)``.
        frames_per_group: Number of consecutive frames in a group.

    Returns:
        Group number of each element of the sequence, shape ``(T, ...)``.

    Raises:
        ValueError: If the shape is empty or the number of frames is not positive.

    Example:
        >>> Time_groups((5, 2), frames_per_group=2)[:, 0].tolist()
        [0, 0, 1, 1, 2]
    """
    if len(sequence_shape) == 0 or frames_per_group < 1:
        raise ValueError(f"Expected a sequence shape (T, ...) and a positive number of frames, got {tuple(sequence_shape)} "
                         f"and {frames_per_group}.")

    # Number the frames, then give all elements of a frame its number.
    num_frames_, *frame_shape_ = sequence_shape
    intervals_: torch.Tensor = torch.arange(num_frames_) // frames_per_group
    return intervals_.reshape(num_frames_, *(1 for _ in frame_shape_)).expand(sequence_shape).clone()
