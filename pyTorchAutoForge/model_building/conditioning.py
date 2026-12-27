"""Feature-wise affine conditioning (FiLM) for feature tensors of any rank.

``FiLMGenerator`` maps a conditioning vector to a scale (gamma) and a shift (beta).
``AffineModulation`` applies them to the features as ``scale * features + shift``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from pyTorchAutoForge.model_building._validation import _Require_positive_int


class AffineModulation(nn.Module):
    """Apply ``scale * features + shift`` with PyTorch broadcasting.

    Example:
        >>> layer = AffineModulation()
        >>> layer(torch.tensor([2.]), torch.tensor([3.]), torch.tensor([1.])).tolist()
        [7.0]
        >>> list(layer.state_dict())
        []
    """

    def forward(self, features: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        """Return ``scale * features + shift``, multiplying first.

        Args:
            features: Feature tensor.
            scale: Scale, broadcastable to ``features``.
            shift: Shift, broadcastable to ``features``.

        Returns:
            The modulated features.
        """
        # Preserve the multiplication order and the original empty state dictionary.
        return scale * features + shift


class FiLMGenerator(nn.Module):
    """Generate the scale (gamma) and shift (beta) from conditioning vectors.

    The layer starts as the identity: before training it returns scale 1 and shift 0 for
    every input. ``param_shape`` is the shape of the scale and the shift after the channel axis.
    ``(1, 1)`` gives one value per channel for 2D feature maps, ``(1,)`` does the same for
    token sequences and ``(1, 1, 1)`` for volumes. Pass the spatial size instead of ones to
    modulate each position separately. The generator weights keep the keys ``generator.0``
    and ``generator.2``.

    Example:
        >>> layer = FiLMGenerator(2, 8, param_shape=(1, 1, 1))
        >>> scale, shift = layer(torch.zeros(3, 2))
        >>> tuple(scale.shape), bool((shift == 0).all())
        ((3, 8, 1, 1, 1), True)
    """

    def __init__(
        self,
        conditioning_size: int,
        num_channels: int,
        hidden_size: int = 64,
        param_shape: tuple[int, ...] = (1, 1),
    ) -> None:
        """Validate the sizes and build a generator that starts as the identity.

        Args:
            conditioning_size: Length of each conditioning vector.
            num_channels: Number of feature channels to modulate.
            hidden_size: Width of the hidden layer of the generator.
            param_shape: Shape of the scale and the shift after the channel axis. A size of 1
                broadcasts over that axis.

        Raises:
            TypeError: If a size or a feature dimension is not an ``int`` (``bool``
                included).
            ValueError: If a size or a feature dimension is not positive.
        """
        super().__init__()

        # Reject sizes that would build empty layers or an empty scale. Also reject floats
        # and bools, which nn.Linear and reshape would fail on later or read as 1.
        _Require_positive_int("conditioning_size", conditioning_size)
        _Require_positive_int("num_channels", num_channels)
        _Require_positive_int("hidden_size", hidden_size)
        for index_, dimension_ in enumerate(param_shape):
            _Require_positive_int(f"param_shape[{index_}]", dimension_)

        self.num_channels = num_channels
        self.param_shape = param_shape

        # Each sample needs one scale and one shift value per channel and position.
        self.params_per_map = num_channels * math.prod(param_shape)

        # Map the conditioning vector to all scale values, followed by all shift values.
        self.generator = nn.Sequential(
            nn.Linear(conditioning_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 2 * self.params_per_map),
        )

        # Start as the identity. With zero weights the output equals the bias, which holds
        # scale 1 and shift 0, so an untrained layer leaves the features unchanged.
        final_layer_ = self.generator[-1]
        assert isinstance(final_layer_, nn.Linear)  # Narrow the Sequential item for mypy.
        nn.init.zeros_(final_layer_.weight)
        with torch.no_grad():
            final_layer_.bias[: self.params_per_map].fill_(1.0)
            final_layer_.bias[self.params_per_map :].zero_()

    def forward(self, conditioning: Tensor) -> tuple[Tensor, Tensor]:
        """Generate the scale (gamma) and shift (beta).

        Args:
            conditioning: Conditioning vectors, shape ``(batch, conditioning_size)``.

        Returns:
            Scale and shift, each shaped ``(batch, num_channels, *param_shape)``.
        """
        parameters_ = self.generator(conditioning)

        # Split the output into its scale half and its shift half, and give each the shape
        # ``(batch, num_channels, *param_shape)``, so that both broadcast against the features.
        output_shape_ = (parameters_.shape[0], self.num_channels, *self.param_shape)
        return (
            parameters_[:, : self.params_per_map].reshape(output_shape_),
            parameters_[:, self.params_per_map :].reshape(output_shape_),
        )
