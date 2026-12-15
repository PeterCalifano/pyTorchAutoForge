"""Real compact matching, flow, token and masked sequence integration fixtures."""

import pytest
import torch
from torch import nn

from pyTorchAutoForge.optimization import CustomLossFcn
from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    EngineConfig,
    LossTerm,
    MeanLoss,
    ScalarAccumulation,
    SequenceConfig,
    BpttMode,
    TrainingEngine,
    TrainingStep,
)

pytestmark = pytest.mark.integration


def test_ragged_matching_native_output_and_masked_correspondences():
    torch.manual_seed(6)

    class Matcher(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = nn.Linear(3, 4)

        def forward(self, left, right):
            return [
                {
                    "scores": self.projection(first) @ self.projection(second).T,
                    "shape": (len(first), len(second)),
                }
                for first, second in zip(left, right, strict=True)
            ]

    def matching(predictions, batch):
        # Sum the cross entropy of the matched points and count them for the mean.
        numerators = []
        count = 0
        for output, matches in zip(predictions, batch["matches"], strict=True):
            eligible = matches >= 0
            numerators.append(
                nn.functional.cross_entropy(
                    output["scores"][eligible], matches[eligible], reduction="sum"
                )
            )
            count += int(eligible.sum())

        return LossTerm("matching", torch.stack(numerators).sum(), count)

    # Share the ragged forward and keep the correspondence mask in the loss.
    step = TrainingStep(
        losses=[matching],
        forward=lambda model, batch: model(batch["left"], batch["right"]),
    )

    # Two ragged pairs. Each match index points into "right"; -1 marks a left point with no
    # match, which the loss leaves out.
    batch = {
        "left": [torch.randn(2, 3), torch.randn(3, 3)],
        "right": [torch.randn(4, 3), torch.randn(2, 3)],
        "matches": [torch.tensor([1, 3]), torch.tensor([0, -1, 1])],
    }
    model = Matcher()
    before = model.projection.weight.detach().clone()
    engine = TrainingEngine(model, torch.optim.Adam(model.parameters(), 0.01), step)
    result = engine.train_epoch([batch])

    # The mass is the count of matched points: 2 in the first pair and 2 in the second.
    assert result.term_totals["matching"][1] == 4
    assert not torch.equal(before, model.projection.weight)


def test_label_free_optical_flow_uses_differentiable_warp_and_reconstruction():
    torch.manual_seed(7)

    class Flow(nn.Module):
        def __init__(self):
            super().__init__()
            self.flow = nn.Conv2d(2, 2, 1)
            # Start with zero flow, so the first warp returns the left image unchanged.
            nn.init.zeros_(self.flow.weight)
            assert self.flow.bias is not None
            nn.init.zeros_(self.flow.bias)

        def forward(self, left, right):
            flow = self.flow(torch.cat((left, right), dim=1))

            # Build the identity sampling grid over the image.
            vertical, horizontal = torch.meshgrid(
                torch.linspace(-1, 1, left.shape[-2]),
                torch.linspace(-1, 1, left.shape[-1]),
                indexing="ij",
            )
            # grid_sample takes (x, y) coordinates in [-1, 1] with shape (N, H, W, 2), so the
            # flow channels move to the last axis before they offset the identity grid.
            grid = torch.stack((horizontal, vertical), dim=-1).unsqueeze(0)
            grid = grid + flow.permute(0, 2, 3, 1) * 0.1
            warped = nn.functional.grid_sample(
                left, grid, align_corners=True, padding_mode="border"
            )
            return {"flow": flow, "warped": warped}

    def smoothness(predictions, batch):
        # Compare neighboring horizontal flow values without any motion labels.
        differences = predictions["flow"].diff(dim=3)

        return LossTerm("smoothness", differences.square().sum(), differences.numel(), 0.01)

    # Reuse the warped image and the flow field from a single prediction.
    photometric = MeanLoss(
        "photometric",
        nn.MSELoss(),
        prediction=lambda output: output["warped"],
        target=lambda batch: batch["right"],
    )
    step = TrainingStep(
        losses=[photometric, smoothness], forward=lambda model, batch: model(**batch)
    )

    # The right image is the left image shifted by one pixel along x. No flow label is
    # given: the model must learn the shift from the photometric error alone.
    left = torch.linspace(0, 1, 64).reshape(1, 1, 8, 8)
    batch = {"left": left, "right": torch.roll(left, 1, dims=-1)}
    model = Flow()
    before = model.flow.weight.detach().clone()
    engine = TrainingEngine(model, torch.optim.Adam(model.parameters(), 0.02), step)
    initial = engine.evaluate([batch]).loss

    # Each row has seven errors of 1/63 and one of 7/63. The initial MSE is 1/567.
    assert initial == pytest.approx(1 / 567)

    # Three epochs of one batch each must move the weights and lower the loss.
    for _ in range(3):
        assert engine.train_epoch([batch]).optimizer_steps == 1
    assert not torch.equal(before, model.flow.weight)

    final = engine.evaluate([batch]).loss
    assert initial is not None
    assert final is not None
    assert final < initial


def test_integer_tokens_attention_masks_and_native_transformer_dictionary():
    torch.manual_seed(8)

    class TokenModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(8, 4, padding_idx=0)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(4, 2, 8, dropout=0, batch_first=True), 1
            )
            self.head = nn.Linear(4, 8)

        def forward(self, tokens, attention_mask):
            assert tokens.dtype == torch.int64
            # True above the diagonal blocks attention to later positions.
            causal = torch.ones(tokens.shape[1], tokens.shape[1], dtype=torch.bool).triu(1)
            hidden = self.encoder(
                self.embedding(tokens), mask=causal, src_key_padding_mask=~attention_mask
            )
            return {"logits": self.head(hidden), "lengths": attention_mask.sum(1)}

    def next_token(predictions, batch):
        # Position t predicts token t + 1. Count only real tokens at that next position.
        eligible = batch["attention_mask"][:, 1:]
        losses = nn.functional.cross_entropy(
            predictions["logits"][:, :-1][eligible],
            batch["tokens"][:, 1:][eligible],
            reduction="sum",
        )

        return LossTerm("next_token", losses, eligible.sum())

    # Pass both tensors as keyword arguments to the same transformer.
    step = TrainingStep(losses=[next_token], forward=lambda model, batch: model(**batch))

    # Token 0 is padding, so the attention mask is tokens != 0.
    tokens = torch.tensor([[1, 2, 3, 0], [3, 2, 0, 0]])
    model = TokenModel()
    before = model.embedding.weight.detach().clone()
    engine = TrainingEngine(model, torch.optim.Adam(model.parameters(), 0.01), step)
    result = engine.train_epoch([{"tokens": tokens, "attention_mask": tokens != 0}])

    # Real next-token targets: 2 and 3 in the first row, 2 in the second.
    assert result.term_totals["next_token"][1] == 3
    assert not torch.equal(before, model.embedding.weight)


def test_mixed_length_gru_resets_and_padding_preserve_only_valid_gradients() -> None:
    class Recurrent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cell = nn.GRUCell(2, 3)
            self.head = nn.Linear(3, 1)

        def forward(self, values: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
            hidden: torch.Tensor = self.cell(values, state)
            return hidden

    def chunks(batch: dict[str, torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        # Split time without separating the two samples.
        return [
            {name: values[index] for name, values in batch.items()}
            for index in range(len(batch["values"]))
        ]

    def forward(
        model: nn.Module, batch: dict[str, torch.Tensor], state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Reset lanes before the step and keep the old state at padded inputs.
        assert isinstance(model, Recurrent)
        reset = torch.where(batch["reset"][:, None], torch.zeros_like(state), state)
        candidate = model(batch["values"], reset)
        state = torch.where(batch["input_valid"][:, None], candidate, reset)

        return model.head(state), state

    def readout(predictions: torch.Tensor, batch: dict[str, torch.Tensor]) -> LossTerm:
        # Count only the lanes whose loss is valid at this chunk.
        error = predictions[batch["loss_valid"]]

        return LossTerm("readout", error.square().sum(), error.numel())

    # Let the engine carry state between chunks, independently of label availability.
    step = TrainingStep(
        losses=[readout],
        forward=forward,
        sequence=SequenceConfig(chunks, initial_state=lambda batch: torch.zeros(2, 3)),
    )

    # Four chunks of two lanes. Lane 0: every input valid, reset at chunk 2, loss at chunk 3.
    # Lane 1: inputs valid at chunks 0 and 1 only, loss at chunk 1, no reset. The inputs
    # require gradients so that the test can see which inputs reach the loss.
    inputs = [torch.full((2, 2), 0.5493061443340549, requires_grad=True) for _ in range(4)]
    sequence = {
        "values": torch.stack(inputs),
        "input_valid": torch.tensor([[True, True], [True, True], [True, False], [True, False]]),
        "loss_valid": torch.tensor([[False, False], [False, True], [False, False], [True, False]]),
        "reset": torch.tensor([[False, False], [False, False], [True, False], [False, False]]),
    }
    # Set z = 1/2 and the first candidate to tanh(atanh(1/2)) = 1/2.
    # Both supervised states then follow 0 -> 1/4 -> 3/8.
    model = Recurrent()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.cell.weight_ih[6, 0] = 1
        model.head.weight[0, 0] = 1
    engine: TrainingEngine[dict[str, torch.Tensor], torch.Tensor] = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.125),
        step,
        EngineConfig(bptt=BpttMode.FULL),
    )
    result = engine.train_epoch([sequence])

    # The mean loss is 9/64. A head gradient of 9/32 subtracts 9/256 from its weight.
    assert result.loss == pytest.approx(0.140625)
    assert model.head.weight[0, 0].item() == pytest.approx(0.96484375)

    # The last input derivative is (3/8) * (1/2) * (3/4). One more step halves it.
    # The reset breaks the earlier path in lane 0 and padding excludes lane 1 at the end.
    torch.testing.assert_close(inputs[0].grad, torch.tensor([[0.0, 0.0], [0.0703125, 0.0]]))
    torch.testing.assert_close(inputs[3].grad, torch.tensor([[0.140625, 0.0], [0.0, 0.0]]))


def test_loader_factory_preserves_native_batch_sampler_collate_and_supplied_loader():
    from torch.utils.data import TensorDataset

    from pyTorchAutoForge.optimization.training import LoaderConfig, build_loader

    # collate records the values of each batch it builds. The batch sampler fixes the order:
    # indices [2, 0] give values [3.0, 1.0], and index [1] gives [2.0].
    calls = []
    batches = [[2, 0], [1]]
    generator = torch.Generator().manual_seed(11)
    dataset = TensorDataset(torch.tensor([[1.0], [2.0], [3.0]]))

    def collate(samples):
        values = torch.stack([sample[0] for sample in samples])
        calls.append(values.flatten().tolist())
        return {"native_values": values}

    def initialize_worker(worker_id):
        raise AssertionError("Zero-worker factory must not invoke worker initialization.")

    loader = build_loader(
        dataset,
        LoaderConfig(),
        batch_sampler=batches,
        collate_fn=collate,
        generator=generator,
        worker_init_fn=initialize_worker,
    )

    # Regress toward zero without manufacturing targets in the loader.
    step = TrainingStep(
        forward=lambda model, batch: model(batch["native_values"]),
        losses=[lambda output, batch: LossTerm("native", output.square().sum(), output.numel())],
    )

    model = nn.Linear(1, 1)
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), step)
    engine.train_epoch(loader)
    engine.evaluate(loader)

    # One pass for training and one for evaluation, each in batch sampler order.
    assert calls == [[3.0, 1.0], [2.0], [3.0, 1.0], [2.0]]

    # The factory passes the caller's objects to PyTorch unchanged.
    assert loader.generator is generator
    assert loader.batch_sampler is batches
    assert loader.worker_init_fn is initialize_worker


class _Shift(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, inputs):
        return inputs + self.bias


def _Masked_mse(predictions, targets):
    valid = torch.isfinite(targets)
    return (predictions[valid] - targets[valid]).square().mean()


def _Masked_mse_with_count(predictions, targets):
    loss = _Masked_mse(predictions, targets)
    return {"lossValue": loss, "lossCount": torch.isfinite(targets).sum()}


# NaN marks a missing target. The first batch has one valid error of 1 in two examples,
# the second three valid errors of 4 in one example, and the third no valid target.
_NAN = float("nan")
_MASKED_BATCHES = [
    (torch.zeros(2, 1), torch.tensor([[1.0], [_NAN]])),
    (torch.zeros(1, 4), torch.tensor([[2.0, 2.0, 2.0, _NAN]])),
    (torch.zeros(1, 2), torch.tensor([[_NAN, _NAN]])),
]


@pytest.mark.parametrize(
    ("loss_fn", "strategy"),
    [
        (_Masked_mse_with_count, AccumulationStrategy.RETAIN_GRAPHS),
        (
            CustomLossFcn(_Masked_mse, count_fn=lambda targets: torch.isfinite(targets).sum()),
            AccumulationStrategy.BACKWARD_PER_MICROBATCH,
        ),
    ],
    ids=["count-after-forward", "count-from-targets"],
)
def test_supervised_loss_count_weights_masked_means_over_an_update(loss_fn, strategy):
    model = _Shift()
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), lr=1.0),
        TrainingStep.paired(loss_fn, name="labels"),
        EngineConfig(gradient_accumulation_steps=3, accumulation_strategy=strategy),
    )
    result = engine.train_epoch(_MASKED_BATCHES)

    # Weighted by valid errors: (1 * 1 + 4 * 3) / 4 = 3.25. Weighted by examples it would be
    # (1 * 2 + 4 * 1) / 3 = 2. The gradient of the pooled loss at bias 0 is
    # 2 * ((0 - 1) + 3 * (0 - 2)) / 4 = -3.5, so one SGD step at lr 1 moves the bias to 3.5.
    assert result.optimizer_steps == 1
    assert result.loss == pytest.approx(3.25)
    assert result.term_totals["labels"][1] == 4
    assert model.bias.item() == pytest.approx(3.5)


def test_target_count_requires_a_mean_and_a_fixed_scalar() -> None:
    """Reject sums and counts that cannot serve as fixed denominators."""
    # A count only weights an existing mean. It cannot turn a sum into a mean.
    with pytest.raises(ValueError, match="mean loss"):
        TrainingStep.paired(CustomLossFcn(nn.MSELoss(reduction="sum"), count_fn=torch.numel))

    # Check before converting to float, which would drop the graph or the extra dimension.
    batch = (torch.zeros(1, 1), torch.ones(1, 1))
    for count in (torch.tensor(1.0, requires_grad=True), torch.tensor([1.0])):
        step = TrainingStep.paired(CustomLossFcn(_Masked_mse, count_fn=lambda targets: count))
        with pytest.raises(ValueError, match="fixed scalar"):
            step.loss_counts(batch)


def test_loss_count_after_forward_requires_retained_graphs():
    # The count is known only after the forward pass, so loss_counts(batch) cannot match it.
    model = _Shift()
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), lr=1.0),
        TrainingStep.paired(_Masked_mse_with_count),
        EngineConfig(
            gradient_accumulation_steps=3,
            accumulation_strategy=AccumulationStrategy.BACKWARD_PER_MICROBATCH,
        ),
    )
    with pytest.raises(ValueError, match="differs from loss_counts.*RETAIN_GRAPHS"):
        engine.train_epoch(_MASKED_BATCHES)


@pytest.mark.parametrize(("as_sum", "rate", "loss"), [(False, 0.25, 64.0), (True, 1 / 4096, 65536.0)])
def test_finite_half_precision_losses_can_exceed_float16_when_added(
    as_sum: bool, rate: float, loss: float
) -> None:
    """Combine two finite scalar losses without overflowing before backward."""

    def squared_error(predictions: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        # Keep each batch sum at 32,768, within the range of float16.
        errors = (predictions - 8).half()

        return errors.square().sum()

    # Supply the sum as an objective or normalize the same errors by their count.
    if as_sum:
        step = TrainingStep(objective=squared_error)
    else:
        step = TrainingStep(
            losses=[lambda pred, data: LossTerm("square", squared_error(pred, data), pred.numel())]
        )

    # Start at zero so the gradient is -16 for the mean and -16,384 for the sum.
    model = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(model.weight)
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), lr=rate),
        step,
        EngineConfig(
            gradient_accumulation_steps=2,
            accumulation_strategy=AccumulationStrategy.RETAIN_GRAPHS,
            scalar_accumulation=ScalarAccumulation.SUM,
        ),
    )
    result = engine.train_epoch([torch.ones(512, 1), torch.ones(512, 1)])

    # Both batches reach one step that moves the weight from 0 to 4.
    assert result.loss == loss
    assert model.weight.item() == 4.0
