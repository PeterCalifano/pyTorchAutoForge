"""Learn from labels, input reconstruction and a latent penalty in one training step on the CPU.

Run ``python -m examples.example_TrainingStepMixedLosses`` from the repository root. The script
first prints the calls of one update: one forward pass per batch, every loss term on that
output, then one backward pass and one optimizer step from the engine. It then trains with
``TrainingEngine`` and prints each term's mean, and trains the same step through
``ModelTrainingManager``. The label error falls to about zero. This example needs no downloads
or tracking server.
"""

from tempfile import TemporaryDirectory

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.optimization import (
    ModelTrainingManager,
    ModelTrainingManagerConfig,
    TaskType,
)
from pyTorchAutoForge.optimization.training import (
    EngineConfig,
    EpochResult,
    LossTerm,
    MeanLoss,
    TrainingEngine,
    TrainingStep,
)


class CallTrace:
    """Print the calls of the first update, then stay silent."""

    def __init__(self) -> None:
        """Start enabled, so that the first update is shown."""
        self.enabled = True

    def report(self, message: str) -> None:
        """Print one call while the trace is enabled."""
        if self.enabled:
            print("   ", message)


TRACE = CallTrace()


class EncoderWithTwoHeads(nn.Module):
    """Encode 4 inputs to 2 latent values, then predict 1 target and rebuild the 4 inputs."""

    def __init__(self) -> None:
        """Build the encoder, the target head and the decoder."""
        super().__init__()
        self.encoder = nn.Linear(4, 2)
        self.head = nn.Linear(2, 1)
        self.decoder = nn.Linear(2, 4)

    def forward(self, inputs: Tensor) -> dict[str, Tensor]:
        """Return the prediction, the reconstruction and the latent code."""
        latent_ = self.encoder(inputs)
        return {
            "target": self.head(latent_),
            "reconstruction": self.decoder(latent_),
            "latent": latent_,
        }


class TracedMSE(nn.MSELoss):
    """Compute the mean squared error and report each call."""

    def __init__(self, term_name: str) -> None:
        """Keep the term name for the trace."""
        super().__init__()
        self.term_name = term_name

    def forward(self, predictions: Tensor, targets: Tensor) -> Tensor:
        """Report the call, then return the plain mean squared error."""
        TRACE.report(f"loss term {self.term_name!r}")
        return super().forward(predictions, targets)


def Forward(model: nn.Module, batch: list[Tensor]) -> dict[str, Tensor]:
    """Run the model once on the inputs of a (inputs, targets) batch."""
    TRACE.report(f"forward on {tuple(batch[0].shape)}  <- TrainingStep, once per batch")
    return model(batch[0])


def Latent_penalty(output: dict[str, Tensor], batch: object) -> LossTerm:
    """Penalize large latent values. Any function that returns a LossTerm is a loss term."""
    TRACE.report("loss term 'latent_l2'")
    latent_ = output["latent"]
    return LossTerm("latent_l2", latent_.square().sum(), latent_.numel(), coefficient=0.01)


def Build_step() -> TrainingStep:
    """Combine a supervised, a self-supervised and a regularizing term on one forward."""
    # Compare the target head with the labels in the second field of the batch.
    labels_ = MeanLoss(
        "labels", TracedMSE("labels"),
        prediction=lambda output: output["target"], target=lambda batch: batch[1],
    )

    # Rebuild the inputs from the latent code, with half the weight of the labels.
    reconstruction_ = MeanLoss(
        "reconstruction", TracedMSE("reconstruction"), coefficient=0.5,
        prediction=lambda output: output["reconstruction"], target=lambda batch: batch[0],
    )
    return TrainingStep(forward=Forward, losses=[labels_, reconstruction_, Latent_penalty])


def Term_means(result: EpochResult) -> str:
    """Format the mean and the coefficient of each loss term of one epoch."""
    return ", ".join(
        f"{name} {total / count:.3f} x{coefficient}"
        for name, (total, count, coefficient) in result.term_totals.items()
    )


def main() -> None:
    """Show the calls of one update, then train with the engine and with the manager."""
    # Make the target a fixed linear function of the input.
    generator_ = torch.Generator().manual_seed(0)
    inputs_ = torch.randn(64, 4, generator=generator_)
    targets_ = inputs_ @ torch.tensor([[1.0], [-2.0], [0.5], [0.0]])
    train_loader_ = DataLoader(TensorDataset(inputs_[:48], targets_[:48]), batch_size=8)
    valid_loader_ = DataLoader(TensorDataset(inputs_[48:], targets_[48:]), batch_size=8)
    step_ = Build_step()

    # Accumulate two batches per update. The hooks show when the engine runs backward and
    # steps the optimizer.
    torch.manual_seed(0)
    model_ = EncoderWithTwoHeads()
    optimizer_ = torch.optim.SGD(model_.parameters(), lr=0.05)
    model_.head.weight.register_hook(
        lambda grad: TRACE.report("backward reaches the model  <- engine")
    )
    optimizer_.register_step_pre_hook(
        lambda optimizer, args, kwargs: TRACE.report("optimizer.step()  <- engine, once per update")
    )
    engine_ = TrainingEngine(
        model_, optimizer_, training_step=step_,
        config=EngineConfig(gradient_accumulation_steps=2),
    )

    print("Calls in the first update (2 batches):")
    engine_.train_epoch(train_loader_, max_batches=2)
    TRACE.enabled = False

    # Train and validate with the engine alone.
    print("\nTrainingEngine.train_epoch and evaluate:")
    for epoch_ in range(1, 31):
        train_ = engine_.train_epoch(train_loader_)
        if epoch_ in (1, 10, 30):
            valid_ = engine_.evaluate(valid_loader_)
            print(
                f"epoch {epoch_:2d}: train {train_.loss:.3f} ({Term_means(train_)}), "
                f"valid {valid_.loss:.3f}"
            )

    # The manager takes the same step and adds the stage plan, model selection and model files.
    print("\nThe same step through ModelTrainingManager:")
    torch.manual_seed(0)
    with TemporaryDirectory() as folder_:
        config_ = ModelTrainingManagerConfig(
            tasktype=TaskType.CUSTOM, epochs=30, learning_rate=0.01, device="cpu",
            checkpoint_dir=folder_, mlflow_logging=False,
        )
        manager_ = ModelTrainingManager(EncoderWithTwoHeads(), None, config_, training_step=step_)
        manager_.fit(train_loader_, valid_loader_)
        print(f"last epoch: {Term_means(manager_.result.history[-1].train)}")


if __name__ == "__main__":
    main()
