"""Fit two outputs with AdamW and a cosine learning-rate schedule on the CPU.

Run ``python -m examples.example_RegressionSupervised`` from the repository root.
Expect decreasing validation loss and a selected epoch and model path under
``checkpoints``. This example needs no downloads or tracking server.
"""

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.datasets import DataloaderIndex
from pyTorchAutoForge.optimization import ModelTrainingManager, ModelTrainingManagerConfig, TaskType


class SimpleNN(nn.Module):
    """Regress two values from a vector through two hidden layers."""

    def __init__(self, input_size: int, output_size: int) -> None:
        """Build the same network for any input and output widths."""
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)

    def forward(self, inputs: Tensor) -> Tensor:
        """Predict one output vector per example."""
        hidden_ = torch.relu(self.fc1(inputs))
        features_ = torch.relu(self.fc2(hidden_))
        predictions_: Tensor = self.fc3(features_)
        return predictions_


def main() -> None:
    """Train and validate the model with the same optimizer used by the scheduler."""
    # Give the network a learnable task and hold out a tenth of the samples.
    torch.manual_seed(7)
    inputs_ = torch.randn(1000, 20)
    targets_ = torch.stack((inputs_[:, 0] + inputs_[:, 1], inputs_[:, 2] - inputs_[:, 3]), dim=1)
    batches_ = DataLoader(TensorDataset(inputs_, targets_), batch_size=128, shuffle=True)
    loaders_ = DataloaderIndex(batches_, split_ratio=0.9)

    # Bind the schedule to the actual optimizer so both share its parameter groups.
    model_ = SimpleNN(input_size=20, output_size=2)
    optimizer_ = torch.optim.AdamW(model_.parameters(), lr=0.01, weight_decay=1e-8)
    epochs_ = 15
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.REGRESSION, epochs=epochs_, optimizer=optimizer_,
        lr_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_, T_max=epochs_),
        eval_example=True, checkpoint_dir="checkpoints", device="cpu", mlflow_logging=False,
    )

    # Read the selected epoch and its weights from the same run.
    trainer_ = ModelTrainingManager(model_, nn.HuberLoss(), config_, dataloader_index=loaders_)
    trainer_.fit()
    if trainer_.result is not None:
        print("Selected epoch", trainer_.result.best_epoch, trainer_.result.model_path)


if __name__ == "__main__":
    main()
