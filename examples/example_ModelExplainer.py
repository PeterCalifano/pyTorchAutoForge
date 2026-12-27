"""Train a CNN to locate blobs and explain its horizontal coordinate.

Run ``python examples/example_ModelExplainer.py ./explainer-plots`` with the ``explain`` extra
installed. The script prints held-out position error and saves one image per method.
"""

import argparse
from collections.abc import Iterator
from pathlib import Path

import matplotlib
import torch
from torch import nn

from pyTorchAutoForge.evaluation import ModelExplainer, Patch_groups
from pyTorchAutoForge.optimization import TrainingStep, TrainingEngine

_IMAGE_SIZE = 16


def _Make_blobs(num_samples: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Make Gaussian blobs with known centers.

    Args:
        num_samples: Number of images to generate.

    Returns:
        Images of shape [B, 1, H, W] and their (x, y) centers of shape [B, 2].
    """
    # Draw subpixel centers with enough margin to keep the blobs inside the image.
    centers_ = 3.0 + (_IMAGE_SIZE - 7) * torch.rand(num_samples, 2)

    # Evaluate a Gaussian at each pixel so every training target is known exactly.
    pixels_ = torch.arange(_IMAGE_SIZE, dtype=torch.float32)
    dx_ = pixels_[None, None, :] - centers_[:, 0, None, None]
    dy_ = pixels_[None, :, None] - centers_[:, 1, None, None]
    return torch.exp(-0.5 * (dx_.square() + dy_.square())).unsqueeze(1), centers_


def Main() -> None:
    """Train on synthetic blobs, then explain held-out predictions."""
    # Take the figure destination from the command line so the example can run headless.
    parser_ = argparse.ArgumentParser(description=__doc__)
    parser_.add_argument("output_folder", type=Path, help="Folder for the SHAP and Integrated Gradients figures")
    output_folder_: Path = parser_.parse_args().output_folder
    output_folder_.mkdir(parents=True, exist_ok=True)
    matplotlib.use("Agg")

    # Fix the seed for reproducibility and use one CPU thread for the small batches.
    torch.manual_seed(7)
    torch.set_num_threads(1)
    train_images_, train_centers_ = _Make_blobs(512)
    test_images_, test_centers_ = _Make_blobs(64)

    # Keep spatial information until the coordinate head so it can locate each blob.
    model_ = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.Softplus(),
        nn.Flatten(), nn.Linear(8 * _IMAGE_SIZE**2, 2),
    )

    # Fit the CNN to the known centers with small random batches.
    optimizer_ = torch.optim.Adam(model_.parameters(), lr=0.005)
    engine_ = TrainingEngine(model_, optimizer_, TrainingStep.paired(nn.MSELoss()))

    def Batches() -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Preserve the original sampling with replacement and its 120 updates."""
        for _ in range(120):
            indices_ = torch.randint(len(train_images_), (32,))
            yield train_images_[indices_], train_centers_[indices_]

    engine_.train_epoch(Batches(), max_batches=120)

    # Check localization on unseen blobs and show the true and predicted x for the explained samples.
    model_.eval()
    with torch.no_grad():
        predicted_ = model_(test_images_)
    print(f"Held-out mean absolute position error: {(predicted_ - test_centers_).abs().mean():.3f} px")
    print("True x:     ", [round(float(value_), 2) for value_ in test_centers_[:4, 0]])
    print("Predicted x:", [round(float(value_), 2) for value_ in predicted_[:4, 0]])

    # Explain x against a blank image. Patches keep the SHAP computation small.
    explainer_ = ModelExplainer(model_, target=0, target_name="x position (px)")
    images_ = test_images_[:4]
    groups_ = Patch_groups((1, _IMAGE_SIZE, _IMAGE_SIZE), patch_size=4)
    shap_ = explainer_.shap(images_, background=0.0, groups=groups_, permutations=4)
    integrated_ = explainer_.integrated_gradients(images_, baseline=0.0, steps=32)

    # Hide the same fraction of patches for each method so the deletion scores can be compared.
    for result_ in (shap_, integrated_):
        deletion_ = explainer_.deletion_test(result_, background=0.0, groups=groups_, hidden_fraction=0.125)
        residuals_ = result_.residuals
        assert residuals_ is not None
        print(f"{result_.method}: max |residual| = {abs(residuals_).max():.4f} px")
        print(f"  Hide {deletion_.num_hidden} patches: top = {deletion_.top_change.mean():.3f} px, "
              f"random = {deletion_.random_change.mean():.3f} px, ratio = {deletion_.ratio:.2f}")

        # Save one sample as an image so the result is available without a display.
        path_ = output_folder_ / f"{result_.method}.png"
        result_.plot_image(sample=0).savefig(path_)
        print(f"  Saved {path_}")


if __name__ == "__main__":
    Main()
