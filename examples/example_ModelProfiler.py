"""Profile an existing model after loading its weights into a new instance.

Run `python -m examples.example_ModelProfiler` with PyTorch installed.
The CPU profiler prints a table and the linear map produces [[6.0], [-2.0]].
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from pyTorchAutoForge.api.torch import LoadModel, SaveModel
from pyTorchAutoForge.evaluation import ModelProfilerHelper


def main() -> None:
    """Save, reload and profile a two-feature regression model on the CPU."""
    # Use known weights so the example also verifies the loaded model's predictions.
    model_ = nn.Linear(2, 1)
    with torch.no_grad():
        model_.weight.copy_(torch.tensor([[2.0, -1.0]]))
        model_.bias.fill_(3.0)
    with TemporaryDirectory() as run_:
        path_ = SaveModel(model_, Path(run_) / "linear.pth")
        restored_ = LoadModel(nn.Linear(2, 1), path_).eval()

    # Supply the exact batch to the profiler and to the prediction call.
    sample_ = torch.tensor([[4.0, 5.0], [-2.0, 1.0]])
    profiler_ = ModelProfilerHelper(restored_, sample_, device="cpu")
    profiler_.run_prof()
    with torch.no_grad():
        print(restored_(sample_).tolist())


if __name__ == "__main__":
    main()
