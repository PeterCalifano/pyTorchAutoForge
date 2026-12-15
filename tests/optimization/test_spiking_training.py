"""Train two real leaky integrate-and-fire cells with the same two-pulse task.

See the Norse LIF equations and the snnTorch surrogate gradient tutorial linked
in the training guide. The cells have different reset gradients.
"""

from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from pyTorchAutoForge.api.torch import LoadModel
from pyTorchAutoForge.optimization import ModelTrainingManager, ModelTrainingManagerConfig, TaskType
from pyTorchAutoForge.optimization.training import (
    BpttMode,
    EngineConfig,
    LossTerm,
    SequenceConfig,
    TrainingPlan,
    TrainingStage,
    TrainingStep,
)


@pytest.mark.parametrize("library", ["norse", "snntorch"])
@pytest.mark.parametrize("mode", [BpttMode.FULL, BpttMode.TRUNCATED])
def test_second_spike_trains_the_first_pulse_across_time(
    tmp_path: Path, library: str, mode: BpttMode
) -> None:
    """Train and reload a projection followed by a spiking neuron."""
    norse_ = pytest.importorskip("norse.torch") if library == "norse" else None

    class SpikingProjection(nn.Module):
        """Keep the neuron and its buffers in the same model as the learned weight."""

        def __init__(self) -> None:
            super().__init__()
            self.projection = nn.Linear(1, 1, bias=False)

            # Match v(t) = v(t-1)/2 + w before a spike. Norse integrates half
            # of the input current and forgets the previous current.
            self.cell: nn.Module
            if norse_ is not None:
                self.cell = norse_.LIFCell(
                    norse_.LIFParameters(
                        tau_mem_inv=500.0,
                        tau_syn_inv=1000.0,
                        v_th=1.0,
                        v_reset=0.0,
                        v_leak=0.0,
                        method="super",
                        alpha=1.0,
                    ),
                    dt=0.001,
                )
            else:
                snn_ = pytest.importorskip("snntorch")
                surrogate_ = pytest.importorskip("snntorch.surrogate")
                self.cell = snn_.Leaky(
                    beta=0.5,
                    threshold=1.0,
                    spike_grad=surrogate_.fast_sigmoid(slope=1.0),
                    reset_mechanism="subtract",
                    reset_delay=True,
                )

        def forward(
            self, pulse: Tensor, state: tuple[Tensor, ...]
        ) -> tuple[Tensor, tuple[Tensor, ...]]:
            """Return a spike and the state to carry to the next pulse."""
            current_ = self.projection(pulse)
            if norse_ is not None:
                spike_, state_ = self.cell(2 * current_, norse_.LIFFeedForwardState(*state))
                return spike_, state_
            spike_, voltage_ = self.cell(current_, state[0])
            return spike_, (voltage_,)

    def Initial_state(batch: Tensor) -> tuple[Tensor, ...]:
        """Start every clip at rest, including validation clips."""
        # Norse also carries the synaptic current.
        zero_ = torch.zeros_like(batch[0, :, :1])

        return (zero_, zero_) if library == "norse" else (zero_,)

    def Spike_error(spikes: Tensor, chunk: Tensor) -> LossTerm:
        """Supervise the final pulse while retaining the whole sequence history."""
        # Select the labelled pulses from the second column.
        labelled_ = chunk[:, 1].bool()
        errors_ = spikes[labelled_] - 1

        return LossTerm("spike", errors_.square().sum(), labelled_.sum())

    # A single scalar projection drives both pulses. No image data or download is needed.
    model_ = SpikingProjection()
    with torch.no_grad():
        model_.projection.weight.fill_(0.5)
    config_ = ModelTrainingManagerConfig(
        tasktype=TaskType.CUSTOM,
        plan=TrainingPlan(
            "pulses",
            (
                TrainingStage(
                    "spikes", 1, engine_config=EngineConfig(bptt=mode, tbptt_chunks=1)
                ),
            ),
        ),
        optimizer=torch.optim.SGD,
        learning_rate=0.125,
        momentum=0.0,
        mlflow_logging=False,
        device="cpu",
        checkpoint_dir=tmp_path,
    )

    # Share the engine's sequence splitting and graph cuts across both cells.
    step_ = TrainingStep(
        forward=lambda model, chunk, state: model(chunk[:, :1], state),
        sequence=SequenceConfig(iter_chunks=iter, initial_state=Initial_state),
        losses=[Spike_error],
    )
    manager_ = ModelTrainingManager(model_, None, config_, training_step=step_)
    clip_ = torch.tensor([[[1.0, 0.0]], [[1.0, 1.0]]])
    manager_.fit([clip_], [clip_, clip_])

    # The first voltages are 1/2 and 3/4. The last spike is zero, the target one.
    # Its surrogate derivative is 16/25. TBPTT cuts all but the immediate path.
    # Full BPTT adds 1/2 for snnTorch, or (1 - 1/2 * 4/9)/2 for Norse's reset.
    # SGD with rate 1/8 gives 0.66, 0.74 and 13/18 respectively.
    expected_ = 0.66
    if mode is BpttMode.FULL:
        expected_ = 13 / 18 if library == "norse" else 0.74
    assert model_.projection.weight.item() == pytest.approx(expected_)
    assert manager_.result is not None
    record_ = manager_.result.history[0]
    assert record_.train.optimizer_steps == 1
    assert record_.train.loss == 1
    assert record_.validation is not None
    assert record_.validation.loss == (1 if mode is BpttMode.TRUNCATED else 0)

    # Reload both layers and start at rest. Only the full-gradient update
    # crosses threshold on pulse two, since 1.5 * 0.66 is still below one.
    restored_ = SpikingProjection().eval()
    LoadModel(restored_, manager_.result.model_path)
    with torch.no_grad():
        first_, state_ = restored_(clip_[0, :, :1], Initial_state(clip_))
        second_, _ = restored_(clip_[1, :, :1], state_)
    assert first_.item() == 0
    assert second_.item() == (0 if mode is BpttMode.TRUNCATED else 1)
