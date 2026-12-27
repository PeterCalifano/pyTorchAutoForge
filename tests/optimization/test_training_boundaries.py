"""Resume at an epoch boundary, multi-batch windows and optional observers.

The tests check a nonadditive objective over a window of batches, an exact resume of model,
optimizer, loader and random state from an epoch checkpoint, the engine state after a failed
phase, how run journals handle failing observers, and that the training engine imports
without the optional tracking and export packages.
"""

import copy
import json
import random
import subprocess
import sys
from collections.abc import Sequence
from typing import cast

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.api.torch import LoadModel, SaveModel
from pyTorchAutoForge.optimization.training import (
    EngineConfig,
    LoaderState,
    ObserverBinding,
    PhaseRecord,
    RecoverySelection,
    ResumeMode,
    RunJournal,
    RunStatus,
    StepResult,
    TrainingEngine,
    TrainingStep,
    WorkerStartMethod,
    load_recovery_checkpoint,
    save_recovery_checkpoint,
)
from tests.training_helpers import Build_tensor_dataset_step, Mean_squared_output

pytestmark = pytest.mark.integration


def test_window_reducer_gradient_matches_the_whole_window_loss() -> None:
    """Make two one-row batches compete in one cross-entropy objective."""

    def reduce_window(results: Sequence[StepResult[None]]) -> StepResult[None]:
        # Compare each row with every row of the window, including its own match.
        embeddings = torch.cat([cast(torch.Tensor, result.outputs) for result in results])
        logits = embeddings @ embeddings.T
        targets = torch.arange(len(embeddings))

        return StepResult(objective=nn.functional.cross_entropy(logits, targets))

    # Start at w = 1 so the two logits rows are [0, 0] and [0, 1].
    model = nn.Linear(1, 1, bias=False).double()
    nn.init.ones_(model.weight)
    batches = [torch.zeros(1, 1, dtype=torch.float64), torch.ones(1, 1, dtype=torch.float64)]

    # Pool the batches before backward. Either row alone would have zero cross entropy.
    result = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.1),
        TrainingStep(reduce_window=reduce_window),
        EngineConfig(window_batches=2),
    ).train_epoch(batches)

    # Check (log(2) + log(1 + exp(-w²))) / 2. At w = 1 its derivative is -1 / (1 + e).
    assert result.loss == pytest.approx(0.5032044340390841, abs=1e-12)
    assert model.weight.item() == pytest.approx(1.0268941421369995, abs=1e-12)
    assert result.windows == 1
    assert result.optimizer_steps == 1


@pytest.mark.parametrize("workers", [0, pytest.param(2, marks=pytest.mark.slow)])
def test_checkpoint_train_validate_resume_rng_loader_optimizer(tmp_path, workers):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    data = TensorDataset(torch.randn(9, 2))

    # Dropout and a shuffled loader make the second epoch depend on the random state, the
    # loader generator and the Adam moments, so a resume must restore all of them.
    def construct():
        """Build a fresh engine and a shuffled loader over the same data."""
        model = nn.Sequential(nn.Linear(2, 4), nn.Dropout(0.2), nn.Linear(4, 1))
        loader = DataLoader(
            data,
            batch_size=3,
            shuffle=True,
            num_workers=workers,
            generator=torch.Generator().manual_seed(91),
            multiprocessing_context=WorkerStartMethod.SPAWN.value if workers else None,
        )
        engine = TrainingEngine(
            model, torch.optim.Adam(model.parameters(), 0.01), Build_tensor_dataset_step()
        )
        return engine, loader

    # Train and validate one epoch, then save an exact checkpoint at the epoch boundary.
    engine, loader = construct()
    engine.train_epoch(loader, max_batches=4)
    engine.evaluate(loader)
    save_recovery_checkpoint(
        tmp_path / "epoch.pt",
        engine,
        components={"loader": LoaderState(loader, data_version="tiny-v1")},
        data_sources=frozenset({"loader"}),
        resume_mode=ResumeMode.EXACT_EPOCH,
    )

    # The expected values come from the uninterrupted run: the next random draws and
    # the weights after a second epoch.
    expected_random = (random.random(), np.random.rand(), torch.rand(2))
    engine.train_epoch(loader)
    expected = copy.deepcopy(engine.model.state_dict())

    restored, restored_loader = construct()
    load_recovery_checkpoint(
        tmp_path / "epoch.pt",
        restored,
        components={"loader": LoaderState(restored_loader, data_version="tiny-v1")},
        data_sources=frozenset({"loader"}),
    )

    # Nine samples in batches of three stop one batch short of the limit.
    assert restored.last_phase == PhaseRecord(max_batches=4, consumed_batches=3)

    # The load restores the Python, NumPy and torch generators to the saved boundary.
    actual_random = (random.random(), np.random.rand(), torch.rand(2))
    assert expected_random[:2] == actual_random[:2]
    torch.testing.assert_close(expected_random[2], actual_random[2], rtol=0, atol=0)

    restored.train_epoch(restored_loader)

    for key in expected:
        torch.testing.assert_close(expected[key], restored.model.state_dict()[key], rtol=0, atol=0)
    assert restored.epoch == 2
    assert restored.optimizer_steps == engine.optimizer_steps


def test_failed_phase_disallows_exact_checkpoint_and_clears_gradients(tmp_path):
    model = nn.Linear(2, 1)

    def forward(module: nn.Module, batch: tuple[torch.Tensor] | None) -> torch.Tensor:
        # Fail inside the second forward after one successful update.
        if batch is None:
            raise RuntimeError("primary failure")

        return cast(torch.Tensor, module(batch[0]))

    # Trigger the failure through the public training loop.
    step = TrainingStep(objective=Mean_squared_output, forward=forward)
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), step)
    with pytest.raises(RuntimeError, match="primary failure"):
        engine.train_epoch([(torch.ones(2, 2),), None])

    # The failed engine drops the partial gradients and refuses every later phase and
    # every exact checkpoint.
    assert all(parameter.grad is None for parameter in model.parameters())
    with pytest.raises(RuntimeError, match="invalid after a failed"):
        engine.evaluate([(torch.ones(2, 2),)])
    with pytest.raises(RuntimeError, match="invalid after a failed"):
        engine.train_epoch([(torch.ones(2, 2),)])
    with pytest.raises(RuntimeError, match="valid phase or stage boundary"):
        save_recovery_checkpoint(tmp_path / "invalid.pt", engine)

    # Round-trip the model weights through SaveModel and LoadModel after the failed epoch.
    weights = SaveModel(engine.model, tmp_path / "interrupted.pth")
    restored = LoadModel(nn.Linear(2, 1), weights)
    inputs = torch.ones(2, 2)
    torch.testing.assert_close(restored(inputs), model(inputs))

    # Training goes on only through a new engine on the same model and optimizer.
    with pytest.raises(RuntimeError, match="new TrainingEngine on the same model and optimizer"):
        engine.train_epoch([(inputs,)])
    continued = TrainingEngine(model, engine.optimizer, Build_tensor_dataset_step())
    assert continued.train_epoch([(inputs,)]).optimizer_steps == 1


def test_noncritical_observer_failures_visible_primary_exception_preserved(tmp_path):
    class Broken:
        """Observer that fails on every event and on close."""

        def emit(self, event):
            raise ValueError("backend offline")

        def close(self, status):
            raise ValueError("close offline")

        @property
        def set_terminal_status(self):
            raise OSError("status offline")

    journal = RunJournal(
        tmp_path / "run", {"recipe": "test"}, observers=[ObserverBinding(Broken())]
    )
    primary = RuntimeError("training failed")

    # The second close must not finish the run again or replace the failed status.
    journal.close(RunStatus.FAILED, primary_error=primary)
    journal.close(RunStatus.COMPLETED)

    events = [
        json.loads(line) for line in (journal.directory / "events.jsonl").read_text().splitlines()
    ]
    assert any(event["kind"] == "observer_error" for event in events)
    assert sum(event["kind"] == "run_finished" for event in events) == 1
    assert any(event["kind"] == "observer_close_failed" for event in events)
    assert any(event["kind"] == "observer_status_failed" for event in events)
    assert events[-1]["payload"]["status"] == "failed"


@pytest.mark.parametrize("failure", ["directory", "manifest", "resume"])
def test_observers_close_once_on_initialization_failure(tmp_path, failure):
    from pyTorchAutoForge.optimization.training import (
        TrainingPlan,
        TrainingPlanRunner,
        TrainingStage,
    )

    class Recording:
        """Critical observer that records each close status, then fails the close."""

        def __init__(self):
            self.close_statuses = []

        def emit(self, event):
            pass

        def close(self, status):
            self.close_statuses.append(status)
            raise ValueError("secondary backend close error")

    observers = [Recording(), Recording()]
    bindings = [ObserverBinding(observer, critical=True) for observer in observers]

    # Each case fails before the run starts: the run folder exists, the manifest is not
    # JSON, or the resume file is missing.
    if failure == "directory":
        (tmp_path / "existing").mkdir()
        with pytest.raises(FileExistsError):
            RunJournal(tmp_path / "existing", {}, observers=bindings)
    elif failure == "manifest":
        with pytest.raises(TypeError, match="not JSON serializable"):
            RunJournal(tmp_path / "bad-manifest", {"invalid": object()}, observers=bindings)
    else:
        model = nn.Linear(2, 1)
        runner = TrainingPlanRunner(
            TrainingEngine(
                model, torch.optim.SGD(model.parameters(), 0.1), Build_tensor_dataset_step()
            ),
            TrainingPlan("v1", (TrainingStage("train", 1),)),
            run_dir=tmp_path / "never-initialized",
            observers=bindings,
            recovery=RecoverySelection.full(),
        )
        with pytest.raises(FileNotFoundError):
            runner.run(lambda progress: [], resume=tmp_path / "missing.pt")
        assert not (tmp_path / "never-initialized").exists()

    # Every observer is closed exactly once as failed, even though the first close raises.
    assert all(observer.close_statuses == [RunStatus.FAILED] for observer in observers)


def test_optional_tracking_export_dependencies_can_be_absent_at_import():
    # Run a fresh interpreter in which the optional packages cannot be found, both
    # through the import system and through importlib.util.find_spec. The imports must
    # work and must not load MLflow or the monitoring package.
    script = "\n".join(
        [
            "import importlib.abc, importlib.util, sys",
            "blocked = {'mlflow','tensorboard','optuna','onnx','onnxruntime','tensorrt'}",
            "class Block(importlib.abc.MetaPathFinder):",
            "    def find_spec(self, fullname, path=None, target=None):",
            "        if fullname.split('.')[0] in blocked:",
            "            raise ModuleNotFoundError(fullname)",
            "sys.meta_path.insert(0, Block())",
            "real_spec = importlib.util.find_spec",
            "def find_spec(name, *args, **kwargs):",
            "    if name.split('.')[0] in blocked: return None",
            "    return real_spec(name, *args, **kwargs)",
            "importlib.util.find_spec = find_spec",
            "from pyTorchAutoForge.optimization.training import TrainingEngine, TrainingPlanRunner",
            "from pyTorchAutoForge.model_building import FiLMGenerator",
            "from pyTorchAutoForge.model_building.modelBuildingBlocks import AutoForgeModule",
            "assert 'mlflow' not in sys.modules",
            "assert 'pyTorchAutoForge.monitoring' not in sys.modules",
        ]
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_initialization_interrupt_finalizes_once_and_records_interruption(tmp_path):
    class Interrupting:
        """Observer that interrupts the first event, as Ctrl-C during startup would."""

        def __init__(self):
            self.closes = []

        def emit(self, event):
            raise KeyboardInterrupt("startup interrupted")

        def close(self, status):
            self.closes.append(status)

    observer = Interrupting()
    with pytest.raises(KeyboardInterrupt, match="startup interrupted"):
        RunJournal(tmp_path / "run", {}, observers=[ObserverBinding(observer)])

    # The journal closes the observer once and ends the file with an interrupted finish.
    assert observer.closes == [RunStatus.INTERRUPTED]
    events = [
        json.loads(line) for line in (tmp_path / "run" / "events.jsonl").read_text().splitlines()
    ]
    assert events[-1]["kind"] == "run_finished"
    assert events[-1]["payload"]["status"] == "interrupted"
    assert events[-1]["payload"]["initialization_failed"] is True
