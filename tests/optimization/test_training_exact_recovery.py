"""Test data sources for exact checkpoints and selected or full loading.

An exact checkpoint needs an explicit declaration for every registered component. Each
data source must support exact replay. The checks must fail before any state changes.
The last tests cover a selected load of the optimizer and scheduler, and a full resume in
a runner that does not save recovery files itself.
"""

import copy
import json
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pyTorchAutoForge.optimization.training import (
    LoaderState,
    LossTerm,
    RecoveryComponent,
    RecoverySelection,
    RequestSource,
    ResumeMode,
    Stateful,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
    load_recovery_checkpoint,
    save_recovery_checkpoint,
)


class RegressionStep:
    """Minimize the squared error between model(inputs) and targets."""

    def step(self, model, batch, state=None):
        error = model(batch[0]) - batch[1]
        return StepResult(losses=(LossTerm("mse", error.square().sum(), error.numel()),))


class Queue:
    """Extra training state with a list of items, initially [1, 3]."""

    def __init__(self):
        self.items = [1, 3]

    def state_dict(self):
        return {"items": self.items.copy()}

    def load_state_dict(self, state):
        self.items = list(state["items"])


class OpaqueSource:
    """Wrap a source and forward only state_dict and load_state_dict.

    The wrapper hides the replay methods of the source, so the engine cannot know whether
    the source supports exact replay.
    """

    def __init__(self, source):
        self.source = source

    def state_dict(self):
        return self.source.state_dict()

    def load_state_dict(self, state):
        self.source.load_state_dict(state)


def _Build():
    """Return a seeded engine and a shuffled loader of 6 samples in batches of 2.

    One epoch gives 3 updates. SGD with momentum gives the optimizer state to compare.
    """
    torch.manual_seed(521)
    model = nn.Linear(2, 1).double()
    engine = TrainingEngine(
        model, torch.optim.SGD(model.parameters(), 0.1, momentum=0.8), RegressionStep()
    )
    loader = DataLoader(
        TensorDataset(
            torch.arange(12, dtype=torch.float64).reshape(6, 2) / 12, torch.ones(6, 1).double()
        ),
        batch_size=2,
        shuffle=True,
        generator=torch.Generator().manual_seed(315),
    )
    return engine, loader


@pytest.mark.parametrize("sources", [frozenset(), frozenset({"validation"})])
def test_exact_validation_loader_cannot_cover_an_undeclared_training_source(tmp_path, sources):
    engine, loader = _Build()
    components: dict[str, Stateful] = {
        "train": OpaqueSource(
            RequestSource(lambda request: request.index, source_id="x", num_samples=2)
        ),
        "validation": LoaderState(loader, data_version="validation-v1"),
    }

    # A missing name might be the only source of training batches.
    with pytest.raises(ValueError, match="every registered component"):
        save_recovery_checkpoint(
            tmp_path / "bad.pt",
            engine,
            components=components,
            data_sources=sources,
            resume_mode=ResumeMode.EXACT_EPOCH,
        )

    assert not (tmp_path / "bad.pt").exists()


def test_only_exact_recovery_rejects_sources_that_cannot_replay(tmp_path):
    engine, loader = _Build()
    source = RequestSource(lambda request: request.index, source_id="x", num_samples=2)
    sources = frozenset({"train", "validation"})
    # The opaque wrapper has no replay methods, and the plain source declares no replay
    # capability, so neither can be saved as exact. Both still work for a normal
    # training-state checkpoint.
    for training, pattern in (
        (OpaqueSource(source), "does not support exact replay"),
        (source, "deterministic source"),
    ):
        components = {"train": training, "validation": LoaderState(loader, data_version="val-v1")}
        with pytest.raises(ValueError, match=pattern):
            save_recovery_checkpoint(
                tmp_path / "bad.pt",
                engine,
                components=components,
                data_sources=sources,
                resume_mode=ResumeMode.EXACT_EPOCH,
            )
        save_recovery_checkpoint(tmp_path / "normal.pt", engine, components=components)
        result = load_recovery_checkpoint(tmp_path / "normal.pt", engine, components=components)
        assert result.resume_mode is ResumeMode.TRAINING_STATE


@pytest.mark.parametrize("change", ["missing", "extra", "overlap", "source", "version"])
def test_exact_load_checks_source_names_and_versions_before_changing_state(tmp_path, change):
    """Reject invalid declarations without advancing the loader or global generator."""
    class SamplingLoader(LoaderState):
        """Represent a source that samples data while checking its saved position."""

        def validate_exact_replay_state(self, state: Mapping[str, object]) -> None:
            super().validate_exact_replay_state(state)
            torch.rand(1)

    # Save an exact checkpoint after one epoch.
    original, loader = _Build()
    original.train_epoch(loader)
    queue = Queue()
    sources = frozenset({"loader"})
    state_names = frozenset({"queue"})
    path = tmp_path / "exact.pt"
    save_recovery_checkpoint(
        path,
        original,
        components={"loader": SamplingLoader(loader, data_version="v1"), "queue": queue},
        data_sources=sources,
        training_state=state_names,
        resume_mode=ResumeMode.EXACT_EPOCH,
    )
    # Give the live queue a value that differs from the saved [1, 3], so a load is visible.
    fresh, fresh_loader = _Build()
    live_queue = Queue()
    live_queue.items = [999]
    registered: dict[str, Stateful] = {
        "loader": SamplingLoader(fresh_loader, data_version="v1"),
        "queue": live_queue,
    }
    # Change one declaration or the saved replay version while keeping the model compatible.
    if change == "missing":
        state_names = frozenset()
    elif change == "extra":
        state_names |= {"unknown"}
    elif change == "overlap":
        state_names |= {"loader"}
    elif change == "source":
        sources |= {"queue"}
        state_names = frozenset()
    else:
        payload = torch.load(path, weights_only=True)
        payload["exact_replay_contracts"]["loader"] = "different-v2"
        torch.save(payload, path)
    before = copy.deepcopy(fresh.model.state_dict())
    generator = fresh_loader.generator.get_state().clone()
    random_state = torch.get_rng_state()

    with pytest.raises(ValueError, match="exact replay"):
        load_recovery_checkpoint(
            path, fresh, components=registered, data_sources=sources, training_state=state_names
        )

    # Nothing was loaded, and the engine is still valid for use.
    assert live_queue.items == [999]
    assert fresh.optimizer.state == {}
    assert fresh.epoch == fresh.optimizer_steps == 0
    assert torch.equal(fresh_loader.generator.get_state(), generator)
    assert torch.equal(torch.get_rng_state(), random_state)
    assert fresh.state_valid
    assert fresh.checkpoint_ready
    for name, value in before.items():
        assert torch.equal(fresh.model.state_dict()[name], value)


def test_exact_replay_validates_the_loss_before_loading_weights(tmp_path: Path) -> None:
    """Reject a changed learning signal even when the data and model are identical."""
    # A single squared error and unit input multiply the weight by 0.8 each epoch.
    data_ = TensorDataset(torch.ones(1, 1), torch.zeros(1, 1))
    loader_ = DataLoader(data_, batch_size=1, generator=torch.Generator().manual_seed(7))
    components_ = {"train": LoaderState(loader_, data_version="unit-input")}
    sources_ = frozenset({"train"})
    model_ = nn.Linear(1, 1, bias=False)
    nn.init.ones_(model_.weight)
    step_ = TrainingStep.paired(nn.MSELoss(), coefficient=1.0)
    engine_ = TrainingEngine(model_, torch.optim.SGD(model_.parameters(), lr=0.1), step_)
    engine_.train_epoch(loader_)

    # Save the state at w = 0.8.
    path_ = tmp_path / "epoch.pt"
    save_recovery_checkpoint(
        path_,
        engine_,
        components=components_,
        data_sources=sources_,
        resume_mode=ResumeMode.EXACT_EPOCH,
    )

    # Doubling the coefficient would give 0.48 next. Preserve the fresh value on failure.
    fresh_ = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(fresh_.weight)
    optimizer_ = torch.optim.SGD(fresh_.parameters(), lr=0.1)
    changed_ = TrainingStep.paired(nn.MSELoss(), coefficient=2.0)
    wrong_ = TrainingEngine(fresh_, optimizer_, changed_)
    with pytest.raises(ValueError, match="training step settings"):
        load_recovery_checkpoint(path_, wrong_, components=components_, data_sources=sources_)

    assert fresh_.weight.item() == 0

    # Rebuild the original objective and continue for one more epoch.
    same_ = TrainingStep.paired(nn.MSELoss(), coefficient=1.0)
    resumed_ = TrainingEngine(fresh_, optimizer_, same_)
    load_recovery_checkpoint(path_, resumed_, components=components_, data_sources=sources_)
    resumed_.train_epoch(loader_)
    assert fresh_.weight.item() == pytest.approx(0.64)


def _Scheduler(optimizer):
    """Multiply the learning rate by 0.4 after each epoch."""
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.4)


def test_exact_save_includes_the_step_and_an_explicit_subset_starts_a_fresh_run(tmp_path):
    # Save the stateful training step as a component named "_training_step".
    class StatefulStep(RegressionStep, Queue):
        pass

    engine, loader = _Build()
    engine.training_step = StatefulStep()
    components = {"loader": LoaderState(loader, data_version="explicit-step-v1")}
    sources = frozenset({"loader"})
    with pytest.raises(ValueError, match="every registered component"):
        save_recovery_checkpoint(
            tmp_path / "exact.pt",
            engine,
            components=components,
            data_sources=sources,
            resume_mode=ResumeMode.EXACT_EPOCH,
        )
    # Include the training step to cover every registered component.
    save_recovery_checkpoint(
        tmp_path / "exact.pt",
        engine,
        components=components,
        data_sources=sources,
        training_state=frozenset({"_training_step"}),
        resume_mode=ResumeMode.EXACT_EPOCH,
    )
    # Select every built-in to leave out the loader and training step.
    fresh, _ = _Build()
    result = load_recovery_checkpoint(
        tmp_path / "exact.pt", fresh, selection=RecoverySelection.selected(RecoveryComponent)
    )

    assert result.resume_mode is ResumeMode.SELECTED_STATE


def test_custom_explicit_replay_protocol_preserves_general_source_extension(tmp_path):
    # A dataset wrapper becomes an exact source when it implements the replay
    # methods and forwards them to the wrapped source.
    class SupportedWrapper(OpaqueSource):
        def replay_version(self):
            return "test.explicit-request-wrapper-v1"

        def validate_exact_replay_state(self, state):
            self.source.validate_exact_replay_state(state)

        def validate_state_dict(self, state):
            self.source.validate_state_dict(state)

    engine, _ = _Build()
    source = SupportedWrapper(
        RequestSource(
            lambda request: request.index,
            source_id="replay-wrapper-v1",
            num_samples=2,
            deterministic=True,
        )
    )
    sources = frozenset({"custom-source"})
    state_names = frozenset({"queue"})
    components: dict[str, Stateful] = {"custom-source": source, "queue": Queue()}
    save_recovery_checkpoint(
        tmp_path / "custom.pt",
        engine,
        components=components,
        data_sources=sources,
        training_state=state_names,
        resume_mode=ResumeMode.EXACT_EPOCH,
    )
    result = load_recovery_checkpoint(
        tmp_path / "custom.pt",
        engine,
        components=components,
        data_sources=sources,
        training_state=state_names,
    )

    assert result.resume_mode is ResumeMode.EXACT_EPOCH


@pytest.mark.parametrize("scheduler_state", [False, True])
def test_selected_load_builds_the_optimizer_and_scheduler_once_and_keeps_their_state(
    tmp_path, scheduler_state
):
    # Train 2 epochs of 3 updates with a scheduler to get the checkpoint to select from.
    original, loader = _Build()
    runner = TrainingPlanRunner(
        original,
        TrainingPlan("source", (TrainingStage("source", 2, scheduler_factory=_Scheduler),)),
        run_dir=tmp_path / "source",
        recovery=RecoverySelection.full(),
    )
    runner.run(lambda progress: loader)
    saved = torch.load(tmp_path / "source/recovery/last.pt", weights_only=True)
    # The factories record each call, so the test can see that each one runs only once.
    fresh, fresh_loader = _Build()
    constructed = []

    def optimizer_factory(model):
        constructed.append("optimizer")
        return torch.optim.SGD(model.parameters(), 0.1, momentum=0.8)

    def scheduler_factory(optimizer):
        constructed.append("scheduler")
        return _Scheduler(optimizer)

    # Without scheduler_state, load only the optimizer. With it, also load the progress
    # counters and the scheduler state.
    selection = RecoverySelection.selected(
        [RecoveryComponent.OPTIMIZER, RecoveryComponent.PROGRESS]
        if scheduler_state
        else [RecoveryComponent.OPTIMIZER],
        registered_components=["_scheduler"] if scheduler_state else [],
    )
    selected = TrainingPlanRunner(
        fresh,
        TrainingPlan(
            "fresh",
            (
                TrainingStage(
                    "new",
                    1,
                    optimizer_factory=optimizer_factory,
                    reset_optimizer=True,
                    scheduler_factory=scheduler_factory,
                    version="selected-prepare-once-v1",
                ),
            ),
        ),
        run_dir=tmp_path / "selected",
    )

    def check_loaded(progress):
        """Check, before the first batch, that the selected state was loaded."""
        # The counters come from the checkpoint only when PROGRESS is selected: 2 epochs
        # and 2 * 3 = 6 updates.
        assert constructed == ["optimizer", "scheduler"]
        assert progress.stage_epoch == 0
        assert selected.engine.epoch == (2 if scheduler_state else 0)
        assert selected.engine.optimizer_steps == (6 if scheduler_state else 0)
        assert (
            selected.engine.optimizer.param_groups[0]["lr"]
            == saved["optimizer"]["param_groups"][0]["lr"]
        )
        # The saved optimizer state is keyed by parameter position, so find the position
        # of each live parameter before comparing the momentum buffers.
        for parameter, values in selected.engine.optimizer.state.items():
            index = next(
                index
                for index, candidate in enumerate(selected.engine.model.parameters())
                if candidate is parameter
            )
            assert torch.equal(
                values["momentum_buffer"], saved["optimizer"]["state"][index]["momentum_buffer"]
            )
        if scheduler_state:
            assert selected.scheduler is not None
            assert selected.scheduler.state_dict() == saved["components"]["_scheduler"]["state"]
        return fresh_loader

    selected.run(
        check_loaded,
        init_checkpoint=tmp_path / "source/recovery/last.pt",
        init_selection=selection,
    )

    # The new stage adds 1 epoch to the loaded counter.
    assert selected.engine.epoch == (3 if scheduler_state else 1)

    # The event log records the load as selected, and no recovery files were written.
    events = [
        json.loads(line) for line in (tmp_path / "selected/events.jsonl").read_text().splitlines()
    ]
    event = next(event for event in events if event["kind"] == "selected_state_loaded")
    assert event["payload"]["resume_mode"] == ResumeMode.SELECTED_STATE.value
    assert not (tmp_path / "selected/recovery").exists()


def test_full_plan_loading_does_not_require_enabling_recovery_saves(tmp_path):
    # Run epoch 0 with recovery saves and fail at the start of epoch 1.
    original, loader = _Build()
    plan = TrainingPlan("independent", (TrainingStage("s", 2),))
    runner = TrainingPlanRunner(
        original, plan, run_dir=tmp_path / "first", recovery=RecoverySelection.full()
    )

    def interrupt(progress):
        if progress.stage_epoch == 1:
            raise RuntimeError("intentional interrupt")
        return loader

    with pytest.raises(RuntimeError, match="intentional"):
        runner.run(interrupt)
    # The resumed runner has no recovery selection, but it can still load the file. It
    # finishes epoch 1, so 2 epochs and 2 * 3 = 6 updates.
    fresh, new_loader = _Build()
    resumed = TrainingPlanRunner(fresh, plan, run_dir=tmp_path / "resumed")
    resumed.run(lambda progress: new_loader, resume=tmp_path / "first/recovery/last.pt")

    assert resumed.engine.epoch == 2
    assert resumed.engine.optimizer_steps == 6
    assert (tmp_path / "resumed/model.pth").is_file()
    assert not (tmp_path / "resumed/recovery").exists()
