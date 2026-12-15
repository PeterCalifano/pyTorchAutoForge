"""Test the final model artifact, selective recovery and durable resume checkpoints.

The tests check which epoch the runner saves as ``model.pth``, that selective recovery
restores only the selected components, that invalid checkpoints and warm-start sources are
rejected before the live model changes, and that a resume checkpoint stays usable after the
temporary snapshots are deleted.
"""

import copy
import json
import random
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import torch
from torch import nn

from pyTorchAutoForge.api.torch import LoadModel, SaveModel
from pyTorchAutoForge.optimization.training import (
    ModelFactory,
    ModelMetadata,
    ObserverBinding,
    RecoveryComponent,
    RecoverySelection,
    ResumeMode,
    RunStatus,
    StartCheckpoint,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
    find_resume_checkpoint,
    load_recovery_checkpoint,
    read_model_metadata,
    read_run_status,
    save_recovery_checkpoint,
)
from tests.training_helpers import Assert_cleanup_message, Assert_state_equal, Mean_squared_output

pytestmark = pytest.mark.integration


def _Construct(model=None, optimizer_factory=None):
    """Build an engine on the given model, by default BatchNorm and Linear with Adam."""
    model = model if model is not None else nn.Sequential(nn.BatchNorm1d(2), nn.Linear(2, 1))
    optimizer = (
        optimizer_factory(model)
        if optimizer_factory is not None
        else torch.optim.Adam(model.parameters(), lr=0.02)
    )

    # Keep the objective independent of the model architecture being restored.
    return TrainingEngine(model, optimizer, TrainingStep(objective=Mean_squared_output))


@pytest.mark.parametrize("configured", [False, True])
def test_model_only_run_saves_best_or_last_and_removes_temporary_snapshots(tmp_path, configured):
    # The learning rate is 0, so only the policy sets the weight. The policy sees the
    # 0-based epoch index, so epochs 1, 2 and 3 end with weights 1, 2 and 3.
    model = nn.Linear(1, 1, bias=False)
    engine = _Construct(model, lambda model: torch.optim.SGD(model.parameters(), lr=0))

    # Lower scores are better, so epoch 2 with score 1.0 is the best epoch.
    scores = iter([3.0, 1.0, 2.0])

    def policy(progress):
        with torch.no_grad():
            model.weight.fill_(progress.stage_epoch + 1)

    def score(train, validation):
        return next(scores)

    plan = TrainingPlan(
        "artifact-v1",
        (
            TrainingStage(
                "final",
                3,
                on_train_epoch_start=policy,
                monitor=score if configured else None,
                version="final-selection-v1",
            ),
        ),
    )
    scratch = tmp_path / "scratch"
    runner = TrainingPlanRunner(
        engine, plan, run_dir=tmp_path / "run", recovery=None, scratch_dir=scratch
    )
    runner.run(lambda progress: [torch.ones(2, 1)])

    # With a selection score the artifact is the best epoch 2, else the last epoch 3.
    path = tmp_path / "run" / "model.pth"
    assert torch.load(path, weights_only=True)["weight"].item() == (2 if configured else 3)
    training = read_model_metadata(path).training
    assert training["stage"] == "final"
    assert training["epoch"] == (2 if configured else 3)
    assert training["score"] == (1.0 if configured else None)
    assert training["selection"] == ("best" if configured else "last")
    assert training["selection_configured"] is configured

    # Without a recovery selection the run keeps only the journal and the model artifact,
    # deletes its temporary snapshots and leaves no resume checkpoint.
    assert {path.name for path in (tmp_path / "run").iterdir()} == {
        "manifest.json",
        "events.jsonl",
        "model.pth",
        "model.pth.json",
    }
    assert not list(scratch.iterdir())
    with pytest.raises(FileNotFoundError):
        find_resume_checkpoint(tmp_path / "run")


def test_configured_selection_without_an_eligible_score_saves_last(tmp_path):
    model = nn.Linear(1, 1)
    runner = TrainingPlanRunner(
        _Construct(model),
        TrainingPlan(
            "empty-selection-v1",
            (TrainingStage("s", 1, monitor=lambda train, validation: None),),
        ),
        run_dir=tmp_path / "run",
    )
    runner.run(lambda progress: [torch.ones(2, 1)])

    # The score function returns None for every epoch, so no epoch is eligible as best.
    training = read_model_metadata(tmp_path / "run" / "model.pth").training
    assert training["selection"] == "last"
    assert training["score"] is None


def test_selected_optimizer_restore_does_not_restore_progress_or_rng(tmp_path):
    baseline = _Construct(nn.Linear(1, 1))
    baseline.train_epoch([torch.ones(3, 1)])
    save_recovery_checkpoint(tmp_path / "state.pt", baseline)

    # Record the Python RNG state before loading; restoring only the optimizer must not
    # change it.
    fresh = _Construct(nn.Linear(1, 1))
    random.seed(771)
    expected_rng = random.getstate()
    result = load_recovery_checkpoint(
        tmp_path / "state.pt",
        fresh,
        selection=RecoverySelection.selected([RecoveryComponent.OPTIMIZER]),
    )

    # The model and the Adam moments come from the checkpoint. The epoch and step counters
    # stay at 0, and the RNG state is unchanged.
    Assert_state_equal(baseline.model.state_dict(), fresh.model.state_dict())
    assert fresh.optimizer.state
    assert fresh.epoch == fresh.optimizer_steps == 0
    assert random.getstate() == expected_rng
    assert result.resume_mode is ResumeMode.SELECTED_STATE
    for actual, expected in zip(
        fresh.optimizer.state.values(), baseline.optimizer.state.values(), strict=True
    ):
        torch.testing.assert_close(actual["exp_avg"], expected["exp_avg"], rtol=0, atol=0)


def test_declared_recovery_model_metadata_mismatch_rejects_before_model_restore(tmp_path):
    original = _Construct(nn.Linear(1, 1))
    saved = ModelMetadata(extra={"dropout": 0.0})
    changed = ModelMetadata(extra={"dropout": 0.5})
    path = tmp_path / "recovery.pt"
    save_recovery_checkpoint(path, original, model_metadata=saved)

    # The expected dropout 0.5 differs from the saved 0.0, so the load must fail before it
    # writes the model.
    fresh = _Construct(nn.Linear(1, 1))
    before = copy.deepcopy(fresh.model)
    with pytest.raises(ValueError, match="model metadata differs"):
        load_recovery_checkpoint(path, fresh, expected_model_metadata=changed)
    Assert_state_equal(before.state_dict(), fresh.model.state_dict())
    assert fresh.state_valid


def test_selected_save_never_captures_unselected_registered_state(tmp_path):
    class Unselected:
        """Component that fails if the checkpoint code reads or restores its state."""

        def state_dict(self):
            raise AssertionError("unselected state was captured")

        def load_state_dict(self, state):
            raise AssertionError("unselected state was restored")

    # An empty selection saves the model only, so neither the component nor the optimizer
    # is captured.
    engine = _Construct(nn.Linear(1, 1))
    selection = RecoverySelection.selected([])
    save_recovery_checkpoint(
        tmp_path / "selected.pt", engine, components={"external": Unselected()}, selection=selection
    )

    payload = torch.load(tmp_path / "selected.pt", weights_only=True)
    assert payload["components"] == {}
    assert "optimizer" not in payload

    # Loading the same checkpoint must not restore the component either.
    fresh = _Construct(nn.Linear(1, 1))
    load_recovery_checkpoint(tmp_path / "selected.pt", fresh, components={"external": Unselected()})


@pytest.mark.parametrize("component", [RecoveryComponent.SCALER, RecoveryComponent.PROGRESS])
def test_selective_dependencies_reject_before_any_model_restore(component):
    # Scaler and progress state belong to an optimizer state, so they need the optimizer.
    with pytest.raises(ValueError, match="requires matching optimizer"):
        RecoverySelection.selected([component])


def test_missing_selected_state_and_component_prevalidation_preserve_live_model(tmp_path):
    # The checkpoint holds the model only, but the load requests full recovery.
    engine = _Construct(nn.Linear(1, 1))
    save_recovery_checkpoint(
        tmp_path / "selected.pt", engine, selection=RecoverySelection.selected([])
    )
    fresh = _Construct(nn.Linear(1, 1))
    before = copy.deepcopy(fresh.model)
    with pytest.raises(ValueError, match="Full recovery requires"):
        load_recovery_checkpoint(
            tmp_path / "selected.pt", fresh, selection=RecoverySelection.full()
        )
    Assert_state_equal(before.state_dict(), fresh.model.state_dict())
    assert fresh.state_valid

    class Reject:
        """Component whose saved state fails validation, so it must never be loaded."""

        def state_dict(self):
            return {"value": 1}

        def validate_state_dict(self, state):
            raise ValueError("component incompatible")

        def load_state_dict(self, state):
            raise AssertionError("must not mutate live component")

    # The component check runs before the model restore, so the live model is unchanged.
    save_recovery_checkpoint(tmp_path / "full.pt", engine, components={"component": Reject()})
    with pytest.raises(ValueError, match="component incompatible"):
        load_recovery_checkpoint(tmp_path / "full.pt", fresh, components={"component": Reject()})
    Assert_state_equal(before.state_dict(), fresh.model.state_dict())
    assert fresh.state_valid
    assert fresh.checkpoint_ready


def test_exact_resume_mode_is_enum_checked_and_requires_validated_data_contract(tmp_path):
    engine = _Construct(nn.Linear(1, 1))

    # A plain string is rejected; the enum value is rejected without a data contract.
    invalid_ = cast(ResumeMode, "exact_epoch")
    with pytest.raises(TypeError, match="ResumeMode"):
        save_recovery_checkpoint(tmp_path / "bad.pt", engine, resume_mode=invalid_)
    with pytest.raises(ValueError, match="data_sources"):
        save_recovery_checkpoint(tmp_path / "bad.pt", engine, resume_mode=ResumeMode.EXACT_EPOCH)
    assert not (tmp_path / "bad.pt").exists()


def test_recovery_checks_registered_dependencies_and_auxiliary_parameters(tmp_path):
    class Schedule:
        """Registered component that needs the optimizer and progress state."""

        def recovery_dependencies(self):
            return frozenset({RecoveryComponent.OPTIMIZER, RecoveryComponent.PROGRESS})

        def state_dict(self):
            return {"step": 3}

        def load_state_dict(self, state):
            pass

    # Omit the optimizer and progress required by this schedule under its caller-given name.
    model = nn.Linear(1, 1)
    engine = _Construct(model)
    components_ = {"extensible_schedule_name": Schedule()}
    selection_ = RecoverySelection.selected([], registered_components=components_)
    with pytest.raises(ValueError, match="additional recovery components"):
        save_recovery_checkpoint(
            tmp_path / "bad.pt", engine, components=components_, selection=selection_
        )

    # Reject the same omission on a selected load from a complete checkpoint.
    save_recovery_checkpoint(tmp_path / "full.pt", engine, components=components_)

    # Give the live model a known value that must survive a failed load.
    with torch.no_grad():
        model.weight.fill_(7)

    with pytest.raises(ValueError, match="additional recovery components"):
        load_recovery_checkpoint(
            tmp_path / "full.pt", engine, components=components_, selection=selection_
        )

    assert model.weight.item() == 7

    # The optimizer also updates an auxiliary module, so restoring the optimizer alone
    # without that module is rejected.
    auxiliary = nn.Linear(1, 1)
    optimizer = torch.optim.Adam([*model.parameters(), *auxiliary.parameters()])
    engine = TrainingEngine(
        model, optimizer, TrainingStep(objective=Mean_squared_output),
        auxiliary_modules={"loss": auxiliary},
    )
    with pytest.raises(ValueError, match="auxiliary model recovery"):
        save_recovery_checkpoint(
            tmp_path / "bad.pt",
            engine,
            selection=RecoverySelection.selected([RecoveryComponent.OPTIMIZER]),
        )
    assert not (tmp_path / "bad.pt").exists()


def test_full_recovery_dependencies_are_durable_after_temporary_snapshots_disappear(tmp_path):
    torch.manual_seed(76)
    initial = nn.Linear(1, 1)
    batches = [torch.tensor([[1.0], [3.0]])]
    # The policy records each epoch before the score is read, so epoch 1 scores 0.0 and
    # epoch 2 scores 10.0. Epoch 1 is the best and the next stage starts from it.
    scores = (0.0, 10.0)
    observations = []

    def score(train, validation):
        return scores[len(observations) - 1]

    def epoch_policy(progress):
        observations.append(progress.stage_epoch)

    plan = TrainingPlan(
        "durable-v1",
        (
            TrainingStage(
                "select",
                2,
                on_train_epoch_start=epoch_policy,
                monitor=score,
                version="durable-selection-v1",
            ),
            TrainingStage("continue", 1, start_from=StartCheckpoint.BEST),
        ),
    )

    class StopBeforeSecond:
        """Critical observer that stops the run when the first stage finishes."""

        def emit(self, event):
            if event["kind"] == "stage_finished" and event["payload"]["stage_index"] == 0:
                raise RuntimeError("interrupt before BEST transition")

        def close(self, status):
            pass

    def build(name, observers=()):
        """Build a runner with full recovery from a copy of the same initial model."""
        model = copy.deepcopy(initial)
        return TrainingPlanRunner(
            _Construct(model),
            plan,
            run_dir=tmp_path / name,
            recovery=RecoverySelection.full(),
            scratch_dir=tmp_path / "scratch",
            observers=observers,
        )

    # Interrupt the run between the stages and delete its temporary snapshots.
    failed = build("failed", [ObserverBinding(StopBeforeSecond(), critical=True)])
    with pytest.raises(RuntimeError, match="before BEST"):
        failed.run(lambda progress: batches)

    # Check that all dependencies survive in the persistent recovery folder.
    scratch = tmp_path / "scratch"
    assert not list(scratch.iterdir())
    checkpoint = find_resume_checkpoint(tmp_path / "failed")
    payload = torch.load(checkpoint, weights_only=True)
    assert Path(payload["metadata"]["best_path"]).exists()
    assert Path(payload["metadata"]["transition_source"]).exists()

    # Resume, then run the same plan without interruption as the reference. Clear the
    # epoch records so the reference reads the same scores.
    resumed = build("resumed")
    resumed.run(lambda progress: batches, resume=checkpoint)
    observations.clear()
    baseline = build("baseline")
    baseline.run(lambda progress: batches)

    # Three epochs with one batch each give three optimizer steps.
    Assert_state_equal(resumed.engine.model.state_dict(), baseline.engine.model.state_dict())
    assert resumed.engine.optimizer_steps == baseline.engine.optimizer_steps == 3
    assert resumed.engine.epoch == baseline.engine.epoch == 3

    # The resumed run records its own copy of the transition source.
    initialized = torch.load(
        tmp_path / "resumed" / "recovery" / "stage-1-initialized.pt", weights_only=True
    )
    assert Path(initialized["metadata"]["transition_source"]).is_file()
    assert not Path(initialized["metadata"]["transition_source"]).is_relative_to(scratch)


@pytest.mark.parametrize("kind", ["model", "internal"])
def test_direct_resume_rejects_nonrecovery_artifacts_before_factories(tmp_path, kind):
    calls = []

    def optimizer_factory(model):
        calls.append("factory")
        return torch.optim.Adam(model.parameters())

    # Write either a public model artifact or an internal training snapshot. Neither is a
    # recovery checkpoint.
    engine = _Construct(nn.Linear(1, 1))
    if kind == "model":
        artifact = SaveModel(engine.model, tmp_path / "input.pth")
    else:
        artifact = tmp_path / "input.pt"
        save_recovery_checkpoint(artifact, engine)
        payload = torch.load(artifact, weights_only=True)
        payload["artifact_kind"] = "internal_snapshot"
        torch.save(payload, artifact)
    scratch = tmp_path / "scratch"
    runner = TrainingPlanRunner(
        _Construct(nn.Linear(1, 1)),
        TrainingPlan(
            "v1",
            (
                TrainingStage(
                    "s",
                    1,
                    reset_optimizer=True,
                    optimizer_factory=optimizer_factory,
                    version="resume-preflight-v1",
                ),
            ),
        ),
        run_dir=tmp_path / "run",
        recovery=RecoverySelection.full(),
        scratch_dir=scratch,
    )
    with pytest.raises(ValueError, match="explicit full recovery"):
        runner.run(lambda progress: [], resume=artifact)

    # The check runs before the optimizer factory and before the run directory exists.
    assert calls == []
    assert not runner.run_dir.exists()
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("primary_failure", [False, True])
def test_snapshot_cleanup_failure_marks_the_run_failed(tmp_path, monkeypatch, primary_failure):
    from tempfile import TemporaryDirectory

    # Limit the injected cleanup failure to the chosen scratch folder.
    scratch = tmp_path / "scratch"
    cleanup = TemporaryDirectory.cleanup
    closes = []

    def fail_cleanup(directory):
        cleanup(directory)
        if Path(directory.name).parent == scratch:
            closes.append(1)
            raise OSError("temporary snapshot cleanup failed")

    monkeypatch.setattr(TemporaryDirectory, "cleanup", fail_cleanup)
    runner = TrainingPlanRunner(
        _Construct(nn.Linear(1, 1)),
        TrainingPlan("cleanup-v1", (TrainingStage("s", 1),)),
        run_dir=tmp_path / "run",
        scratch_dir=scratch,
    )

    def factory(progress):
        if primary_failure:
            raise RuntimeError("primary training failure")
        return [torch.ones(2, 1)]

    # A training error stays the raised error and gets the cleanup error as a note.
    # Without a training error, the cleanup error is raised.
    with pytest.raises(RuntimeError if primary_failure else OSError) as captured:
        runner.run(factory)

    assert closes == [1]
    if primary_failure:
        assert str(captured.value) == "primary training failure"
        Assert_cleanup_message(captured.value, "snapshot cleanup")
    else:
        assert "snapshot cleanup" in str(captured.value)

    # Keep a model published before cleanup, and report the failure in both places.
    assert read_run_status(runner.run_dir) is RunStatus.FAILED
    if not primary_failure:
        assert runner.result is not None
        assert runner.result.status is RunStatus.FAILED
        assert runner.result.model_path.is_file()


@pytest.mark.parametrize(
    "field",
    ["epoch", "optimizer_steps", "last_phase", "python_rng", "numpy_rng", "torch_rng", "cuda_rng"],
)
def test_selected_builtin_payloads_are_validated_before_live_restoration(tmp_path, field):
    class Component:
        """Registered component that accepts only the saved value 2 and counts its loads."""

        def __init__(self, value):
            self.value = value
            self.loads = 0

        def state_dict(self):
            return {"value": self.value}

        def validate_state_dict(self, state):
            assert state["value"] == 2

        def load_state_dict(self, state):
            self.loads += 1
            self.value = state["value"]

    baseline = _Construct(nn.Linear(1, 1))
    baseline.train_epoch([torch.ones(2, 1)])
    save_recovery_checkpoint(
        tmp_path / "state.pt", baseline, components={"component": Component(2)}
    )

    # Replace one built-in field of the checkpoint with an invalid value. The budget
    # consumed 3 batches of a maximum of 2.
    payload = torch.load(tmp_path / "state.pt", weights_only=True)
    invalid = {
        "epoch": -1,
        "optimizer_steps": "invalid",
        "last_phase": {"max_batches": 2, "consumed_batches": 3},
        "python_rng": ("invalid",),
        "numpy_rng": ("invalid",),
        "torch_rng": torch.zeros(3, dtype=torch.uint8),
        "cuda_rng": [],
    }
    payload[field] = invalid[field]
    torch.save(payload, tmp_path / "invalid.pt")

    # Record the live model, component and RNG state before the failing load.
    target = _Construct(nn.Linear(1, 1))
    component = Component(17)
    before = copy.deepcopy(target.model)
    python_rng = random.getstate()
    torch_rng = torch.get_rng_state().clone()
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        load_recovery_checkpoint(
            tmp_path / "invalid.pt", target, components={"component": component}
        )

    # Validation fails before any restore, so nothing live has changed.
    Assert_state_equal(before.state_dict(), target.model.state_dict())
    assert target.optimizer.state == {}
    assert target.epoch == target.optimizer_steps == 0
    assert target.state_valid
    assert target.checkpoint_ready
    assert component.value == 17
    assert component.loads == 0
    assert random.getstate() == python_rng
    torch.testing.assert_close(torch.get_rng_state(), torch_rng, rtol=0, atol=0)


def test_selected_model_recovery_requires_initial_optimizer_groups(tmp_path):
    source = _Construct(nn.Linear(1, 1))
    save_recovery_checkpoint(
        tmp_path / "selected.pt", source, selection=RecoverySelection.selected([])
    )
    # A changed learning rate means the optimizer is no longer fresh.
    target = _Construct(nn.Linear(1, 1))
    before = copy.deepcopy(target.model)
    target.optimizer.param_groups[0]["lr"] = 0.9
    with pytest.raises(ValueError, match="fresh optimizer"):
        load_recovery_checkpoint(tmp_path / "selected.pt", target)
    Assert_state_equal(before.state_dict(), target.model.state_dict())


@pytest.mark.parametrize("incompatibility", ["metadata", "schema", "state"])
def test_warm_start_preflight_preserves_live_model_before_incompatible_source(
    tmp_path, incompatibility
):
    # Each case breaks the source in one way: different metadata, an unknown sidecar format
    # version, or a state dictionary of another shape.
    source = nn.Sequential(nn.Linear(1, 2 if incompatibility == "state" else 1), nn.ReLU())
    source_metadata = ModelMetadata(extra={"setting": 1})
    target_metadata = (
        ModelMetadata(extra={"setting": 2}) if incompatibility == "metadata" else source_metadata
    )
    source_path = SaveModel(source, tmp_path / "source.pth", metadata=source_metadata)
    if incompatibility == "schema":
        sidecar = tmp_path / "source.pth.json"
        payload = json.loads(sidecar.read_text())
        payload["format_version"] = 999
        sidecar.write_text(json.dumps(payload))
    target = _Construct(nn.Sequential(nn.Linear(1, 1), nn.ReLU()))
    before = copy.deepcopy(target.model)
    calls = []

    def optimizer_factory(model):
        calls.append("factory")
        return torch.optim.Adam(model.parameters())

    runner = TrainingPlanRunner(
        target,
        TrainingPlan(
            "warm-preflight-v1",
            (
                TrainingStage(
                    "s",
                    1,
                    warm_start=source_path,
                    reset_optimizer=True,
                    optimizer_factory=optimizer_factory,
                    version="warm-preflight-source-v1",
                ),
            ),
        ),
        run_dir=tmp_path / "run",
        model_metadata=target_metadata,
    )
    # The source is checked before the optimizer factory runs and before the model changes.
    with pytest.raises((ValueError, RuntimeError)):
        runner.run(lambda progress: [torch.ones(2, 1)])

    assert calls == []
    Assert_state_equal(before.state_dict(), target.model.state_dict())
    Assert_state_equal(before.state_dict(), runner.engine.model.state_dict())


def test_warm_start_explicit_source_metadata_can_differ_from_final_metadata(tmp_path):
    # The source and the final model declare different factories.
    source = _Construct(nn.Linear(1, 1))
    source_metadata = ModelMetadata(factory=ModelFactory("demo.source:build"))
    final_metadata = ModelMetadata(factory=ModelFactory("demo.target:build"))
    source_path = SaveModel(source.model, tmp_path / "source.pth", metadata=source_metadata)
    target = _Construct(nn.Linear(1, 1))
    runner = TrainingPlanRunner(
        target,
        TrainingPlan(
            "source-contract-v1",
            (
                TrainingStage(
                    "s",
                    1,
                    warm_start=source_path,
                    warm_start_metadata=source_metadata,
                    reset_optimizer=True,
                    optimizer_factory=lambda model: torch.optim.SGD(model.parameters(), lr=0),
                    version="source-target-v1",
                ),
            ),
        ),
        run_dir=tmp_path / "run",
        model_metadata=final_metadata,
    )
    runner.run(lambda progress: [torch.ones(2, 1)])

    # The learning rate is 0, so the trained and saved weights equal the source weights.
    # The artifact carries the final metadata, apart from the training record.
    Assert_state_equal(source.model.state_dict(), runner.engine.model.state_dict())
    path = runner.run_dir / "model.pth"
    reloaded = LoadModel(nn.Linear(1, 1), path)
    Assert_state_equal(source.model.state_dict(), reloaded.state_dict())
    assert replace(read_model_metadata(path), training={}) == final_metadata


def test_unsavable_component_preserves_last_good_checkpoint(tmp_path: Path) -> None:
    """Identify a custom object before overwriting a usable recovery file."""

    class InvalidSource:
        """Return a path object where the source should have saved a plain string."""

        def state_dict(self) -> dict[str, object]:
            return {"next_batch": Path("batch3")}

        def load_state_dict(self, state: Mapping[str, object]) -> None:
            raise AssertionError("The invalid component must never be restored.")

    # Start with a value that the new engine can only recover from the first save.
    path_ = tmp_path / "epoch.pt"
    model_ = nn.Linear(1, 1, bias=False)
    nn.init.constant_(model_.weight, 7.0)
    engine_ = _Construct(model_)
    save_recovery_checkpoint(path_, engine_)
    nn.init.constant_(model_.weight, 1.0)

    # Report the offending component and field, then recover the previous weights.
    with pytest.raises(TypeError, match=r"source\.next_batch"):
        save_recovery_checkpoint(path_, engine_, components={"source": InvalidSource()})
    load_recovery_checkpoint(path_, engine_)
    torch.testing.assert_close(model_.weight, torch.tensor([[7.0]]))
