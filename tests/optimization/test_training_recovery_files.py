"""Test which checkpoint files a resume accepts, and exact or selected recovery.

The tests cover the best-checkpoint files and the hash check on them, the checks that run
before any factory or data access, selected recovery of the optimizer, and exact restore
of a request source.
"""

import copy
import json
from pathlib import Path

import pytest
import torch

from pyTorchAutoForge.optimization.training import (
    RecoveryComponent,
    RecoverySelection,
    RequestSource,
    ResumeMode,
    StageProgress,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    load_recovery_checkpoint,
    save_recovery_checkpoint,
)
from pyTorchAutoForge.optimization.training.training_checks import (
    RecoveryOptions,
    compare_recovery,
    interrupt_at_epoch,
    training_state_digests,
)
from tests.training_helpers import (
    Build_epoch_engine,
    Build_supervised_engine,
    Epoch_score,
    Single_stage_plan,
    Supervised_batches,
)

pytestmark = pytest.mark.integration


def test_full_recovery_has_no_redundant_private_models_and_keeps_immutable_bests(tmp_path):
    # The score falls by 1 each epoch and lower scores are better, so every one of the 5
    # epochs is a new best.
    def score(train, validation):
        return -train.step_metrics["epoch"]

    runner = TrainingPlanRunner(
        Build_epoch_engine(),
        Single_stage_plan(score, epochs=5),
        scratch_dir=tmp_path / "scratch",
        run_dir=tmp_path / "run",
        recovery=RecoverySelection.full(),
    )

    # With full recovery the runner keeps no private model snapshot at any epoch.
    def loader(progress):
        assert not list((tmp_path / "scratch").rglob("*.pt"))
        return [torch.ones(2, 1, dtype=torch.float64)]

    runner.run(loader)

    # Each best is a new file; a later best does not overwrite an earlier one.
    assert len(list((runner.run_dir / "recovery").glob("stage-0-best-epoch-*.pt"))) == 5


@pytest.mark.parametrize("damage", ["missing", "replaced"])
def test_best_dependency_fails_before_resume_factories_or_state_mutation(tmp_path, damage):
    calls = []

    def optimizer(model):
        calls.append(model)
        return torch.optim.SGD(model.parameters(), lr=0.1)

    stage = TrainingStage(
        "fit", 1, optimizer_factory=optimizer, reset_optimizer=True, monitor=Epoch_score
    )
    plan = TrainingPlan("missing-best", (stage,))
    baseline = TrainingPlanRunner(
        Build_epoch_engine(), plan, run_dir=tmp_path / "base", recovery=RecoverySelection.full()
    )
    baseline.run(lambda progress: [torch.ones(2, 1, dtype=torch.float64)])

    # last.pt names its best checkpoint and stores the file hash. Delete the best file or
    # append bytes to it, so that the hash no longer matches.
    checkpoint = baseline.run_dir / "recovery" / "last.pt"
    payload = torch.load(checkpoint, weights_only=True)
    best = Path(payload["metadata"]["best_path"])
    assert isinstance(payload["metadata"]["best_sha256"], str)
    if damage == "missing":
        best.unlink()
    else:
        with best.open("ab") as stream:
            stream.write(b"changed")

    # An invalid checkpoint must stop the run before the optimizer factory runs again.
    calls.clear()
    resumed = TrainingPlanRunner(
        Build_epoch_engine(), plan, run_dir=tmp_path / "resumed", recovery=RecoverySelection.full()
    )
    before = copy.deepcopy(resumed.engine.model.state_dict())

    with pytest.raises(ValueError, match=r"[Bb]est checkpoint dependency"):
        resumed.run(lambda progress: [], resume=checkpoint)

    assert not calls
    # The failed resume left the model and the optimizer untouched.
    for name, value in before.items():
        torch.testing.assert_close(resumed.engine.model.state_dict()[name], value, rtol=0, atol=0)
    assert resumed.engine.optimizer.state == {}


def test_best_file_itself_is_a_valid_explicit_recovery_checkpoint(tmp_path):
    plan = Single_stage_plan(Epoch_score, epochs=1)
    baseline = TrainingPlanRunner(
        Build_epoch_engine(), plan, run_dir=tmp_path / "base", recovery=RecoverySelection.full()
    )
    baseline.run(lambda progress: [torch.ones(2, 1, dtype=torch.float64)])

    # The only epoch is the best one, so resuming from its file gives the final weights.
    resumed = TrainingPlanRunner(
        Build_epoch_engine(), plan, run_dir=tmp_path / "resumed", recovery=RecoverySelection.full()
    )
    resumed.run(
        lambda progress: [], resume=baseline.run_dir / "recovery" / "stage-0-best-epoch-1.pt"
    )

    for name, value in baseline.engine.model.state_dict().items():
        torch.testing.assert_close(resumed.engine.model.state_dict()[name], value, rtol=0, atol=0)


def test_resume_cannot_change_from_validation_loss_to_training_loss(tmp_path):
    calls = []

    def scheduler(optimizer):
        calls.append(optimizer)
        return torch.optim.lr_scheduler.StepLR(optimizer, 1)

    # Run epoch one with validation and interrupt before the second epoch.
    plan = TrainingPlan("validation", (TrainingStage("fit", 2, scheduler_factory=scheduler),))
    baseline = TrainingPlanRunner(
        Build_epoch_engine(), plan, run_dir=tmp_path / "base", recovery=RecoverySelection.full()
    )

    def training(progress):
        if progress.stage_epoch == 1:
            raise RuntimeError("interrupt")
        return [torch.ones(2, 1, dtype=torch.float64)]

    with pytest.raises(RuntimeError, match="interrupt"):
        baseline.run(
            training, validation_loader=lambda progress: [torch.ones(2, 1, dtype=torch.float64)]
        )

    # The checkpoint used validation, so reject a new run without it before scheduling.
    calls.clear()
    resumed = TrainingPlanRunner(
        Build_epoch_engine(), plan, run_dir=tmp_path / "resumed", recovery=RecoverySelection.full()
    )

    with pytest.raises(ValueError, match="score name of a finished or current stage"):
        resumed.run(lambda progress: [], resume=baseline.run_dir)
    assert not calls


@pytest.mark.parametrize(
    ("components", "reason"),
    [
        ([RecoveryComponent.OPTIMIZER], "_scheduler.*progress"),
        ([RecoveryComponent.OPTIMIZER, RecoveryComponent.PROGRESS], "unavailable in stage"),
    ],
)
def test_selected_scheduler_needs_progress_and_a_scheduler_in_each_stage(
    tmp_path: Path, components: list[RecoveryComponent], reason: str
) -> None:
    """Reject invalid scheduler selections before constructing the stage or reading data."""
    # The first stage has a scheduler and the second has none, but the selection asks to
    # save the scheduler state in every checkpoint.
    plan = TrainingPlan(
        "mixed-schedule-v1",
        (
            TrainingStage(
                "with",
                1,
                scheduler_factory=lambda optimizer: torch.optim.lr_scheduler.StepLR(optimizer, 1),
            ),
            TrainingStage("without", 1),
        ),
    )
    runner = TrainingPlanRunner(
        Build_epoch_engine(),
        plan,
        run_dir=tmp_path / "run",
        recovery=RecoverySelection.selected(components, registered_components=["_scheduler"]),
    )

    # Fail during the plan checks even though the first stage has a scheduler factory.
    with pytest.raises(ValueError, match=reason):
        runner.run(lambda progress: pytest.fail("must reject before data"))

    # The run failed before any update and before it created the run folder.
    assert runner.engine.optimizer_steps == 0
    assert not runner.run_dir.exists()


def test_runner_selected_optimizer_recovery_is_independent_of_final_model_artifact(tmp_path):
    runner = TrainingPlanRunner(
        Build_epoch_engine(),
        Single_stage_plan(epochs=1),
        run_dir=tmp_path / "run",
        recovery=RecoverySelection.selected([RecoveryComponent.OPTIMIZER]),
    )
    runner.run(lambda progress: [torch.ones(2, 1, dtype=torch.float64)])

    # The recovery file holds the optimizer but no progress counters, and the final model
    # file holds no optimizer state.
    saved = torch.load(runner.run_dir / "recovery" / "last.pt", weights_only=True)
    assert saved["resume_mode"] == ResumeMode.SELECTED_STATE.value
    assert "optimizer" in saved
    assert "epoch" not in saved
    assert "optimizer" not in torch.load(runner.run_dir / "model.pth", weights_only=True)


def test_exact_restore_replays_the_last_completed_epoch_after_source_failure(tmp_path):
    def build():
        """Return a seeded engine and a source of 4 batches; batch i holds the value i + 1."""
        torch.manual_seed(141)
        source = RequestSource(
            lambda request: torch.tensor([[float(request.index + 1)]], dtype=torch.float64),
            source_id="exact-direct-v1",
            num_samples=4,
            deterministic=True,
        )
        return Build_epoch_engine(), source

    # Save an exact checkpoint after 2 of the 4 batches, then finish the epoch as the
    # reference.
    baseline, source = build()
    baseline.train_epoch(source, max_batches=2)
    save_recovery_checkpoint(
        tmp_path / "state.pt",
        baseline,
        components={"source": source},
        data_sources=frozenset({"source"}),
        resume_mode=ResumeMode.EXACT_EPOCH,
    )
    baseline.train_epoch(source)

    # Leave the new source with a pending request and mark the new engine as failed. The
    # load must replace this state with the saved one.
    resumed, resumed_source = build()
    iterator = iter(resumed_source)
    next(iterator)
    iterator.close()
    assert resumed_source.state_dict()["pending_requests"]
    resumed.state_valid = False
    resumed.checkpoint_ready = False

    result = load_recovery_checkpoint(
        tmp_path / "state.pt",
        resumed,
        components={"source": resumed_source},
        data_sources=frozenset({"source"}),
    )
    assert result.resume_mode is ResumeMode.EXACT_EPOCH

    # The resumed epoch runs the last 2 batches and matches the reference exactly.
    resumed.train_epoch(resumed_source)
    for name, value in baseline.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], value, rtol=0, atol=0)
    assert resumed_source.committed == source.committed == 4
    assert resumed.optimizer_steps == baseline.optimizer_steps == 4


def test_nondeterministic_source_rejects_exact_resume_mode_before_creating_file(tmp_path):
    # The source is not declared deterministic, so it cannot support an exact checkpoint.
    source = RequestSource(
        lambda request: request.index, source_id="missing-replay-settings", num_samples=1
    )

    with pytest.raises(ValueError, match="deterministic source"):
        save_recovery_checkpoint(
            tmp_path / "invalid.pt",
            Build_epoch_engine(),
            components={"source": source},
            data_sources=frozenset({"source"}),
            resume_mode=ResumeMode.EXACT_EPOCH,
        )

    assert not (tmp_path / "invalid.pt").exists()


def test_selected_model_restore_preserves_dtype_before_any_update(tmp_path: Path) -> None:
    """Load selected weights through a string path without implicit casting."""
    source_ = Build_supervised_engine()
    source_.model.double()
    path_ = str(tmp_path / "weights.pt")
    save_recovery_checkpoint(path_, source_)

    # A refused conversion must preserve the target weight of three.
    target_ = Build_supervised_engine()
    with torch.no_grad():
        next(target_.model.parameters()).fill_(3)
    with pytest.raises(ValueError, match="dtype"):
        load_recovery_checkpoint(path_, target_, selection=RecoverySelection.selected([]))
    assert target_.model(torch.ones(1, 1)).item() == 3

    # An equal dtype permits the restore, including the original weight of one.
    target_.model.double()
    load_recovery_checkpoint(path_, target_, selection=RecoverySelection.selected([]))
    assert target_.model(torch.ones(1, 1, dtype=torch.float64)).item() == 1


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("same", ""),
        ("no_stop", "interruption did not occur"),
        ("empty", "no state fingerprints"),
        ("saving", "unexpectedly saved"),
        ("different_target", "differs from the uninterrupted"),
        ("missing_counter", "resumed global_epoch"),
    ],
)
def test_recovery_comparison_checks_the_attempts(
    tmp_path: Path, case: str, error: str
) -> None:
    """Compare two scalar SGD updates with a real stop and restore after the first."""
    def Attempt(path: Path, options: RecoveryOptions) -> dict[str, object]:
        """Run the same two epochs, with one deliberate mistake in the indicated case."""
        torch.manual_seed(19)
        engine_ = Build_supervised_engine()
        resume_ = options.get("resume")
        runner_ = TrainingPlanRunner(
            engine_, TrainingPlan("compare", (TrainingStage("train", 2),)),
            run_dir=path,
            scratch_dir=tmp_path / "scratch",
            recovery=RecoverySelection.full() if case == "saving" else options.get("recovery"),
        )

        def Batches(progress: StageProgress) -> list[tuple[torch.Tensor, torch.Tensor]]:
            """Use a unit target only in the changed second epoch."""
            if case != "no_stop":
                interrupt_at_epoch(progress, options.get("interrupt_after_epoch"))
            if resume_ is not None and case == "different_target":
                return [(torch.ones(1, 1), torch.ones(1, 1))]
            return Supervised_batches()

        result_ = runner_.run(Batches, resume=resume_)
        # From one, SGD halves the weight twice. Target one changes the last step to +1/4.
        changed_ = resume_ is not None and case == "different_target"
        assert result_.model(torch.ones(1, 1)).item() == (0.75 if changed_ else 0.25)
        record_: dict[str, object] = {
            "global_epoch": runner_.engine.epoch,
            "optimizer_steps": runner_.engine.optimizer_steps,
            "final_training_state_hashes": training_state_digests(runner_),
        }
        if resume_ is not None and case == "missing_counter":
            del record_["global_epoch"]
        if case == "empty":
            record_["final_training_state_hashes"] = {}
        return record_

    # A missing counter or a changed weight must leave enough evidence to diagnose it.
    root_ = tmp_path / "comparison"
    if error:
        with pytest.raises((RuntimeError, ValueError), match=error):
            compare_recovery(root_, Attempt, device="cpu")
        if case in {"missing_counter", "different_target"}:
            report_ = json.loads((root_ / "recovery_comparison.json").read_text())
            assert report_["interrupted_after_global_epoch"] == 1
        return
    comparison_ = compare_recovery(root_, Attempt, device="cpu")
    assert comparison_["final_global_epoch"] == 2
    assert comparison_["optimizer_steps"] == 2
    assert comparison_["same_final_training_state"] is True
