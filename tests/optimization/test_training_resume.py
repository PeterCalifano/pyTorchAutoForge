"""Test resume and selected restore of a training plan.

The tests cover the checks a resume runs on the plan and the optimizer, the restore of
request-source, policy and scheduler state on a full resume, and a selected restore that
loads only the model and starts the schedule from the beginning.
"""

import copy

import pytest
import torch
from torch import nn

from pyTorchAutoForge.optimization.training import (
    EngineConfig,
    RecoverySelection,
    RequestSource,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
    load_recovery_checkpoint,
    save_recovery_checkpoint,
)
from tests.training_helpers import (
    Build_supervised_engine,
    SquareStep,
    Supervised_batches,
)


def test_stage_resume_compares_declared_fields_and_contract_without_reading_callables(
    tmp_path,
):
    # Build the policy with exec so that it has no source file. The resume check must not
    # read the source of a callable, so a different policy on resume is accepted.
    changes = []
    namespace = {"changes": changes}
    exec("def policy(progress):\n    changes.append(progress.stage_epoch)", namespace)

    def plan(contract_id="v1", max_batches=1, policy=namespace["policy"]):
        """Return a two-epoch plan; each argument changes one declared stage field."""
        return TrainingPlan(
            "declared",
            (
                TrainingStage(
                    "fit",
                    2,
                    max_batches=max_batches,
                    version=contract_id,
                    on_train_epoch_start=policy,
                ),
            ),
        )

    def construct(name, training_plan):
        """Return a runner with full recovery in its own run folder."""
        return TrainingPlanRunner(
            Build_supervised_engine(),
            training_plan,
            run_dir=tmp_path / name,
            recovery=RecoverySelection.full(),
        )

    def interrupt(progress):
        """Load data for epoch 0 and fail at epoch 1."""
        if progress.stage_epoch:
            raise RuntimeError("interrupted after the first epoch")
        return Supervised_batches()

    # The policy runs before the loader in each epoch, so it records epochs 0 and 1
    # before the loader fails in epoch 1.
    initial = construct("initial", plan())
    with pytest.raises(RuntimeError, match="interrupted after"):
        initial.run(interrupt)
    assert changes == [0, 1]

    # A different contract id or batch budget is a different plan, so resume refuses it.
    for variant, training_plan in (
        ("contract", plan("v2")),
        ("budget", plan(max_batches=2)),
    ):
        with pytest.raises(ValueError, match="Resume plan differs"):
            construct(variant, training_plan).run(
                lambda progress: Supervised_batches(), resume=initial.run_dir
            )

    # A different policy callable is accepted. The resumed run finishes the second epoch
    # and calls the new policy, which appends 99.
    resumed = construct("resumed", plan(policy=lambda progress: changes.append(99)))
    resumed.run(lambda progress: Supervised_batches(), resume=initial.run_dir)

    assert resumed.engine.epoch == 2
    assert changes[-1] == 99


@pytest.mark.integration
def test_restore_rejects_optimizer_class_and_freeze_policy_changes(tmp_path):
    model = nn.Linear(1, 1)
    original = TrainingEngine(model, torch.optim.Adam(model.parameters()), SquareStep())
    save_recovery_checkpoint(tmp_path / "initial.pt", original)

    # Same model, but AdamW in place of Adam.
    different = TrainingEngine(model, torch.optim.AdamW(model.parameters()), SquareStep())
    with pytest.raises(ValueError, match="optimizer class differs"):
        load_recovery_checkpoint(tmp_path / "initial.pt", different)

    # Same optimizer class, but the weight is now frozen.
    model.weight.requires_grad_(False)
    different = TrainingEngine(model, torch.optim.Adam(model.parameters()), SquareStep())
    with pytest.raises(ValueError, match="requires_grad flags of the model"):
        load_recovery_checkpoint(tmp_path / "initial.pt", different)


@pytest.mark.integration
def test_runner_last_resume_restores_source_budget_policy_and_scheduler(tmp_path):
    from pyTorchAutoForge.optimization.training import TrainingPlan, TrainingPlanRunner

    initial = nn.Linear(1, 1)
    plan = TrainingPlan(
        "source-runner-v1",
        (
            TrainingStage(
                "train",
                2,
                scheduler_factory=lambda optimizer: torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=1, gamma=0.5
                ),
            ),
        ),
    )

    def construct(directory):
        """Return a runner, its request source and the list of requested indices.

        The source records each request index and returns a 1x1 batch of index + 1. Its
        budget is 2 requests per epoch, and the engine accumulates the 2 batches into one
        update.
        """
        requests = []
        source = RequestSource(
            lambda request: requests.append(request.index)
            or torch.full((1, 1), float(request.index + 1)),
            source_id="runner",
            num_samples=2,
            max_uncommitted_batches=2,
        )
        model = copy.deepcopy(initial)
        engine = TrainingEngine(
            model,
            torch.optim.SGD(model.parameters(), 0.01),
            SquareStep(),
            EngineConfig(gradient_accumulation_steps=2),
        )
        runner = TrainingPlanRunner(
            engine,
            plan,
            run_dir=directory,
            components={"source": source},
            recovery=RecoverySelection.full(),
        )
        return runner, source, requests

    # Run epoch 0 and fail at the start of epoch 1.
    failed, original_source, first_requests = construct(tmp_path / "failed")
    expected_versions = {}

    def failing_loader(progress):
        if progress.stage_epoch == 1:
            raise RuntimeError("interrupted between source budgets")
        expected_versions[progress.stage_epoch] = progress.epoch_id
        original_source.epoch_id = progress.epoch_id
        return original_source

    with pytest.raises(RuntimeError, match="between source budgets"):
        failed.run(failing_loader)

    # Resume epoch 1 with a new source. Its cursor comes from the checkpoint, so the
    # loader opens the next budget of 2 requests when the first budget is used up.
    resumed, resumed_source, resumed_requests = construct(tmp_path / "resumed")

    def open_budget(source, progress):
        """Start the next two requests only after consuming the previous budget."""
        if source.committed == source.num_samples:
            source.next_epoch(2)
        expected_versions[progress.stage_epoch] = progress.epoch_id
        source.epoch_id = progress.epoch_id
        return source

    resumed.run(lambda progress: open_budget(resumed_source, progress), resume=tmp_path / "failed")

    # Run the same source continuously to check the cursor across the interruption.
    baseline, baseline_source, baseline_requests = construct(tmp_path / "baseline")
    baseline.run(lambda progress: open_budget(baseline_source, progress))

    # Two epochs of 2 requests each give requests 0 to 3, split 2 and 2 between the
    # failed and the resumed run.
    assert first_requests + resumed_requests == baseline_requests == [0, 1, 2, 3]
    assert resumed_source.committed == baseline_source.committed == 4
    assert resumed_source.attempts == baseline_source.attempts == 4
    assert resumed_source.epoch_id == baseline_source.epoch_id == expected_versions[1]

    # The resumed run must match the uninterrupted run in learning rate and weights.
    assert (
        resumed.engine.optimizer.param_groups[0]["lr"]
        == baseline.engine.optimizer.param_groups[0]["lr"]
    )
    for actual, expected in zip(
        resumed.engine.model.parameters(), baseline.engine.model.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _Engine():
    """Return a seeded 2-to-1 linear engine trained by SGD with lr 0.2 and momentum 0.8."""
    torch.manual_seed(723)
    model = nn.Linear(2, 1)

    # Keep the objective scalar across the scheduler restarts.
    step = TrainingStep(
        forward=lambda model, batch: model(batch[0]),
        objective=lambda prediction, batch: (prediction - batch[1]).square().mean(),
    )

    return TrainingEngine(model, torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.8), step)


def _Scheduler(optimizer):
    """Halve the learning rate after each epoch."""
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)


def _Warmup(optimizer):
    """Scale the learning rate linearly from 0.25 to 1 over 3 scheduler steps."""
    return torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.25, end_factor=1.0, total_iters=3
    )


def _Batches():
    """Return the same batch of two samples three times, so one epoch has three updates."""
    return [(torch.tensor([[0.2, 0.4], [0.8, 0.9]]), torch.tensor([[0.1], [0.7]]))] * 3


# Learning rates from the base lr 0.2. No scheduler: 0.2 before and after. StepLR: 0.2,
# then 0.2 * 0.5 = 0.1 after one epoch. LinearLR: 0.2 * 0.25 = 0.05, then
# 0.2 * (0.25 + 0.75 / 3) = 0.1 after one step.
@pytest.mark.parametrize(
    ("schedule_factory", "initial_lr", "final_lr"),
    [(None, 0.2, 0.2), (_Scheduler, 0.2, 0.1), (_Warmup, 0.05, 0.1)],
)
def test_model_only_selected_recovery_starts_fresh_schedule_then_updates(
    tmp_path, schedule_factory, initial_lr, final_lr
):
    # Train two epochs with a scheduler to get a checkpoint with optimizer and scheduler
    # state.
    source = TrainingPlanRunner(
        _Engine(),
        TrainingPlan("source", (TrainingStage("source", 2, scheduler_factory=_Scheduler),)),
        run_dir=tmp_path / "source",
        recovery=RecoverySelection.full(),
    )
    source.run(lambda progress: _Batches())
    path = tmp_path / "source/recovery/last.pt"
    saved = torch.load(path, weights_only=True)

    # Overwrite the weight of the new engine, so the test can see that the load replaced it.
    engine = _Engine()
    with torch.no_grad():
        engine.model.weight.fill_(-9)
    constructions = []

    def scheduler(optimizer):
        """Record each scheduler construction, then build the parametrized schedule."""
        constructions.append("scheduler")
        return schedule_factory(optimizer)

    fresh = TrainingPlanRunner(
        engine,
        TrainingPlan(
            "fresh",
            (
                TrainingStage(
                    "fresh",
                    1,
                    scheduler_factory=scheduler if schedule_factory else None,
                    version="selected-fresh-schedule-v1",
                ),
            ),
        ),
        run_dir=tmp_path / "fresh",
    )

    def after_load(progress):
        """Check that only the model was loaded, before the first batch."""
        assert progress.stage_epoch == 0
        assert fresh.engine.epoch == fresh.engine.optimizer_steps == 0
        assert not fresh.engine.optimizer.state
        assert fresh.engine.optimizer.param_groups[0]["lr"] == initial_lr
        for name, value in fresh.engine.model.state_dict().items():
            torch.testing.assert_close(value, saved["model"][name], rtol=0, atol=0)
        if schedule_factory is not None:
            assert constructions == ["scheduler"]
            assert fresh.scheduler.last_epoch == 0
            assert fresh.engine.optimizer.param_groups[0]["initial_lr"] == 0.2
        return _Batches()

    # An empty selection loads the model only.
    fresh.run(after_load, init_checkpoint=path, init_selection=RecoverySelection.selected([]))

    # One epoch of three batches gives three updates and one scheduler step.
    assert fresh.engine.epoch == 1
    assert fresh.engine.optimizer_steps == 3
    assert fresh.engine.optimizer.state
    assert fresh.engine.optimizer.param_groups[0]["lr"] == final_lr
    assert not (tmp_path / "fresh/recovery").exists()

    # Reference: plain PyTorch SGD from the saved weights, with a fresh optimizer and
    # schedule, over the same three batches.
    reference = nn.Linear(2, 1)
    reference.load_state_dict(saved["model"], strict=True)
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.2, momentum=0.8)
    schedule = schedule_factory(optimizer) if schedule_factory else None
    for inputs, targets in _Batches():
        optimizer.zero_grad(set_to_none=True)
        (reference(inputs) - targets).square().mean().backward()
        optimizer.step()
    if schedule is not None:
        schedule.step()

    for name, value in fresh.engine.model.state_dict().items():
        torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("progressed", [False, True])
def test_scheduler_baseline_does_not_accept_used_optimizer_or_progress(tmp_path, progressed):
    source = TrainingPlanRunner(
        _Engine(),
        TrainingPlan("source", (TrainingStage("source", 1),)),
        run_dir=tmp_path / "source",
        recovery=RecoverySelection.full(),
    )
    source.run(lambda progress: _Batches())

    # Use the engine before the selected load. With progressed, a full epoch also advances
    # the engine counters. Without it, one manual optimizer step fills only the optimizer
    # state.
    engine = _Engine()
    if progressed:
        engine.train_epoch(_Batches())
    else:
        engine.optimizer.zero_grad(set_to_none=True)
        engine.model(_Batches()[0][0]).square().sum().backward()
        engine.optimizer.step()
        engine.optimizer.zero_grad(set_to_none=True)
    before = copy.deepcopy(engine.model.state_dict())

    runner = TrainingPlanRunner(
        engine,
        TrainingPlan("used", (TrainingStage("used", 1, scheduler_factory=_Scheduler),)),
        run_dir=tmp_path / "used",
    )
    calls = []

    def loader(progress):
        calls.append(progress)
        return _Batches()

    with pytest.raises(ValueError, match="fresh-stage engine" if progressed else "fresh optimizer"):
        runner.run(
            loader,
            init_checkpoint=tmp_path / "source/recovery/last.pt",
            init_selection=RecoverySelection.selected([]),
        )

    # The run fails before it asks for data and before it loads the model.
    assert not calls
    for name, value in runner.engine.model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_full_resume_restores_existing_scheduler_state_after_initialization(tmp_path):
    plan = TrainingPlan("same", (TrainingStage("train", 2, scheduler_factory=_Scheduler),))
    reference = TrainingPlanRunner(_Engine(), plan, run_dir=tmp_path / "reference")
    reference.run(lambda progress: _Batches())

    # Run epoch 0 and fail at the start of epoch 1.
    interrupted = TrainingPlanRunner(
        _Engine(), plan, run_dir=tmp_path / "interrupted", recovery=RecoverySelection.full()
    )

    def stop(progress):
        if progress.stage_epoch == 1:
            raise RuntimeError("intentional epoch interruption")
        return _Batches()

    with pytest.raises(RuntimeError, match="intentional"):
        interrupted.run(stop)

    # The runner builds the scheduler, then the resume must overwrite its state with the
    # saved state.
    resumed = TrainingPlanRunner(_Engine(), plan, run_dir=tmp_path / "resumed")
    resumed.run(lambda progress: _Batches(), resume=tmp_path / "interrupted/recovery/last.pt")

    assert resumed.scheduler.state_dict() == reference.scheduler.state_dict()
    assert (
        resumed.engine.optimizer.state_dict()["param_groups"]
        == reference.engine.optimizer.state_dict()["param_groups"]
    )
    for name, value in reference.engine.model.state_dict().items():
        torch.testing.assert_close(resumed.engine.model.state_dict()[name], value, rtol=0, atol=0)
