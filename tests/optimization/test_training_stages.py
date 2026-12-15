"""Stage, policy and replay integrations using actual CPU optimization.

The tests compare accumulation strategies, check the AMP update order, run two-stage plans
with frozen layers and progressive policies, and resume runs from recovery files after
interrupted journal commits or interrupted file publication.
"""

import copy
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from pyTorchAutoForge.optimization.training import (
    AccumulationStrategy,
    AutomaticOptimization,
    EngineConfig,
    LinearSchedule,
    LossTerm,
    RecoverySelection,
    SchedulerInterval,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    find_resume_checkpoint,
    read_model_metadata,
)
from tests.training_helpers import Build_epoch_engine, Epoch_score, Single_stage_plan

pytestmark = pytest.mark.integration


class RegressionStep:
    """Squared error against the target 1, normalized by the number of outputs."""

    def step(self, model, batch, state=None):
        error = model(batch) - 1
        return StepResult(losses=(LossTerm("mse", error.square().sum(), error.numel()),))

    # Count one output per row before the forward pass.
    def loss_counts(self, batch):
        return {"mse": float(len(batch))}


def test_backward_per_microbatch_releases_each_graph_before_the_next_forward() -> None:
    model = nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        model.weight.zero_()
    events = []

    class TracedStep(RegressionStep):
        """Record each forward pass and each backward pass through the loss total."""

        def step(self, model, batch, state=None):
            events.append("forward")
            result = super().step(model, batch, state)
            result.losses[0].total.register_hook(lambda gradient: events.append("backward"))
            return result

    # The first seven rows give gradient -24/7 and weight 3/7. The three
    # remaining rows give gradient -8/7 and weight 4/7.
    batches = [
        torch.full((size, 1), value, dtype=torch.float64)
        for size, value in ((2, 1.0), (5, 2.0), (3, 1.0))
    ]
    engine = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.125),
        TracedStep(),
        EngineConfig(
            gradient_accumulation_steps=2,
            accumulation_strategy=AccumulationStrategy.BACKWARD_PER_MICROBATCH,
        ),
    )
    result = engine.train_epoch(batches)
    assert events == ["forward", "backward"] * 3
    assert result.optimizer_steps == 2
    assert model.weight.item() == pytest.approx(4 / 7)


def test_amp_backward_outside_autocast_and_one_clip_step_per_update():
    model = nn.Linear(2, 1)
    events = []

    class Policy(AutomaticOptimization):
        """Record backward and commit calls, and check that backward runs outside autocast."""

        def backward(self, objective, scaler):
            assert not torch.is_autocast_enabled("cpu")
            events.append("backward")
            super().backward(objective, scaler)

        def optimizer_step(self, model, optimizer, scaler, max_grad_norm):
            events.append("commit")
            return super().optimizer_step(model, optimizer, scaler, max_grad_norm)

    # Three batches with 2 per update give two update groups: one of 2 batches and one of 1.
    result = TrainingEngine(
        model,
        torch.optim.SGD(model.parameters(), 0.1),
        RegressionStep(),
        EngineConfig(gradient_accumulation_steps=2, amp=True, amp_dtype=torch.bfloat16, max_grad_norm=0.5),
        update_policy=Policy(),
    ).train_epoch([torch.ones(2, 2)] * 3)

    # The default strategy runs one backward per group, then one commit with one clip.
    assert result.optimizer_steps == 2
    assert events == ["backward", "commit", "backward", "commit"]


def test_two_stage_freeze_progressive_policy_and_initialized_resume(tmp_path):
    torch.manual_seed(3)
    initial = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1))
    batch = torch.tensor([[0.1, 0.5], [0.2, 0.7]])
    policy_values = []
    frozen = []

    def optimizer_factory(model):
        """Record the first layer at the start of the second stage and optimize only trainables."""
        frozen.append(model[0].weight.detach().clone())
        return torch.optim.SGD(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=0.02,
            momentum=0.8,
        )

    # The schedule goes linearly from 0 at epoch 0 to 1 at epoch 2, so the two epochs of
    # the second stage read 0.0 and 0.5.
    schedule = LinearSchedule(0, 1, 0, 2)

    def policy(progress):
        policy_values.append(schedule.value_at(progress.stage_epoch))

    # The second stage trains only the last layer ("2.*") with a new optimizer.
    plan = TrainingPlan(
        "two-stage-v1",
        (
            TrainingStage("ordinary", 1),
            TrainingStage(
                "progressive",
                2,
                version="progressive-fixture-v1",
                trainable_patterns=("2.*",),
                reset_optimizer=True,
                optimizer_factory=optimizer_factory,
                on_train_epoch_start=policy,
            ),
        ),
    )

    def construct(directory):
        """Build a runner with full recovery from a fresh copy of the initial model."""
        model = copy.deepcopy(initial)
        engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), RegressionStep())
        return TrainingPlanRunner(
            engine, plan, run_dir=directory, recovery=RecoverySelection.full()
        )

    # 1 + 2 epochs. The frozen first layer keeps the value it had when stage 2 started.
    runner = construct(tmp_path / "run")
    assert len(runner.run(lambda progress: [batch, batch]).history) == 3
    torch.testing.assert_close(runner.engine.model[0].weight, frozen[0], rtol=0, atol=0)
    assert {0.0, 0.5}.issubset(set(policy_values))

    # A new run resumed from the start of stage 2 must end with the same weights, bit for bit.
    expected = copy.deepcopy(runner.engine.model.state_dict())
    resumed = construct(tmp_path / "resume")
    resumed.run(
        lambda progress: [batch, batch],
        resume=tmp_path / "run" / "recovery" / "stage-1-initialized.pt",
    )

    for key, value in expected.items():
        torch.testing.assert_close(value, resumed.engine.model.state_dict()[key], rtol=0, atol=0)
    events = [
        json.loads(line) for line in (tmp_path / "run" / "events.jsonl").read_text().splitlines()
    ]
    assert sum(event["kind"] == "stage_started" for event in events) == 2
    assert sum(event["kind"] == "run_finished" for event in events) == 1


def test_optimizer_reordering_is_rejected_before_positional_state_load(tmp_path):
    from pyTorchAutoForge.optimization.training import (
        load_recovery_checkpoint,
        save_recovery_checkpoint,
    )

    # Optimizer state is stored by position. Reversing the parameter order would load
    # each state into the wrong parameter, so the load must fail.
    model = nn.Linear(2, 1)
    engine = TrainingEngine(model, torch.optim.Adam(model.parameters()), RegressionStep())
    save_recovery_checkpoint(tmp_path / "state.pt", engine)
    reordered = TrainingEngine(
        model, torch.optim.Adam(list(reversed(list(model.parameters())))), RegressionStep()
    )

    with pytest.raises(ValueError, match="optimizer parameters or their order"):
        load_recovery_checkpoint(tmp_path / "state.pt", reordered)


def test_update_scheduler_and_generic_lr_stop_metadata(tmp_path):
    # StepLR halves the learning rate after every optimizer update. With 2 updates per
    # epoch, epoch 1 ends at 0.1 * 0.5**2 = 0.025, below the 0.03 stop threshold.
    model = nn.Linear(2, 1)
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), RegressionStep())
    plan = TrainingPlan(
        "updates-v1",
        (
            TrainingStage(
                "train",
                5,
                scheduler_factory=lambda optimizer: torch.optim.lr_scheduler.StepLR(
                    optimizer, step_size=1, gamma=0.5
                ),
                scheduler_interval=SchedulerInterval.STEP,
                stop_when=lambda context: max(context.learning_rates) < 0.03,
            ),
        ),
    )
    runner = TrainingPlanRunner(
        engine,
        plan,
        run_dir=tmp_path / "run",
        checkpoint_metadata={"preprocessing": "native-float-v1"},
        recovery=RecoverySelection.full(),
    )

    run_result = runner.run(lambda progress: [torch.ones(2, 2)] * 2)

    # The stage stops after 1 of 5 epochs, and last.pt carries the caller metadata.
    assert len(run_result.history) == 1
    assert runner.engine.optimizer.param_groups[0]["lr"] == pytest.approx(0.025)
    payload = torch.load(tmp_path / "run" / "recovery" / "last.pt", weights_only=True)
    assert payload["metadata"]["stage_complete"] is True
    assert payload["metadata"]["preprocessing"] == "native-float-v1"
    assert find_resume_checkpoint(tmp_path / "run").name == "last.pt"


def test_runner_rejects_caller_metadata_that_would_replace_its_own_keys(tmp_path):
    plan = Single_stage_plan(Epoch_score, epochs=1)
    runner = TrainingPlanRunner(
        Build_epoch_engine(),
        plan,
        run_dir=tmp_path / "run",
        checkpoint_metadata={"caller": "v1"},
        recovery=RecoverySelection.full(),
    )
    runner.run(lambda progress: [torch.ones(2, 1, dtype=torch.float64)])

    # The caller key reaches the recovery file and the model file next to the runner keys.
    recovery = torch.load(tmp_path / "run" / "recovery" / "last.pt", weights_only=True)
    training = read_model_metadata(tmp_path / "run" / "model.pth").training
    assert recovery["metadata"]["caller"] == "v1"
    assert training["caller"] == "v1"

    # A caller value under a runner key would replace the runner's value in the file, so
    # every such key is refused. transition_source is written only at a stage transition.
    runner_keys = (set(recovery["metadata"]) | set(training)) - {"caller"}
    assert {"stage_index", "score"} <= runner_keys
    for key in sorted(runner_keys | {"transition_source"}):
        with pytest.raises(ValueError, match="reserved by the runner"):
            TrainingPlanRunner(
                Build_epoch_engine(), plan, run_dir=tmp_path / key, checkpoint_metadata={key: 0}
            )


def test_transition_checkpoint_wins_after_missing_journal_commit(tmp_path):
    from pyTorchAutoForge.optimization.training import ObserverBinding

    initial = nn.Linear(2, 1)
    transforms = []

    def transform(model):
        """Wrap the linear model, and count the calls."""
        assert isinstance(model, nn.Linear)
        transforms.append(1)
        return nn.Sequential(model, nn.Identity())

    class FailCommit:
        """Critical observer that fails when the journal commits a stage transition."""

        def emit(self, event):
            if event["kind"] == "stage_transition_committed":
                raise RuntimeError("journal commit interrupted")

        def close(self, status):
            pass

    plan = TrainingPlan(
        "transform-v1",
        (
            TrainingStage(
                "transformed",
                1,
                version="transform-fixture-v1",
                model_transform=transform,
                reset_optimizer=True,
                optimizer_factory=lambda model: torch.optim.SGD(model.parameters(), 0.1),
            ),
        ),
    )

    def construct(directory, observers=()):
        """Build a runner with full recovery from a fresh copy of the initial model."""
        model = copy.deepcopy(initial)
        return TrainingPlanRunner(
            TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), RegressionStep()),
            plan,
            run_dir=directory,
            observers=observers,
            recovery=RecoverySelection.full(),
        )

    # The run stops after the transition file is written but before the journal commit.
    failed = construct(tmp_path / "failed", [ObserverBinding(FailCommit(), critical=True)])
    with pytest.raises(RuntimeError, match="journal commit interrupted"):
        failed.run(lambda progress: [torch.ones(2, 2)])

    # Resume from the transition file even when the journal entry is missing.
    checkpoint = find_resume_checkpoint(tmp_path / "failed")
    assert checkpoint.name == "stage-0-initialized.pt"

    resumed = construct(tmp_path / "resumed")
    resumed.run(lambda progress: [torch.ones(2, 2)], resume=tmp_path / "failed")

    # One transform per run, and the one epoch of one batch gives one optimizer step.
    assert len(transforms) == 2  # Prepare each fresh graph once.
    assert resumed.engine.optimizer_steps == 1


def test_changed_current_stage_is_rejected_even_when_future_changes_are_allowed(tmp_path):
    model = nn.Linear(2, 1)
    initial = copy.deepcopy(model)
    runner = TrainingPlanRunner(
        TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), RegressionStep()),
        TrainingPlan("plan-v1", (TrainingStage("train", 1),)),
        run_dir=tmp_path / "run",
        recovery=RecoverySelection.full(),
    )
    runner.run(lambda progress: [torch.ones(2, 2)])

    # The resumed plan changes the epoch count of the stage that the checkpoint is in.
    # allow_changed_future_stages covers only later stages, so the resume must fail.
    altered = TrainingPlanRunner(
        TrainingEngine(initial, torch.optim.SGD(initial.parameters(), 0.1), RegressionStep()),
        TrainingPlan("plan-v1", (TrainingStage("train", 2),)),
        run_dir=tmp_path / "altered",
        recovery=RecoverySelection.full(),
    )
    with pytest.raises(ValueError, match="stage specification changed"):
        altered.run(
            lambda progress: [torch.ones(2, 2)],
            resume=tmp_path / "run" / "recovery" / "last.pt",
            allow_changed_future_stages=True,
        )


def test_failed_last_checkpoint_write_preserves_the_previous_best_and_allows_resume(
    tmp_path, monkeypatch
):
    import pyTorchAutoForge.optimization.training.training_plan as stage_module

    initial = nn.Linear(2, 1, bias=False)
    initial.weight.data.fill_(0.25)
    plan = TrainingPlan("publication-v1", (TrainingStage("train", 2),))

    def construct(directory):
        """Build a runner with full recovery from a fresh copy of the initial model."""
        model = copy.deepcopy(initial)
        return TrainingPlanRunner(
            TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), RegressionStep()),
            plan,
            run_dir=directory,
            recovery=RecoverySelection.full(),
        )

    real_save = stage_module.save_recovery_checkpoint
    previous_files = []

    # Fail the epoch-2 last.pt after its best file exists. After epoch 1, record the
    # exact bytes of last.pt and of the best file it names.
    def failing_last(path, engine, **kwargs):
        if path.name == "last.pt" and engine.epoch == 2:
            assert (path.parent / "stage-0-best-epoch-2.pt").exists()
            raise OSError("last publication interrupted")
        real_save(path, engine, **kwargs)
        if path.name == "last.pt" and engine.epoch == 1:
            payload = torch.load(path, weights_only=True)
            best_path = Path(payload["metadata"]["best_path"])
            previous_files.append((path.read_bytes(), best_path, best_path.read_bytes()))

    monkeypatch.setattr(stage_module, "save_recovery_checkpoint", failing_last)
    with pytest.raises(OSError, match="last publication interrupted"):
        construct(tmp_path / "failed").run(lambda progress: [torch.ones(2, 2)])

    # The new best file must not overwrite the one that the old last.pt names.
    last_bytes, best_path, best_bytes = previous_files[0]
    assert (tmp_path / "failed" / "recovery" / "last.pt").read_bytes() == last_bytes
    assert best_path.read_bytes() == best_bytes
    assert find_resume_checkpoint(tmp_path / "failed").name == "last.pt"

    # Resuming replays epoch 2 and must match an uninterrupted run bit for bit.
    monkeypatch.setattr(stage_module, "save_recovery_checkpoint", real_save)
    resumed = construct(tmp_path / "resumed")
    resumed.run(lambda progress: [torch.ones(2, 2)], resume=tmp_path / "failed")
    baseline = construct(tmp_path / "baseline")
    baseline.run(lambda progress: [torch.ones(2, 2)])

    assert resumed.engine.epoch == baseline.engine.epoch == 2
    for actual, expected in zip(
        resumed.engine.model.parameters(), baseline.engine.model.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
