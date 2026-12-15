"""Exercise stage contracts, scheduling and runner selection.

The tests run ``TrainingPlanRunner`` on tiny linear models. They check what the runner does
when no selection score is available, how it guards against callbacks that change the model
structure, how many private snapshots it keeps, and how each epoch policy version reaches
stop conditions, data loader workers and request sources.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from pyTorchAutoForge.optimization.training import (
    EpochInfoDelivery,
    EpochRecord,
    LossTerm,
    PhaseRecord,
    RecoverySelection,
    RequestSource,
    StageProgress,
    StartCheckpoint,
    StepResult,
    TrainingEngine,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
    TrainingStep,
    save_recovery_checkpoint,
)
from tests.training_helpers import (
    Build_epoch_engine,
    Build_supervised_engine,
    Mean_squared_output,
    Single_stage_plan,
    Supervised_batches,
)

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("plateau", [False, True])
@pytest.mark.parametrize("selection", ["ineligible", "nonfinite"])
def test_unavailable_selection_preserves_patience_and_required_plateau_metric(
    tmp_path, plateau, selection
):
    import json

    def Masked_error(predictions: torch.Tensor, batch: dict[str, torch.Tensor | bool]) -> LossTerm:
        """Exclude unlabelled batches from the score used for stage selection."""
        residual_ = predictions - 1
        count_ = residual_.numel() if batch["eligible"] else 0

        return LossTerm("mse", residual_.square().sum(), count_)

    def scheduler_factory(optimizer):
        """Build a plateau scheduler that halves the learning rate after one flat epoch."""
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=0, factor=0.5)

    def nonfinite_score(train, validation):
        """Return a selection score that the runner must reject."""
        return float("nan")

    # Every validation batch has zero mass, so the validation loss is missing. The
    # "nonfinite" case also replaces it with a NaN custom score.
    torch.manual_seed(14)
    model = nn.Linear(1, 1)
    step = TrainingStep(
        forward=lambda model, batch: model(batch["x"]), losses=[Masked_error]
    )
    engine = TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), step)
    stage = TrainingStage(
        "train",
        3,
        early_stopping_patience=1,
        scheduler_factory=scheduler_factory if plateau else None,
        monitor=nonfinite_score if selection == "nonfinite" else None,
    )
    runner = TrainingPlanRunner(
        engine,
        TrainingPlan("missing-selection-v1", (stage,)),
        run_dir=tmp_path / "run",
        recovery=RecoverySelection.full(),
    )

    def run():
        """Run the plan with eligible training batches and ineligible validation batches."""
        return runner.run(
            lambda progress: [{"x": torch.ones(2, 1), "eligible": True}],
            validation_loader=lambda progress: [{"x": torch.ones(2, 1), "eligible": False}],
        )

    # A plateau scheduler cannot step without a score. The first epoch fails before the
    # scheduler steps, so the learning rate stays at the SGD value 0.1 and no last.pt exists.
    if plateau:
        with pytest.raises(ValueError, match="Plateau scheduler requires an eligible"):
            run()

        assert runner.scheduler.last_epoch == 0
        assert runner.engine.optimizer.param_groups[0]["lr"] == 0.1
        events = [
            json.loads(line)
            for line in (tmp_path / "run" / "events.jsonl").read_text().splitlines()
        ]
        missing = [event for event in events if event["kind"] == "selection_unavailable"]
        assert len(missing) == 1
        assert not (tmp_path / "run" / "recovery" / "last.pt").exists()
        return

    # Without a scheduler the stage runs its full budget of 3 epochs, one step per epoch.
    # A missing score is not a bad epoch, so patience 1 never stops the stage early.
    run_result = run()

    assert len(run_result.history) == runner.engine.epoch == runner.engine.optimizer_steps == 3
    payload = torch.load(tmp_path / "run" / "recovery" / "last.pt", weights_only=True)
    assert payload["metadata"]["bad_epochs"] == 0
    assert payload["metadata"]["best"] is None

    # Each of the 3 epochs reports one missing score with the reason of its case.
    events = [
        json.loads(line) for line in (tmp_path / "run" / "events.jsonl").read_text().splitlines()
    ]
    missing = [event for event in events if event["kind"] == "selection_unavailable"]
    assert len(missing) == 3
    expected = "nonfinite_score" if selection == "nonfinite" else "no_eligible_selection"
    assert {event["payload"]["reason"] for event in missing} == {expected}


@pytest.mark.parametrize("mutation", ["trainability", "graph", "optimizer_order"])
def test_callback_structural_changes_fail_before_loader_or_forward(tmp_path, mutation):
    # The hook records every forward call, so the test can show that none happened.
    model = nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1)).double()
    forwards = []
    model.register_forward_pre_hook(lambda module, args: forwards.append(1))

    def policy(progress):
        """Make the one structural change named by ``mutation``."""
        if mutation == "trainability":
            model[0].requires_grad_(False)
        elif mutation == "graph":
            model.append(nn.Tanh())
        else:
            runner.engine.optimizer.param_groups[0]["params"].reverse()

    runner = TrainingPlanRunner(
        Build_epoch_engine(model),
        TrainingPlan(
            "policy-guard-v1",
            (TrainingStage("s", 2, on_train_epoch_start=policy, version="policy-guard-v1"),),
        ),
        run_dir=tmp_path / "run",
    )

    def loader(progress):
        pytest.fail("A structural callback must fail before requesting input")

    with pytest.raises(ValueError, match="model_transform, trainable_patterns"):
        runner.run(loader)

    # The failed run closes the engine, so it can no longer save a recovery file.
    assert forwards == []
    assert not runner.engine.state_valid
    with pytest.raises(RuntimeError, match="valid phase or stage boundary"):
        save_recovery_checkpoint(tmp_path / "invalid.pt", runner.engine)


@pytest.mark.parametrize("configured", [False, True])
def test_best_checkpoint_storage_preserves_other_files_in_scratch_directory(tmp_path, configured):
    # The caller owns the scratch folder. The sentinel file must survive the run.
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    sentinel = scratch / "caller.txt"
    sentinel.write_text("keep")
    observed = []
    runner = TrainingPlanRunner(
        Build_epoch_engine(),
        Single_stage_plan(
            (lambda train, validation: train.loss) if configured else None, epochs=12
        ),
        run_dir=tmp_path / "run",
        scratch_dir=scratch,
    )

    def loader(progress):
        """Count the private snapshots at the start of each epoch."""
        files = list(scratch.glob("*/*.pt"))
        observed.append(len(files))
        assert len([path for path in files if "-best-" in path.name]) <= int(configured)
        return [torch.ones(2, 1, dtype=torch.float64)]

    runner.run(loader)

    # Over 12 epochs the runner keeps at most two snapshots, plus one best file when a
    # selection score is configured. It removes its own folder and leaves the sentinel.
    assert max(observed) <= (3 if configured else 2)
    assert sentinel.read_text() == "keep"
    assert list(scratch.iterdir()) == [sentinel]


def test_epoch_record_carries_the_completed_epoch_id(tmp_path):
    versions = []

    def stop(context):
        """Record the policy version and stop after the second epoch."""
        versions.append(context.progress.epoch_info.epoch_id)
        return context.progress.stage_epoch == 2

    runner = TrainingPlanRunner(
        Build_epoch_engine(),
        TrainingPlan(
            "stop-version-v1",
            (TrainingStage("s", 5, stop_when=stop, version="stop-version-v1"),),
        ),
        run_dir=tmp_path / "run",
    )
    runner.run(lambda progress: [torch.ones(2, 1, dtype=torch.float64)])

    # stop_when ends the 5-epoch stage after epoch 2. Each epoch has its own nonempty version.
    assert len(versions) == 2
    assert all(versions)
    assert versions[0] != versions[1]


class EpochSampleDataset(Dataset):
    """Eight samples whose content is built from the epoch policy the dataset holds."""

    def __init__(self, policy=None):
        self.policy = policy

    def set_epoch_info(self, epoch_info):
        self.policy = epoch_info

    def __len__(self):
        return 8

    # Each sample stores the policy version and epoch, and x = stage_epoch + 1, so a
    # sample built under a stale policy is visible in the batch.
    def __getitem__(self, index):
        assert self.policy is not None
        return {
            "x": torch.tensor([float(self.policy.stage_epoch + 1)]),
            "version": self.policy.epoch_id,
            "epoch": self.policy.stage_epoch,
        }


@pytest.mark.parametrize(
    "delivery", [EpochInfoDelivery.DATASET, EpochInfoDelivery.LOADER_FACTORY]
)
def test_two_workers_prefetch_receive_exact_epoch_info_before_samples(tmp_path, delivery):
    dataset = EpochSampleDataset()
    observed = []
    progress_seen = []
    policy_calls = []

    def Record_batch(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
        """Record the worker's version and epoch before forwarding the input."""
        observed.append((tuple(batch["version"]), batch["epoch"].tolist(), batch["x"].tolist()))

        output_: torch.Tensor = model(batch["x"])

        return output_

    # DATASET reuses one dataset and the runner sends it the policy. LOADER_FACTORY
    # builds a new dataset from the policy in the progress. Two spawned workers that
    # prefetch 3 batches each would read a stale policy if it arrived late.
    def factory(progress):
        progress_seen.append(progress)
        target = (
            EpochSampleDataset(progress.epoch_info)
            if delivery is EpochInfoDelivery.LOADER_FACTORY
            else dataset
        )
        return DataLoader(
            target,
            batch_size=2,
            num_workers=2,
            prefetch_factor=3,
            multiprocessing_context="spawn",
            generator=torch.Generator().manual_seed(900),
        )

    def policy(progress):
        policy_calls.append(progress)

    model = nn.Linear(1, 1)
    step = TrainingStep(forward=Record_batch, objective=Mean_squared_output)
    runner = TrainingPlanRunner(
        TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.01), step),
        TrainingPlan(
            "policy-v1",
            (
                TrainingStage(
                    "stage",
                    2,
                    on_train_epoch_start=policy,
                    version="policy-snapshot-v1",
                    epoch_info_delivery=delivery,
                ),
            ),
        ),
        run_dir=tmp_path / "run",
    )
    runner.run(factory)

    # 8 samples in batches of 2 give 4 batches per epoch. Every batch of an epoch carries
    # that epoch's version, its index and x = epoch + 1 from EpochSampleDataset.
    assert len(policy_calls) == len(progress_seen) == 2
    assert progress_seen[0].epoch_id != progress_seen[1].epoch_id
    for epoch, progress in enumerate(progress_seen):
        for versions, epochs, values in observed[epoch * 4 : (epoch + 1) * 4]:
            assert versions == (progress.epoch_id,) * 2
            assert epochs == [epoch] * 2
            assert values == [[float(epoch + 1)]] * 2


def test_reject_undeliverable_epoch_info_before_prefetch(tmp_path: Path) -> None:
    """Reject missing or invalid receivers before any worker receives a policy."""
    dataset_ = EpochSampleDataset()

    class InvalidReceiver(list[torch.Tensor]):
        """Expose a noncallable attribute in place of a receiver method."""

        set_epoch_info = False

    # Exercise delivery through the public runner, before a batch can be consumed.
    stage_ = TrainingStage("train", 1, epoch_info_delivery=EpochInfoDelivery.DATASET)
    plan_ = TrainingPlan("receiver", (stage_,))
    for index_, (loader_, error_, message_) in enumerate(
        (
            (iter([torch.ones(1)]), ValueError, "explicit.*receiver"),
            (InvalidReceiver(), TypeError, "callable"),
            (DataLoader(Subset(dataset_, [0, 1])), ValueError, "EpochInfoListener"),
            (
                DataLoader(dataset_, num_workers=2, persistent_workers=True),
                ValueError,
                "persistent",
            ),
        )
    ):
        runner_ = TrainingPlanRunner(Build_epoch_engine(), plan_, run_dir=tmp_path / str(index_))

        def Batches(
            progress: StageProgress, batches: Iterable[torch.Tensor] = loader_
        ) -> Iterable[torch.Tensor]:
            return batches

        with pytest.raises(error_, match=message_):
            runner_.run(Batches)
        assert dataset_.policy is None
        assert runner_.engine.optimizer_steps == 0


def test_model_only_policy_does_not_require_worker_receiver(tmp_path):
    calls = []

    def policy(progress):
        calls.append(progress)

    # Feed the first tuple field to the model without adding a target.
    step = TrainingStep(
        objective=Mean_squared_output, forward=lambda model, batch: model(batch[0])
    )

    # The stage has a policy but the TensorDataset has no set_epoch_info. The run must
    # still work with two workers, because the policy only touches the model.
    model = nn.Linear(1, 1)
    runner = TrainingPlanRunner(
        TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), step),
        TrainingPlan(
            "model-policy",
            (TrainingStage("s", 1, on_train_epoch_start=policy, version="model-policy-v1"),),
        ),
        run_dir=tmp_path / "run",
    )
    runner.run(
        lambda progress: DataLoader(TensorDataset(torch.ones(6, 1)), batch_size=2, num_workers=2)
    )

    assert len(calls) == 1


def test_trainer_batch_and_renderer_request_share_one_fixed_epoch_version(tmp_path):
    rendered = []
    forwarded = []
    versions = []

    def generate(request):
        """Render a batch tagged with the policy version of the request."""
        rendered.append(request.epoch_id)
        return {"x": torch.ones(2, 1), "version": request.epoch_id}

    # The source yields 2 requests per epoch budget.
    source = RequestSource(generate, source_id="policy-renderer", num_samples=2)

    class VersionCheckStep:
        """Check that the engine context and the rendered batch agree on the version."""

        def set_context(self, context):
            self.context = context

        def step(self, model, batch, state=None):
            assert self.context.epoch_id == batch["version"]
            forwarded.append(self.context.epoch_id)
            return StepResult(objective=model(batch["x"]).square().mean())

    # Open a new budget when the previous epoch used up the old one.
    def factory(progress):
        versions.append(progress.epoch_id)
        if source.committed == source.num_samples:
            source.next_epoch()
        return source

    model = nn.Linear(1, 1)
    runner = TrainingPlanRunner(
        TrainingEngine(model, torch.optim.SGD(model.parameters(), 0.1), VersionCheckStep()),
        TrainingPlan("trainer-renderer-v1", (TrainingStage("s", 2),)),
        run_dir=tmp_path / "run",
    )
    runner.run(factory)

    # Two epochs of 2 requests each: every request and every step uses its epoch's version.
    assert rendered == forwarded == [versions[0]] * 2 + [versions[1]] * 2
    assert versions[0] != versions[1]


@pytest.mark.parametrize(("load_best_model_at_end", "expected"), [(True, 0.25), (False, 0.125)])
def test_selected_model_matches_file_without_rewinding_optimizer(
    tmp_path: Path, load_best_model_at_end: bool, expected: float
) -> None:
    scores_ = iter([3.0, 1.0, 2.0])
    stage_ = TrainingStage(
        "fit", 3, monitor=lambda train, validation: next(scores_), version="three"
    )
    runner_ = TrainingPlanRunner(
        Build_supervised_engine(),
        TrainingPlan("scores", (stage_,)),
        run_dir=tmp_path / "run",
        load_best_model_at_end=load_best_model_at_end,
    )
    result_ = runner_.run(
        lambda progress: Supervised_batches(),
        validation_loader=lambda progress: Supervised_batches(),
    )

    # SGD halves the weight at every update. The second epoch wins the custom score.
    assert result_.best_epoch == 2
    assert result_.best_score == 1
    assert [row_.improved for row_ in result_.history] == [True, True, False]
    assert [row_.validation.loss for row_ in result_.history if row_.validation] == [
        0.25,
        0.0625,
        0.015625,
    ]
    assert result_.model(torch.ones(1, 1)).item() == expected
    assert torch.load(result_.model_path, weights_only=True)["weight"].item() == expected
    assert runner_.engine.model(torch.ones(1, 1)).item() == 0.125
    parameter_ = runner_.engine.optimizer.param_groups[0]["params"][0]
    assert parameter_.item() == 0.125


def test_stage_starts_from_initial_best_and_uses_its_own_schedule(tmp_path: Path) -> None:
    """Load the selected starting weight even when publication keeps the last epoch."""
    def Schedule(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LambdaLR:
        """Keep the original base for each stage."""
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0)

    def Batches(progress: StageProgress) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Check that the best weights keep the actual training batch count."""
        if progress.stage_index == 1 and progress.stage_epoch == 0:
            assert runner_.engine.last_phase == PhaseRecord(max_batches=2, consumed_batches=1)
        return Supervised_batches()

    # Target zero halves weight one in stage A. Validation prefers the original one.
    plan_ = TrainingPlan("restart", (
        TrainingStage("a", 1, max_batches=2, scheduler_factory=Schedule),
        TrainingStage(
            "b", 2, start_from=StartCheckpoint.BEST, learning_rate=0.125,
            scheduler_factory=Schedule,
        ),
    ))
    runner_ = TrainingPlanRunner(
        Build_supervised_engine(), plan_, run_dir=tmp_path / "run",
        load_best_model_at_end=False, eval_on_start=True,
    )
    result_ = runner_.run(
        Batches,
        validation_loader=lambda progress: [(torch.ones(1, 1), torch.ones(1, 1))],
    )

    # B starts from 1. A rate of 1/8 removes a quarter each time, leaving 9/16.
    assert result_.history[0].best_epoch == 0
    assert result_.history[1].train.loss == 1
    assert result_.model(torch.ones(1, 1)).item() == 0.5625
    with pytest.raises(ValueError, match="carry_scheduler"):
        TrainingStage("other", 2, carry_scheduler=True, learning_rate=0.125)


def test_on_epoch_end_cannot_invalidate_the_saved_score(tmp_path: Path) -> None:
    """Refuse to publish a weight changed after validation."""
    def Change_weight(model: nn.Module, record: EpochRecord) -> None:
        """Change the weight from 0.5 to 2.5 after scoring it against zero."""
        assert record.score == 0.25
        with torch.no_grad():
            next(model.parameters()).add_(2)

    runner_ = TrainingPlanRunner(
        Build_supervised_engine(), TrainingPlan("freeze", (TrainingStage("a", 1),)),
        run_dir=tmp_path / "run", on_epoch_end=Change_weight,
    )
    with pytest.raises(ValueError, match="on_epoch_end"):
        runner_.run(
            lambda progress: Supervised_batches(),
            validation_loader=lambda progress: Supervised_batches(),
        )
    assert not runner_.engine.state_valid
    assert not (tmp_path / "run" / "model.pth").exists()


def test_interrupt_retains_last_completed_model(tmp_path: Path) -> None:
    """Expose the completed selection while propagating an interrupt to the caller."""
    def Batches(progress: StageProgress) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Stop after the first weight update."""
        if progress.global_epoch == 1:
            raise KeyboardInterrupt
        return Supervised_batches()

    plan_ = TrainingPlan("interrupt", (TrainingStage("a", 2),))
    runner_ = TrainingPlanRunner(
        Build_supervised_engine(), plan_, run_dir=tmp_path / "run",
        recovery=RecoverySelection.full(),
    )
    with pytest.raises(KeyboardInterrupt):
        runner_.run(Batches)
    assert runner_.result is not None
    assert runner_.result.model(torch.ones(1, 1)).item() == 0.5
    assert torch.load(runner_.result.model_path, weights_only=True)["weight"].item() == 0.5

    # Interrupt the resumed run before its first update. The saved first epoch
    # remains the latest completed selection even though this attempt has no history.
    resumed_ = TrainingPlanRunner(
        Build_supervised_engine(), plan_, run_dir=tmp_path / "resumed",
    )
    with pytest.raises(KeyboardInterrupt):
        resumed_.run(Batches, resume=runner_.run_dir)
    assert resumed_.result is not None
    assert resumed_.result.history == ()
    assert torch.load(resumed_.result.model_path, weights_only=True)["weight"].item() == 0.5
