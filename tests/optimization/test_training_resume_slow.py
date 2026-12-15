"""Test full recovery with a DataLoader that runs two spawned worker processes.

The test is marked slow and runs only with ``--run-slow``.
"""

import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from pyTorchAutoForge.optimization.training import (
    BestCheckpointAction,
    EpochInfoDelivery,
    LoaderState,
    RecoverySelection,
    StartCheckpoint,
    TrainingPhase,
    TrainingPlan,
    TrainingPlanRunner,
    TrainingStage,
)
from tests.training_helpers import Build_epoch_engine, Epoch_score, EpochInfoDataset

pytestmark = pytest.mark.integration


class CollateReceiver:
    """Collate function that adds 0.1 per stage epoch, so it fails without a policy."""

    def __init__(self):
        self.policy = None

    def identity_payload(self):
        return {"contract_id": "collate-policy-v1"}

    def set_epoch_info(self, epoch_info):
        self.policy = epoch_info

    def __call__(self, samples):
        assert self.policy is not None
        return torch.stack(samples) + self.policy.stage_epoch * 0.1


@pytest.mark.slow
def test_two_worker_collate_policy_with_validation_best_and_full_resume(tmp_path):
    # Stage "best" starts from the best checkpoint of stage "ordinary". Both stages send
    # the epoch policy to the receivers in the workers, for training and validation.
    torch.manual_seed(901)
    initial = nn.Linear(1, 1).double()
    plan = TrainingPlan(
        "collate-best-v1",
        (
            TrainingStage(
                "ordinary",
                2,
                monitor=Epoch_score,
                epoch_info_delivery=EpochInfoDelivery.DATASET,
                validation_epoch_info_delivery=EpochInfoDelivery.DATASET,
            ),
            TrainingStage(
                "best",
                1,
                start_from=StartCheckpoint.BEST,
                epoch_info_delivery=EpochInfoDelivery.DATASET,
                validation_epoch_info_delivery=EpochInfoDelivery.DATASET,
            ),
        ),
    )

    def build(name):
        """Return a runner, its two-worker loader and its collate receiver.

        The loader uses spawn, so each worker gets a pickled copy of the collate
        function, and a seeded generator, so the resumed run can restore its state.
        """
        collate = CollateReceiver()
        loader = DataLoader(
            EpochInfoDataset(),
            batch_size=1,
            num_workers=2,
            prefetch_factor=3,
            multiprocessing_context="spawn",
            collate_fn=collate,
            generator=torch.Generator().manual_seed(11),
        )
        runner = TrainingPlanRunner(
            Build_epoch_engine(copy.deepcopy(initial)),
            plan,
            run_dir=tmp_path / name,
            recovery=RecoverySelection.full(),
            components={"loader": LoaderState(loader, data_version="collate-best-loader-v1")},
            best_checkpoint_actions={"loader": BestCheckpointAction.KEEP_CURRENT},
        )
        return runner, loader, collate

    # The same loader serves training and validation, so the last policy it received is
    # the validation one.
    baseline, loader, collate = build("baseline")
    baseline.run(lambda progress: loader, validation_loader=lambda progress: loader)
    assert collate.policy.phase is TrainingPhase.VALIDATE

    # Resume from the checkpoint written when stage 1 ("best") was initialized.
    resumed, resumed_loader, resumed_collate = build("resumed")
    resumed.run(
        lambda progress: resumed_loader,
        validation_loader=lambda progress: resumed_loader,
        resume=baseline.run_dir / "recovery" / "stage-1-initialized.pt",
    )

    # The resumed run matches the full run in weights, loader generator and last policy.
    for name, value in baseline.engine.model.state_dict().items():
        torch.testing.assert_close(resumed.engine.model.state_dict()[name], value, rtol=0, atol=0)
    torch.testing.assert_close(
        resumed_loader.generator.get_state(), loader.generator.get_state(), rtol=0, atol=0
    )
    assert resumed_collate.policy == collate.policy
