import optuna
import pytest

from pyTorchAutoForge.hparams_optim import GetOptunaStudy


def test_saved_study_loads_with_its_trials(tmp_path) -> None:
    # Save a study whose trials try x = 0, 1 and 2 on (x - 2)^2, so the best value is 0
    study_ = optuna.create_study(study_name="demo", storage=f"sqlite:///{tmp_path / 'demo.db'}")
    for x_ in (0.0, 1.0, 2.0):
        study_.enqueue_trial({"x": x_})
    study_.optimize(lambda trial: (trial.suggest_float("x", -5.0, 5.0) - 2.0) ** 2, n_trials=3)

    loaded_ = GetOptunaStudy("demo", storagePath=str(tmp_path))
    assert len(loaded_.trials) == 3
    assert loaded_.best_value == 0.0

    # A study without a database file gives a clear error
    with pytest.raises(FileNotFoundError, match="missing.db"):
        GetOptunaStudy("missing", storagePath=str(tmp_path))
