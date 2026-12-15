"""Configure the MLflow store and manage the UI independently from training."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlflow.entities import Experiment


def StartMLflowUI(port: int = 8080) -> subprocess.Popen[bytes]:
    """Start the MLflow UI in a child process.

    Args:
        port: TCP port on which the UI should listen.

    Returns:
        Process handle, available before the UI starts listening.

    Raises:
        OSError: If the MLflow command cannot be started.
    """
    # Inherit stdout and stderr so logging can proceed without a pipe reader.
    return subprocess.Popen(["mlflow", "ui", "--port", str(port)])


def SetupMlflowTrackingSession(experiment_name: str,
                               database_root_dir: str | Path | None = None,
                               use_tracking_server: bool = False,
                               server_port: int = 7500,
                               debug: bool = False,
                               database_filename: str = "mlflow_database") -> tuple[Experiment, str]:
    """Configure MLflow and select the experiment for interactive use.

    Args:
        experiment_name: Name of the experiment to create or reuse.
        database_root_dir: Root for the local SQLite store.
        use_tracking_server: Connect to the local HTTP server.
        server_port: Port of that server.
        debug: Select the debug experiment.
        database_filename: Stem of the SQLite filename.

    Returns:
        Selected experiment and the URI to pass to a run logger.
    """
    import mlflow

    if database_root_dir is not None and not isinstance(database_root_dir, (str, Path)):
        raise TypeError(
            f"database_root_dir must be a string, Path, or None. Got {type(database_root_dir)}."
        )

    # Set up MLflow to use a SQLite backend database (standard general db)
    if database_root_dir is None:
        database_root_dir = os.getenv("SCRATCH")
        if database_root_dir is not None:
            print("\033[38;5;208mWARNING no root dir for database provided. Found SCRATCH env. variable will be used: " +
                  database_root_dir + "\033[0m")
        else:
            print("\033[38;5;208mWARNING: no root dir for database provided and SCRATCH env. variable is not set. Using current working directory...\033[0m")
            database_root_dir = "."
    else:
        database_root_dir = str(database_root_dir)

    database_root_dir = os.path.join(
        database_root_dir, "mlflow-storage", "mlflow-logs")
    os.makedirs(database_root_dir, exist_ok=True)

    # Path to the sqlite database
    sqlite_path = os.path.join(database_root_dir, f"{database_filename}.db")

    # MLflow database URI must start with sqlite:///
    tracking_uri = f"sqlite:///{sqlite_path}"

    if use_tracking_server:
        tracking_uri = f"http://127.0.0.1:{server_port}"

    # Set tracking URI
    mlflow.set_tracking_uri(tracking_uri)
    print(f"--- MLflow tracking URI set to: {tracking_uri}")

    # Create or select experiment
    exp_name = experiment_name
    if debug:
        exp_name = "debug_session"

    # Set experiment and get experiment object
    experiment_obj = mlflow.set_experiment(exp_name)

    return experiment_obj, tracking_uri


def CleanExperimentRuns(experiment_id: str, 
                        include_all: bool = True) -> int:
    """
    Remove all runs from an experiment without deleting the experiment.

    Args:
        experiment_id: The MLflow experiment ID.
        include_all: If True, includes all runs (both active and deleted).

    Returns:
        The number of runs marked as deleted.
    """
    from mlflow.entities import ViewType
    from mlflow.tracking import MlflowClient

    client: MlflowClient = MlflowClient()
    view_type = ViewType.ALL if include_all else ViewType.ACTIVE_ONLY

    runs = client.search_runs([experiment_id], 
                              filter_string="", 
                              run_view_type=view_type, 
                              max_results=50000)

    for r in runs:
        client.delete_run(r.info.run_id)  # Delete entry in experiment

    return len(runs)
