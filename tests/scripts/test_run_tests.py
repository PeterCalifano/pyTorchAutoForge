import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("discovery", ["conda_exe", "path", "explicit"])
def test_run_tests_finds_environment_and_passes_pytest_arguments(
    tmp_path: Path, discovery: str,
) -> None:
    # Create a fake environment whose Python prints the command it receives.
    conda_base_ = tmp_path / "conda base"
    python_ = conda_base_ / "envs" / "test_env" / "bin" / "python"
    python_.parent.mkdir(parents=True)
    python_.write_text("#!/bin/bash\nprintf '%s\\n' \"$@\"\n")
    python_.chmod(0o755)

    # Expose the conda base through the requested discovery path.
    env_ = dict(os.environ, PTAF_TEST_CONDA_BASE=str(conda_base_))
    env_.pop("CONDA_HOME", None)
    env_.pop("CONDA_EXE", None)
    options_ = ["-e", "test_env"]
    if discovery == "explicit":
        env_["CONDA_HOME"] = str(tmp_path / "wrong")
        options_ += ["-c", str(conda_base_)]
    else:
        executable_ = tmp_path / ("named-conda" if discovery == "conda_exe" else "conda")
        executable_.write_text(
            "#!/bin/bash\n"
            "[[ \"$1\" == info && \"$2\" == --base ]] || exit 2\n"
            "printf '%s\\n' \"$PTAF_TEST_CONDA_BASE\"\n"
        )
        executable_.chmod(0o755)
        if discovery == "conda_exe":
            env_["CONDA_EXE"] = str(executable_)
        else:
            env_["PATH"] = str(tmp_path) + os.pathsep + env_.get("PATH", "")

    # Verify the selected Python receives only the forwarded pytest arguments.
    script_ = Path(__file__).resolve().parents[2] / "run_tests.sh"
    result_ = subprocess.run(
        [str(script_), *options_, "--", "-q", "tests/utils"],
        env=env_, capture_output=True, text=True, timeout=10, check=False,
    )
    assert result_.returncode == 0, result_.stderr
    assert result_.stdout.splitlines() == ["-m", "pytest", "-q", "tests/utils"]
