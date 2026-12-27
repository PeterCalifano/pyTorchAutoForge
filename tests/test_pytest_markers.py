"""Check that the repository test configuration skips slow tests under any -m expression."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize(
    ("extra_args", "expected_summary"),
    [
        (["-m", "not gpu"], "1 passed, 1 skipped"),
        (["-m", "not gpu", "--run-slow"], "2 passed"),
    ],
)
def test_marker_expression_keeps_slow_tests_opt_in(
    tmp_path: Path, extra_args: list[str], expected_summary: str
) -> None:
    """Run one slow and one ordinary test with the repository settings and conftest."""
    tests_ = tmp_path / "tests"
    tests_.mkdir()
    shutil.copy2(_REPO_ROOT / "tests" / "conftest.py", tests_ / "conftest.py")
    (tests_ / "test_sample.py").write_text(
        "import pytest\n\n\n"
        "@pytest.mark.slow\n"
        "def test_slow():\n    pass\n\n\n"
        "def test_fast():\n    pass\n"
    )

    # Use the repository pytest settings, but collect only the two sample tests.
    command_ = [
        sys.executable, "-m", "pytest", "-c", str(_REPO_ROOT / "pyproject.toml"),
        "--rootdir", str(tmp_path), "-p", "no:cacheprovider", str(tests_), *extra_args,
    ]
    environment_ = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result_ = subprocess.run(command_, cwd=tmp_path, env=environment_, capture_output=True,
                             text=True, check=False)

    assert result_.returncode == 0, result_.stdout + result_.stderr
    assert expected_summary in result_.stdout.splitlines()[-1]
