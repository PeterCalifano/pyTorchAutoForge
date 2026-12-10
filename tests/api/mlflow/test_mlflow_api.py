import os
import subprocess
from unittest.mock import Mock

import pytest

from pyTorchAutoForge.api import StartMLflowUI


def test_start_mlflow_ui_returns_the_child_process(monkeypatch: pytest.MonkeyPatch) -> None:
    # Intercept both launch paths so a regression cannot start a server.
    process_ = object()
    popen_ = Mock(return_value=process_)
    monkeypatch.setattr(subprocess, "Popen", popen_)
    monkeypatch.setattr(os, "system", Mock(side_effect=AssertionError("Unexpected shell command")))

    assert StartMLflowUI(port=8765) is process_
    popen_.assert_called_once_with(["mlflow", "ui", "--port", "8765"])
