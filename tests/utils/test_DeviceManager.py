import os
import subprocess
import sys

import pytest
import test
from pyTorchAutoForge.utils.DeviceManager import GetDeviceMulti, GetCudaAvailability

#def test_GetDevice_():
#    # TODO
#    # Test the GetDevice function
#    assert GetDeviceMulti() == "cuda:0" or GetDeviceMulti(
#    ) == "cpu" or GetDeviceMulti() == "mps"
#
#    print("GetDevice() test passed. Selected device: ", GetDeviceMulti())

def test_GetCudaAvailability(): 

    GetCudaAvailability()

@pytest.mark.parametrize("readthedocs", [False, True])
def test_get_device_multi_honors_device_override_in_cpu_fallbacks(readthedocs: bool) -> None:
    # Load each fallback in a fresh process to avoid changing other imports.
    code_ = """
import os
import sys
sys.modules["pynvml"] = None

import torch
from pyTorchAutoForge.utils import GetDeviceMulti

requested = torch.device("cpu:0")
assert GetDeviceMulti(selection_override=requested, expected_max_vram_gb=2.5) == requested
if os.environ["READTHEDOCS"] == "True":
    assert GetDeviceMulti(selection_override="mps") == "cpu"
"""
    environment_ = {**os.environ, "READTHEDOCS": "True" if readthedocs else "False"}
    result_ = subprocess.run(
        [sys.executable, "-c", code_], capture_output=True, text=True, timeout=30, check=False,
        env=environment_,
    )
    assert result_.returncode == 0, result_.stderr


if __name__ == "__main__":
    import sys
    import os

    #test_GetDevice_()
    test_GetCudaAvailability()
