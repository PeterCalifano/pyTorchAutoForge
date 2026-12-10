import json
from pathlib import Path

import numpy as np
import torch
import pytest
from pyTorchAutoForge.evaluation.ModelProfiler import ModelProfilerHelper

# Dummy model for testing purposes
class DummyModel(torch.nn.Module):
    def forward(self, x):
        return x

@pytest.fixture
def dummy_model():
    return DummyModel()

def test_profiler_with_shape(dummy_model, capsys):
    # Test using an input shape provided as a list.
    profiler = ModelProfilerHelper(dummy_model, (2, 3))
    prof = profiler.run_prof()
    # Capture printed profiling table output.
    captured = capsys.readouterr().out.lower()
    # Verify that output includes an indication of CPU timing.
    assert "cpu" in captured
    assert profiler.last_prof is not None

def test_profiler_with_tensor(dummy_model):
    # Test using an actual tensor sample for input.
    sample = torch.randn(2, 3)
    profiler = ModelProfilerHelper(dummy_model, sample)
    prof = profiler.run_prof()
    assert profiler.last_prof is not None

def test_profiler_with_numpy(dummy_model):
    # Test using a numpy array as an input sample.
    input_array = np.random.randn(2, 3)
    profiler = ModelProfilerHelper(dummy_model, input_array)
    # This should convert the numpy array to a torch tensor and run inference.
    prof = profiler.run_prof()
    assert profiler.last_prof is not None

def test_invalid_input(dummy_model):
    # Test that providing an invalid type for input_sample raises a TypeError.
    with pytest.raises(TypeError):
        ModelProfilerHelper(dummy_model, {"invalid": "input"})

def test_export_trace(tmp_path: Path, dummy_model: DummyModel) -> None:
    trace_path_ = tmp_path / "trace.json"
    profiler_ = ModelProfilerHelper(
        dummy_model, torch.ones(2, 3), device="cpu",
        activities=(torch.profiler.ProfilerActivity.CPU,), output_prof_filename=str(trace_path_),
    )
    profiler_.run_prof()

    # Read the trace and check that it contains the profiled forward pass.
    assert trace_path_.is_file()
    trace_ = json.loads(trace_path_.read_text(encoding="utf-8"))
    assert any(event_.get("name") == "model_inference" for event_ in trace_["traceEvents"])


def test_profiler_with_numpy_dump_trace(dummy_model):
    # Test using a numpy array as an input sample.
    input_array = np.random.randn(2, 3)
    outfile = "trace_dump.json"
    profiler = ModelProfilerHelper(dummy_model, input_array, output_prof_filename=outfile)
    # This should convert the numpy array to a torch tensor and run inference.
    
    prof = profiler.run_prof()
    assert profiler.last_prof is not None

    import os
    assert os.path.exists(outfile)
    # Clean up
    os.remove(outfile)



def test_run_prof_records_configured_shapes_on_indexed_cpu() -> None:
    # Use an indexed device to exercise table sorting without CUDA.
    profiler_ = ModelProfilerHelper(
        torch.nn.Linear(3, 2, bias=True), torch.ones(2, 3), device="cpu:0",
        activities=(torch.profiler.ProfilerActivity.CPU,), record_shapes=True,
    )
    result_ = profiler_.run_prof()

    # Verify the profiled operation received the sample, weight, and bias shapes.
    linear_ = next(
        event_ for event_ in result_.key_averages(group_by_input_shape=True)
        if event_.key == "aten::linear"
    )
    assert linear_.input_shapes == [[2, 3], [2, 3], [2]]


if __name__ == '__main__':
    import sys, pytest
    sys.exit(pytest.main([__file__]))
