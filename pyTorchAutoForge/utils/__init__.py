"""Device selection, conversions between tensors and arrays, timing and other helpers."""

from typing import TYPE_CHECKING

from pyTorchAutoForge._lazy_exports import Install_lazy_exports

# Show the real types to editors and type checkers, without importing the modules at run time.
if TYPE_CHECKING:
    from .utils import (
        AddZerosPadding,
        GetSamplesFromDataset,
        getNumOfTrainParams,
        GetDevice,
        ComputeModelParamsStorageSize,
        Align_batch_dim,
    )
    from .LossLandscapeVisualizer import Plot2DlossLandscape
    from .DeviceManager import GetDeviceMulti
    from .conversion_utils import (
        Rgb_to_grayscale,
        json2numpy,
        numpy_to_torch,
        torch_to_numpy,
    )
    from .timing_utils import timeit_averaged, timeit_averaged_
    from .argument_parsers import PTAF_training_parser
    from .context_management import _timeout_handler, TimeoutException

# Keep this a literal list: the top-level package parses it to build its lazy exports.
__all__ = [
    "Rgb_to_grayscale",
    'GetDevice',  
    'GetDeviceMulti', 
    'Align_batch_dim', 
    'Plot2DlossLandscape', 
    'ComputeModelParamsStorageSize',
    'AddZerosPadding', 
    'GetSamplesFromDataset', 
    'getNumOfTrainParams', 
    'torch_to_numpy', 
    'numpy_to_torch', 
    'timeit_averaged', 
    'timeit_averaged_',
    'PTAF_training_parser',
    '_timeout_handler', 
    'TimeoutException',
    'json2numpy'
    ]

# Say which module defines each public name, so that using one name loads only that module.
Install_lazy_exports(__name__, {
    "Rgb_to_grayscale": ".conversion_utils",
    "AddZerosPadding": ".utils",
    "GetSamplesFromDataset": ".utils",
    "getNumOfTrainParams": ".utils",
    "GetDevice": ".utils",
    "ComputeModelParamsStorageSize": ".utils",
    "Align_batch_dim": ".utils",
    "Plot2DlossLandscape": ".LossLandscapeVisualizer",
    "GetDeviceMulti": ".DeviceManager",
    "torch_to_numpy": ".conversion_utils",
    "numpy_to_torch": ".conversion_utils",
    "json2numpy": ".conversion_utils",
    "timeit_averaged": ".timing_utils",
    "timeit_averaged_": ".timing_utils",
    "PTAF_training_parser": ".argument_parsers",
    "_timeout_handler": ".context_management",
    "TimeoutException": ".context_management",
})
