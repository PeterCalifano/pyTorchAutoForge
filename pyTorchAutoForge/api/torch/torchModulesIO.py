"""
    Module containing a set of basic functions to load and save objects inheriting nn.Module (models and datasets).
"""

import os
import pathlib
import sys
from enum import Enum
from zipfile import BadZipFile

import torch
from torch.utils.data import Dataset

from pyTorchAutoForge.utils.utils import AddZerosPadding


class AutoForgeModuleSaveMode(Enum):
    """   
    Enumeration for AutoForge Module Save Modes.

    This enum defines the various methods available for saving modules,
    including approaches that use tracing and state dictionary management.

    Attributes:
        traced_dynamo (str): Save the module using the traced dynamo approach.
        scripted_torchscript (str): Save the module using the traced TorchScript method.
        model_state_dict (str): Save the module's state dictionary.
        model_arch_state (str): Save the model's architecture state.
    """
    TRACED_DINAMO = "traced_dynamo"
    SCRIPTED_TORCHSCRIPT = "scripted_torchscript"
    MODEL_STATE_DICT = "model_state_dict"
    MODEL_ARCH_STATE = "model_arch_state"


def SaveModel(model: torch.nn.Module,
              model_filename: str | pathlib.Path,
              save_mode: AutoForgeModuleSaveMode | str = AutoForgeModuleSaveMode.MODEL_ARCH_STATE,
              example_input: torch.Tensor | None = None, 
              target_device: str | torch.device = 'cpu',
              model_base_name: str | None = None) -> None:
    """Save a whole model, its weights, or a traced model.

    Args:
        model: Model to save.
        model_filename: Output path. Its suffix is replaced according to the save mode.
        save_mode: Save-mode enum member or its string value.
        example_input: Sample tensor with the shape expected by the model. Required for tracing.
        target_device: Device on which to trace the model.
        model_base_name: Optional base name retained for compatibility.

    Raises:
        ValueError: If the mode is unknown or a trace mode has no example input.
    """
    # Validate the mode and its required input before creating files.
    mode_ = AutoForgeModuleSaveMode(save_mode)
    traced_ = mode_ in (
        AutoForgeModuleSaveMode.TRACED_DINAMO, AutoForgeModuleSaveMode.SCRIPTED_TORCHSCRIPT,
    )
    if traced_ and example_input is None:
        raise ValueError(f"{mode_.value} requires example_input.")

    # Apply the format and device suffixes to the filename in the requested directory.
    model_path_ = pathlib.Path(model_filename)
    stem_ = model_path_.stem
    device_ = torch.device(target_device)
    if traced_:
        device_suffix_ = "_" + str(device_).replace(":", "")
        filename_ = stem_.replace(device_suffix_, "") + device_suffix_ + ".pt"
    elif mode_ == AutoForgeModuleSaveMode.MODEL_STATE_DICT:
        filename_ = stem_ + "_statedict.pth"
    else:
        filename_ = stem_ + ".pth"
    model_path_ = model_path_.with_name(filename_)

    # A bare filename already has the current directory available.
    if model_path_.parent != pathlib.Path("."):
        model_path_.parent.mkdir(parents=True, exist_ok=True)

    # Save the selected format with the model in evaluation mode.
    model.eval()
    if traced_ and example_input is not None:
        sample_ = example_input.detach().to(device_)
        if mode_ == AutoForgeModuleSaveMode.TRACED_DINAMO:
            exported_program_ = torch.export.export(model.to(device_), (sample_,))
            torch.export.save(exported_program_, model_path_)
        else:
            traced_model_ = torch.jit.trace(model.to(device_), sample_)
            torch.jit.save(traced_model_, model_path_)
        print(f"Saving {mode_.value} torch model as file:", model_path_)
    elif mode_ == AutoForgeModuleSaveMode.MODEL_STATE_DICT:
        print("Saving state dict of torch model as file:", model_path_)
        torch.save(model.state_dict(), model_path_)
    else:
        print("Saving torch model as file:", model_path_)
        torch.save(model, model_path_)


# %% Function to load model state into empty model- 04-05-2024, updated 11-06-2024
def LoadModel(model: torch.nn.Module | None, 
              model_filename: str | os.PathLike[str],
              load_as_traced: bool = False, 
              load_strict : bool = False) -> torch.nn.Module:
    """Load a saved model or restore weights into a supplied model.

    Args:
        model: Model that receives the weights, or None to load a complete model.
        model_filename: Checkpoint path, with an optional .pt or .pth suffix.
        load_as_traced: Load a TorchScript or torch.export model.
        load_strict: Require matching keys when restoring weights.

    Returns:
        Module ready for inference. Dynamo exports load as inference-only modules.
        Their ``.train()`` and ``.eval()`` methods raise ``NotImplementedError``.

    Raises:
        FileNotFoundError: If the checkpoint path does not exist.
        RuntimeError: If the model or strict weight loading fails.
        ValueError: If the checkpoint does not contain a recognized model or weights.
    """
    # Append the implied suffix to paths without a recognized extension.
    model_filepath_ = os.fspath(model_filename)
    _, extension_ = os.path.splitext(model_filepath_)
    if extension_ not in (".pt", ".pth"):
        model_filepath_ += ".pt" if load_as_traced else ".pth"

    if not os.path.isfile(model_filepath_):
        raise FileNotFoundError('No file found at:', model_filepath_)

    if load_as_traced:
        print('Loading traced model from filename: ', model_filepath_)

        if model is not None:
            print('\033[38;5;208mload_as_traced is specified as true, but model has been provided. Model will be overwritten by checkpoint load.\033[0m')

        # Try both trace formats because SaveModel gives them the same suffix.
        try:
            model = torch.jit.load(model_filepath_)
        except RuntimeError as trace_error_:
            try:
                # Use the inference graph as exported, since it cannot switch to eval mode.
                exported_model_: torch.nn.Module = torch.export.load(model_filepath_).module()
            except (BadZipFile, KeyError) as export_error_:
                raise trace_error_ from export_error_
            return exported_model_

        if model is None:
            raise ValueError('Model loaded from file failed: found to be None.')
        
        print('Traced model correctly loaded.')

        return model.eval()
    
    else:
        print(f'Loading model, load_strict={load_strict}, from file: {model_filepath_}')

        if model is not None:
            print("Selected mode: 'state dict only'.")
            loaded_model_ = torch.load(model_filepath_, map_location="cpu", weights_only=False)

            # Handle different input formats (state dict only, model with state dict)
            if hasattr(loaded_model_, "state_dict"):
                loaded_state = loaded_model_.state_dict()

            elif isinstance(loaded_model_, dict):
                # If dict, check for state_dict or model_state_dict keys
                if "state_dict" in loaded_model_:
                    loaded_state = loaded_model_["state_dict"]
                elif "model_state_dict" in loaded_model_:
                    loaded_state = loaded_model_["model_state_dict"]
                else:
                    # If loaded_model_ is actually a state dict itself
                    loaded_state = loaded_model_
            else:
                raise ValueError("Unrecognized checkpoint format")
            
            # Inject state dict into model
            incompatible_keys = model.load_state_dict(loaded_state, strict=load_strict)

            if incompatible_keys.missing_keys or incompatible_keys.unexpected_keys:
                if incompatible_keys.missing_keys:
                    print(f'\033[38;5;208mWarning: Missing keys in state_dict: {incompatible_keys.missing_keys}\033[0m')
                if incompatible_keys.unexpected_keys:
                    print(f'\033[38;5;214mWarning: Unexpected keys in state_dict: {incompatible_keys.unexpected_keys}\033[0m')

                # Wait for user input to continue
                usr_input = input('Do you want to continue anyway? (Y/n): ')

                while usr_input.lower() not in ['y', 'n', 'no', 'yes']:
                    usr_input = input('Please enter Y or n: ').lower()

                if usr_input == 'n' or usr_input == 'no':
                    print('Termination input received. Exiting program...')
                    sys.exit(0)
                elif usr_input == 'Y' or usr_input == 'yes':
                    print('Continuation input received. Going on with program execution...')
                
        else:
            print("Selected mode: 'model with state dict'.")
            model = torch.load(model_filepath_,
                               map_location='cpu', 
                               weights_only=False)
            
        if model is None:
            raise ValueError('Model loaded failed: found to be None.')
        print('Model correctly loaded.')
        return model.eval()

# %% Function to save Dataset object - 01-06-2024
def SaveDataset(datasetObj: Dataset, datasetFilePath: str = '', datasetName: str = 'dataset') -> None:

    try:
        if not (os.path.isdir(datasetFilePath)):
            os.makedirs(datasetFilePath)
        torch.save(datasetObj, os.path.join(
            datasetFilePath, datasetName + ".pt"))
    except Exception as exception:
        print('Failed to save dataset object with error: ', exception)

# %% Function to load Dataset object - 01-06-2024
def LoadDataset(datasetFilePath: str, datasetName: str = 'dataset') -> Dataset:
    return torch.load(os.path.join(datasetFilePath, datasetName + ".pt"))


# %% Auxiliary functions

def ValidateDictLoading(model: torch.nn.Module | torch.nn.ModuleDict | torch.nn.ModuleList,
                        model_name: str, 
                        filepath: str):

    # Load the saved state dict (just to compare)
    checkpoint = torch.load(os.path.join(filepath, model_name +'.pth'))
    saved_state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

    # Get the current state dict from the model
    current_state_dict = model.state_dict()

    # Check if the model's parameters match the saved parameters
    for param_name in current_state_dict:
        if not torch.equal(current_state_dict[param_name], saved_state_dict[param_name]):
            raise ValueError(f"Mismatch found in parameter: {param_name}")

    else:
        print("All model parameters are correctly loaded.")
