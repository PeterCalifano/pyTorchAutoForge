"""Convert NumPy arrays, PyTorch tensors and dataset metadata between formats."""

import yaml, sys, os, json
from torch import Tensor, from_numpy
import numpy as np
from numpy.typing import NDArray
import torch
from typing import Any, Literal, TypeAlias
from pathlib import Path
import numbers

# %% Types
ArrayOrTensor: TypeAlias = np.ndarray | Tensor
dtype_: TypeAlias = np.dtype | torch.dtype | Literal["source"]
numpy_types : TypeAlias = np.floating | np.integer | np.bool_

# %% Interfaces between numpy and torch tensors

def Rgb_to_grayscale(x: torch.Tensor) -> torch.Tensor:
    """Return one grayscale channel per image as a BCHW tensor.

    Args:
        x: A grayscale image, CHW image or BCHW batch. RGB uses the Rec. 601
            weights. Other multiple-channel inputs use a channel mean.

    Returns:
        The grayscale image with an explicit batch and channel axis.
    """
    # Add only the missing axes. Quantiles and gradients require floating-point values.
    if x.ndim not in (2, 3, 4):
        raise ValueError(f"Expected HW, CHW or BCHW, got {tuple(x.shape)}.")
    images_ = x if x.is_floating_point() else x.float()
    if x.ndim == 2:
        return images_[None, None]
    if x.ndim == 3:
        images_ = images_[None]
    if images_.shape[1] == 1:
        return images_
    if images_.shape[1] == 3:
        return 0.299 * images_[:, :1] + 0.587 * images_[:, 1:2] + 0.114 * images_[:, 2:3]
    return images_.mean(dim=1, keepdim=True)


def Divide_targets_by_scale(targets: Tensor, scale: Tensor) -> Tensor:
    """Divide targets by the same scale in training and evaluation.

    Args:
        targets: Labels in the source units.
        scale: Scalar or per-output divisors broadcastable to the target shape.

    Returns:
        Labels in model units. Floating labels retain their precision. Integer
        labels become floating-point values under true division.

    Raises:
        ValueError: Broadcasting the divisors would add targets.
    """
    # NumPy supplies float64 vectors even for float32 labels. Preserve the dtype
    # expected by the loss while computing the quotient at the higher precision.
    scaled_ = targets / scale.to(targets.device)
    if scaled_.shape != targets.shape:
        raise ValueError("target_scale must preserve the target shape.")
    return scaled_.to(targets.dtype) if targets.is_floating_point() else scaled_


def torch_to_numpy(
    tensor: Tensor | NDArray[numpy_types], dtype: dtype_ = "source"
) -> NDArray[numpy_types]:
    """Convert a tensor or array to a NumPy array on the CPU.

    Args:
        tensor: Tensor to detach or NumPy array to reuse.
        dtype: NumPy output dtype, or "source" to keep the input precision.

    Returns:
        An array that may share CPU storage with the input. NumPy has no native
        bfloat16 dtype, so bfloat16 values are represented exactly as float32.

    Raises:
        ValueError: The input is neither a tensor nor a NumPy array.
        TypeError: A Torch dtype was supplied instead of a NumPy dtype.
    """
    # Convert only the unsupported dtype before crossing the NumPy boundary.
    if isinstance(tensor, Tensor):
        cpu_ = tensor.detach().cpu()
        array_ = (cpu_.float() if cpu_.dtype == torch.bfloat16 else cpu_).numpy()
    elif isinstance(tensor, np.ndarray):
        array_ = tensor
    else:
        raise ValueError("Input must be a torch.Tensor or np.ndarray")

    # Preserve the input precision unless a NumPy conversion was requested.
    if dtype == "source":
        return array_
    if isinstance(dtype, torch.dtype):
        raise TypeError("Pass a NumPy dtype to torch_to_numpy.")
    return array_.astype(dtype)


def numpy_to_torch(array: Tensor | NDArray[numpy_types], dtype: dtype_ = "source") -> Tensor:

    if isinstance(array, np.ndarray):
        # Convert numpy array to torch tensor
        tensor = from_numpy(array)
        if dtype == "source":
            return tensor
        return tensor.to(dtype)
    
    elif isinstance(array, Tensor):
        # Return the tensor itself
        if dtype == "source":
            return array
        return array.to(dtype)
    else:
        raise ValueError("Input must be a torch.Tensor or np.ndarray")

# %% Conversion functions from json/yml to hdf5 and vice versa
def json_yml_to_hdf5(input_filepath: str, output_hdf5_filepath: str):
    """
    Convert a JSON or YAML file to an HDF5 file. 
    Each key from the config file becomes a dataset in the HDF5 file.

    Parameters:
        input_filepath (str): Path to the JSON or YAML file.
        output_hdf5_filepath (str): Path where the HDF5 file will be saved.
    """

    import h5py

    # Load data from JSON or YAML file.
    parsed_data_dict = load_json_yml(input_filepath)

    # Open the HDF5 file for writing.
    with h5py.File(output_hdf5_filepath, 'w') as hdf5_file:

        # For every key, create a dataset.
        for key, value in parsed_data_dict.items():
            # If the value is a list of numbers, convert it to a NumPy array.
            if isinstance(value, list) and all(isinstance(i, (int, float)) for i in value):
                data = np.array(value)
            else:
                data = value
                
            # Write dataset
            hdf5_file.create_dataset(key, data=data)

def load_json_yml(filepath : str) -> Any:
    """
    Load a data file from a JSON or YAML file.
    
    Parameters:
        filepath (str): The path to the JSON or YAML file.
        
    Returns:
        dict: The configuration data.
    """
    # Check file exists
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Input file {filepath} not found.")

    ext = os.path.splitext(filepath)[1].lower()

    with open(filepath, 'r') as f:
        if ext == '.json':
            return json.load(f)
        
        elif ext in ('.yaml', '.yml'):
            return yaml.safe_load(f)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")
        
def hdf5_to_json_yml(input_hdf5_filepath: str, output_filepath: str):
    """
    Convert an HDF5 file (with each key stored as a dataset in the root)
    into a single JSON or YAML file.

    Parameters:
        input_hdf5_filepath (str): Path to the HDF5 file.
        output_filepath (str): Path where the output file will be saved.  
                               Format (JSON or YAML) is determined by the extension.
    """
    import h5py

    data_to_parse = {}

    # Open the HDF5 file for reading.
    with h5py.File(input_hdf5_filepath, 'r') as hdf5_file:

        for key in hdf5_file.keys():
            data = hdf5_file[key][()]
            # If the data is stored as a numpy array, convert to list (or scalar if single value).
            if isinstance(data, np.ndarray):
                if data.ndim == 0:
                    data = data.item()
                else:
                    data = data.tolist()

            elif hasattr(data, 'tolist'):
                data = data.tolist()

            data_to_parse[key] = data

    # Determine the output format from the file extension.
    if output_filepath.lower().endswith('.json'):

        # To json format
        with open(output_filepath, 'w') as f:
            json.dump(data_to_parse, f, indent=4)

    elif output_filepath.lower().endswith(('.yaml', '.yml')):

        # To yaml format
        with open(output_filepath, 'w') as f:
            yaml.dump(data_to_parse, f)
    else:
        raise ValueError(
            "Output file must have a .json, .yaml, or .yml extension.")

def merge_json_yml_to_hdf5(input_filepaths: tuple[str, ...], output_hdf5_filepath : str):
    """
    Merge multiple JSON or YAML configuration files into a single HDF5 file.
    For each key found in any input file, the HDF5 file will include a dataset
    containing a list of values gathered from the input files. If a key is missing in
    a file, None will be used as a placeholder.
    
    Parameters:
        input_filepaths (list[str]): List of paths to JSON or YAML files.
        output_hdf5_filepath (str): Path where the output HDF5 file will be saved.
    """
    import h5py

    # Compute the union of keys from all input files.
    all_keys = set()
    parsed_file_list = []

    for filepath in input_filepaths:

        parsed_file = load_json_yml(filepath)
        parsed_file_list.append(parsed_file)
        all_keys.update(parsed_file.keys())

    # Initialize a dictionary to hold merged data.
    merged_data : dict[str, Any] = {key: [] for key in all_keys}

    # For each file, append the value for each key (or None if key not found).
    for parsed_file in parsed_file_list:

        for key in all_keys:
            merged_data[key].append(parsed_file.get(key, None))

    # Write merged data to the HDF5 file.
    with h5py.File(output_hdf5_filepath, 'w') as hdf5_file:
        for key, value_list in merged_data.items():
            try:
                # Try converting to a numpy array (works well if data is homogeneous).
                data_array = np.array(value_list)
                hdf5_file.create_dataset(key, data=data_array)
            
            except Exception:
                # Fallback: store as a JSON string in case of heterogeneous data.
                json_string = json.dumps(value_list)
                dtype = h5py.string_dtype(encoding='utf-8')
                hdf5_file.create_dataset(key, data=json_string, dtype=dtype)

# %% Json to/from numpy
class json2numpy():
    """
    Custom JSON decoder for NumPy data types.
    """

    def __call__(self, object: str | Path | dict[str, Any] | list[Any]) -> dict[str, Any]:
        """Convert JSON lists of numbers to NumPy arrays.

        Args:
            object: JSON text, a .json file path, or a parsed dictionary or list.

        Returns:
            Converted dictionary. Other JSON values are wrapped under the data key.

        Raises:
            FileNotFoundError: If the .json file does not exist.
            ValueError: If the JSON is invalid or a Path has a different suffix.
        """
        # Treat other strings as JSON text so decimal points stay part of the value.
        if isinstance(object, str) and not object.endswith(".json"):
            parsed_ = json.loads(object)
        elif isinstance(object, (str, Path)):
            if isinstance(object, Path) and object.suffix != ".json":
                raise ValueError("Provide JSON text or a .json file path.")
            with open(object) as file_:
                parsed_ = json.load(file_)
        else:
            parsed_ = object

        # Preserve the dictionary return format for top-level values.
        result_ = json2numpy.json_to_numpy_(obj=parsed_)
        return result_ if isinstance(result_, dict) else {"data": result_}

    @classmethod
    def json_to_numpy_(cls, obj):
        """
        Recursively convert any list of numbers (or nested lists of numbers
        of uniform shape) into a NumPy array.  Leave strings, dicts, mixed
        lists, etc. alone.
        """
        # Determine if data is a dict, recursively convert
        if isinstance(obj, dict):
            return {k: json2numpy.json_to_numpy_(v) for k, v in obj.items()}

        # Determine if data is list
        if isinstance(obj, list):
            converted_ = [json2numpy.json_to_numpy_(el) for el in obj]

            # Determine if list of scalars
            if all(isinstance(el, numbers.Number) for el in converted_):
                return np.array(converted_)

            # Determine if a list of equally‐shaped arrays
            if all(isinstance(el, np.ndarray) for el in converted_):
                shapes = {el.shape for el in converted_}

                if len(shapes) == 1:
                    # Stack them into a matrix if they all have the same shape
                    return np.stack(converted_)

            # Fallback case, leave them as list of inhomogeneous arrays
            return converted_

        # Default case, leave the object as is
        return obj


# %% Manual testing for development
if __name__ == '__main__':
    import h5py

    output_filename = "merged_labels"
    
    # Get files in folder_path
    folder_path = "/home/peterc/devDir/projects-DART/operative/operative-develop/dataset_gen/output/Dataset_ABRAM_6547698b4de39d19e9b7d8a561c9b94d/labels"

    output_filename = os.path.join(folder_path, output_filename)
    input_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith(('.json', '.yaml', '.yml'))]

    # Merge multiple configuration files into one HDF5 file.
    merge_json_yml_to_hdf5(input_files, output_filename + ".hdf5")

    # Try to load the merged file
    with h5py.File(output_filename + ".hdf5", 'r') as hdf5_file:
        for key in hdf5_file.keys():
            print(f"{key}: {hdf5_file[key][()]}")
