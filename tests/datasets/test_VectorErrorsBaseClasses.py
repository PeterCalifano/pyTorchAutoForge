import pytest
import numpy as np
import torch

from pyTorchAutoForge.datasets.LabelsClasses import PTAF_Datakey
from pyTorchAutoForge.datasets.vector_error_models.VectorErrorsBaseClasses import (
    Vector1dErrorModel,
    Vector1dErrorStackModel,
    Vector1dAugmentationConfig,
    Vector1dAugmentationHelper,
    DistributionType,
    GaussianParams,
    PoissonParams,
    UniformParams,
    NegExponentialParams,
)


def _gaussian_model(**kwargs: object) -> Vector1dErrorModel:
    return Vector1dErrorModel(
        variable_name="x",
        shape=(1,),
        error_type=DistributionType.GAUSSIAN,
        parameters=GaussianParams(mean=0.0, std=1.0),
        **kwargs,
    )


def _uniform_model(low: float, high: float, **kwargs: object) -> Vector1dErrorModel:
    return Vector1dErrorModel(
        variable_name="x",
        shape=(1,),
        error_type=DistributionType.UNIFORM,
        parameters=UniformParams(low=low, high=high),
        **kwargs,
    )


def test_stack_keys_unknown_datakey_raises() -> None:
    model = _gaussian_model()
    with pytest.raises(ValueError):
        Vector1dErrorStackModel(keys=("not_a_key",), error_models=(model,))


def test_key_size_match_allows() -> None:
    model = _gaussian_model()
    stack = Vector1dErrorStackModel(
        keys=(PTAF_Datakey.BBOX_XYWH,),
        error_models=(model,),
        key_sizes=(4,),
    )
    values = torch.zeros(4)
    assert stack.apply(values).shape == values.shape


def test_key_size_mismatch_raises() -> None:
    model = _gaussian_model()
    with pytest.raises(ValueError):
        Vector1dErrorStackModel(
            keys=(PTAF_Datakey.BBOX_XYWH,),
            error_models=(model,),
            key_sizes=(3,),
        )


def test_key_size_required_for_unknown() -> None:
    model = _gaussian_model()
    with pytest.raises(ValueError):
        Vector1dErrorStackModel(keys=(PTAF_Datakey.IMAGE,), error_models=(model,))

    stack = Vector1dErrorStackModel(
        keys=(PTAF_Datakey.IMAGE,),
        error_models=(model,),
        key_sizes=(8,),
    )
    values = torch.zeros(8)
    assert stack.apply(values).shape == values.shape


def test_global_indices_validation() -> None:
    model_ok = _gaussian_model(target_indices=(0, 1, 2, 3))
    stack = Vector1dErrorStackModel(
        keys=(PTAF_Datakey.BBOX_XYWH,), error_models=(model_ok,)
    )
    values = torch.zeros(4)
    assert stack.apply(values).shape == values.shape

    model_too_many = _gaussian_model(target_indices=(0, 1, 2, 3, 4))
    with pytest.raises(ValueError):
        Vector1dErrorStackModel(
            keys=(PTAF_Datakey.BBOX_XYWH,), error_models=(model_too_many,)
        )

    model_oob = _gaussian_model(target_indices=(4,))
    with pytest.raises(ValueError):
        Vector1dErrorStackModel(
            keys=(PTAF_Datakey.BBOX_XYWH,), error_models=(model_oob,)
        )

    model_negative = _gaussian_model(target_indices=(-1,))
    with pytest.raises(ValueError):
        Vector1dErrorStackModel(
            keys=(PTAF_Datakey.BBOX_XYWH,), error_models=(model_negative,)
        )


def test_local_indices_exceed_target_size_raises() -> None:
    model = _gaussian_model(
        target_keys=(PTAF_Datakey.BBOX_XYWH,),
        target_indices=(0, 1, 2, 3, 4),
    )
    with pytest.raises(ValueError):
        Vector1dErrorStackModel(
            keys=(PTAF_Datakey.BBOX_XYWH, PTAF_Datakey.RANGE_TO_COM),
            error_models=(model,),
        )


def test_local_indices_mapping() -> None:
    model = _uniform_model(
        low=1.0,
        high=1.0,
        target_keys=(PTAF_Datakey.BBOX_XYWH,),
        target_indices=(1, 3),
    )
    stack = Vector1dErrorStackModel(
        keys=(PTAF_Datakey.BBOX_XYWH, PTAF_Datakey.RANGE_TO_COM),
        error_models=(model,),
    )
    values = torch.zeros(5)
    out, err = stack.apply(values, return_error=True)

    expected = torch.zeros(5)
    expected[1] = 1.0
    expected[3] = 1.0

    assert torch.allclose(err, expected)
    assert torch.allclose(out, expected)


def test_target_keys_full_slice() -> None:
    model = _uniform_model(
        low=2.0,
        high=2.0,
        target_keys=(PTAF_Datakey.RANGE_TO_COM,),
    )
    stack = Vector1dErrorStackModel(
        keys=(PTAF_Datakey.BBOX_XYWH, PTAF_Datakey.RANGE_TO_COM),
        error_models=(model,),
    )
    values = torch.zeros(5)
    out = stack.apply(values)

    assert torch.allclose(out[:4], torch.zeros(4))
    assert out[4].item() == 2.0


def test_return_error_shapes() -> None:
    model = _uniform_model(low=1.0, high=1.0)
    stack = Vector1dErrorStackModel(
        keys=(PTAF_Datakey.BBOX_XYWH,), error_models=(model,)
    )
    values = torch.zeros((2, 4))
    out, err = stack.apply(values, return_error=True)

    assert out.shape == values.shape
    assert err.shape == values.shape


def test_vector_augmentation_helper_torch_return_error() -> None:
    """Preserve both the original values and the last error after changing the outputs."""
    bias_ = _uniform_model(low=1.5, high=1.5, target_keys=(PTAF_Datakey.RANGE_TO_COM,))
    helper_ = Vector1dAugmentationHelper(Vector1dAugmentationConfig(
        keys=(PTAF_Datakey.BBOX_XYWH, PTAF_Datakey.RANGE_TO_COM),
        error_models=(bias_,), return_error=True,
    ))

    # Apply a fixed range error and leave the four bounding box entries alone.
    values_ = torch.tensor([[2., 3., 4., 5., 6.]])
    out_, error_ = helper_(values_)
    torch.testing.assert_close(out_, torch.tensor([[2., 3., 4., 5., 7.5]]))
    torch.testing.assert_close(error_, torch.tensor([[0., 0., 0., 0., 1.5]]))

    # A caller can reuse its buffers without changing the audit of the previous call.
    out_.zero_()
    error_.zero_()
    torch.testing.assert_close(values_, torch.tensor([[2., 3., 4., 5., 6.]]))
    torch.testing.assert_close(helper_.get_last_error(), torch.tensor([[0., 0., 0., 0., 1.5]]))
    torch.testing.assert_close(helper_(values_, return_error=False), torch.tensor([[2., 3., 4., 5., 7.5]]))


def test_vector_augmentation_helper_numpy_roundtrip() -> None:
    model = _uniform_model(
        low=2.0,
        high=2.0,
        target_keys=(PTAF_Datakey.BBOX_XYWH,),
        target_indices=(0, 2),
    )
    helper = Vector1dAugmentationHelper(
        Vector1dAugmentationConfig(
            keys=(PTAF_Datakey.BBOX_XYWH,),
            error_models=(model,),
        )
    )
    values = np.zeros((3, 4), dtype=np.float32)

    out = helper(values)

    assert isinstance(out, np.ndarray)
    expected = np.zeros_like(values)
    expected[:, 0] = 2.0
    expected[:, 2] = 2.0
    assert np.allclose(out, expected)
    assert helper.get_last_error() is not None
    assert torch.allclose(helper.get_last_error(), torch.from_numpy(expected))


def test_vector_augmentation_config_rejects_negative_target_index() -> None:
    with pytest.raises(ValueError):
        Vector1dAugmentationConfig(
            keys=(PTAF_Datakey.BBOX_XYWH,),
            target_input_index=-1,
        )


def test_param_validation_gaussian_std_negative() -> None:
    with pytest.raises(ValueError):
        Vector1dErrorModel(
            variable_name="x",
            shape=(1,),
            error_type=DistributionType.GAUSSIAN,
            parameters=GaussianParams(mean=0.0, std=-1.0),
        )


def test_param_validation_poisson_rate_negative() -> None:
    with pytest.raises(ValueError):
        Vector1dErrorModel(
            variable_name="x",
            shape=(1,),
            error_type=DistributionType.POISSON,
            parameters=PoissonParams(rate=-1.0),
        )


def test_param_validation_exponential_rate_zero() -> None:
    with pytest.raises(ValueError):
        Vector1dErrorModel(
            variable_name="x",
            shape=(1,),
            error_type=DistributionType.NEG_EXPONENTIAL,
            parameters=NegExponentialParams(rate=0.0),
        )


def test_param_validation_uniform_low_gt_high() -> None:
    with pytest.raises(ValueError):
        Vector1dErrorModel(
            variable_name="x",
            shape=(1,),
            error_type=DistributionType.UNIFORM,
            parameters=UniformParams(low=2.0, high=1.0),
        )
