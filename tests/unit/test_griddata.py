import numpy as np
import pytest

from pyconvert.utils.grid_data import GridData, TransformGrid


def test_transform_grid_identity_mapping():
    data = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    src = GridData(
        data=data,
        voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        voxel_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )

    transformer = TransformGrid(
        output_volume_size=np.array([2, 2, 2]),
        output_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        output_voxel_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )

    out = transformer(src)

    assert out.data.shape == (2, 2, 2)
    assert np.allclose(out.data, data)


def test_transform_grid_out_of_bounds_uses_default_value():
    src = GridData(
        data=np.ones((2, 2, 2), dtype=np.float32),
        voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        voxel_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )

    transformer = TransformGrid(
        output_volume_size=np.array([2, 2, 2]),
        output_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        output_voxel_origin=np.array([10.0, 10.0, 10.0], dtype=np.float64),
        default_pixel_value=-42.0,
    )

    out = transformer(src)

    assert np.all(out.data == -42.0)


def test_transform_grid_fraction_scaling():
    src = GridData(
        data=np.full((2, 2, 2), 8.0, dtype=np.float32),
        voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        voxel_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )

    transformer = TransformGrid(
        output_volume_size=np.array([2, 2, 2]),
        output_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        output_voxel_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )

    out = transformer(src, fractions=4)
    assert np.allclose(out.data, 2.0)


def test_transform_grid_set_interpolator_nearest():
    transformer = TransformGrid(
        output_volume_size=np.array([2, 2, 2]),
        output_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        output_voxel_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )

    transformer.set_interpolator("nearest")

    assert transformer.interpolation_order == 0


def test_transform_grid_raises_when_input_origin_missing():
    src = GridData(
        data=np.zeros((2, 2, 2), dtype=np.float32),
        voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        voxel_origin=None,
    )

    transformer = TransformGrid(
        output_volume_size=np.array([2, 2, 2]),
        output_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        output_voxel_origin=np.array([0.0, 0.0, 0.0], dtype=np.float64),
    )

    with pytest.raises(TypeError):
        transformer(src)
