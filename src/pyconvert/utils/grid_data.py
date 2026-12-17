"""
GridData and TransformGrid classes for 3D medical image processing.

This module provides the GridData dataclass for representing 3D grid data (such as CT or dose
arrays) and the TransformGrid class for resampling GridData objects using scipy.ndimage.

Classes:
  - GridData: Typed container for 3D voxel data and its spatial geometry.
  - TransformGrid: Resamples a GridData to a target resolution and origin.

Typical usage example::

    grid = GridData(data=image_array, voxel_size=spacing, voxel_origin=origin)
    transformer = TransformGrid(output_volume_size, output_voxel_size, output_voxel_origin)
    resampled_grid = transformer(grid)
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.ndimage import affine_transform

__all__ = ["GridData", "TransformGrid"]


@dataclass
class GridData:
    """Typed container for a 3D voxel array and its spatial geometry.

    All coordinates follow the DICOM LPH+ convention (x=Left, y=Posterior, z=Head).
    Data is stored in (x, y, z) axis order.

    Attributes:
        data: 3D array containing the voxel values, shape (x, y, z).
        voxel_size: Physical size of each voxel in mm, shape (3,).
        voxel_origin: Physical position of the first voxel centre in mm, shape (3,).
                      None when the origin is not yet known.
    """

    data: np.ndarray
    voxel_size: np.ndarray
    voxel_origin: np.ndarray | None = None

    def __post_init__(self):
        self.voxel_size = np.asarray(self.voxel_size, dtype="float64")
        if self.voxel_origin is not None:
            self.voxel_origin = np.asarray(self.voxel_origin, dtype="float64")


class TransformGrid:
    """Resamples a GridData object to a target geometry using scipy.ndimage.

    Attributes:
        output_volume_size: Number of voxels in (x, y, z).
        output_voxel_size: Voxel size of the output grid in mm.
        output_origin: Physical origin of the output grid in mm.
        interpolation_order: scipy interpolation order (0=nearest, 1=linear).
        default_pixel_value: Fill value for regions outside the input grid.
    """

    def __init__(
        self,
        output_volume_size: np.ndarray,
        output_voxel_size: np.ndarray,
        output_voxel_origin: np.ndarray,
        default_pixel_value: float = 0.0,
    ):
        self.output_volume_size = output_volume_size
        self.output_voxel_size = output_voxel_size
        self.output_origin = output_voxel_origin
        self.interpolation_order = 1
        self.default_pixel_value = default_pixel_value

    def set_interpolator(self, mode: str = "linear") -> None:
        """Set resampling interpolation mode ('nearest' or 'linear')."""
        self.interpolation_order = 0 if mode == "nearest" else 1

    def __call__(self, input_grid: GridData, fractions: int = 1) -> GridData:
        """Resample input_grid to the configured output geometry.

        Args:
            input_grid: Source GridData to resample.
            fractions: Divisor applied to the resampled values (used for dose
                       per-fraction normalisation). Defaults to 1 (no scaling).

        Returns:
            A new GridData with the resampled data at the output geometry.
        """
        input_data = input_grid.data.astype(np.float32)
        # voxel_origin is Optional on GridData; a missing origin raises a TypeError when
        # indexed below (a test relies on this), so cast rather than assert.
        input_origin = cast(np.ndarray, input_grid.voxel_origin)
        input_voxel_size = input_grid.voxel_size

        # Diagonal mapping from output index to input continuous index
        diag_matrix = self.output_voxel_size / input_voxel_size
        offset = (self.output_origin - input_origin) / input_voxel_size

        resampled_data = affine_transform(
            input_data,
            matrix=diag_matrix,
            offset=offset,
            output_shape=tuple(self.output_volume_size),
            order=self.interpolation_order,
            cval=self.default_pixel_value,
            prefilter=self.interpolation_order > 0,
        )

        return GridData(
            data=(resampled_data / fractions).astype(np.float32),
            voxel_size=self.output_voxel_size,
            voxel_origin=self.output_origin,
        )
