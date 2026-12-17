"""CT reverse round-trip test.

Writes the preprocessed MrAlderson CT back to DICOM through ``write_case_dicom``
(``gen_ct``), reads the slices back, reconstructs the HU volume (applying
RescaleSlope/Intercept), and asserts:

* the reconstructed volume matches the preprocessed HU volume within the int16
  write-time quantization tolerance (data fidelity), and
* the slice geometry (pixel spacing, orientation, origin, slice spacing) is
  preserved (spatial fidelity).

The reverse write is interpolation-free (the forward path already resampled), so
the only expected loss is int16 quantization of HU; the check uses an absolute
bound with float rounding slack rather than integer-HU equality.
"""

from pathlib import Path

import numpy as np
import pydicom
import pytest

from pyconvert.constants import Modality

# Reverse writing is interpolation-free, so the only data loss is int16
# quantization of HU at write time: stored = round((hu - intercept) / slope), so
# |recon - hu| <= slope / 2. We add a small absolute slack for float32 rounding of
# the stored value at CT magnitudes (|hu| up to a few thousand). The resulting bound
# is ~2 orders of magnitude tighter than any real spatial/intensity regression (tens
# to hundreds of HU).
_CT_QUANT_SLACK_HU = 1e-2


def _read_ct_volume(case_dir: Path) -> tuple[np.ndarray, list]:
    """Read the written CT slices and reconstruct the HU volume.

    Args:
        case_dir: Directory holding the written ``CT_slice_*.dcm`` files.

    Returns:
        tuple: ``(volume, datasets)`` where ``volume`` is the reconstructed HU
        array in ``(x, y, z)`` order (matching ``grid_data.data``) and
        ``datasets`` is the slice datasets sorted by ``InstanceNumber``.
    """
    datasets = [pydicom.dcmread(p, force=True) for p in case_dir.glob("CT_slice_*.dcm")]
    assert datasets, f"no CT slices written in {case_dir}"
    datasets.sort(key=lambda d: int(d.InstanceNumber))
    volume_zyx = np.stack(
        [
            d.pixel_array.astype(np.float64) * float(d.RescaleSlope) + float(d.RescaleIntercept)
            for d in datasets
        ]
    )
    return np.transpose(volume_zyx, (2, 1, 0)), datasets


def test_ct_roundtrip_within_quantization_tolerance(
    reverse_preprocessed_case, reverse_written_case_dirs
):
    """Read-back HU matches the preprocessed HU within int16 quantization."""
    ct = reverse_preprocessed_case.get_handler(Modality.CT)
    expected = np.asarray(ct.grid_data.data, dtype=np.float64)
    slope = float(ct.slope)

    recon, _ = _read_ct_volume(reverse_written_case_dirs["reuse"])

    assert recon.shape == expected.shape, f"shape {recon.shape} != {expected.shape}"
    atol = slope * 0.5 + _CT_QUANT_SLACK_HU
    np.testing.assert_allclose(recon, expected, rtol=0.0, atol=atol)


def test_ct_roundtrip_preserves_geometry(reverse_preprocessed_case, reverse_written_case_dirs):
    """Pixel spacing, orientation, origin and slice spacing survive the round-trip."""
    ct = reverse_preprocessed_case.get_handler(Modality.CT)
    voxel_size = np.asarray(ct.output_voxel_size, dtype=np.float64)
    voxel_origin = np.asarray(ct.output_voxel_origin, dtype=np.float64)

    _, datasets = _read_ct_volume(reverse_written_case_dirs["reuse"])
    first = datasets[0]

    # DICOM PixelSpacing is (row=y, column=x).
    assert np.allclose(
        [float(v) for v in first.PixelSpacing], [abs(voxel_size[1]), abs(voxel_size[0])]
    ), f"PixelSpacing {list(first.PixelSpacing)} != {[abs(voxel_size[1]), abs(voxel_size[0])]}"

    # Axis-aligned LPS orientation.
    assert np.allclose(
        [float(v) for v in first.ImageOrientationPatient], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ), f"ImageOrientationPatient {list(first.ImageOrientationPatient)} not axis-aligned"

    # First-slice position is the volume origin.
    assert np.allclose([float(v) for v in first.ImagePositionPatient], voxel_origin), (
        f"ImagePositionPatient {list(first.ImagePositionPatient)} != origin {list(voxel_origin)}"
    )

    # Uniform slice spacing equal to the z voxel size.
    z_positions = np.array([float(d.ImagePositionPatient[2]) for d in datasets])
    assert np.allclose(np.diff(z_positions), voxel_size[2]), (
        f"slice spacing {np.diff(z_positions)} != voxel_size[2] {voxel_size[2]}"
    )


def test_ct_roundtrip_detects_corruption(reverse_preprocessed_case, reverse_written_case_dirs):
    """An HU offset and a 1-voxel spatial roll both break the tolerance."""
    ct = reverse_preprocessed_case.get_handler(Modality.CT)
    expected = np.asarray(ct.grid_data.data, dtype=np.float64)
    slope = float(ct.slope)
    recon, _ = _read_ct_volume(reverse_written_case_dirs["reuse"])
    atol = slope * 0.5 + _CT_QUANT_SLACK_HU

    # A +50 HU bump on every voxel (>> quantization) must fail.
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(recon, expected + 50.0, rtol=0.0, atol=atol)

    # A 1-voxel roll along z (spatial shift) must fail.
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(np.roll(recon, 1, axis=2), expected, rtol=0.0, atol=atol)
