"""Structure reverse round-trip test.

Writes the preprocessed MrAlderson structures back to DICOM through
``write_case_dicom`` (``gen_struct``), reloads the RTSTRUCT against the written CT
series, rebuilds each ROI mask from its contours via the vendored ``rt_utils``, and
checks the reconstructed masks equal the preprocessed masks exactly, since structure
labels are discrete.

Orientation: ``gen_struct`` writes masks after a ``(1, 0, 2)`` row/col swap that
``rt_utils.add_roi`` expects, and ``rt_utils.get_roi_mask_by_name`` inverts that swap
on read, so the reconstructed mask comes back in the handler's ``(x, y, z)`` order and
is compared without a transpose. The mirror-asymmetric FemoralHead_L/R pair would
expose a stray x<->y swap.
"""

from pathlib import Path

import numpy as np
import pytest

from pyconvert.constants import Modality
from pyconvert.rt_utils.rtstruct_builder import RTSTRUCTBuilder


def _load_rtstruct(case_dir: Path):
    """Load the written RTSTRUCT against the written CT series in the same dir.

    Args:
        case_dir: Directory holding ``generated_rtstruct.dcm`` and ``CT_slice_*.dcm``.

    Returns:
        RTSTRUCT: The loaded structure set, ready for mask reconstruction.
    """
    return RTSTRUCTBuilder.create_from(
        dicom_series_path=str(case_dir),
        rt_struct_path=str(case_dir / "generated_rtstruct.dcm"),
    )


def test_struct_roundtrip_roi_names_match(reverse_preprocessed_case, reverse_written_case_dirs):
    """Every preprocessed ROI is present in the written RTSTRUCT, and no extras."""
    structure_set = reverse_preprocessed_case.get_handler(Modality.RTSTRUCT)
    rtstruct = _load_rtstruct(reverse_written_case_dirs["reuse"])
    # structures is keyed by ROI number; the ROI name lives on each Structure.
    assert set(rtstruct.get_roi_names()) == {s.name for s in structure_set.structures.values()}


def test_struct_roundtrip_roi_numbers_match(reverse_preprocessed_case, reverse_written_case_dirs):
    """The preserved ROINumber round-trips per ROI (discrete identity, lossless).

    gen_struct writes each Structure's preserved number rather than letting rt_utils
    re-mint by insertion position. MrAlderson's ROINumbers are 2..7 (Body=2, PTV=3,
    ...), so a positional re-mint (1..N) would fail this.
    """
    structure_set = reverse_preprocessed_case.get_handler(Modality.RTSTRUCT)
    rtstruct = _load_rtstruct(reverse_written_case_dirs["reuse"])

    written_number_by_name = {
        str(roi.ROIName): int(roi.ROINumber) for roi in rtstruct.ds.StructureSetROISequence
    }
    for structure in structure_set.structures.values():
        assert written_number_by_name[structure.name] == structure.number, (
            f"ROI '{structure.name}': written ROINumber "
            f"{written_number_by_name[structure.name]} != source {structure.number}"
        )


def test_struct_roundtrip_masks_are_lossless(reverse_preprocessed_case, reverse_written_case_dirs):
    """Each reconstructed ROI mask equals the preprocessed mask exactly."""
    structure_set = reverse_preprocessed_case.get_handler(Modality.RTSTRUCT)
    rtstruct = _load_rtstruct(reverse_written_case_dirs["reuse"])

    for structure in structure_set.structures.values():
        roi_name = structure.name
        assert structure.grid_data is not None, f"{roi_name} lost its grid_data"
        expected = np.asarray(structure.grid_data.data, dtype=np.uint8) > 0
        recon = rtstruct.get_roi_mask_by_name(roi_name)
        assert recon.shape == expected.shape, (
            f"{roi_name}: mask shape {recon.shape} != {expected.shape}"
        )
        np.testing.assert_array_equal(
            recon, expected, err_msg=f"RTSTRUCT round-trip mask differs for {roi_name}"
        )


def test_struct_roundtrip_detects_corruption(reverse_preprocessed_case, reverse_written_case_dirs):
    """A 1-voxel spatial roll breaks the exact mask equality."""
    structure_set = reverse_preprocessed_case.get_handler(Modality.RTSTRUCT)
    rtstruct = _load_rtstruct(reverse_written_case_dirs["reuse"])

    roi_name = "PTV"
    expected = np.asarray(structure_set.get_struct(roi_name).grid_data.data, dtype=np.uint8) > 0
    recon = rtstruct.get_roi_mask_by_name(roi_name)

    # Unmutated: exactly equal.
    np.testing.assert_array_equal(recon, expected)

    # A 1-voxel roll (spatial shift) must break exact equality.
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(np.roll(recon, 1, axis=0), expected)


def test_struct_roundtrip_roi_types_match(reverse_preprocessed_case, reverse_written_case_dirs):
    """The RTROIInterpretedType round-trips per ROI."""
    structure_set = reverse_preprocessed_case.get_handler(Modality.RTSTRUCT)
    rtstruct = _load_rtstruct(reverse_written_case_dirs["reuse"])

    written_type_by_roi_number = {
        int(obs.ReferencedROINumber): str(obs.RTROIInterpretedType)
        for obs in getattr(rtstruct.ds, "RTROIObservationsSequence", [])
        if hasattr(obs, "ReferencedROINumber") and hasattr(obs, "RTROIInterpretedType")
    }

    for structure in structure_set.structures.values():
        expected_type = (structure.roi_type or "UNDEFINED").upper()
        actual_type = written_type_by_roi_number.get(structure.number)
        assert actual_type == expected_type, (
            f"ROI '{structure.name}' (number {structure.number}): written RTROIInterpretedType "
            f"'{actual_type}' != expected '{expected_type}'"
        )
