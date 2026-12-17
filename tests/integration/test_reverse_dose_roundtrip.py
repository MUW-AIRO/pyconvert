"""Dose reverse round-trip test.

Writes the preprocessed MrAlderson plan dose back to DICOM through
``write_case_dicom`` (``gen_dose``), reads the RTDOSE back, reconstructs the dose
grid (``pixel_array * DoseGridScaling``), and asserts:

* the reconstructed grid matches the preprocessed dose grid within the uint16
  write-time quantization tolerance (data fidelity), and
* the dose grid geometry (pixel spacing, orientation, origin, frame offsets) is
  preserved and the dose shares the CT Frame of Reference (spatial alignment).

The reverse write is interpolation-free, so the only expected loss is uint16
quantization of dose at write time: ``stored = round(dose / DoseGridScaling)``, so
``|recon - dose| <= DoseGridScaling / 2``. The tolerance is read from the written
``DoseGridScaling`` rather than hardcoded, so it tracks whatever scaling the writer
chooses.

``write_case_dicom`` writes the plan dose (``beam_ref_number=0``, ``grid_data_dict[0]``),
which the forward path stores as the total plan dose (~61.36 Gy for the phantom).
``gen_dose`` sizes ``DoseGridScaling`` to that maximum (full uint16 range), so
``DoseSummationType="PLAN"`` carries the total.
"""

import logging
from pathlib import Path

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset

from pyconvert.case import Case
from pyconvert.constants import Modality
from pyconvert.handlers.dose import Dose
from pyconvert.writers.gen_dose import create_dose_dicom

# Reconstruction tolerance = the uint16 quantization half-step (0.5 * DoseGridScaling),
# inflated by a small relative margin that absorbs float-rounding and round-half-to-even
# tie effects at the quantization boundary (the reconstruction is
# ``round(dose / DoseGridScaling) * DoseGridScaling`` in mixed float32/float64, and the
# stored ``DoseGridScaling`` is a DICOM Decimal String), plus a tiny absolute floor. The
# half-step term scales with the dose magnitude. The 1% margin is far below any real dose
# regression: the perturbations checked below (a +0.5 Gy offset, a 1-voxel spatial roll)
# are thousands of half-steps.
_DOSE_HALFSTEP_FLOAT_MARGIN = 0.01
_DOSE_FLOAT_SLACK_GY = 1e-6


def _dose_quantization_atol(scaling: float) -> float:
    """Reconstruction tolerance: uint16 half-step + a small float/tie margin."""
    return scaling * 0.5 * (1.0 + _DOSE_HALFSTEP_FLOAT_MARGIN) + _DOSE_FLOAT_SLACK_GY


def _read_dose(case_dir: Path) -> tuple[np.ndarray, float, pydicom.Dataset]:
    """Read the written RTDOSE and reconstruct the dose grid.

    Args:
        case_dir: Directory holding ``generated_rtdose.dcm``.

    Returns:
        tuple: ``(grid, scaling, dataset)`` where ``grid`` is the reconstructed dose
        in ``(x, y, z)`` order (matching ``grid_data_dict[*].data``), ``scaling`` is
        the ``DoseGridScaling`` used, and ``dataset`` is the RTDOSE dataset.
    """
    ds = pydicom.dcmread(case_dir / "generated_rtdose.dcm", force=True)
    scaling = float(ds.DoseGridScaling)
    # RTDOSE pixel_array is (frames=z, rows=y, cols=x); transpose to (x, y, z).
    grid = np.transpose(ds.pixel_array.astype(np.float64) * scaling, (2, 1, 0))
    return grid, scaling, ds


def test_dose_roundtrip_within_quantization_tolerance(
    reverse_preprocessed_case, reverse_written_case_dirs
):
    """Read-back dose matches the preprocessed total plan dose within uint16 quantization.

    MrAlderson's plan dose is ~61 Gy total; a per-fraction dose would peak at ~3 Gy
    (61 / 20 fractions), so the ``> 30 Gy`` check confirms the total is written.
    """
    dose = reverse_preprocessed_case.get_handler(Modality.RTDOSE)
    expected = np.asarray(dose.grid_data_dict[0].data, dtype=np.float64)

    recon, scaling, _ = _read_dose(reverse_written_case_dirs["reuse"])

    assert recon.shape == expected.shape, f"shape {recon.shape} != {expected.shape}"
    assert float(recon.max()) > 30.0, (
        f"reconstructed dose peaks at {recon.max():.3f} Gy; expected the TOTAL (~61 Gy), "
        "not a per-fraction magnitude"
    )
    atol = _dose_quantization_atol(scaling)
    np.testing.assert_allclose(recon, expected, rtol=0.0, atol=atol)


def test_dose_roundtrip_preserves_geometry_and_frame(
    reverse_preprocessed_case, reverse_written_case_dirs
):
    """Dose spacing/orientation/origin/offsets survive and share the CT frame."""
    dose = reverse_preprocessed_case.get_handler(Modality.RTDOSE)
    voxel_size = np.asarray(dose.output_voxel_size, dtype=np.float64)
    voxel_origin = np.asarray(dose.output_voxel_origin, dtype=np.float64)

    case_dir = reverse_written_case_dirs["reuse"]
    _, _, ds = _read_dose(case_dir)

    assert np.allclose([float(v) for v in ds.PixelSpacing], voxel_size[:2]), (
        f"PixelSpacing {list(ds.PixelSpacing)} != {list(voxel_size[:2])}"
    )
    assert np.allclose(
        [float(v) for v in ds.ImageOrientationPatient], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ), f"ImageOrientationPatient {list(ds.ImageOrientationPatient)} not axis-aligned"
    assert np.allclose([float(v) for v in ds.ImagePositionPatient], voxel_origin), (
        f"ImagePositionPatient {list(ds.ImagePositionPatient)} != origin {list(voxel_origin)}"
    )

    # Uniform frame offsets, spacing == z voxel size, starting at 0.
    offsets = np.array([float(v) for v in ds.GridFrameOffsetVector])
    assert offsets[0] == 0.0, f"GridFrameOffsetVector does not start at 0: {offsets[0]}"
    assert np.allclose(np.diff(offsets), voxel_size[2]), (
        f"frame offset spacing {np.diff(offsets)} != voxel_size[2] {voxel_size[2]}"
    )

    # The dose must share the CT case frame (spatial alignment).
    ct_slice = pydicom.dcmread(sorted(case_dir.glob("CT_slice_*.dcm"))[0], force=True)
    assert ds.FrameOfReferenceUID == ct_slice.FrameOfReferenceUID, (
        "dose FrameOfReferenceUID does not match the CT frame"
    )


def test_dose_roundtrip_detects_corruption(reverse_preprocessed_case, reverse_written_case_dirs):
    """A dose offset and a 1-voxel roll both break the tolerance."""
    dose = reverse_preprocessed_case.get_handler(Modality.RTDOSE)
    expected = np.asarray(dose.grid_data_dict[0].data, dtype=np.float64)
    recon, scaling, _ = _read_dose(reverse_written_case_dirs["reuse"])
    atol = _dose_quantization_atol(scaling)

    # A +0.5 Gy bump on every voxel (>> quantization) must fail.
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(recon, expected + 0.5, rtol=0.0, atol=atol)

    # A 1-voxel roll along z (spatial shift) must fail.
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(np.roll(recon, 1, axis=2), expected, rtol=0.0, atol=atol)


def _plan_without_dose_ref_sequence(src_plan: Path, dst_plan: Path) -> None:
    """Copy an RTPLAN with its ``DoseReferenceSequence`` removed.

    Forces ``gen_dose`` into the 'create a minimal PLAN dose reference' branch. Reads
    and rewrites a fresh copy so the shared session-scoped written plan is never mutated.
    """
    ds = pydicom.dcmread(src_plan, force=True)
    if "DoseReferenceSequence" in ds:
        del ds.DoseReferenceSequence
    ds.save_as(dst_plan, enforce_file_format=True)


def test_dose_generated_reference_uses_real_target_roi_number(
    reverse_preprocessed_case, reverse_written_case_dirs, tmp_path
):
    """A generated PLAN DoseReference references the real target ROI, not '1'.

    Strips the written plan's ``DoseReferenceSequence`` so ``gen_dose`` builds a
    fresh reference, then supplies the target ROI number (MrAlderson PTV=3, read from
    the source plan's prescriptions) and checks the emitted reference carries it.
    """
    prescriptions = reverse_preprocessed_case.get_handler(Modality.RTPLAN).processed_plan_info[
        "Prescriptions"
    ]
    target_roi = prescriptions[0]["referenced_roi_number"]
    assert target_roi is not None and int(target_roi) != 1, (
        "test needs a target ROI number other than 1"
    )

    stripped_plan = tmp_path / "plan_no_dose_ref.dcm"
    _plan_without_dose_ref_sequence(
        reverse_written_case_dirs["reuse"] / "generated_rtplan.dcm", stripped_plan
    )

    create_dose_dicom(
        dose_handler=reverse_preprocessed_case.get_handler(Modality.RTDOSE),
        beam_ref_number=0,
        rt_plan_path=str(stripped_plan),
        output_dir=str(tmp_path),
        target_roi_number=int(target_roi),
        update_plan=True,
    )

    # With update_plan, gen_dose saves the augmented plan back to rt_plan_path.
    written_plan = pydicom.dcmread(stripped_plan, force=True)
    dose_ref = written_plan.DoseReferenceSequence[0]
    assert int(dose_ref.ReferencedROINumber) == int(target_roi)
    assert int(dose_ref.ReferencedROINumber) != 1


def test_dose_generated_reference_no_target_roi_emits_site_not_fabricated_one(
    reverse_preprocessed_case, reverse_written_case_dirs, tmp_path, caplog
):
    """With no resolvable target ROI, gen_dose warns and emits a SITE reference.

    It must not fabricate ``ReferencedROINumber="1"``: the reference is emitted with
    ``DoseReferenceStructureType="SITE"`` and no ``ReferencedROINumber`` (the
    DICOM-valid no-ROI form), and a warning is logged.
    """
    stripped_plan = tmp_path / "plan_no_dose_ref.dcm"
    _plan_without_dose_ref_sequence(
        reverse_written_case_dirs["reuse"] / "generated_rtplan.dcm", stripped_plan
    )

    with caplog.at_level(logging.WARNING, logger="pyconvert.writers.gen_dose"):
        create_dose_dicom(
            dose_handler=reverse_preprocessed_case.get_handler(Modality.RTDOSE),
            beam_ref_number=0,
            rt_plan_path=str(stripped_plan),
            output_dir=str(tmp_path),
            target_roi_number=None,
            update_plan=True,
        )

    written_plan = pydicom.dcmread(stripped_plan, force=True)
    dose_ref = written_plan.DoseReferenceSequence[0]
    assert "ReferencedROINumber" not in dose_ref, "gen_dose fabricated an ROI link"
    assert dose_ref.DoseReferenceStructureType == "SITE"
    assert "roinumber=1" in caplog.text.lower()


def test_dose_reverse_write_preserves_source_dose_reference_uid(
    reverse_preprocessed_case: Case, reverse_written_case_dirs: dict[str, Path]
) -> None:
    """gen_dose preserves the source DoseReferenceUID; it is never the RTDOSE SOP.

    ``DoseReferenceUID`` (300A,0013) is the stable identity of the dose-reference
    (prescription) entity, not a pointer to an RTDOSE instance (DICOM PS3.3
    C.8.8.14). Overwriting it with the written RTDOSE ``SOPInstanceUID`` would create
    a non-standard plan->dose reference and discard the source UID.

    Args:
        reverse_preprocessed_case (Case): The preprocessed MrAlderson case fixture.
        reverse_written_case_dirs (dict[str, Path]): Written-case directories keyed by
            identity mode.
    """
    source_plan = reverse_preprocessed_case.get_handler(Modality.RTPLAN).dcm_plan
    assert source_plan is not None
    source_dose_ref_uid = str(source_plan.DoseReferenceSequence[0].DoseReferenceUID)
    assert source_dose_ref_uid, "test needs a source DoseReferenceUID"

    case_dir = reverse_written_case_dirs["reuse"]
    written_plan = pydicom.dcmread(case_dir / "generated_rtplan.dcm", force=True)
    written_dose = pydicom.dcmread(case_dir / "generated_rtdose.dcm", force=True)
    written_dose_ref_uid = str(written_plan.DoseReferenceSequence[0].DoseReferenceUID)

    # (a) the source prescription UID survives the reverse write untouched.
    assert written_dose_ref_uid == source_dose_ref_uid, (
        f"DoseReferenceUID {written_dose_ref_uid} != source {source_dose_ref_uid}"
    )
    # (b) it is not the RTDOSE SOPInstanceUID.
    assert written_dose_ref_uid != str(written_dose.SOPInstanceUID), (
        "DoseReferenceUID was hijacked with the RTDOSE SOPInstanceUID"
    )


def test_dose_fraction_group_reference_resolves_on_written_case(
    reverse_written_case_dirs: dict[str, Path],
) -> None:
    """The reuse-written MrAlderson plan's FractionGroup dose reference resolves.

    The FractionGroup's ``ReferencedDoseReferenceNumber`` must name a
    ``DoseReferenceNumber`` that exists in the plan's ``DoseReferenceSequence`` (no
    dangling reference).

    Args:
        reverse_written_case_dirs (dict[str, Path]): Written-case directories keyed by
            identity mode.
    """
    written_plan = pydicom.dcmread(
        reverse_written_case_dirs["reuse"] / "generated_rtplan.dcm", force=True
    )
    dose_ref_numbers = {int(i.DoseReferenceNumber) for i in written_plan.DoseReferenceSequence}
    referenced = int(
        written_plan.FractionGroupSequence[0]
        .ReferencedDoseReferenceSequence[0]
        .ReferencedDoseReferenceNumber
    )
    assert referenced in dose_ref_numbers, (
        f"ReferencedDoseReferenceNumber {referenced} not in {dose_ref_numbers}"
    )


def _plan_with_dangling_prone_dose_ref(
    src_plan: Path, dst_plan: Path, dose_ref_number: int, prescription: float
) -> None:
    """Copy an RTPLAN whose dose reference is numbered != 1 and carries a prescription.

    Sets ``DoseReferenceSequence[0].DoseReferenceNumber`` to ``dose_ref_number`` and
    seeds ``FractionGroupSequence[0].ReferencedDoseReferenceSequence[0]`` with a
    matching ``ReferencedDoseReferenceNumber`` and a ``TargetPrescriptionDose``. A writer
    that assumed number 1 would leave the FractionGroup reference dangling and drop the
    prescription. Reads and rewrites a fresh copy so the shared session-scoped written
    plan is never mutated.

    Args:
        src_plan (Path): The source RTPLAN to copy.
        dst_plan (Path): Where to write the modified RTPLAN.
        dose_ref_number (int): The ``DoseReferenceNumber`` to stamp (chosen != 1).
        prescription (float): The ``TargetPrescriptionDose`` to seed on the
            fraction-group reference.
    """
    ds = pydicom.dcmread(src_plan, force=True)
    ds.DoseReferenceSequence[0].DoseReferenceNumber = int(dose_ref_number)
    fg_ref = Dataset()
    fg_ref.ReferencedDoseReferenceNumber = int(dose_ref_number)
    fg_ref.TargetPrescriptionDose = float(prescription)
    ds.FractionGroupSequence[0].ReferencedDoseReferenceSequence = [fg_ref]
    ds.save_as(dst_plan, enforce_file_format=True)


def test_dose_fraction_group_reference_resolves_and_preserves_prescription(
    reverse_preprocessed_case: Case, reverse_written_case_dirs: dict[str, Path], tmp_path: Path
) -> None:
    """A non-1 FractionGroup dose reference resolves and its prescription survives.

    Seeds a plan whose ``DoseReferenceNumber`` is 5 and whose FractionGroup reference
    carries ``TargetPrescriptionDose=54.0``, then runs ``gen_dose``. Checks the written
    FractionGroup reference resolves to ``DoseReferenceNumber`` 5 and the prescription
    survives.

    Args:
        reverse_preprocessed_case (Case): The preprocessed MrAlderson case fixture.
        reverse_written_case_dirs (dict[str, Path]): Written-case directories keyed by
            identity mode.
        tmp_path (Path): Pytest temporary directory for the seeded plan + dose output.
    """
    seeded_plan = tmp_path / "plan_dangling_prone.dcm"
    _plan_with_dangling_prone_dose_ref(
        reverse_written_case_dirs["reuse"] / "generated_rtplan.dcm",
        seeded_plan,
        dose_ref_number=5,
        prescription=54.0,
    )

    create_dose_dicom(
        dose_handler=reverse_preprocessed_case.get_handler(Modality.RTDOSE),
        beam_ref_number=0,
        rt_plan_path=str(seeded_plan),
        output_dir=str(tmp_path),
        update_plan=True,
    )

    # With update_plan, gen_dose saves the augmented plan back to rt_plan_path.
    written_plan = pydicom.dcmread(seeded_plan, force=True)
    dose_ref_numbers = {int(i.DoseReferenceNumber) for i in written_plan.DoseReferenceSequence}
    fg_ref = written_plan.FractionGroupSequence[0].ReferencedDoseReferenceSequence[0]
    referenced = int(fg_ref.ReferencedDoseReferenceNumber)

    assert 1 not in dose_ref_numbers, "test needs a dose reference numbered other than 1"
    # Resolves to the real DoseReferenceNumber (5), not a dangling 1.
    assert referenced in dose_ref_numbers, (
        f"ReferencedDoseReferenceNumber {referenced} dangles; not in {dose_ref_numbers}"
    )
    assert referenced == 5
    # The source prescription on the fraction-group reference survives the write.
    assert float(fg_ref.TargetPrescriptionDose) == 54.0


def test_beam_dose_roundtrip_within_quantization_tolerance(
    reverse_preprocessed_case: Case, reverse_written_case_dirs: dict[str, Path]
) -> None:
    """Read-back beam dose matches the preprocessed beam dose within uint16 quantization."""
    dose = reverse_preprocessed_case.get_handler(Modality.RTDOSE)
    expected = np.asarray(dose.grid_data_dict[1].data, dtype=np.float64)

    case_dir = reverse_written_case_dirs["reuse"]
    beam_dose_file = case_dir / "generated_rtdose_beam_1.dcm"
    assert beam_dose_file.is_file(), f"Expected {beam_dose_file} to exist"

    ds = pydicom.dcmread(beam_dose_file, force=True)
    assert ds.DoseSummationType == "BEAM"

    # DICOM PS 3.3 Table C.8-38: ReferencedFractionGroupSequence is nested under
    # ReferencedRTPlanSequence[0]
    assert hasattr(ds, "ReferencedRTPlanSequence") and len(ds.ReferencedRTPlanSequence) > 0
    plan_ref = ds.ReferencedRTPlanSequence[0]
    fg_seq = getattr(plan_ref, "ReferencedFractionGroupSequence", None)
    assert fg_seq and len(fg_seq) > 0
    fg_ref = fg_seq[0]
    beam_seq = getattr(fg_ref, "ReferencedBeamSequence", None)
    assert beam_seq and len(beam_seq) > 0
    beam_ref = beam_seq[0]
    assert int(beam_ref.ReferencedBeamNumber) == 1

    scaling = float(ds.DoseGridScaling)
    recon = np.transpose(ds.pixel_array.astype(np.float64) * scaling, (2, 1, 0))

    assert recon.shape == expected.shape, f"shape {recon.shape} != {expected.shape}"
    atol = _dose_quantization_atol(scaling)
    np.testing.assert_allclose(recon, expected, rtol=0.0, atol=atol)

    # Orientation & frame
    ct_slice = pydicom.dcmread(sorted(case_dir.glob("CT_slice_*.dcm"))[0], force=True)
    assert ds.FrameOfReferenceUID == ct_slice.FrameOfReferenceUID


def test_beam_dose_reloads_into_dose_handler(
    reverse_written_case_dirs: dict[str, Path],
) -> None:
    """The written case directory containing plan and beam doses reloads into Dose handler."""
    case_dir = reverse_written_case_dirs["reuse"]
    handlers = Dose.from_dicom(case_dir)
    assert len(handlers) == 1, f"Expected 1 plan group handler, got {len(handlers)}"
    handler = handlers[0]
    assert 0 in handler.dose_distributions, "Plan dose (key 0) missing in reloaded handler"
    assert 1 in handler.dose_distributions, "Beam dose (key 1) missing in reloaded handler"


def test_create_dose_dicom_custom_filename(
    reverse_preprocessed_case: Case, reverse_written_case_dirs: dict[str, Path], tmp_path: Path
) -> None:
    """create_dose_dicom respects an explicit output_filename."""
    custom_name = "custom_beam_dose.dcm"
    plan_path = reverse_written_case_dirs["reuse"] / "generated_rtplan.dcm"
    dose_handler = reverse_preprocessed_case.get_handler(Modality.RTDOSE)

    res = create_dose_dicom(
        dose_handler=dose_handler,
        beam_ref_number=1,
        rt_plan_path=str(plan_path),
        output_dir=str(tmp_path),
        output_filename=custom_name,
    )
    assert (tmp_path / custom_name).is_file()
    assert res["path"] == str(tmp_path / custom_name)


def test_create_dose_dicom_invalid_beam_ref_raises(
    reverse_preprocessed_case: Case, reverse_written_case_dirs: dict[str, Path], tmp_path: Path
) -> None:
    """create_dose_dicom raises KeyError for a beam_ref_number absent in grid_data_dict."""
    plan_path = reverse_written_case_dirs["reuse"] / "generated_rtplan.dcm"
    dose_handler = reverse_preprocessed_case.get_handler(Modality.RTDOSE)

    with pytest.raises(KeyError, match="beam_ref_number 999 not found"):
        create_dose_dicom(
            dose_handler=dose_handler,
            beam_ref_number=999,
            rt_plan_path=str(plan_path),
            output_dir=str(tmp_path),
        )
