"""Unit tests for the RTDOSE writer's in-plane geometry (``writers.gen_dose``).

Checks the PixelSpacing convention on a non-square dose grid, which the committed
phantom (3 mm x 3 mm) cannot exercise: DICOM ``PixelSpacing`` is (row spacing, column
spacing) = (y, x) for an axial grid, while pyconvert voxel sizes are (x, y, z). The
written file is read back through ``Dose.from_dicom`` so writer and reader are checked
against each other on a real DICOM file, not only on mock datasets.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pydicom
import pytest

from pyconvert.handlers.dose import Dose
from pyconvert.handlers.plan.plan_handler import Plan
from pyconvert.utils.grid_data import GridData
from pyconvert.writers.gen_dose import create_dose_dicom
from pyconvert.writers.gen_plan import create_dicom_plan

# Dose pixels 3 mm wide (x), 2 mm tall (y), planes 2.5 mm apart; 4 columns, 5 rows, 3 planes.
VOXEL_SIZE_XYZ = np.array([3.0, 2.0, 2.5])
VOXEL_ORIGIN_XYZ = np.array([-10.0, -20.0, -30.0])
SHAPE_XYZ = (4, 5, 3)


def _plan_copy(dicom_filepath, tmp_path) -> Path:
    """Copy the phantom RTPLAN to ``tmp_path`` and return the copy.

    ``create_dose_dicom`` can update the plan file it is given (``update_plan``), so tests
    never hand it the committed phantom plan.
    """
    plan_dir = tmp_path / "plan"
    plan_dir.mkdir()
    source_plans = sorted((dicom_filepath / "MrAlderson" / "Case1").glob("RP*.dcm"))
    assert len(source_plans) == 1
    return Path(shutil.copy(source_plans[0], plan_dir / "plan.dcm"))


def _dose_handler(data: np.ndarray) -> Dose:
    """A preprocessed-looking ``Dose`` handler holding ``data`` as its plan dose (key 0)."""
    handler = Dose()
    handler.grid_data_dict = {
        0: GridData(data=data, voxel_size=VOXEL_SIZE_XYZ, voxel_origin=VOXEL_ORIGIN_XYZ)
    }
    handler.output_voxel_size = VOXEL_SIZE_XYZ
    handler.output_voxel_origin = VOXEL_ORIGIN_XYZ
    return handler


@pytest.fixture
def written_nonsquare_rtdose(dicom_filepath, tmp_path) -> Path:
    """Write a small non-square PLAN dose and return the path of the RTDOSE file."""
    data = np.arange(np.prod(SHAPE_XYZ), dtype=np.float32).reshape(SHAPE_XYZ)
    result = create_dose_dicom(
        dose_handler=_dose_handler(data),
        beam_ref_number=0,
        rt_plan_path=str(_plan_copy(dicom_filepath, tmp_path)),
        output_dir=tmp_path / "dose",
    )
    return Path(result["path"])


def test_gen_dose_writes_pixel_spacing_as_row_then_column(written_nonsquare_rtdose):
    ds = pydicom.dcmread(written_nonsquare_rtdose)

    assert (int(ds.Rows), int(ds.Columns)) == (5, 4)
    # (row spacing, column spacing) = (y, x) = (2, 3)
    assert [float(v) for v in ds.PixelSpacing] == [2.0, 3.0]


def test_written_nonsquare_rtdose_reloads_with_the_same_voxel_size(written_nonsquare_rtdose):
    handler = Dose.from_dicom(written_nonsquare_rtdose.parent)[0]

    assert handler.input_voxel_size.tolist() == VOXEL_SIZE_XYZ.tolist()
    assert handler.input_volume_size.tolist() == list(SHAPE_XYZ)
    assert handler.image_positions[0].tolist() == VOXEL_ORIGIN_XYZ.tolist()


# --- Dose values an RTDOSE cannot store ----------------------------------------------


def test_gen_dose_writes_an_all_zero_dose_as_zeros(dicom_filepath, tmp_path):
    """An all-zero dose is legitimate; it must not divide by zero or write a zero scaling."""
    result = create_dose_dicom(
        dose_handler=_dose_handler(np.zeros(SHAPE_XYZ, dtype=np.float32)),
        beam_ref_number=0,
        rt_plan_path=str(_plan_copy(dicom_filepath, tmp_path)),
        output_dir=tmp_path / "dose",
    )

    ds = pydicom.dcmread(result["path"])
    assert float(ds.DoseGridScaling) == 1.0
    assert not ds.pixel_array.any()
    reloaded = Dose.from_dicom(Path(result["path"]).parent)[0]
    assert reloaded.dose_distributions[0].shape == SHAPE_XYZ
    assert not reloaded.dose_distributions[0].any()


@pytest.mark.parametrize(
    ("bad_value", "message"),
    [(-0.02, "negative values"), (np.nan, "NaN or infinite"), (np.inf, "NaN or infinite")],
)
def test_gen_dose_rejects_values_an_rtdose_cannot_store(
    dicom_filepath, tmp_path, bad_value, message
):
    """Negative, NaN and infinite dose raise before anything is written or the plan is touched."""
    data = np.full(SHAPE_XYZ, 2.0, dtype=np.float32)
    data[1, 2, 1] = bad_value
    plan_copy = _plan_copy(dicom_filepath, tmp_path)
    plan_bytes = plan_copy.read_bytes()
    dose_dir = tmp_path / "dose"

    with pytest.raises(ValueError, match=message):
        create_dose_dicom(
            dose_handler=_dose_handler(data),
            beam_ref_number=0,
            rt_plan_path=str(plan_copy),
            output_dir=dose_dir,
        )

    assert not list(dose_dir.glob("*.dcm"))
    assert plan_copy.read_bytes() == plan_bytes


def test_gen_dose_writes_a_positive_slice_thickness_for_a_top_down_dose(dicom_filepath, tmp_path):
    """Frames stored in descending z (negative z step): thickness positive, frames in place."""
    data = np.arange(np.prod(SHAPE_XYZ), dtype=np.float32).reshape(SHAPE_XYZ)
    handler = _dose_handler(data)
    top_down_step = -abs(float(VOXEL_SIZE_XYZ[2]))
    handler.output_voxel_size = np.array(
        [VOXEL_SIZE_XYZ[0], VOXEL_SIZE_XYZ[1], top_down_step], dtype=float
    )

    result = create_dose_dicom(
        dose_handler=handler,
        beam_ref_number=0,
        rt_plan_path=str(_plan_copy(dicom_filepath, tmp_path)),
        output_dir=tmp_path / "dose",
    )

    written = pydicom.dcmread(result["path"])
    assert float(written.SliceThickness) == abs(top_down_step)
    # The frame offsets keep the direction: frame k lies k steps BELOW the first one.
    offsets = [float(v) for v in written.GridFrameOffsetVector]
    assert offsets == pytest.approx([k * top_down_step for k in range(SHAPE_XYZ[2])])
    assert float(written.ImagePositionPatient[2]) == float(VOXEL_ORIGIN_XYZ[2])


# --- The plan file is only written to when asked, and only when it changes ---------------


def _plan_without_dose_references(dicom_filepath, tmp_path) -> Path:
    """A copy of the phantom plan stripped of its dose reference and fraction-group link."""
    plan_path = _plan_copy(dicom_filepath, tmp_path)
    ds = pydicom.dcmread(plan_path)
    del ds.DoseReferenceSequence
    for group in ds.FractionGroupSequence:
        if "ReferencedDoseReferenceSequence" in group:
            del group.ReferencedDoseReferenceSequence
    ds.save_as(plan_path)
    return plan_path


def _write_plan_dose(plan_path: Path, tmp_path: Path, **kwargs) -> pydicom.Dataset:
    data = np.arange(np.prod(SHAPE_XYZ), dtype=np.float32).reshape(SHAPE_XYZ)
    result = create_dose_dicom(
        dose_handler=_dose_handler(data),
        beam_ref_number=0,
        rt_plan_path=str(plan_path),
        output_dir=tmp_path / "dose",
        **kwargs,
    )
    return pydicom.dcmread(result["path"])


@pytest.mark.parametrize(
    "stripped", [False, True], ids=["complete-plan", "plan-without-references"]
)
def test_gen_dose_leaves_the_plan_file_untouched_by_default(dicom_filepath, tmp_path, stripped):
    """Handing over an original plan must not alter it, whatever it lacks."""
    plan_path = (
        _plan_without_dose_references(dicom_filepath, tmp_path)
        if stripped
        else _plan_copy(dicom_filepath, tmp_path)
    )
    before = plan_path.read_bytes()

    written = _write_plan_dose(plan_path, tmp_path)

    assert plan_path.read_bytes() == before
    # The dose still points at the plan.
    plan_uid = pydicom.dcmread(plan_path, stop_before_pixels=True).SOPInstanceUID
    assert written.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID == plan_uid


def test_gen_dose_update_plan_adds_missing_dose_references(dicom_filepath, tmp_path):
    plan_path = _plan_without_dose_references(dicom_filepath, tmp_path)
    before = plan_path.read_bytes()

    _write_plan_dose(plan_path, tmp_path, update_plan=True)

    assert plan_path.read_bytes() != before
    updated = pydicom.dcmread(plan_path)
    numbers = {int(item.DoseReferenceNumber) for item in updated.DoseReferenceSequence}
    linked = updated.FractionGroupSequence[0].ReferencedDoseReferenceSequence[0]
    assert int(linked.ReferencedDoseReferenceNumber) in numbers


def test_gen_dose_update_plan_does_not_rewrite_a_plan_that_needs_no_change(
    dicom_filepath, tmp_path
):
    """Run twice: the first run completes the plan, the second finds nothing to change."""
    plan_path = _plan_without_dose_references(dicom_filepath, tmp_path)
    _write_plan_dose(plan_path, tmp_path, update_plan=True)
    after_first = plan_path.read_bytes()
    modified_at = plan_path.stat().st_mtime_ns

    _write_plan_dose(plan_path, tmp_path, update_plan=True)

    assert plan_path.read_bytes() == after_first
    assert plan_path.stat().st_mtime_ns == modified_at  # not even re-saved


def test_gen_dose_update_plan_keeps_the_prescription_of_a_plan_written_from_plan_json(
    dicom_filepath, tmp_path
):
    """Plan from its JSON alone, then the dose on top: 60 Gy stays, the link points at it."""
    case_dir = dicom_filepath / "MrAlderson" / "Case1"
    source = Plan()
    source._load_dicom_file(pydicom.dcmread(sorted(case_dir.glob("RP*.dcm"))[0]))
    plan = Plan.from_json(plan_dict=json.loads(json.dumps(source.preprocess(interpolate=False))))
    plan.preprocess(interpolate=False)
    create_dicom_plan(
        plan=plan, output_dir=tmp_path / "plan", structure_set=sorted(case_dir.glob("RS*.dcm"))[0]
    )
    plan_path = tmp_path / "plan" / "generated_rtplan.dcm"

    _write_plan_dose(plan_path, tmp_path, update_plan=True)

    updated = pydicom.dcmread(plan_path)
    assert len(updated.DoseReferenceSequence) == 1  # no second, bare entry added
    item = updated.DoseReferenceSequence[0]
    assert float(item.TargetPrescriptionDose) == 60.0
    assert int(item.ReferencedROINumber) == 3
    linked = updated.FractionGroupSequence[0].ReferencedDoseReferenceSequence[0]
    assert int(linked.ReferencedDoseReferenceNumber) == int(item.DoseReferenceNumber) == 1


def test_dose_written_without_a_series_gets_its_own_not_the_plan_series(dicom_filepath, tmp_path):
    """The RTDOSE gets its own series, not the RTPLAN's (one kind of object per series)."""
    plan_path = _plan_copy(dicom_filepath, tmp_path)
    plan = pydicom.dcmread(plan_path, stop_before_pixels=True)

    written = _write_plan_dose(plan_path, tmp_path)

    assert written.SeriesInstanceUID != plan.SeriesInstanceUID
    assert written.StudyInstanceUID == plan.StudyInstanceUID  # the study is still the plan's
    assert written.StudyDate == plan.StudyDate


def test_dose_uses_the_series_it_is_given(dicom_filepath, tmp_path):
    plan_path = _plan_copy(dicom_filepath, tmp_path)

    written = _write_plan_dose(plan_path, tmp_path, series_instance_uid="1.2.3.dose.series")

    assert written.SeriesInstanceUID == "1.2.3.dose.series"
