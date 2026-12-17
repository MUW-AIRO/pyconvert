import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest

from pyconvert.handlers.dose import Dose
from pyconvert.uid.set import UIDSet


def _make_plan_dose(ref_uid: str, sop_uid: str, value: float):
    return SimpleNamespace(
        DoseSummationType="PLAN",
        ReferencedRTPlanSequence=[SimpleNamespace(ReferencedSOPInstanceUID=ref_uid)],
        DoseUnits="GY",
        DoseGridScaling=0.1,
        pixel_array=np.full((2, 2, 2), value, dtype=np.float64),
        PixelSpacing=[2.0, 2.0],
        SliceThickness=3.0,
        GridFrameOffsetVector=[0.0, 3.0],
        ImagePositionPatient=[10.0, 20.0, 30.0],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        NumberOfFrames=2,
        SOPInstanceUID=sop_uid,
        SeriesInstanceUID=f"{sop_uid}.series",
        StudyInstanceUID="1.2.3.study",
        FrameOfReferenceUID="1.2.3.for",
    )


def _make_beam_dose(ref_uid: str, beam_number: int, value: float):
    return SimpleNamespace(
        DoseSummationType="BEAM",
        ReferencedRTPlanSequence=[
            SimpleNamespace(
                ReferencedSOPInstanceUID=ref_uid,
                ReferencedFractionGroupSequence=[
                    SimpleNamespace(
                        ReferencedBeamSequence=[SimpleNamespace(ReferencedBeamNumber=beam_number)]
                    )
                ],
            )
        ],
        DoseUnits="GY",
        DoseGridScaling=0.1,
        pixel_array=np.full((2, 2, 2), value, dtype=np.float64),
        PixelSpacing=[2.0, 2.0],
        SliceThickness=3.0,
        GridFrameOffsetVector=[0.0, 3.0],
        ImagePositionPatient=[10.0, 20.0, 30.0],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        NumberOfFrames=2,
    )


def test_dose_from_dicom_returns_empty_when_no_files(monkeypatch, tmp_path):
    class ReaderEmpty:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = []

    monkeypatch.setattr("pyconvert.handlers.dose.DataReader", ReaderEmpty)

    handlers = Dose.from_dicom(tmp_path)
    assert handlers == []


def test_dose_from_dicom_groups_by_referenced_plan(monkeypatch, tmp_path):
    plan_a = _make_plan_dose(ref_uid="plan-A", sop_uid="1.2.3", value=10.0)
    beam_a = _make_beam_dose(ref_uid="plan-A", beam_number=3, value=20.0)
    plan_b = _make_plan_dose(ref_uid="plan-B", sop_uid="1.2.4", value=30.0)

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = [plan_a, beam_a, plan_b]

    monkeypatch.setattr("pyconvert.handlers.dose.DataReader", ReaderWithFiles)

    handlers = Dose.from_dicom(tmp_path)

    assert len(handlers) == 2
    # one handler should contain plan + beam keys {0, 3}
    keys = sorted([sorted(h.dose_distributions.keys()) for h in handlers])
    assert keys == [[0], [0, 3]]


def test_dose_load_dicom_rejects_non_axial_orientation():
    plan_dose = _make_plan_dose(ref_uid="plan-A", sop_uid="1.2.3", value=10.0)
    plan_dose.ImageOrientationPatient = [
        1.0,
        0.0,
        0.0,
        0.0,
        0.9659258262890683,
        0.25881904510252074,
    ]

    dose = Dose()

    with pytest.raises(ValueError, match="Non-axial ImageOrientationPatient"):
        dose._load_dicom_files([plan_dose])


def test_dose_load_dicom_falls_back_when_no_plan_dose():
    beam_only = SimpleNamespace(
        DoseSummationType="BEAM",
        ReferencedRTPlanSequence=[
            SimpleNamespace(
                ReferencedSOPInstanceUID="plan-A",
                ReferencedFractionGroupSequence=[
                    SimpleNamespace(
                        ReferencedBeamSequence=[SimpleNamespace(ReferencedBeamNumber=1)]
                    )
                ],
            )
        ],
        DoseUnits="GY",
        DoseGridScaling=0.1,
        pixel_array=np.full((2, 2, 2), 5.0, dtype=np.float64),
        PixelSpacing=[2.0, 2.0],
        SliceThickness=3.0,
        GridFrameOffsetVector=[0.0, 3.0],
        ImagePositionPatient=[10.0, 20.0, 30.0],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        NumberOfFrames=2,
        SOPInstanceUID="1.2.3",
        SeriesInstanceUID="1.2.3.series",
        StudyInstanceUID="1.2.3.study",
        FrameOfReferenceUID="1.2.3.for",
    )

    dose = Dose()
    dose._load_dicom_files([beam_only])

    assert dose.uid_set.sop_instance_uid == "1.2.3"
    assert 1 in dose.dose_distributions


def test_dose_extract_referenced_uids_from_dicom():
    dcm = SimpleNamespace(
        ReferencedRTPlanSequence=[SimpleNamespace(ReferencedSOPInstanceUID="plan-uid")]
    )
    dose = Dose()

    dose._extract_referenced_uids(dcm)

    assert dose.referenced_uids["ReferencedRTPlanSOPInstanceUID"] == "plan-uid"


def test_dose_set_reference_warns_on_conflict():
    dose = Dose()
    dose.referenced_uids = {"ReferencedRTPlanSOPInstanceUID": "old"}

    referenced_plan = SimpleNamespace(uid_set=UIDSet(sop_instance_uid="new"))

    with pytest.warns(UserWarning):
        dose.set_reference(referenced_plan=referenced_plan)

    assert dose.referenced_uids["ReferencedRTPlanSOPInstanceUID"] == "new"


def test_get_referenced_plan_uid_handles_missing_sequence():
    dcm = SimpleNamespace()
    assert Dose._get_referenced_plan_uid(dcm) == "unknown"


def test_dose_from_nifti_uses_uid_extension_when_present(monkeypatch, tmp_path):
    affine = np.array(
        [[1.0, 0.0, 0.0, 10.0], [0.0, 2.0, 0.0, 20.0], [0.0, 0.0, 3.0, 30.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    data = np.ones((4, 5, 6), dtype=np.float32)
    fake_img = SimpleNamespace(affine=affine, dataobj=data)

    uid_set = UIDSet(sop_instance_uid="9.9.9", series_instance_uid="9.9.9.1")

    monkeypatch.setattr("pyconvert.handlers.dose.nib.load", lambda _p: fake_img)
    monkeypatch.setattr(
        "pyconvert.handlers.dose.read_uid_extension", lambda _p: (uid_set, {"k": "v"})
    )
    monkeypatch.setattr("pyconvert.handlers.dose.read_object_info", lambda _p: {})

    dose = Dose.from_nifti(tmp_path / "dose.nii.gz")

    assert dose.uid_set.sop_instance_uid == "9.9.9"
    assert dose.referenced_uids == {"k": "v"}
    assert 0 in dose.dose_distributions


def test_dose_preprocess_populates_grid_dict_and_applies_fractions():
    dose = Dose()
    dose.dose_distributions = {0: np.full((2, 2, 2), 8.0, dtype=np.float64)}
    dose.input_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    dose.image_positions = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]

    dose.preprocess(
        isocenter=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        output_volume_size=np.array([2, 2, 2]),
        output_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        fractions=4,
    )

    assert 0 in dose.grid_data_dict
    non_zero = dose.grid_data_dict[0].data[dose.grid_data_dict[0].data > 0]
    assert non_zero.size > 0
    assert np.allclose(non_zero, 2.0)


def test_dose_save_npy_uses_uid_suffix_when_requested(tmp_path):
    dose = Dose()
    dose.uid_set = UIDSet(sop_instance_uid="1.2.3")
    dose.grid_data_dict = {0: SimpleNamespace(data=np.zeros((2, 2, 2), dtype=np.float32))}

    dose.save_npy(tmp_path, save_uids=True)

    assert (tmp_path / "Dose_0_1.2.3.npy").exists()


def test_dose_resample_to_reference_populates_grid_dict():
    dose = Dose()
    dose.dose_distributions = {0: np.ones((2, 2, 2), dtype=np.float64)}
    dose.input_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    dose.image_positions = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]

    reference = SimpleNamespace(
        input_volume_size=np.array([3, 3, 3]),
        input_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        image_positions=[np.array([0.0, 0.0, 0.0], dtype=np.float64)],
    )

    dose.resample_to_reference(reference, fractions=2)

    assert 0 in dose.grid_data_dict
    assert dose.grid_data_dict[0].data.shape == (3, 3, 3)


def test_dose_save_nifti_writes_uid_extension(monkeypatch, tmp_path):
    dose = Dose()
    dose.uid_set = UIDSet(sop_instance_uid="1.2.3")
    dose.referenced_uids = {"ReferencedRTPlanSOPInstanceUID": "plan"}
    dose.grid_data_dict = {0: SimpleNamespace(data=np.ones((2, 2, 2), dtype=np.float32))}
    dose.output_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    dose.output_voxel_origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    saved_paths = []
    uid_calls = {"count": 0}

    def _fake_nib_save(_img, path):
        saved_paths.append(Path(path))

    def _fake_write_uid_extension(path, uid_set, nifti_img, referenced_uids, object_info=None):
        uid_calls["count"] += 1
        assert uid_set.sop_instance_uid == "1.2.3"
        assert referenced_uids["ReferencedRTPlanSOPInstanceUID"] == "plan"
        assert object_info == {
            "Modality": "RTDOSE",
            "DoseSummationType": "PLAN",
            "ReferencedBeamNumber": None,
        }

    monkeypatch.setattr("pyconvert.handlers.dose.nib.save", _fake_nib_save)
    monkeypatch.setattr("pyconvert.handlers.dose.write_uid_extension", _fake_write_uid_extension)

    dose.save_nifti(tmp_path, save_uids=True)

    assert saved_paths[0].name == "Dose_0_1.2.3.nii.gz"
    assert uid_calls["count"] == 1


class _MalformedSeq:
    """A truthy, sized sequence-like object that raises when indexed.

    Models a present-but-malformed ``ReferencedRTPlanSequence``: the length
    check passes but the ``[0]`` access fails, exercising the narrowed except.
    """

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index):
        raise IndexError("malformed referenced-plan sequence")


def test_extract_referenced_uids_malformed_sequence_debug_logs(caplog):
    """A present-but-malformed ReferencedRTPlanSequence debug-logs, does not crash."""
    dose = Dose()
    dcm = SimpleNamespace(ReferencedRTPlanSequence=_MalformedSeq())

    with caplog.at_level(logging.DEBUG, logger="pyconvert.handlers.dose"):
        dose._extract_referenced_uids(dcm)

    # No crash, nothing recorded into the UID graph inputs.
    assert "ReferencedRTPlanSOPInstanceUID" not in dose.referenced_uids
    # The malformed case is surfaced at debug, naming what was dropped.
    assert any(
        record.levelno == logging.DEBUG and "ReferencedRTPlanSequence" in record.getMessage()
        for record in caplog.records
    )


def test_extract_referenced_uids_absent_sequence_is_silent(caplog):
    """An absent ReferencedRTPlanSequence logs nothing and leaves referenced_uids unset."""
    dose = Dose()
    dcm = SimpleNamespace()  # no ReferencedRTPlanSequence attribute

    with caplog.at_level(logging.DEBUG, logger="pyconvert.handlers.dose"):
        dose._extract_referenced_uids(dcm)

    assert "ReferencedRTPlanSOPInstanceUID" not in dose.referenced_uids
    assert caplog.records == []


def test_get_referenced_plan_uid_malformed_sequence_debug_logs(caplog):
    """A malformed sequence returns 'unknown' and debug-logs, without crashing."""
    dcm = SimpleNamespace(ReferencedRTPlanSequence=_MalformedSeq())

    with caplog.at_level(logging.DEBUG, logger="pyconvert.handlers.dose"):
        result = Dose._get_referenced_plan_uid(dcm)

    assert result == "unknown"
    assert any(record.levelno == logging.DEBUG for record in caplog.records)


def _plan_and_beam_dose() -> Dose:
    """A dose handler holding a plan dose (key 0) and a beam-1 dose with distinct identities."""
    plan = _make_plan_dose("plan-ref", "1.2.3.plan", 10.0)
    beam = _make_beam_dose("plan-ref", 1, 7.0)
    beam.SOPInstanceUID = "1.2.3.beam1"
    beam.SeriesInstanceUID = "1.2.3.beam1.series"
    beam.StudyInstanceUID = "1.2.3.study"
    beam.FrameOfReferenceUID = "1.2.3.for"
    dose = Dose()
    dose._load_dicom_files([plan, beam])
    return dose


def test_load_dicom_records_identity_per_dose():
    """Plan and beam RTDOSE keep their own SOP/Series UIDs and summation types."""
    dose = _plan_and_beam_dose()
    assert dose.dose_summation_types == {0: "PLAN", 1: "BEAM"}
    assert dose.dose_uid_sets[0].sop_instance_uid == "1.2.3.plan"
    assert dose.dose_uid_sets[1].sop_instance_uid == "1.2.3.beam1"
    assert dose.dose_uid_sets[1].series_instance_uid == "1.2.3.beam1.series"
    assert dose.uid_set.sop_instance_uid == "1.2.3.plan"  # handler identity = plan dose


def test_save_nifti_writes_each_dose_identity_and_reads_it_back(tmp_path):
    """Each dose file carries its own UIDs and type; a beam file reloads under its beam number."""
    from pyconvert.uid.nifti import read_object_info, read_uid_extension

    dose = _plan_and_beam_dose()
    dose.save_nifti(tmp_path, save_uids=True, save_original=True)

    plan_file = tmp_path / "Dose_0_1.2.3.plan.nii.gz"
    beam_file = tmp_path / "Dose_1_1.2.3.plan.nii.gz"  # filename keeps the handler (plan) UID
    assert read_uid_extension(plan_file)[0].sop_instance_uid == "1.2.3.plan"
    assert read_uid_extension(beam_file)[0].sop_instance_uid == "1.2.3.beam1"
    assert read_object_info(plan_file) == {
        "Modality": "RTDOSE",
        "DoseSummationType": "PLAN",
        "ReferencedBeamNumber": None,
    }
    assert read_object_info(beam_file) == {
        "Modality": "RTDOSE",
        "DoseSummationType": "BEAM",
        "ReferencedBeamNumber": 1,
    }

    reloaded = Dose.from_nifti(beam_file)
    assert list(reloaded.dose_distributions) == [1]
    assert reloaded.dose_summation_types == {1: "BEAM"}
    assert reloaded.dose_uid_sets[1].sop_instance_uid == "1.2.3.beam1"
    assert np.allclose(reloaded.dose_distributions[1], 0.7)


def test_from_nifti_without_object_info_stays_plan_dose(tmp_path):
    """Files written before object_info existed still load as the plan dose (key 0)."""
    from pyconvert.uid.nifti import write_uid_extension

    dose = _plan_and_beam_dose()
    dose.save_nifti(tmp_path, save_uids=True, save_original=True)
    beam_file = tmp_path / "Dose_1_1.2.3.plan.nii.gz"
    write_uid_extension(beam_file, UIDSet(sop_instance_uid="1.2.3.plan"))  # legacy header

    reloaded = Dose.from_nifti(beam_file)
    assert list(reloaded.dose_distributions) == [0]
    assert reloaded.uid_set.sop_instance_uid == "1.2.3.plan"


# --- Dose z geometry comes from GridFrameOffsetVector --------------------------------


def _make_multi_frame_dose(offsets, slice_thickness=3.0, origin_z=30.0):
    """Build a PLAN dose mock with one frame per entry of ``offsets``."""
    dose = _make_plan_dose("plan-A", "1.2.3", 1.0)
    dose.pixel_array = np.full((len(offsets), 2, 2), 1.0, dtype=np.float64)
    dose.NumberOfFrames = len(offsets)
    dose.GridFrameOffsetVector = list(offsets)
    dose.SliceThickness = slice_thickness
    dose.ImagePositionPatient = [10.0, 20.0, origin_z]
    return dose


def _load(dose_dataset) -> Dose:
    dose = Dose()
    dose._load_dicom_files([dose_dataset])
    return dose


@pytest.mark.parametrize("slice_thickness", [5.0, None, 3.0])
def test_dose_z_voxel_size_comes_from_frame_offsets_not_slice_thickness(slice_thickness):
    # Planes are 3 mm apart whatever SliceThickness says (5 mm, empty, or 3 mm).
    dose = _load(_make_multi_frame_dose([0.0, 3.0, 6.0, 9.0], slice_thickness=slice_thickness))

    assert dose.input_voxel_size.tolist() == [2.0, 2.0, 3.0]
    assert [float(p[2]) for p in dose.image_positions] == [30.0, 33.0, 36.0, 39.0]


def test_dose_absolute_frame_offsets_are_not_added_to_the_origin_twice():
    # Absolute form: the first element equals the ImagePositionPatient z (-679).
    dose = _load(_make_multi_frame_dose([-679.0, -676.0, -673.0], origin_z=-679.0))

    assert [float(p[2]) for p in dose.image_positions] == [-679.0, -676.0, -673.0]
    assert dose.input_voxel_size[2] == 3.0


def test_dose_descending_frame_offsets_give_signed_spacing():
    dose = _load(_make_multi_frame_dose([0.0, -3.0, -6.0]))

    assert dose.input_voxel_size[2] == -3.0
    assert [float(p[2]) for p in dose.image_positions] == [30.0, 27.0, 24.0]


def test_dose_rejects_non_uniform_frame_offsets():
    with pytest.raises(ValueError, match="Non-uniform slice spacing"):
        _load(_make_multi_frame_dose([0.0, 3.0, 6.0, 12.0]))


def test_dose_rejects_ambiguous_first_frame_offset():
    with pytest.raises(ValueError, match="Ambiguous GridFrameOffsetVector"):
        _load(_make_multi_frame_dose([5.0, 8.0, 11.0]))


def test_dose_rejects_frame_offset_count_mismatch():
    dose = _make_multi_frame_dose([0.0, 3.0, 6.0])
    dose.NumberOfFrames = 4

    with pytest.raises(ValueError, match="3 entries but NumberOfFrames is 4"):
        _load(dose)


def test_dose_rejects_single_frame():
    with pytest.raises(ValueError, match="at least 2 slice positions"):
        _load(_make_multi_frame_dose([0.0]))


def test_dose_rejects_missing_frame_offset_vector():
    dose = _make_multi_frame_dose([0.0, 3.0])
    del dose.GridFrameOffsetVector

    with pytest.raises(ValueError, match="no GridFrameOffsetVector"):
        _load(dose)


def test_dose_maps_pixel_spacing_row_col_to_y_x():
    # PixelSpacing = (row spacing, column spacing): dose pixels 2 mm tall (y), 3 mm wide (x).
    dataset = _make_multi_frame_dose([0.0, 2.5, 5.0])
    dataset.PixelSpacing = [2.0, 3.0]

    assert _load(dataset).input_voxel_size.tolist() == [3.0, 2.0, 2.5]


# --- One file per slot, supported dose kinds only, Gy only ---------------------------


def _dose_of_kind(summation_type: str, value: float, sop_uid: str):
    """A plan-level dose mock of the given DoseSummationType for plan ``plan-A``."""
    dose = _make_plan_dose("plan-A", sop_uid, value)
    dose.DoseSummationType = summation_type
    return dose


def test_dose_unsupported_summation_type_is_skipped_not_stored_as_plan_dose(caplog):
    plan_dose = _dose_of_kind("PLAN", 60.0, "1.2.3.1")
    fraction_dose = _dose_of_kind("FRACTION", 2.0, "1.2.3.2")

    for ordering in ([plan_dose, fraction_dose], [fraction_dose, plan_dose]):
        dose = Dose()
        with caplog.at_level(logging.WARNING, logger="pyconvert.handlers.dose"):
            dose._load_dicom_files(ordering)

        assert set(dose.dose_distributions) == {0}
        assert float(dose.dose_distributions[0].max()) == pytest.approx(6.0)  # 60 x scaling 0.1
        assert dose.uid_set.sop_instance_uid == "1.2.3.1"
    assert any("unsupported DoseSummationType" in record.getMessage() for record in caplog.records)


def test_dose_two_plan_doses_for_one_plan_raise():
    doses = [_dose_of_kind("PLAN", 60.0, "1.2.3.1"), _dose_of_kind("PLAN", 59.0, "1.2.3.2")]

    with pytest.raises(ValueError, match="More than one RTDOSE for the plan dose"):
        Dose()._load_dicom_files(doses)


def test_dose_two_doses_for_one_beam_raise():
    doses = [_make_beam_dose("plan-A", 1, 30.0), _make_beam_dose("plan-A", 1, 31.0)]

    with pytest.raises(ValueError, match="More than one RTDOSE for beam 1"):
        Dose()._load_dicom_files(doses)


def test_dose_only_unsupported_kinds_raise():
    with pytest.raises(ValueError, match="No PLAN or BEAM RTDOSE to load"):
        Dose()._load_dicom_files([_dose_of_kind("FRACTION", 2.0, "1.2.3.2")])


@pytest.mark.parametrize("units", ["RELATIVE", None])
def test_dose_not_in_gray_raises(units):
    dose = _dose_of_kind("PLAN", 60.0, "1.2.3.1")
    if units is None:
        del dose.DoseUnits
    else:
        dose.DoseUnits = units

    with pytest.raises(ValueError, match="not 'GY'"):
        Dose()._load_dicom_files([dose])


def test_dose_plan_and_beam_doses_load_into_their_own_slots():
    doses = [
        _dose_of_kind("PLAN", 60.0, "1.2.3.1"),
        _make_beam_dose("plan-A", 1, 30.0),
        _make_beam_dose("plan-A", 2, 30.0),
    ]
    dose = Dose()
    dose._load_dicom_files(doses)

    assert set(dose.dose_distributions) == {0, 1, 2}


def test_merge_nifti_refuses_handlers_without_geometry():
    """A handler that was never loaded has no grid to compare: refused, not crashed."""
    with pytest.raises(ValueError, match="without grid geometry"):
        Dose.merge_nifti([Dose(), Dose()])


# --- Every RTDOSE of a plan must lie on one dose grid ---------------------------------------


def _plan_and_beam(**beam_changes):
    """A plan dose and a beam-1 dose on the same 2 x 2 x 2 grid; ``beam_changes`` alter the beam."""
    plan = _make_plan_dose("plan-ref", "1.2.3.plan", 10.0)
    beam = _make_beam_dose("plan-ref", 1, 7.0)
    beam.SOPInstanceUID = "1.2.3.beam1"
    for attribute, value in beam_changes.items():
        setattr(beam, attribute, value)
    return plan, beam


def _load_all(datasets) -> Dose:
    dose = Dose()
    dose._load_dicom_files(list(datasets))
    return dose


def test_beam_dose_on_the_plan_dose_grid_loads():
    dose = _load_all(_plan_and_beam())

    assert sorted(dose.dose_distributions) == [0, 1]


@pytest.mark.parametrize(
    ("beam_changes", "attribute"),
    [
        ({"ImagePositionPatient": [13.0, 20.0, 30.0]}, "ImagePositionPatient"),  # shifted 3 mm in x
        ({"ImagePositionPatient": [10.0, 20.0, 33.0]}, "ImagePositionPatient"),  # one plane up
        ({"PixelSpacing": [2.5, 2.0]}, "PixelSpacing"),
        ({"PixelSpacing": [2.0, 1.0]}, "PixelSpacing"),
        ({"GridFrameOffsetVector": [0.0, 2.5]}, "plane 1 at z"),  # other plane spacing
        ({"GridFrameOffsetVector": [0.0, -3.0]}, "plane 1 at z"),  # planes run the other way
        (
            {
                "pixel_array": np.full((3, 2, 2), 7.0),
                "NumberOfFrames": 3,
                "GridFrameOffsetVector": [0.0, 3.0, 6.0],
            },
            "grid size",
        ),
        ({"pixel_array": np.full((2, 3, 2), 7.0)}, "grid size"),  # more rows
        ({"pixel_array": np.full((2, 2, 4), 7.0)}, "grid size"),  # more columns
    ],
)
def test_beam_dose_on_another_grid_is_refused_naming_what_differs(beam_changes, attribute):
    """A beam dose on another grid raises instead of being placed on the plan dose grid."""
    datasets = _plan_and_beam(**beam_changes)

    with pytest.raises(ValueError, match="RTDOSE grids differ within one plan") as error:
        _load_all(datasets)

    message = str(error.value)
    assert attribute in message
    assert "the dose of beam 1 (SOPInstanceUID 1.2.3.beam1)" in message
    assert "the plan dose (SOPInstanceUID 1.2.3.plan)" in message


def test_beam_dose_grid_is_checked_whatever_the_file_order():
    plan, beam = _plan_and_beam(ImagePositionPatient=[13.0, 20.0, 30.0])

    with pytest.raises(ValueError, match="RTDOSE grids differ within one plan"):
        _load_all([beam, plan])


@pytest.mark.parametrize(
    "beam_changes",
    [
        {"ImagePositionPatient": [10.0004, 20.0, 29.9996]},
        {"PixelSpacing": [2.0004, 2.0]},
        {"GridFrameOffsetVector": [0.0, 3.0004]},
        {"GridFrameOffsetVector": [30.0, 33.0]},  # absolute form of the same plane positions
    ],
)
def test_difference_below_the_rounding_tolerance_or_of_notation_only_loads(beam_changes):
    dose = _load_all(_plan_and_beam(**beam_changes))

    assert sorted(dose.dose_distributions) == [0, 1]


def test_beam_doses_without_a_plan_dose_are_compared_with_the_first():
    first = _make_beam_dose("plan-ref", 1, 7.0)
    first.SOPInstanceUID = "1.2.3.beam1"
    first.SeriesInstanceUID = "1.2.3.beam1.series"
    first.StudyInstanceUID = "1.2.3.study"
    first.FrameOfReferenceUID = "1.2.3.for"
    second = _make_beam_dose("plan-ref", 2, 5.0)
    second.SOPInstanceUID = "1.2.3.beam2"

    assert sorted(_load_all([first, second]).dose_distributions) == [1, 2]

    second.ImagePositionPatient = [10.0, 26.0, 30.0]
    with pytest.raises(ValueError, match="RTDOSE grids differ within one plan") as error:
        _load_all([first, second])
    assert "the dose of beam 2 (SOPInstanceUID 1.2.3.beam2) has ImagePositionPatient" in str(
        error.value
    )
    assert "the dose of beam 1 (SOPInstanceUID 1.2.3.beam1), whose grid is used" in str(error.value)


def test_beam_dose_that_is_not_axial_is_refused():
    datasets = _plan_and_beam(ImageOrientationPatient=[0.0, 1.0, 0.0, 1.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="Non-axial ImageOrientationPatient"):
        _load_all(datasets)


def _phantom_doses(dicom_filepath):
    """The phantom's plan dose and beam dose, freshly read (both 111 x 76 x 113, 3 mm)."""
    files = sorted((dicom_filepath / "MrAlderson" / "Case1").glob("RD*.dcm"))
    datasets = [pydicom.dcmread(f) for f in files]
    assert sorted(ds.DoseSummationType for ds in datasets) == ["BEAM", "PLAN"]
    return datasets


def test_phantom_plan_and_beam_dose_share_a_grid_and_load(dicom_filepath):
    dose = _load_all(_phantom_doses(dicom_filepath))

    assert sorted(dose.dose_distributions) == [0, 1]
    assert dose.dose_distributions[0].shape == dose.dose_distributions[1].shape == (113, 76, 111)


def test_phantom_beam_dose_moved_by_one_voxel_is_refused(dicom_filepath):
    datasets = _phantom_doses(dicom_filepath)
    beam = next(ds for ds in datasets if ds.DoseSummationType == "BEAM")
    position = [float(v) for v in beam.ImagePositionPatient]
    beam.ImagePositionPatient = [position[0] + 3.0, position[1], position[2]]

    with pytest.raises(ValueError, match="RTDOSE grids differ within one plan") as error:
        _load_all(datasets)
    assert "ImagePositionPatient" in str(error.value)


# --- .npy output keeps float32 precision -----------------------------------------------------

# 60.004 Gy and 0.0123 Gy are not float16 values (60.004 rounds to 60.0 there); all are float32.
_DOSE_VALUES = np.array([[[60.004, 0.0123], [12.3456, 0.0]], [[59.99, 1.0e-4], [2.5, 61.3]]])


@pytest.mark.parametrize("save_original", [False, True])
def test_dose_save_npy_writes_float32_values_unrounded(tmp_path, save_original):
    """Values are written as float32: 60.004 Gy does not come back as 60.0 Gy (float16)."""
    dose = Dose()
    expected = _DOSE_VALUES.astype(np.float32)
    if save_original:
        dose.dose_distributions = {0: _DOSE_VALUES, 3: 2.0 * _DOSE_VALUES}
        expected_beam = (2.0 * _DOSE_VALUES).astype(np.float32)
    else:
        dose.grid_data_dict = {
            0: SimpleNamespace(data=_DOSE_VALUES),
            3: SimpleNamespace(data=2.0 * _DOSE_VALUES),
        }
        expected_beam = (2.0 * _DOSE_VALUES).astype(np.float32)

    dose.save_npy(tmp_path, save_original=save_original)

    written = np.load(tmp_path / "Dose_0.npy")
    assert written.dtype == np.float32
    assert np.array_equal(written, expected)
    assert written[0, 0, 0] != np.float16(60.004)  # what float16 would have stored
    assert np.array_equal(np.load(tmp_path / "Dose_3.npy"), expected_beam)
