"""Identity coherence of a case written back to DICOM.

Writes the MrAlderson phantom back to DICOM via ``write_case_dicom`` in both identity
modes and checks the emitted files form one coherent DICOM case: a single
``StudyInstanceUID``, ``FrameOfReferenceUID`` and ``PatientID`` across CT / RTSTRUCT /
RTPLAN / RTDOSE, with resolving cross-references (RTSTRUCT->CT, RTPLAN->RTSTRUCT,
RTDOSE->RTPLAN). Only identity is checked here, not clinical validity.
"""

from datetime import datetime
from pathlib import Path

import pydicom
import pytest

MODES = ["reuse", "generate"]


def _read_case(case_dir: Path):
    """Read every written DICOM object back from a case directory."""
    ct = [pydicom.dcmread(p, force=True) for p in sorted(case_dir.glob("CT_slice_*.dcm"))]
    struct = pydicom.dcmread(case_dir / "generated_rtstruct.dcm", force=True)
    plan = pydicom.dcmread(case_dir / "generated_rtplan.dcm", force=True)
    dose = pydicom.dcmread(case_dir / "generated_rtdose.dcm", force=True)
    return ct, struct, plan, dose


def _identity_sets(ct, struct, plan, dose):
    """Collect the distinct Study / Frame / Patient identifiers across all objects."""
    studies = {d.StudyInstanceUID for d in ct} | {
        struct.StudyInstanceUID,
        plan.StudyInstanceUID,
        dose.StudyInstanceUID,
    }
    frames = {d.FrameOfReferenceUID for d in ct} | {
        struct.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID,
        plan.FrameOfReferenceUID,
        dose.FrameOfReferenceUID,
    }
    patients = {d.PatientID for d in ct} | {
        struct.PatientID,
        plan.PatientID,
        dose.PatientID,
    }
    return studies, frames, patients


@pytest.mark.parametrize("mode", MODES)
def test_written_case_shares_one_identity(reverse_written_case_dirs, mode):
    """Both modes emit a single Study + Frame + Patient across every object."""
    ct, struct, plan, dose = _read_case(reverse_written_case_dirs[mode])
    assert len(ct) > 0, "no CT slices were written"

    studies, frames, patients = _identity_sets(ct, struct, plan, dose)
    assert len(studies) == 1, f"[{mode}] multiple StudyInstanceUIDs: {studies}"
    assert len(frames) == 1, f"[{mode}] multiple FrameOfReferenceUIDs: {frames}"
    assert len(patients) == 1, f"[{mode}] multiple PatientIDs: {patients}"


@pytest.mark.parametrize("mode", MODES)
def test_written_case_shares_one_patient_demographic(reverse_written_case_dirs, mode):
    """Every written object agrees on PatientName, PatientSex and PatientBirthDate.

    A TPS warns about inconsistent patient demographics when the imported objects
    disagree on name, sex or date of birth. All three are taken from the source CT and
    shared by every writer, so for MrAlderson the agreed values must be the source
    values ("ALDERSON^Michl^^^" / "M" / "20071212"), not empty fields or the
    ``PatientID`` ("TRAINING02") used as a name.

    Args:
        reverse_written_case_dirs: Written-case directories keyed by identity mode.
        mode (str): The identity mode under test ("reuse" or "generate").
    """
    ct, struct, plan, dose = _read_case(reverse_written_case_dirs[mode])

    names = {str(d.PatientName) for d in ct} | {
        str(struct.PatientName),
        str(plan.PatientName),
        str(dose.PatientName),
    }
    sexes = {str(d.PatientSex) for d in ct} | {
        str(struct.PatientSex),
        str(plan.PatientSex),
        str(dose.PatientSex),
    }
    births = {str(d.PatientBirthDate) for d in ct} | {
        str(struct.PatientBirthDate),
        str(plan.PatientBirthDate),
        str(dose.PatientBirthDate),
    }
    assert len(names) == 1, f"[{mode}] inconsistent PatientName across objects: {names}"
    assert len(sexes) == 1, f"[{mode}] inconsistent PatientSex across objects: {sexes}"
    assert len(births) == 1, f"[{mode}] inconsistent PatientBirthDate across objects: {births}"
    # The agreed values are the MrAlderson source demographics.
    assert names == {"ALDERSON^Michl^^^"}, f"[{mode}] PatientName {names} != source"
    assert sexes == {"M"}, f"[{mode}] PatientSex {sexes} != source 'M'"
    assert births == {"20071212"}, f"[{mode}] PatientBirthDate {births} != source '20071212'"


@pytest.mark.parametrize("mode", MODES)
def test_written_case_cross_references_resolve(reverse_written_case_dirs, mode):
    """RTSTRUCT->CT, RTPLAN->RTSTRUCT and RTDOSE->RTPLAN references all resolve."""
    ct, struct, plan, dose = _read_case(reverse_written_case_dirs[mode])

    ct_sops = {d.SOPInstanceUID for d in ct}
    struct_ct_refs = {
        img.ReferencedSOPInstanceUID
        for ref in struct.ReferencedFrameOfReferenceSequence
        for study in ref.RTReferencedStudySequence
        for series in study.RTReferencedSeriesSequence
        for img in series.ContourImageSequence
    }
    assert struct_ct_refs, f"[{mode}] RTSTRUCT references no CT images"
    assert struct_ct_refs <= ct_sops, (
        f"[{mode}] RTSTRUCT->CT refs do not resolve to written CT SOPs"
    )

    assert (
        plan.ReferencedStructureSetSequence[0].ReferencedSOPInstanceUID == struct.SOPInstanceUID
    ), f"[{mode}] RTPLAN does not reference the written RTSTRUCT"
    assert dose.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID == plan.SOPInstanceUID, (
        f"[{mode}] RTDOSE does not reference the written RTPLAN"
    )


def test_generate_mode_mints_fresh_identity(reverse_written_case_dirs):
    """generate mode mints an identity distinct from the reused (source) identity."""
    reuse_study = pydicom.dcmread(
        sorted(reverse_written_case_dirs["reuse"].glob("CT_slice_*.dcm"))[0], force=True
    ).StudyInstanceUID
    generate_study = pydicom.dcmread(
        sorted(reverse_written_case_dirs["generate"].glob("CT_slice_*.dcm"))[0], force=True
    ).StudyInstanceUID
    assert generate_study != reuse_study


def test_coherence_check_detects_mismatch(reverse_written_case_dirs):
    """Corrupting one object's Study makes the coherence check fail."""
    ct, struct, plan, dose = _read_case(reverse_written_case_dirs["reuse"])

    # Unmutated: coherent.
    studies, _, _ = _identity_sets(ct, struct, plan, dose)
    assert len(studies) == 1

    # Mutate the plan's Study -> the same check now reports incoherence.
    plan.StudyInstanceUID = "1.2.3.4.5.6.7.8.9"
    studies_broken, _, _ = _identity_sets(ct, struct, plan, dose)
    assert len(studies_broken) == 2


# --- Series: every written series is a new one; study date: one value for the case ---------


def _source_objects(dicom_filepath) -> list[pydicom.Dataset]:
    """Headers of every object of the source phantom case (CT, RTSTRUCT, RTPLAN, RTDOSE)."""
    source_dir = dicom_filepath / "MrAlderson" / "Case1"
    return [pydicom.dcmread(p, stop_before_pixels=True) for p in sorted(source_dir.glob("*.dcm"))]


def _written_doses(case_dir: Path) -> list[pydicom.Dataset]:
    return [pydicom.dcmread(p, force=True) for p in sorted(case_dir.glob("generated_rtdose*.dcm"))]


@pytest.mark.parametrize("mode", MODES)
def test_every_written_series_is_new_and_holds_one_kind_of_object(
    reverse_written_case_dirs, dicom_filepath, mode
):
    """Also in reuse mode: new images under a source series UID would be merged into that
    series by any system that holds the originals."""
    ct, struct, plan, _ = _read_case(reverse_written_case_dirs[mode])
    doses = _written_doses(reverse_written_case_dirs[mode])
    source_series = {str(ds.SeriesInstanceUID) for ds in _source_objects(dicom_filepath)}

    ct_series = {str(d.SeriesInstanceUID) for d in ct}
    dose_series = {str(d.SeriesInstanceUID) for d in doses}
    assert len(ct_series) == 1, "the written CT slices must form ONE series"
    assert len(dose_series) == 1, "the doses of one write share one series"
    written = [*ct_series, str(struct.SeriesInstanceUID), str(plan.SeriesInstanceUID), *dose_series]
    assert len(set(written)) == 4, f"[{mode}] two kinds of object share a series: {written}"
    assert not set(written) & source_series, f"[{mode}] a source SeriesInstanceUID was reused"
    # New instances as well.
    source_instances = {str(ds.SOPInstanceUID) for ds in _source_objects(dicom_filepath)}
    assert not {str(d.SOPInstanceUID) for d in [*ct, struct, plan, *doses]} & source_instances


def test_reuse_mode_still_writes_into_the_source_study_and_frame(
    reverse_written_case_dirs, dicom_filepath
):
    source_ct = next(ds for ds in _source_objects(dicom_filepath) if ds.Modality == "CT")
    ct, _, plan, dose = _read_case(reverse_written_case_dirs["reuse"])

    for written in (ct[0], plan, dose):
        assert written.StudyInstanceUID == source_ct.StudyInstanceUID
        assert written.FrameOfReferenceUID == source_ct.FrameOfReferenceUID


@pytest.mark.parametrize("mode", MODES)
def test_written_case_states_one_study_date_and_time(reverse_written_case_dirs, mode):
    ct, struct, plan, _ = _read_case(reverse_written_case_dirs[mode])
    objects = [*ct, struct, plan, *_written_doses(reverse_written_case_dirs[mode])]

    assert len({str(d.StudyDate) for d in objects}) == 1
    assert len({str(d.StudyTime) for d in objects}) == 1


def test_reuse_mode_keeps_the_source_study_date_and_time(reverse_written_case_dirs, dicom_filepath):
    """The study exists already; it does not get the day of the conversion as its date."""
    source_ct = next(ds for ds in _source_objects(dicom_filepath) if ds.Modality == "CT")
    ct, struct, plan, dose = _read_case(reverse_written_case_dirs["reuse"])

    assert str(source_ct.StudyDate) != datetime.now().strftime("%Y%m%d")  # a real past date
    for written in (ct[0], struct, plan, dose):
        assert str(written.StudyDate) == str(source_ct.StudyDate)
        assert str(written.StudyTime) == str(source_ct.StudyTime)
    # The series is new and is dated by the write.
    assert str(ct[0].SeriesDate) != str(source_ct.StudyDate)


def test_generate_mode_dates_the_new_study_by_the_write(reverse_written_case_dirs, dicom_filepath):
    """Including the plan, which is deep-copied from the source."""
    source_ct = next(ds for ds in _source_objects(dicom_filepath) if ds.Modality == "CT")
    ct, struct, plan, dose = _read_case(reverse_written_case_dirs["generate"])

    for written in (ct[0], struct, plan, dose):
        assert str(written.StudyDate) == str(ct[0].SeriesDate)  # the day of the write
        assert str(written.StudyDate) != str(source_ct.StudyDate)
