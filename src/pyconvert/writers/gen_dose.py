"""Reverse-path writer: build an RTDOSE from a processed Dose handler.

Part of the DICOM reverse path (``pyconvert.writers``). ``create_dose_dicom`` writes
a preprocessed :class:`~pyconvert.handlers.dose.Dose` handler back to an RTDOSE
object, resolving the plan/dose cross-references (the plan ``DoseReferenceUID``
and the FractionGroup ``ReferencedDoseReferenceNumber``) against the source
RTPLAN rather than hardcoding them.
"""

import logging
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from pyconvert.handlers.dose import Dose

logger = logging.getLogger(__name__)


def _resolve_target_roi_number(plan_ds: Dataset, target_roi_number: int | None) -> int | None:
    """Resolve the target ROI number for a generated PLAN dose reference.

    Resolution order: the ``ReferencedROINumber`` of the first ``TARGET`` entry in the
    plan's ``DoseReferenceSequence``, then the caller-supplied ``target_roi_number``.
    Returns None when neither is available; the caller then writes a reference without
    an ROI instead of guessing one.

    Args:
        plan_ds (Dataset): The RT plan dataset (may or may not carry a
            ``DoseReferenceSequence``).
        target_roi_number (int | None): A target ROI number supplied by the caller.

    Returns:
        int | None: The resolved target ROI number, or None if none is available.
    """
    for item in getattr(plan_ds, "DoseReferenceSequence", None) or []:
        if getattr(item, "DoseReferenceType", None) == "TARGET":
            roi = getattr(item, "ReferencedROINumber", None)
            if roi is not None:
                return int(roi)
    if target_roi_number is not None:
        return int(target_roi_number)
    return None


def _resolve_target_dose_reference_number(plan_ds: Dataset) -> int | None:
    """Resolve the ``DoseReferenceNumber`` the FractionGroup reference must point at.

    Prefers the first ``TARGET`` entry in the plan's ``DoseReferenceSequence`` (the
    prescription the plan dose realises), falling back to the first entry that carries
    a ``DoseReferenceNumber``. Returns None when no entry carries a
    ``DoseReferenceNumber``; the caller then leaves the FractionGroup reference unchanged.

    Args:
        plan_ds (Dataset): The RT plan dataset carrying the (preserved or freshly
            built) ``DoseReferenceSequence``.

    Returns:
        int | None: The ``DoseReferenceNumber`` to reference, or None if none exists.
    """
    dose_refs = getattr(plan_ds, "DoseReferenceSequence", None) or []
    for item in dose_refs:
        if getattr(item, "DoseReferenceType", None) == "TARGET":
            number = getattr(item, "DoseReferenceNumber", None)
            if number is not None:
                return int(number)
    for item in dose_refs:
        number = getattr(item, "DoseReferenceNumber", None)
        if number is not None:
            return int(number)
    return None


def create_dose_dicom(
    dose_handler: Dose,
    beam_ref_number: int = 0,
    rt_plan_path: str | None = None,
    output_dir: str | Path = "./output",
    output_filename: str | Path | None = None,
    study_instance_uid: str | None = None,
    series_instance_uid: str | None = None,
    frame_of_reference_uid: str | None = None,
    patient_id: str | None = None,
    patient_name: str | None = None,
    target_roi_number: int | None = None,
    patient_sex: str | None = None,
    patient_birth_date: str | None = None,
    update_plan: bool = False,
) -> dict:
    """
    Create a DICOM Dose series from a 3D Dose volume.

    The plan file at ``rt_plan_path`` is read for the references and the identity, and is
    left untouched unless ``update_plan`` is set.

    Study, frame of reference and patient identity come from the explicit arguments if
    given (the orchestrator passes the shared case identity), otherwise from the linked
    RT plan. The dose always references the plan's SOPInstanceUID, so ``rt_plan_path``
    is required.

    Args:
        dose_handler (Dose): Preprocessed Dose handler with grid_data.
        beam_ref_number (int): Reference number for the beam. 0 is full plan dose.
        rt_plan_path (str | None): Path to the RT plan DICOM file (required; used
            for the plan SOP reference, fraction count, and identity fallback).
        output_dir (str | Path): Directory to save the generated DICOM files.
        output_filename (str | Path | None): Filename for the generated DICOM file.
            Defaults to ``"generated_rtdose.dcm"`` when ``beam_ref_number == 0``,
            and ``"generated_rtdose_beam_{beam_ref_number}.dcm"`` otherwise.
        study_instance_uid (str | None): Anchor StudyInstanceUID; if None, read
            from the plan.
        series_instance_uid (str | None): SeriesInstanceUID; if None, minted fresh. It is
            never read from the plan: an RTDOSE in the RTPLAN's series would put two kinds
            of object into one series.
        frame_of_reference_uid (str | None): Anchor FrameOfReferenceUID; if None,
            read from the plan.
        patient_id (str | None): Anchor PatientID; if None, read from the plan.
        patient_name (str | None): Anchor PatientName; if None, read from the plan.
        target_roi_number (int | None): Target ROI number to reference when the plan
            carries no ``DoseReferenceSequence`` and a minimal PLAN dose reference
            must be created. When None and no target ROI can be resolved, a SITE
            reference without a ``ReferencedROINumber`` is written.
        patient_sex (str | None): Anchor PatientSex; if None, read from the plan.
        patient_birth_date (str | None): Anchor PatientBirthDate; if None, read from
            the plan.
        update_plan (bool): For a PLAN dose only: also make the plan file at
            ``rt_plan_path`` self-consistent for this dose - add a dose reference if the plan
            has none and point its fraction group at an existing dose reference - and save it
            back in place if that changed anything. Meant for a plan this pipeline has just
            written (``write_case_dicom`` sets it). Default False: the plan file is not
            written to.

    Returns:
        dict: The identity actually written: keys ``study_instance_uid``,
        ``series_instance_uid``, ``sop_instance_uid``, ``frame_of_reference_uid``,
        ``patient_id``, and ``path``.

    Raises:
        ValueError: If ``rt_plan_path`` is not given, or if the dose to write contains NaN,
            infinite, or negative values. An RTDOSE stores unsigned integers and cannot
            represent them; what an unchecked conversion stores instead depends on the CPU.
            The check runs before any file is written or the plan file is touched.
        KeyError: If ``beam_ref_number`` is not a key of ``dose_handler.grid_data_dict``.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if rt_plan_path is None:
        raise ValueError("rt_plan_path must be provided to link Dose to RT Plan.")
    plan_ds = pydicom.dcmread(rt_plan_path)

    if beam_ref_number not in dose_handler.grid_data_dict:
        raise KeyError(
            f"beam_ref_number {beam_ref_number} not found in dose_handler.grid_data_dict "
            f"(available keys: {sorted(dose_handler.grid_data_dict.keys())})"
        )

    if beam_ref_number == 0:
        summation_type = "PLAN"
    else:
        summation_type = "BEAM"
    dose_grid = dose_handler.grid_data_dict[beam_ref_number]

    # GridData stores data in (x, y, z); transpose to (z, y, x) for DICOM frames
    dose_volume = np.transpose(dose_grid.data, (2, 1, 0))

    rows, cols = int(dose_volume.shape[1]), int(dose_volume.shape[2])
    num_frames = int(dose_volume.shape[0])

    # uint16 storage scaling. ``dose_volume`` is the total plan dose; DoseGridScaling is
    # sized to its maximum so the full uint16 range is used and read-back
    # (stored * DoseGridScaling) is within DoseGridScaling / 2 of the input.
    #
    # Only finite, non-negative dose can be stored. The float -> uint16 cast of a NaN,
    # infinity or negative value is undefined (CPU-dependent), so such input is rejected.
    if not np.all(np.isfinite(dose_volume)):
        raise ValueError(
            f"Dose {beam_ref_number} contains NaN or infinite values; it cannot be written "
            "to an RTDOSE."
        )
    min_dose = float(np.min(dose_volume))
    if min_dose < 0.0:
        raise ValueError(
            f"Dose {beam_ref_number} contains negative values (minimum {min_dose} Gy); an "
            "RTDOSE stores unsigned integers and cannot represent negative dose."
        )
    max_dose = float(np.max(dose_volume))
    if max_dose > 0.0:
        dose_scaling = max_dose / (2**16 - 1)
        stored = np.rint(dose_volume / dose_scaling).astype(np.uint16)
    else:
        # An all-zero dose (e.g. a beam that does not reach this grid) is legitimate: there
        # is no maximum to scale to, so store zeros under a unit scaling instead of dividing
        # by zero and writing DoseGridScaling = 0.
        dose_scaling = 1.0
        stored = np.zeros(dose_volume.shape, dtype=np.uint16)

    # Read RT plan to get metadata for UIDs and patient info
    plan = pydicom.dcmread(rt_plan_path)

    # Resolve identity: explicit arg (orchestrator) -> read from the linked plan
    # (standalone). The plan SOP is always referenced below regardless of source.
    study_uid = study_instance_uid if study_instance_uid is not None else plan.StudyInstanceUID
    # The dose is its own series: a series holds one modality, so the plan's is not used.
    series_uid = series_instance_uid if series_instance_uid is not None else generate_uid()
    frame_of_ref_uid = (
        frame_of_reference_uid if frame_of_reference_uid is not None else plan.FrameOfReferenceUID
    )
    dose_patient_id = patient_id if patient_id is not None else plan.PatientID
    dose_patient_name = patient_name if patient_name is not None else plan.PatientName
    # PatientSex/PatientBirthDate: explicit anchor arg -> the linked plan's value.
    dose_patient_sex = patient_sex if patient_sex is not None else plan.PatientSex
    dose_patient_birth_date = (
        patient_birth_date if patient_birth_date is not None else plan.PatientBirthDate
    )
    sop_instance_uid = generate_uid()

    now = datetime.now()
    study_date = plan.StudyDate
    study_time = plan.StudyTime

    # Create file meta information
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = pydicom.uid.RTDoseStorage
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    if output_filename is not None:
        filename = output_dir / output_filename
    elif beam_ref_number == 0:
        filename = output_dir / "generated_rtdose.dcm"
    else:
        filename = output_dir / f"generated_rtdose_beam_{beam_ref_number}.dcm"

    file_ds = FileDataset(
        filename_or_obj=str(filename),
        dataset={},
        file_meta=file_meta,
        preamble=b"\0" * 128,
        is_implicit_VR=False,
        is_little_endian=True,
    )

    # Patient Information
    file_ds.PatientName = dose_patient_name
    file_ds.PatientID = dose_patient_id
    file_ds.PatientBirthDate = dose_patient_birth_date
    file_ds.PatientSex = dose_patient_sex

    # Study Information
    file_ds.StudyInstanceUID = study_uid
    file_ds.StudyDate = study_date
    file_ds.StudyTime = study_time
    file_ds.StudyID = plan.StudyID

    # Series Information
    file_ds.SeriesInstanceUID = series_uid
    file_ds.SeriesNumber = plan.SeriesNumber
    # SeriesDescription (0008,103E) is Type 3 (optional); copy it only when the
    # source plan carries it, otherwise leave it absent to preserve fidelity.
    if "SeriesDescription" in plan:
        file_ds.SeriesDescription = plan.SeriesDescription
    file_ds.Modality = "RTDOSE"
    file_ds.SeriesDate = now.strftime("%Y%m%d")
    file_ds.SeriesTime = now.strftime("%H%M%S.%f")

    # Frame of Reference
    file_ds.FrameOfReferenceUID = frame_of_ref_uid

    # SOP Class and Instance UIDs
    file_ds.SOPClassUID = pydicom.uid.RTDoseStorage
    file_ds.SOPInstanceUID = sop_instance_uid

    # Image Information
    file_ds.Rows = rows
    file_ds.Columns = cols
    file_ds.SamplesPerPixel = 1
    file_ds.PhotometricInterpretation = "MONOCHROME2"
    file_ds.BitsAllocated = 16
    file_ds.BitsStored = 16
    file_ds.HighBit = 15
    file_ds.PixelRepresentation = 0
    file_ds.NumberOfFrames = str(num_frames)

    # Geometry, from the preprocessed Dose attributes
    pixel_spacing = dose_handler.output_voxel_size[:2]
    slice_spacing = float(dose_handler.output_voxel_size[2])
    voxel_origin = dose_handler.output_voxel_origin
    # A dose stored top-down has a negative z step. The frame offsets below keep that sign
    # (it is what places the frames); a thickness is a size and is written positive.
    file_ds.SliceThickness = abs(slice_spacing)
    # pixel_spacing holds the (x, y) voxel size; DICOM PixelSpacing is (row spacing,
    # column spacing) = (y, x) for an axial grid, so the two values are written swapped.
    file_ds.PixelSpacing = [float(pixel_spacing[1]), float(pixel_spacing[0])]
    file_ds.ImagePositionPatient = [
        float(voxel_origin[0]),
        float(voxel_origin[1]),
        float(voxel_origin[2]),
    ]
    file_ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    file_ds.GridFrameOffsetVector = [float(i * slice_spacing) for i in range(num_frames)]

    # Dose
    file_ds.DoseUnits = "GY"
    file_ds.DoseType = "PHYSICAL"
    file_ds.DoseSummationType = summation_type
    file_ds.DoseGridScaling = float(dose_scaling)
    file_ds.TissueHeterogeneityCorrection = "IMAGE"

    # Pixel Data
    file_ds.PixelData = stored.tobytes()

    # Link dose back to plan
    file_ds.ReferencedRTPlanSequence = [Dataset()]
    file_ds.ReferencedRTPlanSequence[0].ReferencedSOPClassUID = plan_ds.SOPClassUID
    file_ds.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID = plan_ds.SOPInstanceUID

    if summation_type == "PLAN" and not update_plan:
        # The dose references the plan (above); the plan file itself is not touched.
        pass
    elif summation_type == "PLAN":
        plan_before = deepcopy(plan_ds)
        # Link the PLAN dose into the plan (not required by DICOM, but useful). An
        # existing DoseReferenceSequence (with its prescription) is kept as is; a new
        # entry is created only when none exists.
        #
        # DoseReferenceUID (300A,0013) identifies the dose reference (prescription), not
        # an RTDOSE instance (DICOM PS3.3 C.8.8.14), so it is never set to the RTDOSE
        # SOPInstanceUID. The dose -> plan link is ReferencedRTPlanSequence, set above.
        existing_dose_refs = getattr(plan_ds, "DoseReferenceSequence", None)
        if not existing_dose_refs or len(existing_dose_refs) == 0:
            # The plan has no DoseReferenceSequence: build a minimal target reference
            # for the FractionGroup to point at, with its own DoseReferenceUID. The
            # target ROI number is resolved, not assumed to be 1.
            plan_ds.DoseReferenceSequence = [Dataset()]
            dose_ref = plan_ds.DoseReferenceSequence[0]
            dose_ref.DoseReferenceNumber = 1
            dose_ref.DoseReferenceType = "TARGET"
            # A new dose-reference UID, distinct from the RTDOSE SOPInstanceUID.
            dose_ref.DoseReferenceUID = generate_uid()

            resolved_roi = _resolve_target_roi_number(plan_ds, target_roi_number)
            if resolved_roi is None:
                # No target ROI available. ReferencedROINumber is Type 1C (required for
                # POINT/VOLUME, absent for SITE), so write a SITE reference without one.
                logger.warning(
                    "gen_dose: no target ROI number resolvable for the generated PLAN "
                    "DoseReference (plan has no prescription and none was supplied); "
                    "emitting a SITE reference without a ReferencedROINumber instead of "
                    "fabricating ROINumber=1."
                )
                dose_ref.DoseReferenceStructureType = "SITE"
                dose_ref.DoseReferenceDescription = "Generated plan dose"
            else:
                dose_ref.DoseReferenceStructureType = "VOLUME"
                dose_ref.ReferencedROINumber = int(resolved_roi)

        # Point the FractionGroup at a dose reference that exists in the
        # DoseReferenceSequence. An existing fraction-group reference is kept (only its
        # number is corrected); a new one is created only when none exists.
        target_dose_ref_number = _resolve_target_dose_reference_number(plan_ds)
        fraction_group = plan_ds.FractionGroupSequence[0]
        existing_fg_refs = getattr(fraction_group, "ReferencedDoseReferenceSequence", None)
        if existing_fg_refs and len(existing_fg_refs) > 0:
            # Preserve the source reference (incl. any TargetPrescriptionDose); only
            # correct its number to a real DoseReferenceNumber.
            if target_dose_ref_number is not None:
                existing_fg_refs[0].ReferencedDoseReferenceNumber = int(target_dose_ref_number)
        elif target_dose_ref_number is not None:
            # No source fraction-group reference: create one.
            fg_ref = Dataset()
            fg_ref.ReferencedDoseReferenceNumber = int(target_dose_ref_number)
            fraction_group.ReferencedDoseReferenceSequence = [fg_ref]
        # Save only when the plan really changed: a plan that already carries its dose
        # reference and fraction-group link is left byte-for-byte as it is.
        if plan_ds != plan_before:
            plan_ds.save_as(rt_plan_path, enforce_file_format=True)
            logger.info("Updated RT Plan at %s to reference generated dose.", rt_plan_path)
    else:
        # BEAM dose references the beam within the RT Plan's fraction group
        # (DICOM PS 3.3 Table C.8-38 RT Dose Module: ReferencedFractionGroupSequence
        # is nested within ReferencedRTPlanSequence[0]).
        fraction_group_number = 1
        for fg in getattr(plan_ds, "FractionGroupSequence", []) or []:
            for b in getattr(fg, "ReferencedBeamSequence", []) or []:
                if getattr(b, "ReferencedBeamNumber", None) == beam_ref_number:
                    fraction_group_number = int(getattr(fg, "FractionGroupNumber", 1))
                    break

        beam_ref = Dataset()
        beam_ref.ReferencedBeamNumber = int(beam_ref_number)
        fg_ref = Dataset()
        fg_ref.ReferencedFractionGroupNumber = int(fraction_group_number)
        fg_ref.ReferencedBeamSequence = [beam_ref]
        file_ds.ReferencedRTPlanSequence[0].ReferencedFractionGroupSequence = [fg_ref]

    file_ds.save_as(str(filename), enforce_file_format=True)
    logger.info("RT Dose saved to %s", filename)

    return {
        "study_instance_uid": str(study_uid),
        "series_instance_uid": str(series_uid),
        "sop_instance_uid": str(sop_instance_uid),
        "frame_of_reference_uid": str(frame_of_ref_uid),
        "patient_id": str(dose_patient_id),
        "path": str(filename),
    }


# Example usage
if __name__ == "__main__":
    # Use example patient data
    data_path = "tests/example_data/dicom/MrAlderson"
    plan_path = "tests/example_data/tmp/GeneAlderson/generated_rtplan.dcm"

    dose_handler = Dose.from_dicom(
        dicom_path=Path(data_path),
    )[0]
    # Preprocess using manually set parameters from example patient plan.
    # Without fractions= the dose keeps its total magnitude.
    dose_handler.preprocess(
        isocenter=np.array([5.149291, -174.8227, -608.7299]),
        output_volume_size=np.array([128, 128, 128]),
        output_voxel_size=np.array([3.125, 3.125, 3.125]),
    )

    create_dose_dicom(
        dose_handler=dose_handler,
        rt_plan_path=plan_path,
        beam_ref_number=0,
        output_dir="tests/example_data/tmp/GeneAlderson",
        update_plan=True,  # plan_path is a generated plan, not an original
    )

    # Write beam dose if beam 1 exists in the handler
    if 1 in dose_handler.grid_data_dict:
        create_dose_dicom(
            dose_handler=dose_handler,
            rt_plan_path=plan_path,
            beam_ref_number=1,
            output_dir="tests/example_data/tmp/GeneAlderson",
        )
