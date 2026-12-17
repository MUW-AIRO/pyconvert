"""Reverse-path writer: build a CT DICOM series from a processed CT handler.

Part of the DICOM reverse path (``pyconvert.writers``). ``create_ct_series_dicom``
turns a preprocessed :class:`~pyconvert.handlers.image.CT` handler into a coherent CT
image series on disk, stamping the shared case anchor (study / Frame of Reference
/ patient identity and demographics) threaded by
:mod:`pyconvert.writers.reverse_case`.
"""

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from pyconvert.handlers.image import CT

logger = logging.getLogger(__name__)

# Range of the signed 16-bit stored pixel values the CT series is written with.
_INT16_MIN, _INT16_MAX = -32768, 32767


def _to_stored_values(volume: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    """Convert a HU volume to the signed 16-bit stored values of a CT series.

    Inverts ``HU = slope * stored + intercept`` and rounds to the nearest integer (the
    quantisation DICOM's integer pixel storage implies). Values that cannot be stored are
    refused: writing them clipped or as arbitrary integers would put wrong HU into a file
    that looks valid.

    Args:
        volume: The CT volume in HU.
        slope: RescaleSlope to write.
        intercept: RescaleIntercept to write.

    Returns:
        np.ndarray: The stored values as ``int16``, shaped like ``volume``.

    Raises:
        ValueError: If the volume holds NaN or infinite values, or values whose stored form
            lies outside the signed 16-bit range.
    """
    stored = np.rint((np.asarray(volume, dtype=np.float64) - intercept) / slope)
    non_finite = int(np.count_nonzero(~np.isfinite(stored)))
    if non_finite:
        raise ValueError(
            f"The CT holds {non_finite} non-finite value(s) (NaN or infinite); it cannot be "
            "written as a CT series."
        )
    out_of_range = int(np.count_nonzero((stored < _INT16_MIN) | (stored > _INT16_MAX)))
    if out_of_range:
        raise ValueError(
            f"The CT holds {out_of_range} value(s) outside the storable range: stored values "
            f"{stored.min():.0f} .. {stored.max():.0f} (HU {float(np.min(volume)):g} .. "
            f"{float(np.max(volume)):g} with slope {slope:g}, intercept {intercept:g}) do not "
            f"fit signed 16 bit ({_INT16_MIN} .. {_INT16_MAX})."
        )
    return stored.astype(np.int16)


def create_ct_series_dicom(
    ct_handler: CT,
    patient_id: str = "12345",
    patient_name: str = "Test^Patient",
    output_dir: str | Path = "./output",
    study_instance_uid: str | None = None,
    series_instance_uid: str | None = None,
    frame_of_reference_uid: str | None = None,
    patient_sex: str = "",
    patient_birth_date: str = "",
    study_date: str | None = None,
    study_time: str | None = None,
) -> dict:
    """
    Create a DICOM CT series from a 3D CT volume, with one file per slice.

    The CT anchors the case's study and frame of reference. ``study_instance_uid`` and
    ``frame_of_reference_uid`` are taken from the explicit argument if given (the
    orchestrator passes the shared case identity), else from ``ct_handler.uid_set``,
    else minted fresh.

    The written slices are new images and form a new series: ``series_instance_uid`` is
    the explicit argument or a fresh UID, never the source series UID (which would make
    other systems merge the slices into the source series).

    Args:
        ct_handler (CT): Preprocessed CT handler with grid_data.
        patient_id (str): Patient ID to include in DICOM metadata.
        patient_name (str): Patient name to include in DICOM metadata.
        output_dir (str): Directory to save the generated DICOM files.
        study_instance_uid (str | None): StudyInstanceUID to write; if None, read
            from ``ct_handler.uid_set`` or minted fresh.
        series_instance_uid (str | None): SeriesInstanceUID to write; if None, minted
            fresh (the source series UID on ``ct_handler.uid_set`` is never reused).
        frame_of_reference_uid (str | None): FrameOfReferenceUID to write; if None,
            read from ``ct_handler.uid_set`` or minted fresh.
        patient_sex (str): PatientSex (0010,0040) to stamp on every slice. Empty
            string when unknown.
        patient_birth_date (str): PatientBirthDate (0010,0030) to stamp on every
            slice. Empty string when unknown.
        study_date (str | None): StudyDate (0008,0020) of the study the series is written
            into, ``YYYYMMDD``. An empty string writes the attribute empty (Type 2: an
            existing study whose date is not known). None uses the time of writing, which
            is right for a study that is created by this call.
        study_time (str | None): StudyTime (0008,0030), likewise.

    Returns:
        dict: The identity actually written, for cross-referencing by downstream
        writers (RTSTRUCT/RTPLAN/RTDOSE): keys ``study_instance_uid``,
        ``series_instance_uid``, ``frame_of_reference_uid``, ``patient_id`` and
        ``sop_instance_uids`` (the per-slice SOPInstanceUIDs, in slice order).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rescale_slope = float(ct_handler.slope)
    rescale_intercept = float(ct_handler.intercept)
    voxel_size = getattr(ct_handler, "output_voxel_size", None)
    voxel_origin = getattr(ct_handler, "output_voxel_origin", None)

    if voxel_size is None or voxel_origin is None or ct_handler.grid_data is None:
        raise ValueError(
            "CT handler must be preprocessed before generating DICOM output. "
            "Expected output_voxel_size, output_voxel_origin and grid_data to be set."
        )

    voxel_size = np.asarray(voxel_size, dtype=np.float64)
    voxel_origin = np.asarray(voxel_origin, dtype=np.float64)

    # Pixel spacing in DICOM is (row, column) = (y, x)
    pixel_spacing = (float(abs(voxel_size[1])), float(abs(voxel_size[0])))
    slice_spacing = float(voxel_size[2])

    # Volume comes in (x, y, z) format from GridData
    # Transpose to (z, y, x) for slice-by-slice iteration
    volume = np.transpose(ct_handler.grid_data.data, (2, 1, 0))

    # Convert HU-like data back to stored pixel values so TPS can reconstruct HU
    # CT.py applies: hu = slope * raw + intercept
    # Here we invert: raw = (hu - intercept) / slope
    bits_allocated = 16
    bits_stored = 16
    stored = _to_stored_values(volume, rescale_slope, rescale_intercept)
    # Tube voltage of the source scan, if the handler carries one (loaded from DICOM, or from
    # a pipeline-written NIfTI header). KVP is Type 2: written empty when unknown, never guessed.
    kvp = getattr(ct_handler, "source_attributes", {}).get("KVP")
    # Patient position of the source scan (HFS, HFP, FFS, ...), carried the same way. It is
    # Type 2C in the General Series Module (PS3.3 C.7.3.1): written empty when unknown. Writing
    # a default would label a prone or feet-first patient as head-first supine.
    patient_position = getattr(ct_handler, "source_attributes", {}).get("PatientPosition")
    if patient_position is None:
        logger.warning(
            "The CT carries no PatientPosition (not loaded from DICOM or from a pyconvert-written "
            "NIfTI header); the CT series is written with an empty PatientPosition."
        )

    depth, height, width = stored.shape

    # Resolve the series identity: explicit arg -> handler.uid_set -> mint fresh.
    # TODO: think about prefixes for UIDs
    uid_set = getattr(ct_handler, "uid_set", None)

    def _resolve(explicit: str | None, attr: str) -> str:
        if explicit is not None:
            return explicit
        if uid_set is not None and getattr(uid_set, attr, None) is not None:
            return getattr(uid_set, attr)
        return generate_uid()

    study_uid = _resolve(study_instance_uid, "study_instance_uid")
    # A new series for the newly written images; never the source series of the handler.
    series_uid = series_instance_uid if series_instance_uid is not None else generate_uid()
    frame_of_ref_uid = _resolve(frame_of_reference_uid, "frame_of_reference_uid")

    # Collect the per-slice SOPInstanceUIDs so downstream writers can cross-reference.
    sop_instance_uids: list[str] = []

    now = datetime.now()
    # The series is created now, whatever study it goes into.
    series_date = now.strftime("%Y%m%d")
    series_time = now.strftime("%H%M%S.%f")
    if study_date is None:
        study_date = series_date
    if study_time is None:
        study_time = series_time

    # Create one DICOM file per slice
    for i in range(depth):
        # Create file meta information
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = pydicom.uid.CTImageStorage  # CT Image Storage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        # Create the FileDataset instance
        sop_instance_uid = file_meta.MediaStorageSOPInstanceUID
        sop_instance_uids.append(str(sop_instance_uid))
        filename = output_dir / f"CT_slice_{i + 1:03d}.dcm"

        file_ds = FileDataset(
            filename_or_obj=str(filename),
            dataset={},
            file_meta=file_meta,
            preamble=b"\0" * 128,
            is_implicit_VR=False,
            is_little_endian=True,
        )

        # Patient Information, shared by all objects of the case so a TPS does not warn
        # about inconsistent demographics.
        file_ds.PatientName = patient_name
        file_ds.PatientID = patient_id
        file_ds.PatientBirthDate = patient_birth_date
        file_ds.PatientSex = patient_sex

        # Study Information
        file_ds.StudyInstanceUID = study_uid
        file_ds.StudyDate = study_date
        file_ds.StudyTime = study_time
        file_ds.StudyID = "1"

        # Series Information
        file_ds.SeriesInstanceUID = series_uid
        file_ds.SeriesNumber = "1"
        file_ds.SeriesDescription = "CT Series"
        file_ds.Modality = "CT"
        file_ds.SeriesDate = series_date
        file_ds.SeriesTime = series_time

        # Frame of Reference
        file_ds.FrameOfReferenceUID = frame_of_ref_uid

        # SOP Class and Instance UIDs
        file_ds.SOPClassUID = pydicom.uid.CTImageStorage  # CT Image Storage
        file_ds.SOPInstanceUID = sop_instance_uid

        # Image Information
        file_ds.ImageType = ["DERIVED", "SECONDARY"]
        file_ds.Rows = height
        file_ds.Columns = width
        file_ds.SamplesPerPixel = 1
        file_ds.PhotometricInterpretation = "MONOCHROME2"
        file_ds.BitsAllocated = bits_allocated
        file_ds.BitsStored = bits_stored
        file_ds.HighBit = bits_stored - 1
        file_ds.PixelRepresentation = 1

        # Pixel Spacing (row spacing, column spacing)
        file_ds.PixelSpacing = [str(pixel_spacing[0]), str(pixel_spacing[1])]

        # Image Position Patient - defines the position of the first voxel
        # Use voxel_origin as base and add slice offset
        file_ds.ImagePositionPatient = [
            float(voxel_origin[0]),
            float(voxel_origin[1]),
            float(voxel_origin[2] + i * slice_spacing),
        ]

        file_ds.PatientPosition = "" if patient_position is None else str(patient_position)
        file_ds.InstanceNumber = str(i + 1)
        file_ds.AcquisitionNumber = "1"

        # Image Orientation Patient - defines the direction cosines
        file_ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

        # Slice Location
        file_ds.SliceLocation = float(voxel_origin[2] + i * slice_spacing)
        file_ds.SliceThickness = str(abs(slice_spacing))
        file_ds.RescaleIntercept = str(rescale_intercept)
        file_ds.RescaleSlope = str(rescale_slope)

        # Display metadata written as generic defaults. RescaleType="HU" is correct (the
        # reverse of CT.py's slope/intercept is HU); WindowCenter/Width are soft-tissue
        # viewing presets and do not affect the reconstructed HU volume or geometry.
        file_ds.RescaleType = "HU"
        file_ds.WindowCenter = "40"
        file_ds.WindowWidth = "400"
        file_ds.KVP = None if kvp is None else f"{float(kvp):g}"

        file_ds.SmallestImagePixelValue = int(stored[i, :, :].min())
        file_ds.LargestImagePixelValue = int(stored[i, :, :].max())

        # Add pixel data for this slice
        file_ds.PixelData = stored[i, :, :].tobytes()

        # Save the file
        file_ds.save_as(str(filename), enforce_file_format=True)
        logger.info("DICOM slice %03d saved to %s", i + 1, filename)

    return {
        "study_instance_uid": str(study_uid),
        "series_instance_uid": str(series_uid),
        "frame_of_reference_uid": str(frame_of_ref_uid),
        "patient_id": patient_id,
        "sop_instance_uids": sop_instance_uids,
    }


# Example usage
if __name__ == "__main__":
    # Use example patient data
    data_path = "tests/example_data/dicom/MrAlderson"

    ct_handler = CT.from_dicom(
        dicom_path=Path(data_path),
    )[0]
    assert isinstance(ct_handler, CT)

    # Preprocess using manually set parameters from example patient plan
    ct_handler.preprocess(
        isocenter=np.array([5.149291, -174.8227, -608.7299]),
        output_volume_size=np.array([128, 128, 128]),
        output_voxel_size=np.array([3.125, 3.125, 3.125]),
    )

    # ct_handler.save_nifti(save_path=Path("tests/example_data/tmp/"))

    create_ct_series_dicom(
        ct_handler=ct_handler,
        output_dir="tests/example_data/tmp/GeneAlderson",
        patient_id="TRAINING02",
        patient_name="Alderson^Michl",
    )
