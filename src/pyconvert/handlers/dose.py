"""
DoseHandler module for preprocessing DICOM RT dose data or NIfTI dose files.

This module defines the DoseHandler class, which is responsible for handling and preprocessing dose
distributions from DICOM RT files or NIfTI files as part of the radiotherapy data pipeline. The
DoseHandler class inherits from AbstractTypeHandler and provides methods for extracting, validating,
and organizing dose data for further analysis or model input.

Classes:
  - Dose: Represents and preprocesses a single dose distribution from DICOM or NIfTI.

Typical usage example::

    # From DICOM
    dose_handler = Dose.from_dicom(data_path)

    # From NIfTI
    dose_handler = Dose.from_nifti(nifti_path)
"""

import logging
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional, cast

import nibabel as nib
import numpy as np

from pyconvert.handlers.abstract_type import AbstractType
from pyconvert.handlers.data_reader import DataReader
from pyconvert.uid.nifti import read_object_info, read_uid_extension, write_uid_extension
from pyconvert.uid.set import UIDSet
from pyconvert.utils.geometry import (
    compute_uniform_slice_spacing,
    compute_voxel_origin,
    create_nifti_affine,
    nifti_affine_to_lps,
    validate_axial_orientation,
)
from pyconvert.utils.grid_data import GridData, TransformGrid

__all__ = ["Dose"]

logger = logging.getLogger(__name__)

# Absolute tolerance (mm) for classifying the first GridFrameOffsetVector element as
# zero (relative offsets) or as the ImagePositionPatient z (absolute positions).
_FRAME_OFFSET_ATOL = 1e-3
# Tolerance (mm) when comparing the grids of two RTDOSE files of one plan: origin, pixel
# spacing and plane positions. It absorbs the rounding of DICOM decimal strings only.
_GRID_ATOL_MM = 1e-3
# Tolerance for the direction cosines of two RTDOSE files of one plan.
_ORIENTATION_ATOL = 1e-6

# DoseSummationType values this handler models: the plan dose (key 0) and per-beam doses
# (keyed by referenced beam number). Other kinds (FRACTION, MULTI_PLAN, BRACHY, ...) are
# different quantities and are skipped with a warning, never stored as the plan dose.
_SUPPORTED_SUMMATION_TYPES = ("PLAN", "BEAM")


SourceFormat = Literal["dicom", "nifti"]


def _optional_str(value: object) -> str | None:
    """Return ``str(value)``, or None when the DICOM attribute is absent or empty."""
    return str(value) if value not in (None, "") else None


class Dose(AbstractType):
    """
    Represents and preprocesses a dose distribution from DICOM or NIfTI.

    The Dose class encapsulates a dose dataset, extracts relevant metadata,
    and preprocesses the dose array for further analysis or model input. It provides methods
    for validating the dose object and for constructing a GridData representation of the dose.

    Use factory methods to create instances:
        - Dose.from_dicom(): Load from DICOM files
        - Dose.from_nifti(): Load from NIfTI file

    Attributes: Referenced_Plan: The referenced RT plan sequence from the DICOM dose dataset (DICOM
    mode only).
        info (dict): Extracted information such as beam number, Gray value, and boost status.
        path (Path): Path to the dose file.
        DoseSummationType (str): Type of dose summation (e.g., "BEAM").
        ReferencedBeamNumber (int or None): Referenced beam number if applicable.
        GridData_dict (dict): Dictionary of 3D grid data representations of the dose distributions.
        source_format (str): Either "dicom" or "nifti" indicating the data source.
    """

    def __init__(self):
        """Initialize a Dose instance. Use factory methods to create instances."""
        super().__init__()
        self.data_path: Path | None = None  # Path to original data (DICOM directory or NIfTI file)
        self.source_format: SourceFormat | None = None
        self.dose_distributions: dict = {}
        self.grid_data_dict: dict = {}
        # Per-dose identity, keyed like dose_distributions (0 = plan dose, n = beam n): each
        # plan/beam RTDOSE keeps its own SOP/Series UIDs and summation type so they are written
        # to (and read back from) that dose's own NIfTI header, not the plan dose's.
        self.dose_uid_sets: dict[int, UIDSet] = {}
        self.dose_summation_types: dict[int, str] = {}

        # Geometry attributes
        self.input_voxel_size = None
        self.input_volume_size = None
        self.image_positions: list = []

        # DICOM specific attributes
        self.dicom_doses = None

        # NifTI specific attributes
        self._nifti_affine = None

    @classmethod
    def from_dicom(cls, dicom_path: Path) -> list["Dose"]:
        """
        Create Dose instances grouped by referenced RT Plan.

        Groups dose files by their ReferencedRTPLANSOPInstanceUID and creates
        one handler per plan. Each handler contains the plan dose and all
        associated beam doses.

        Args:
            dicom_path (Path): Path to directory containing RT Dose DICOM files.

        Returns:
            List of Dose instances, one per referenced RT Plan.
        """
        dicom_path = Path(dicom_path)

        # Read all dose files
        reader = DataReader(dicom_path, DICOM_module="RT Dose Storage")

        if not reader.dcm_files:
            return []

        # Group doses by their referenced plan
        plan_groups: dict[str, list] = defaultdict(list)
        for dcm in reader.dcm_files:
            ref_plan_uid = cls._get_referenced_plan_uid(dcm)
            plan_groups[ref_plan_uid].append(dcm)

        # Create one handler per plan group
        handlers = []
        for _plan_uid, dose_dcms in plan_groups.items():
            instance = cls()
            instance.data_path = dicom_path
            instance.source_format = "dicom"
            instance._load_dicom_files(dose_dcms)
            handlers.append(instance)

        return handlers

    def _load_dicom_files(self, dose_dcms: list) -> None:
        """
        Load dose data from a list of DICOM datasets (grouped by plan).

        The DoseDistributions dictionary is populated with the dose arrays from the DICOM datasets
        and ordered by their ReferencedBeamNumber if applicable. ReferencedBeamNumber 0 is always
        used for the primary plan dose.

        Only PLAN and BEAM doses are modelled. A dose of another ``DoseSummationType`` is
        skipped with a logged warning; it is never stored under key 0 as if it were the plan
        dose. Every loaded dose must be in Gy, and each
        slot (the plan dose; each beam number) may be filled by one file only.

        Args:
            dose_dcms: List of pydicom FileDataset objects for one plan's doses.

        Raises:
            ValueError: If no PLAN or BEAM dose is present, if a dose is not in ``DoseUnits``
                ``GY``, if two files claim the same slot (two plan doses, or two doses for
                one beam), or if the files do not all lie on one dose grid (see
                ``_require_same_grid``).
        """
        skipped_types = sorted(
            {
                str(dose.DoseSummationType)
                for dose in dose_dcms
                if dose.DoseSummationType not in _SUPPORTED_SUMMATION_TYPES
            }
        )
        if skipped_types:
            logger.warning(
                "Skipping %d RTDOSE object(s) with unsupported DoseSummationType %s; only %s "
                "doses are loaded.",
                sum(d.DoseSummationType not in _SUPPORTED_SUMMATION_TYPES for d in dose_dcms),
                skipped_types,
                list(_SUPPORTED_SUMMATION_TYPES),
            )
        dose_dcms = [d for d in dose_dcms if d.DoseSummationType in _SUPPORTED_SUMMATION_TYPES]
        if not dose_dcms:
            raise ValueError(
                f"No PLAN or BEAM RTDOSE to load (only DoseSummationType {skipped_types} "
                "present); these dose kinds are not supported."
            )
        for dose in dose_dcms:
            units = getattr(dose, "DoseUnits", None)
            if units != "GY":
                raise ValueError(
                    f"RTDOSE DoseUnits is {units!r}, not 'GY' (SOPInstanceUID "
                    f"{getattr(dose, 'SOPInstanceUID', '<unknown>')}); a relative dose cannot "
                    "be loaded as absolute dose."
                )
        self.dicom_doses = dose_dcms

        # Find primary (plan) dose for geometry and UIDs
        primary_dose = None
        for dose in dose_dcms:
            if dose.DoseSummationType == "PLAN":
                primary_dose = dose
                break
        if primary_dose is None:
            primary_dose = dose_dcms[0]

        self.extract_uids_from_dicom(primary_dose)
        self._extract_referenced_uids(primary_dose)

        validate_axial_orientation(
            primary_dose.ImageOrientationPatient,
            context=f"dose SOPInstanceUID {getattr(primary_dose, 'SOPInstanceUID', '<unknown>')}",
        )

        # One geometry (taken from the primary dose below) positions every dose of this
        # handler, so every other file must lie on that grid.
        for dose in dose_dcms:
            if dose is not primary_dose:
                self._require_same_grid(primary_dose, dose)

        # Extract dose distributions
        for dose in dose_dcms:
            if dose.DoseSummationType == "BEAM":
                ReferencedBeamNumber = int(
                    dose.ReferencedRTPlanSequence[0]
                    .ReferencedFractionGroupSequence[0]
                    .ReferencedBeamSequence[0]
                    .ReferencedBeamNumber
                )
            else:
                ReferencedBeamNumber = 0  # Use 0 for the primary plan dose

            if ReferencedBeamNumber in self.dose_distributions:
                slot = (
                    "the plan dose" if ReferencedBeamNumber == 0 else f"beam {ReferencedBeamNumber}"
                )
                raise ValueError(
                    f"More than one RTDOSE for {slot} of the same RT plan. The reader cannot "
                    "tell which one is intended; keep one file per plan dose and per beam in "
                    "the case folder."
                )

            scaling = np.array(dose.DoseGridScaling, dtype="float64")
            dose_array = np.array(dose.pixel_array, dtype="float64") * scaling
            dose_array = np.transpose(dose_array, (2, 1, 0))
            dose_array.flags.writeable = False
            self.dose_distributions[ReferencedBeamNumber] = dose_array
            self.dose_summation_types[ReferencedBeamNumber] = str(dose.DoseSummationType)
            sop_uid = getattr(dose, "SOPInstanceUID", None)
            if sop_uid is not None:
                self.dose_uid_sets[ReferencedBeamNumber] = UIDSet(
                    sop_instance_uid=str(sop_uid),
                    series_instance_uid=_optional_str(getattr(dose, "SeriesInstanceUID", None)),
                    study_instance_uid=_optional_str(getattr(dose, "StudyInstanceUID", None)),
                    frame_of_reference_uid=_optional_str(
                        getattr(dose, "FrameOfReferenceUID", None)
                    ),
                )

        # Extract geometry from primary dose. The frame positions and the z voxel size both
        # come from GridFrameOffsetVector. SliceThickness (0018,0050) is Type 2 (may be
        # empty) and is a nominal thickness, not the plane spacing, so it is not used.
        frame_positions = self._frame_positions_z(primary_dose)
        slice_spacing = compute_uniform_slice_spacing(
            frame_positions,
            context=f"dose SOPInstanceUID {getattr(primary_dose, 'SOPInstanceUID', '<unknown>')}",
        )
        self.input_volume_size = np.array(primary_dose.pixel_array.shape[::-1], dtype="int32")
        # DICOM PixelSpacing is (row spacing, column spacing): for an axial image the first
        # value is the y step and the second the x step. Voxel sizes here are (x, y, z).
        self.input_voxel_size = np.array(
            [
                primary_dose.PixelSpacing[1],
                primary_dose.PixelSpacing[0],
                slice_spacing,
            ],
            dtype="float64",
        )
        for frame_z in frame_positions:
            pos = np.array(primary_dose.ImagePositionPatient, dtype="float64")
            pos[2] = frame_z
            self.image_positions.append(pos)

    @staticmethod
    def _dose_label(dose) -> str:
        """Describe an RTDOSE dataset for an error message (kind, beam number, SOP UID)."""
        kind = str(getattr(dose, "DoseSummationType", "RTDOSE"))
        label = "the plan dose" if kind == "PLAN" else f"the {kind} dose"
        if kind == "BEAM":
            try:
                beam_number = int(
                    dose.ReferencedRTPlanSequence[0]
                    .ReferencedFractionGroupSequence[0]
                    .ReferencedBeamSequence[0]
                    .ReferencedBeamNumber
                )
                label = f"the dose of beam {beam_number}"
            except (AttributeError, IndexError, TypeError, ValueError):
                pass
        return f"{label} (SOPInstanceUID {getattr(dose, 'SOPInstanceUID', '<unknown>')})"

    @classmethod
    def _require_same_grid(cls, reference, other) -> None:
        """Raise unless ``other`` lies on the dose grid of ``reference``.

        The handler holds one geometry (origin, voxel size, plane positions) for the plan dose
        and every beam dose. DICOM does not require beam doses to share the plan dose's grid;
        a file on another grid is refused rather than resampled.

        Args:
            reference: The RT Dose dataset the handler takes its geometry from.
            other: Another RT Dose dataset of the same plan.

        Raises:
            ValueError: If the two differ in grid size, image position, pixel spacing, plane
                positions or image orientation (positions and spacings beyond
                ``_GRID_ATOL_MM``), naming the attribute and both values.
        """
        validate_axial_orientation(
            other.ImageOrientationPatient,
            context=f"dose SOPInstanceUID {getattr(other, 'SOPInstanceUID', '<unknown>')}",
        )

        def differs(attribute: str, value_other, value_reference) -> ValueError:
            return ValueError(
                f"RTDOSE grids differ within one plan: {cls._dose_label(other)} has "
                f"{attribute} {value_other}, but {cls._dose_label(reference)}, whose grid is "
                f"used for every dose of the plan, has {value_reference}. A dose on another "
                "grid would be placed on that grid (shifted or stretched) and is therefore "
                "not loaded."
            )

        shape_other = tuple(int(n) for n in np.shape(other.pixel_array))
        shape_reference = tuple(int(n) for n in np.shape(reference.pixel_array))
        if shape_other != shape_reference:
            raise differs("grid size (planes, rows, columns)", shape_other, shape_reference)

        comparisons = (
            ("ImagePositionPatient", "ImagePositionPatient", _GRID_ATOL_MM),
            ("PixelSpacing", "PixelSpacing", _GRID_ATOL_MM),
            ("ImageOrientationPatient", "ImageOrientationPatient", _ORIENTATION_ATOL),
        )
        for attribute, keyword, tolerance in comparisons:
            value_other = [float(v) for v in getattr(other, keyword)]
            value_reference = [float(v) for v in getattr(reference, keyword)]
            if len(value_other) != len(value_reference) or not np.allclose(
                value_other, value_reference, rtol=0.0, atol=tolerance
            ):
                raise differs(attribute, value_other, value_reference)

        planes_other = cls._frame_positions_z(other)
        planes_reference = cls._frame_positions_z(reference)
        if not np.allclose(planes_other, planes_reference, rtol=0.0, atol=_GRID_ATOL_MM):
            worst = int(np.argmax(np.abs(planes_other - planes_reference)))
            raise differs(
                f"plane {worst} at z",
                float(planes_other[worst]),
                float(planes_reference[worst]),
            )

    @staticmethod
    def _frame_positions_z(dose) -> np.ndarray:
        """Resolve the z position of every dose plane from ``GridFrameOffsetVector``.

        DICOM (PS3.3 C.8.8.3.2) allows two forms of the vector: option (a), relative
        offsets whose first element is zero (plane z = ``ImagePositionPatient`` z +
        offset), and option (b), absolute positions whose first element equals the
        ``ImagePositionPatient`` z (axial orientation only, which the caller validates).
        Both are resolved to absolute plane positions; any other first element is
        ambiguous and is rejected rather than guessed.

        Args:
            dose: The RT Dose dataset.

        Returns:
            np.ndarray: Plane z positions in mm, one per frame, in frame order.

        Raises:
            ValueError: If the vector is missing, if its length differs from
                ``NumberOfFrames``, or if its first element is neither zero nor the
                ``ImagePositionPatient`` z.
        """
        context = f"dose SOPInstanceUID {getattr(dose, 'SOPInstanceUID', '<unknown>')}"
        raw_offsets = getattr(dose, "GridFrameOffsetVector", None)
        if raw_offsets is None:
            raise ValueError(
                f"RTDOSE has no GridFrameOffsetVector; cannot position its planes ({context})."
            )
        offsets = np.atleast_1d(np.asarray(raw_offsets, dtype="float64"))
        number_of_frames = int(getattr(dose, "NumberOfFrames", offsets.size))
        if offsets.size != number_of_frames:
            raise ValueError(
                f"GridFrameOffsetVector has {offsets.size} entries but NumberOfFrames is "
                f"{number_of_frames} ({context})."
            )

        origin_z = float(dose.ImagePositionPatient[2])
        if abs(offsets[0]) <= _FRAME_OFFSET_ATOL:
            return origin_z + offsets
        if abs(offsets[0] - origin_z) <= _FRAME_OFFSET_ATOL:
            return offsets
        raise ValueError(
            f"Ambiguous GridFrameOffsetVector: its first element {offsets[0]} is neither 0 "
            f"(relative offsets) nor the ImagePositionPatient z {origin_z} (absolute "
            f"positions) ({context})."
        )

    @classmethod
    def from_nifti(
        cls,
        nifti_path: Path,
        referenced_plan: Optional["AbstractType"] = None,
    ) -> "Dose":
        """
        Create a Dose instance from a NIfTI file.

        Args:
            nifti_path (Path): Path to a NIfTI dose file (.nii or .nii.gz).
            referenced_plan (Optional[AbstractType]): Plan handler this dose references.
                                                      Used to establish UID references when loading
                                                      NIfTI files without embedded UIDs.

        Returns:
            Dose: A Dose instance loaded from NIfTI data.
        """
        instance = cls()
        instance.data_path = Path(nifti_path)
        instance.source_format = "nifti"

        nifti_img = cast(nib.Nifti1Image, nib.load(nifti_path))
        affine = nifti_img.affine
        data = np.asarray(nifti_img.dataobj, dtype="float64")

        # Geometry in DICOM LPS with positive voxel sizes (the inverse of the LPS->RAS
        # conversion applied when writing NIfTI); reversed axes are flipped to match.
        voxel_size, origin, flip_axes = nifti_affine_to_lps(affine, data.shape)
        if flip_axes:
            data = np.flip(data, axis=flip_axes).copy()
        instance.input_volume_size = np.array(data.shape, dtype=np.int32)
        instance.input_voxel_size = voxel_size

        # Generate image positions for each slice
        num_slices = data.shape[2]
        for i in range(num_slices):
            pos = np.array([origin[0], origin[1], origin[2] + i * voxel_size[2]], dtype="float64")
            instance.image_positions.append(pos)

        data.flags.writeable = False
        # A pipeline-written header says which dose this file holds; a BEAM dose goes back under
        # its beam number, everything else (incl. header-less files) under 0 = plan dose.
        object_info = read_object_info(nifti_path)
        dose_key = 0
        beam_number = object_info.get("ReferencedBeamNumber")
        if object_info.get("DoseSummationType") == "BEAM" and beam_number is not None:
            dose_key = int(beam_number)  # type: ignore[call-overload]
        instance.dose_distributions = {dose_key: data}
        if object_info.get("DoseSummationType"):
            instance.dose_summation_types[dose_key] = str(object_info["DoseSummationType"])

        # Affine of the (possibly flipped) data, in the pipeline's NIfTI convention
        instance._nifti_affine = create_nifti_affine(voxel_size, origin)

        # Load UIDs from NIfTI extension or generate new ones
        uid_set, referenced_uids = read_uid_extension(nifti_path)
        if uid_set is not None:
            instance.uid_set = uid_set
            instance.referenced_uids = referenced_uids
            instance.dose_uid_sets[dose_key] = uid_set
        else:
            # No embedded UID header: mint Series/SOP only; the owning Case assigns
            # the shared Study + Frame (Case._assign_case_identity).
            instance.generate_instance_uids()

        # Establish references from provided handlers (warns if conflicting)
        instance.set_reference(referenced_plan=referenced_plan)

        return instance

    @classmethod
    def merge_nifti(cls, doses: list["Dose"]) -> "Dose":
        """Combine single-dose NIfTI handlers of one plan into one handler.

        ``from_nifti`` loads one file (one plan or beam dose) per handler; a pipeline-written case
        holds the plan dose and its beam doses as separate files. This merges them back into the
        one-handler-per-plan layout of the DICOM path. The plan dose (key 0) becomes the base, so
        the merged handler keeps the plan dose's identity and geometry.

        Args:
            doses: Handlers loaded with :meth:`from_nifti` that belong to the same plan.

        Returns:
            Dose: The merged handler (the plan-dose handler, extended in place).

        Raises:
            ValueError: If ``doses`` is empty, a handler carries no grid geometry, the grids
                differ, or two files hold the same dose key (never silently overwritten).
        """
        if not doses:
            raise ValueError("No dose handlers to merge.")
        ordered = sorted(doses, key=lambda d: 0 if 0 in d.dose_distributions else 1)
        merged = ordered[0]
        for other in ordered[1:]:
            if (
                other.input_volume_size is None
                or other.input_voxel_size is None
                or merged.input_volume_size is None
                or merged.input_voxel_size is None
                or not other.image_positions
                or not merged.image_positions
            ):
                raise ValueError(
                    "Cannot merge dose handlers without grid geometry: "
                    f"{other.data_path} / {merged.data_path} (load them with Dose.from_nifti)."
                )
            same_grid = (
                np.array_equal(other.input_volume_size, merged.input_volume_size)
                and np.allclose(other.input_voxel_size, merged.input_voxel_size)
                and np.allclose(other.image_positions[0], merged.image_positions[0])
            )
            if not same_grid:
                raise ValueError(
                    f"Cannot merge dose files on different grids: {other.data_path} vs "
                    f"{merged.data_path}"
                )
            duplicate = set(other.dose_distributions) & set(merged.dose_distributions)
            if duplicate:
                raise ValueError(
                    f"Dose key(s) {sorted(duplicate)} present in both {other.data_path} and "
                    f"{merged.data_path}"
                )
            merged.dose_distributions.update(other.dose_distributions)
            merged.dose_uid_sets.update(other.dose_uid_sets)
            merged.dose_summation_types.update(other.dose_summation_types)
        return merged

    def _extract_referenced_uids(self, dcm) -> None:
        """Extract referenced UIDs from RTDOSE DICOM dataset.

        RTDOSE references:
        - ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID > the RTPLAN this dose is for
        """
        try:
            ref_plan_seq = getattr(dcm, "ReferencedRTPlanSequence", None)
            if ref_plan_seq and len(ref_plan_seq) > 0:
                ref_plan_sop = getattr(ref_plan_seq[0], "ReferencedSOPInstanceUID", None)
                if ref_plan_sop:
                    self.referenced_uids["ReferencedRTPlanSOPInstanceUID"] = str(ref_plan_sop)
        except (AttributeError, IndexError, TypeError):
            # Present but malformed sequence: log the dropped link at debug level.
            logger.debug(
                "Dropped RTPLAN reference: malformed ReferencedRTPlanSequence on RTDOSE dataset",
                exc_info=True,
            )

    @staticmethod
    def _get_referenced_plan_uid(dcm) -> str:
        """Extract the referenced RT Plan UID from a dose DICOM dataset."""
        try:
            ref_plan_seq = getattr(dcm, "ReferencedRTPlanSequence", None)
            if ref_plan_seq and len(ref_plan_seq) > 0:
                return str(getattr(ref_plan_seq[0], "ReferencedSOPInstanceUID", "unknown"))
        except (AttributeError, IndexError, TypeError):
            # Present but malformed sequence: log at debug level, fall back to "unknown".
            logger.debug(
                "Could not read RTPLAN reference: malformed ReferencedRTPlanSequence on "
                "RTDOSE dataset",
                exc_info=True,
            )
        return "unknown"

    def set_reference(
        self,
        referenced_plan: Optional["AbstractType"] = None,
    ) -> None:
        """Set references to other handlers, with warnings for conflicts.

        Args:
            referenced_plan: Plan this dose references.
        """
        import warnings

        if referenced_plan is not None and referenced_plan.uid_set is not None:
            existing = self.referenced_uids.get("ReferencedRTPlanSOPInstanceUID")
            new_uid = referenced_plan.uid_set.sop_instance_uid
            if existing and existing != new_uid:
                warnings.warn(
                    f"Dose already references Plan {existing}, overwriting with {new_uid}",
                    UserWarning,
                    stacklevel=2,
                )
            if new_uid:
                self.referenced_uids["ReferencedRTPlanSOPInstanceUID"] = new_uid

    def preprocess(  # type: ignore[override]  # base AbstractType.preprocess uses **kwargs
        self,
        isocenter: np.ndarray,
        output_volume_size: np.ndarray,
        output_voxel_size: np.ndarray,
        fractions: int = 1,
    ):
        """Resample all dose distributions onto a fixed output grid centred at the isocenter.

        ``Case.preprocess_all`` calls this with the default ``fractions=1``, so the dose
        keeps its native (total) magnitude; pass ``fractions`` for per-fraction dose.

        Args:
            isocenter (np.ndarray): Patient-space isocenter coordinates in mm.
            output_volume_size (np.ndarray): Number of voxels along each axis of the output volume.
            output_voxel_size (np.ndarray): Voxel size in mm for each axis of the output volume.
            fractions (int, optional): Divisor applied to the resampled dose (per-fraction
                normalisation). Defaults to 1 (total dose preserved).
        """
        # Store transformation parameters for NIfTI saving
        self.output_volume_size = output_volume_size
        self.output_voxel_size = output_voxel_size
        self.output_voxel_origin = compute_voxel_origin(
            isocenter, output_volume_size, output_voxel_size
        )

        Transformer = TransformGrid(
            output_volume_size=self.output_volume_size,
            output_voxel_size=self.output_voxel_size,
            output_voxel_origin=self.output_voxel_origin,
        )

        # Load GridData_dict with original dose and geometry, then transform
        assert self.input_voxel_size is not None  # geometry set at load
        self.grid_data_dict = {}
        if len(self.dose_distributions) <= 1:
            for dose_key, dose_array in self.dose_distributions.items():
                tmp_GridData = GridData(
                    data=dose_array,
                    voxel_size=self.input_voxel_size,
                    voxel_origin=self.image_positions[0],
                )
                self.grid_data_dict[dose_key] = Transformer(tmp_GridData, fractions=fractions)
        else:

            def _transform_dose(item):
                k, arr = item
                grid = GridData(
                    data=arr,
                    voxel_size=self.input_voxel_size,
                    voxel_origin=self.image_positions[0],
                )
                return k, Transformer(grid, fractions=fractions)

            max_workers = min(os.cpu_count() or 4, len(self.dose_distributions))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                for k, res in executor.map(_transform_dose, self.dose_distributions.items()):
                    self.grid_data_dict[k] = res

    def resample_to_reference(
        self,
        reference: AbstractType,
        fractions: int = 1,
    ):
        """
        Resample the Dose to the referenced geometry using TransformGrid, e.g., to align the dose to
        a reference CT or structure set geometry.

        The transformation to the reference geometry is defined by the reference's original geometry
        parameters, i.e. the reference's input_volume_size, input_voxel_size, and
        input_voxel_origin. If it is desired to use the reference's output geometry parameters, i.e.
        the ones after the reference has been preprocessed, then the preprocess method should be
        called on the Dose directly with the same parameters that were used to preprocess the
        reference, before calling this method. This function overwrites the current GridData_dict,
        which may be filled or unfilled beforehand, with the resampled version. If the GridData_dict
        is already filled and should be preserved, then it should be backed up before calling this
        method and restored afterwards if needed.

        Args:
            reference (AbstractType): The handler whose geometry to resample to.
            fractions (int, optional): Divisor applied to the resampled dose. E.g. for 60 Gy
                over 20 fractions, setting fractions to 20 scales the result to one fraction.
                Defaults to 1 (total dose preserved).
        """
        # Store transformation parameters for NIfTI saving.
        # The reference is an image-like handler whose geometry is populated.
        assert reference.input_volume_size is not None
        assert reference.input_voxel_size is not None
        self.output_volume_size = reference.input_volume_size
        self.output_voxel_size = reference.input_voxel_size
        self.output_voxel_origin = reference.image_positions[0]

        # Create TransformGrid for resampling to reference geometry
        Transformer = TransformGrid(
            output_volume_size=self.output_volume_size,
            output_voxel_size=self.output_voxel_size,
            output_voxel_origin=self.output_voxel_origin,
            default_pixel_value=0.0,  # Dose outside original geometry is set to 0
        )

        # Load GridData_dict with original dose and geometry, then transform
        assert self.input_voxel_size is not None  # geometry set at load
        self.grid_data_dict = {}
        for dose_key, dose_array in self.dose_distributions.items():
            tmp_GridData = GridData(
                data=dose_array,
                voxel_size=self.input_voxel_size,
                voxel_origin=self.image_positions[0],
            )

            self.grid_data_dict[dose_key] = Transformer(tmp_GridData, fractions=fractions)

    def _nifti_identity(self, dose_key: int) -> tuple[UIDSet | None, dict[str, object]]:
        """Return the UIDs and object description written to one dose's NIfTI header.

        Args:
            dose_key: Key in ``dose_distributions`` (0 = plan dose, n = beam n).

        Returns:
            tuple: ``(uid_set, object_info)`` - the dose's own UIDs (falling back to the handler's
            for doses without recorded identity) and ``{"Modality": "RTDOSE",
            "DoseSummationType", "ReferencedBeamNumber"}``.
        """
        uid_set = self.dose_uid_sets.get(dose_key, self.uid_set)
        summation = self.dose_summation_types.get(dose_key, "PLAN" if dose_key == 0 else "BEAM")
        object_info: dict[str, object] = {
            "Modality": "RTDOSE",
            "DoseSummationType": summation,
            "ReferencedBeamNumber": int(dose_key) if summation == "BEAM" else None,
        }
        return uid_set, object_info

    def propagate_original(self):
        """
        Populate grid_data_dict with the original data and set output geometry to original geometry.
        This allows working with the data in its native grid without resampling.
        """
        assert self.input_volume_size is not None
        assert self.input_voxel_size is not None
        assert len(self.image_positions) > 0

        self.output_volume_size = self.input_volume_size.copy()
        self.output_voxel_size = self.input_voxel_size.copy()
        self.output_voxel_origin = self.image_positions[0].copy()

        self.grid_data_dict = {}
        for dose_key, dose_array in self.dose_distributions.items():
            self.grid_data_dict[dose_key] = GridData(
                data=dose_array.copy(),
                voxel_size=self.input_voxel_size.copy(),
                voxel_origin=self.image_positions[0].copy(),
            )

    def save_npy(self, save_path: Path, save_uids: bool = False, save_original: bool = False):
        """Save dose distributions as NumPy .npy files.

        The values are written as float32, the type the NIfTI output uses, so ``.npy`` and
        NIfTI hold the same numbers.

        Args:
            save_path (Path): Directory in which to write the files.
            save_uids (bool, optional): Append the SOP Instance UID to each filename. Defaults to
                False.
            save_original (bool, optional): Save the original (un-resampled) dose arrays instead of
                the preprocessed ones. Defaults to False.

        Raises:
            ValueError: If save_original is False and preprocess() has not been called yet.
        """
        if not save_original and not self.grid_data_dict:
            raise ValueError(
                "Object has not yet been preprocessed, cannot save resampled version. Call preprocess() before saving the resampled version."  # noqa: E501
            )

        os.makedirs(save_path, exist_ok=True)

        if not save_original:
            for dose_key, griddata in self.grid_data_dict.items():
                file_name = (
                    f"Dose_{dose_key}.npy"
                    if not save_uids
                    else f"Dose_{dose_key}_{self.uid_set.sop_instance_uid}.npy"
                )
                np.save(save_path / file_name, griddata.data.astype(np.float32))
        else:
            for dose_key, dose_array in self.dose_distributions.items():
                file_name = (
                    f"Dose_{dose_key}.npy"
                    if not save_uids
                    else f"Dose_{dose_key}_{self.uid_set.sop_instance_uid}.npy"
                )
                np.save(save_path / file_name, dose_array.astype(np.float32))

    def save_nifti(self, save_path: Path, save_uids: bool = False, save_original: bool = False):
        """Save dose distributions as NIfTI .nii.gz files.

        Args:
            save_path (Path): Directory in which to write the files.
            save_uids (bool, optional): Append the SOP Instance UID to each filename. Defaults to
                False.
            save_original (bool, optional): Save the original (un-resampled) dose arrays instead of
                the preprocessed ones. Defaults to False.

        Raises:
            ValueError: If save_original is False and preprocess() has not been called yet.
        """
        if not save_original and not self.grid_data_dict:
            raise ValueError(
                "Object has not yet been preprocessed, cannot save resampled version. Call preprocess() before saving the resampled version."  # noqa: E501
            )

        os.makedirs(save_path, exist_ok=True)

        if not save_original:
            affine = create_nifti_affine(self.output_voxel_size, self.output_voxel_origin)
            for dose_key, griddata in self.grid_data_dict.items():
                dose_data = griddata.data.astype(np.float32)

                nifti_img = nib.Nifti1Image(dose_data, affine)

                # Code = 1 means RAH+ coordinate system from scanner
                nifti_img.header.set_qform(affine, code=1)
                nifti_img.header.set_sform(affine, code=1)
                nifti_img.header.set_data_dtype(np.float32)

                file_name = (
                    f"Dose_{dose_key}.nii.gz"
                    if not save_uids
                    else f"Dose_{dose_key}_{self.uid_set.sop_instance_uid}.nii.gz"
                )
                nib.save(nifti_img, save_path / file_name)

                # Write this dose's own UIDs and type to its NIfTI extension
                uid_set, object_info = self._nifti_identity(dose_key)
                if uid_set is not None:
                    write_uid_extension(
                        save_path / file_name,
                        uid_set,
                        nifti_img,
                        self.referenced_uids,
                        object_info=object_info,
                    )
        else:
            assert self.input_voxel_size is not None  # geometry set at load
            affine = (
                self._nifti_affine
                if self._nifti_affine is not None
                else create_nifti_affine(self.input_voxel_size, self.image_positions[0])
            )
            for dose_key, dose_array in self.dose_distributions.items():
                dose_data = dose_array.astype(np.float32)

                nifti_img = nib.Nifti1Image(dose_data, affine)

                # Code = 1 means RAH+ coordinate system from scanner
                nifti_img.header.set_qform(affine, code=1)
                nifti_img.header.set_sform(affine, code=1)
                nifti_img.header.set_data_dtype(np.float32)

                file_name = (
                    f"Dose_{dose_key}.nii.gz"
                    if not save_uids
                    else f"Dose_{dose_key}_{self.uid_set.sop_instance_uid}.nii.gz"
                )
                nib.save(nifti_img, save_path / file_name)

                # Write this dose's own UIDs and type to its NIfTI extension
                uid_set, object_info = self._nifti_identity(dose_key)
                if uid_set is not None:
                    write_uid_extension(
                        save_path / file_name,
                        uid_set,
                        nifti_img,
                        self.referenced_uids,
                        object_info=object_info,
                    )
