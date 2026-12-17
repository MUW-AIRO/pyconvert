"""
Image module for preprocessing medical images in DICOM or NIfTI format.

This module defines the AbstractImage base class and concrete subclasses (CT, MRI, Image)
for handling and preprocessing medical images as part of the DICOM RT data pipeline.
AbstractImage provides shared functionality for loading, preprocessing, and saving image data,
while subclasses configure modality-specific behaviour via class attributes.

Classes:
  - AbstractImage: Base class with all general image processing logic.
  - CT: Handles CT images (default pixel value -1024 HU).
  - MRI: Handles MRI images (default pixel value 0).
  - Image: Generic image handler for any other modality.

Typical usage example::

    # CT from DICOM
    ct = CT.from_dicom(data_path)

    # MRI from NIfTI
    mri = MRI.from_nifti(nifti_path)

    # Generic image from NIfTI
    img = Image.from_nifti(nifti_path)
"""

import os
from collections import defaultdict
from pathlib import Path
from typing import Literal, cast

import nibabel as nib
import numpy as np

from pyconvert.handlers.abstract_type import AbstractType
from pyconvert.handlers.data_reader import DataReader
from pyconvert.uid.nifti import read_object_info, read_uid_extension, write_uid_extension
from pyconvert.utils.geometry import (
    compute_uniform_slice_spacing,
    compute_voxel_origin,
    create_nifti_affine,
    nifti_affine_to_lps,
    validate_series_slices,
)
from pyconvert.utils.grid_data import GridData, TransformGrid

__all__ = ["AbstractImage", "CT", "MRI", "Image"]


SourceFormat = Literal["dicom", "nifti"]


class AbstractImage(AbstractType):
    """
    Base class for medical image handlers (CT, MRI, generic Image).

    Provides shared logic for loading images from DICOM directories or NIfTI files,
    preprocessing (rescaling, resampling), and saving to NumPy / NIfTI formats.
    Subclasses configure modality-specific behaviour through class attributes.

    Class Attributes:
        dicom_module (str): DICOM SOP Class name used by DataReader (e.g. "CT Image Storage").
        default_pixel_value (float): Background pixel value used during resampling.
        file_prefix (str): Prefix for saved files (e.g. "CT" > "CT.npy", "CT.nii.gz").
        has_rescale (bool): Whether DICOM data carries RescaleSlope / RescaleIntercept.
        nifti_modality (str | None): DICOM Modality written to the NIfTI UID header's
            ``object_info`` (e.g. "CT"), so header-aware readers can classify the file; None
            for generic images, which are written without it.
        carried_attributes (dict[str, type]): DICOM attributes of the source slices that are
            carried through the pipeline (DICOM -> handler -> NIfTI ``object_info`` -> handler
            -> DICOM writer), with the Python type they are held as. They describe the
            acquisition, are not derivable from the voxel data, and would otherwise have to be
            invented when DICOM is written back (e.g. ``KVP`` for CT).

    Instance Attributes:
        dicom_files (list): List of DICOM slice objects (DICOM mode only).
        slope (float): Rescale slope for pixel value normalization.
        intercept (float): Rescale intercept for pixel value normalization.
        GridData (GridData): 3D grid data representation of the image series.
        source_format (str): Either "dicom" or "nifti" indicating the data source.
    """

    dicom_module: str = ""
    default_pixel_value: float = 0.0
    file_prefix: str = "image"
    has_rescale: bool = False
    nifti_modality: str | None = None
    carried_attributes: dict[str, type] = {}

    def __init__(self):
        """Initialize an AbstractImage instance. Use factory methods to create instances."""
        super().__init__()
        self.data_path: Path | None = None  # Path to original data (DICOM directory or NIfTI file)
        self.source_format: SourceFormat | None = None

        # Geometry and image data attributes
        self.input_volume_size: np.ndarray | None = None
        self.input_voxel_size: np.ndarray | None = None
        self.image_positions: list[np.ndarray] = []
        self.image_array: np.ndarray | None = None
        self.grid_data: GridData | None = None
        self.slope = 1.0
        self.intercept = 0.0
        # Values of ``carried_attributes`` known for this image (keyword -> value). A keyword
        # is absent when the source does not state it unambiguously; it is never guessed.
        self.source_attributes: dict[str, object] = {}

        # Output-grid geometry, set by preprocess()/resample_to_reference().
        self.output_volume_size: np.ndarray | None = None
        self.output_voxel_size: np.ndarray | None = None
        self.output_voxel_origin: np.ndarray | None = None

        # DICOM-specific attributes
        self.dicom_files: list | None = None

        # NIfTI-specific attributes
        self._nifti_affine: np.ndarray | None = None

    @classmethod
    def from_dicom(cls, dicom_path: Path) -> list["AbstractImage"]:
        """
        Create instances for all series in a DICOM directory.

        Groups files by SeriesInstanceUID and creates one handler per series.
        This supports cases with multiple CT scans (e.g., planning CT + adaptive CT).

        Args:
            dicom_path (Path): Path to directory containing DICOM files.

        Returns:
            List of handler instances, one per unique SeriesInstanceUID.
        """
        dicom_path = Path(dicom_path)

        # Read all files matching this modality
        reader = DataReader(dicom_path, DICOM_module=cls.dicom_module)

        if not reader.dcm_files:
            return []

        # Group files by SeriesInstanceUID
        series_groups: dict[str, list] = defaultdict(list)
        for dicom_file in reader.dcm_files:
            series_uid = getattr(dicom_file, "SeriesInstanceUID", "unknown")
            series_groups[str(series_uid)].append(dicom_file)

        # Create one handler per series
        handlers = []
        for _series_uid, dicom_files in series_groups.items():
            instance = cls()
            instance.data_path = dicom_path
            instance.source_format = "dicom"
            instance._load_dicom_files(dicom_files)
            handlers.append(instance)

        return handlers

    def _load_dicom_files(self, dicom_files: list) -> None:
        """
        Load data from a list of pre-filtered DICOM datasets.

        This is used by from_dicom_all() to load a specific series.

        Args:
            dicom_files: List of pydicom FileDataset objects (already filtered by series).
        """
        # Sort by SliceLocation or ImagePositionPatient (if SliceLocation not available) to ensure correct order  # noqa: E501
        if all(hasattr(dicom, "SliceLocation") for dicom in dicom_files):
            dicom_files.sort(key=lambda s: float(s.SliceLocation))
        elif all(hasattr(dicom, "ImagePositionPatient") for dicom in dicom_files):
            dicom_files.sort(key=lambda s: float(s.ImagePositionPatient[2]))

        self.dicom_files = dicom_files

        # Extract UIDs from first slice
        first_slice = dicom_files[0]
        self.extract_uids_from_dicom(first_slice)
        self.source_attributes = self._read_carried_attributes(dicom_files)

        # Every slice on the first slice's grid (orientation, in-plane origin, pixel spacing,
        # matrix size), not only the first one.
        validate_series_slices(
            dicom_files,
            context=f"series {getattr(first_slice, 'SeriesInstanceUID', '<unknown>')}",
        )

        if len(dicom_files) < 2:
            raise ValueError("Need at least 2 slices for volumetric data!")

        # One spacing for the whole stack, taken over its full extent; a missing slice or
        # variable spacing raises instead of being stacked at the wrong heights.
        slice_spacing = compute_uniform_slice_spacing(
            [float(dicom.ImagePositionPatient[2]) for dicom in dicom_files],
            context=f"series {getattr(first_slice, 'SeriesInstanceUID', '<unknown>')}",
        )
        # DICOM PixelSpacing is (row spacing, column spacing): for an axial image the first
        # value is the y step and the second the x step. Voxel sizes here are (x, y, z).
        self.input_voxel_size = np.array(
            [first_slice.PixelSpacing[1], first_slice.PixelSpacing[0], slice_spacing],
            dtype=np.float32,
        )
        rows, columns = first_slice.Rows, first_slice.Columns

        self.image_array = np.zeros((len(dicom_files), rows, columns), dtype="float64")
        for ind, item in enumerate(dicom_files):
            self.image_array[ind] = np.array(item.pixel_array, dtype="float64")
            self.image_positions.append(np.array(item.ImagePositionPatient, dtype="float64"))
        # Transpose from (z,y,x) to (x,y,z)
        self.input_volume_size = np.array(self.image_array.shape[::-1], dtype=np.int32)

        if self.has_rescale:
            # RescaleSlope/RescaleIntercept are Type 1 in the CT Image Module, so no
            # defaults are substituted. They are stated per slice and may differ between
            # slices; each slice is converted with its own values.
            missing = [
                index
                for index, dcm_slice in enumerate(dicom_files)
                if not hasattr(dcm_slice, "RescaleSlope")
                or not hasattr(dcm_slice, "RescaleIntercept")
            ]
            if missing:
                raise ValueError(
                    "DICOM series is missing RescaleSlope/RescaleIntercept on slice(s) "
                    f"{missing[:10]}; cannot rescale to HU (series "
                    f"{getattr(first_slice, 'SeriesInstanceUID', '<unknown>')})"
                )
            slopes = np.array([float(s.RescaleSlope) for s in dicom_files], dtype="float64")
            intercepts = np.array([float(s.RescaleIntercept) for s in dicom_files], dtype="float64")
            # The first slice's values are kept as the handler's: the CT writer re-encodes the
            # whole volume with one slope and intercept (and refuses values that do not fit).
            self.slope = float(slopes[0])
            self.intercept = float(intercepts[0])
            self.image_array = self.image_array * slopes[:, None, None] + intercepts[:, None, None]

        # Transpose from (z,y,x) to (x,y,z)
        self.image_array = np.transpose(self.image_array, (2, 1, 0))
        self.image_array.flags.writeable = False

    @classmethod
    def from_nifti(cls, nifti_path: Path) -> "AbstractImage":
        """
        Create an instance from a NIfTI file.

        Args:
            nifti_path (Path): Path to a NIfTI file (.nii or .nii.gz).

        Returns:
            An instance of the calling class loaded from NIfTI data.
        """
        instance = cls()
        instance.data_path = Path(nifti_path)
        instance.source_format = "nifti"

        # Load NIfTI file
        nifti_img = cast(nib.Nifti1Image, nib.load(nifti_path))
        affine = nifti_img.affine
        data = np.asarray(nifti_img.dataobj, dtype="float64")

        instance.image_array = data
        instance.image_array.flags.writeable = False

        # For NIfTI, typically no rescaling needed (already in HU / intensity)
        instance.slope = 1.0
        instance.intercept = 0.0

        # Geometry in DICOM LPS with positive voxel sizes (the inverse of the LPS->RAS
        # conversion applied when writing NIfTI); reversed axes are flipped to match.
        voxel_size, origin, flip_axes = nifti_affine_to_lps(affine, data.shape)
        if flip_axes:
            instance.image_array = np.flip(instance.image_array, axis=flip_axes).copy()
            instance.image_array.flags.writeable = False
        instance.input_volume_size = np.array(data.shape, dtype=np.int32)
        instance.input_voxel_size = voxel_size

        # Generate image positions for each slice (z dimension)
        num_slices = instance.image_array.shape[2]  # z dimension after transpose
        for i in range(num_slices):
            pos = np.array([origin[0], origin[1], origin[2] + i * voxel_size[2]], dtype="float64")
            instance.image_positions.append(pos)

        # Affine of the (possibly flipped) data, in the pipeline's NIfTI convention
        instance._nifti_affine = create_nifti_affine(voxel_size, origin)

        # Load UIDs from NIfTI extension or generate new ones
        uid_set, referenced_uids = read_uid_extension(nifti_path)
        if uid_set is not None:
            instance.uid_set = uid_set
            instance.referenced_uids = referenced_uids
        else:
            # No embedded UID header: mint Series/SOP only; the owning Case assigns
            # the shared Study + Frame (Case._assign_case_identity).
            instance.generate_instance_uids()

        # Acquisition attributes a pipeline-written header carries (absent in other NIfTI).
        object_info = read_object_info(nifti_path) if cls.carried_attributes else {}
        for keyword, value_type in cls.carried_attributes.items():
            if object_info.get(keyword) is not None:
                instance.source_attributes[keyword] = value_type(object_info[keyword])

        return instance

    @classmethod
    def _read_carried_attributes(cls, dicom_files: list) -> dict[str, object]:
        """Read this class's ``carried_attributes`` from the slices of one series.

        An attribute is carried only when every slice states it and all slices agree; an
        empty, missing or varying value is left out, because a single value for the volume
        would then be a guess.

        Args:
            dicom_files: The pydicom datasets of one image series.

        Returns:
            dict[str, object]: Keyword -> value (converted to the declared type).
        """
        carried: dict[str, object] = {}
        for keyword, value_type in cls.carried_attributes.items():
            values = [getattr(dicom, keyword, None) for dicom in dicom_files]
            if any(value is None or value == "" for value in values):
                continue
            converted = {value_type(value) for value in values}
            if len(converted) == 1:
                carried[keyword] = converted.pop()
        return carried

    def _sort_files(self, attr: str):
        """
        Sort DICOM files based on a specific attribute.

        Args:
            attr (str): The DICOM attribute to sort by.
        """
        assert self.dicom_files is not None  # DICOM mode only; set before sorting
        self.dicom_files.sort(key=lambda x: getattr(x, attr))

    def preprocess(  # type: ignore[override]  # base AbstractType.preprocess uses **kwargs
        self,
        isocenter: np.ndarray | None = None,  # TODO: doesn't it cause errors if isocenter is None?
        output_volume_size: np.ndarray | None = None,
        output_voxel_size: np.ndarray | None = None,
    ):
        """
        Preprocess the image by rescaling pixel values and resampling onto a
        uniform grid centred on the given isocenter.
        """
        # Resampling requires an isocenter and output grid geometry; the None
        # defaults are placeholders (see TODO above), not a valid call.
        assert isocenter is not None
        assert output_volume_size is not None and output_voxel_size is not None
        assert self.image_array is not None and self.input_voxel_size is not None
        # Load GridData with original image and geometry
        self.grid_data = GridData(
            data=self.image_array,
            voxel_size=self.input_voxel_size,
            voxel_origin=self.image_positions[0],
        )
        # Store transformation parameters for NIfTI saving
        # These are not the same as the original image voxel origin (i.e. image_positions[0])
        # and resolution (i.e. voxel_size) from the DICOM/NIfTI file
        self.output_volume_size = output_volume_size
        self.output_voxel_size = output_voxel_size
        self.output_voxel_origin = compute_voxel_origin(
            isocenter, output_volume_size, output_voxel_size
        )

        Transformer = TransformGrid(
            output_volume_size=self.output_volume_size,
            output_voxel_size=self.output_voxel_size,
            output_voxel_origin=self.output_voxel_origin,
            default_pixel_value=self.default_pixel_value,
        )

        self.grid_data = Transformer(self.grid_data)

    def resample_to_reference(
        self,
        reference: AbstractType,
    ):
        """
        Resample the image to the referenced geometry using TransformGrid.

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
        """
        # Store voxel origin and resolution of the output grid (i.e. after resampling).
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
            default_pixel_value=self.default_pixel_value,
        )

        # Load GridData with original image and geometry, then transform
        assert self.image_array is not None and self.input_voxel_size is not None  # set at load
        self.grid_data = GridData(
            data=self.image_array,
            voxel_size=self.input_voxel_size,
            voxel_origin=self.image_positions[0],
        )
        self.grid_data = Transformer(self.grid_data)

    def propagate_original(self):
        """
        Populate grid_data with the original data and set output geometry to original geometry.
        This allows working with the data in its native grid without resampling.
        """
        assert self.image_array is not None
        assert self.input_volume_size is not None
        assert self.input_voxel_size is not None
        assert len(self.image_positions) > 0

        self.output_volume_size = self.input_volume_size.copy()
        self.output_voxel_size = self.input_voxel_size.copy()
        self.output_voxel_origin = self.image_positions[0].copy()

        self.grid_data = GridData(
            data=self.image_array.copy(),
            voxel_size=self.input_voxel_size.copy(),
            voxel_origin=self.image_positions[0].copy(),
        )

    def save_npy(self, save_path: Path, save_uids: bool = False, save_original: bool = False):
        """Save the image volume as a NumPy .npy file.

        The values are written as float32, the type the NIfTI output uses, so ``.npy`` and
        NIfTI hold the same numbers.

        Args:
            save_path (Path): Directory in which to write the file.
            save_uids (bool, optional): Append the SOP Instance UID to the filename. Defaults to
                False.
            save_original (bool, optional): Save the original (un-resampled) image instead of
                the preprocessed volume. Defaults to False.

        Raises:
            ValueError: If save_original is False and preprocess() has not been called yet.
        """
        if not save_original and self.grid_data is None:
            raise ValueError(
                "Object has not yet been preprocessed, cannot save resampled version. Call preprocess() before saving the resampled version."  # noqa: E501
            )

        os.makedirs(save_path, exist_ok=True)

        file_name = (
            f"{self.file_prefix}.npy"
            if not save_uids
            else f"{self.file_prefix}_{self.uid_set.sop_instance_uid}.npy"
        )

        if not save_original:
            assert self.grid_data is not None  # guaranteed by the guard above
            np.save(save_path / file_name, self.grid_data.data.astype(np.float32))
        else:
            assert self.image_array is not None  # set at load
            np.save(save_path / file_name, self.image_array.astype(np.float32))

    def save_nifti(self, save_path: Path, save_uids: bool = False, save_original: bool = False):
        """Save the image volume as a NIfTI .nii.gz file.

        Args:
            save_path (Path): Directory in which to write the file.
            save_uids (bool, optional): Append the SOP Instance UID to the filename. Defaults to
                False.
            save_original (bool, optional): Save the original (un-resampled) image instead of
                the preprocessed volume. Defaults to False.

        Raises:
            ValueError: If save_original is False and preprocess() has not been called yet.
        """
        if not save_original and self.grid_data is None:
            raise ValueError(
                "Object has not yet been preprocessed, cannot save resampled version. Call preprocess() before saving the resampled version."  # noqa: E501
            )

        os.makedirs(save_path, exist_ok=True)

        if not save_original:
            # grid_data (and thus the output geometry) is guaranteed by the guard above.
            assert self.grid_data is not None
            assert self.output_voxel_size is not None and self.output_voxel_origin is not None
            affine = create_nifti_affine(self.output_voxel_size, self.output_voxel_origin)
            img_data = self.grid_data.data.astype(np.float32)
        else:
            assert self.image_array is not None and self.input_voxel_size is not None  # set at load
            affine = (
                self._nifti_affine
                if self._nifti_affine is not None
                else create_nifti_affine(self.input_voxel_size, self.image_positions[0])
            )
            img_data = self.image_array.astype(np.float32)

        nifti_img = nib.Nifti1Image(img_data, affine)

        # Code = 1 means RAH+ coordinate system from scanner
        nifti_img.header.set_qform(affine, code=1)
        nifti_img.header.set_sform(affine, code=1)
        nifti_img.header.set_data_dtype(np.float32)

        file_name = (
            f"{self.file_prefix}.nii.gz"
            if not save_uids
            else f"{self.file_prefix}_{self.uid_set.sop_instance_uid}.nii.gz"
        )
        nib.save(nifti_img, save_path / file_name)

        # Write UIDs (and, for CT/MR, the modality and the carried acquisition attributes) to
        # the NIfTI extension
        if self.uid_set is not None:
            write_uid_extension(
                save_path / file_name,
                self.uid_set,
                nifti_img,
                self.referenced_uids,
                object_info=(
                    {"Modality": self.nifti_modality, **self.source_attributes}
                    if self.nifti_modality
                    else None
                ),
            )


class CT(AbstractImage):
    """
    CT image handler.

    Configures AbstractImage for CT data:
      - DICOM SOP Class: "CT Image Storage"
      - Default pixel value: -1024.0 (air in Hounsfield Units)
      - File prefix: "CT"
      - Reads RescaleSlope / RescaleIntercept from DICOM headers.
      - Carries the tube voltage (``KVP``) and the ``PatientPosition`` (HFS, FFP, ...) of
        the source scan, so a CT written back to DICOM states the real values (or none)
        instead of invented ones.
    """

    dicom_module: str = "CT Image Storage"
    nifti_modality: str | None = "CT"
    carried_attributes: dict[str, type] = {"KVP": float, "PatientPosition": str}
    default_pixel_value: float = -1024.0
    file_prefix: str = "CT"
    has_rescale: bool = True

    # TODO: Implement HU - density conversions


class MRI(AbstractImage):
    """
    MRI image handler.

    Configures AbstractImage for MR data:
      - DICOM SOP Class: "MR Image Storage"
      - Default pixel value: 0.0
      - File prefix: "MRI"
      - No RescaleSlope / RescaleIntercept in standard MR DICOM.
    """

    dicom_module: str = "MR Image Storage"
    nifti_modality: str | None = "MR"
    carried_attributes: dict[str, type] = {"PatientPosition": str}
    default_pixel_value: float = 0.0
    file_prefix: str = "MRI"
    has_rescale: bool = False


class Image(AbstractImage):
    """
    Generic image handler for any modality not covered by CT or MRI.

    By default uses a zero background pixel value and writes files with the
    prefix "image". Override class attributes or pass a custom ``dicom_module``
    when loading modalities that require it.

    Example::

        class PET(Image):
            dicom_module = "Positron Emission Tomography Image Storage"
            file_prefix = "PET"
    """

    dicom_module: str = ""
    default_pixel_value: float = 0.0
    file_prefix: str = "image"
    has_rescale: bool = False
