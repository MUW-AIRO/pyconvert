"""
StructureSetHandler module for handling DICOM RT Structure Set data or NIfTI mask files.

This module defines the StructureSetHandler class, which is responsible for extracting, processing,
and organizing structure set (ROI) information from DICOM RT Structure Set files or NIfTI mask files
as part of the preprocessing pipeline. It integrates with RTSTRUCTBuilder and RTSTRUCT utilities to
generate masks for relevant ROIs (e.g., PTV, bladder, rectum, femoral heads, body) and constructs 3D
grid data representations for further analysis or model input.

Classes:
  - StructureSet: Handles the extraction and processing of structure set data for a patient.
  - Structure: Container for a single ROI/structure.

Typical usage example::

    # From DICOM
    structure_handler = StructureSet.from_dicom(data_path)

    # From NIfTI masks
    structure_handler = StructureSet.from_nifti(
        mask_dir, roi_mapping={"PTV": "mask_PTVT_427.nii.gz"}
    )
"""

import json
import logging
import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Optional, cast

import nibabel as nib
import numpy as np
from pydicom import FileDataset, dcmread

from pyconvert.handlers.abstract_type import AbstractType
from pyconvert.handlers.data_reader import DataReader
from pyconvert.rt_utils.rtstruct import RTSTRUCT
from pyconvert.rt_utils.rtstruct_builder import RTSTRUCTBuilder
from pyconvert.uid.nifti import read_uid_extension, write_uid_extension
from pyconvert.uid.set import UIDSet
from pyconvert.utils.geometry import (
    compute_uniform_slice_spacing,
    compute_voxel_origin,
    create_nifti_affine,
    nifti_affine_to_lps,
    validate_series_slices,
)
from pyconvert.utils.grid_data import GridData, TransformGrid
from pyconvert.utils.nifti_roi_meta import (
    read_roi_meta_dict,
    read_roi_meta_extension,
    write_roi_meta_extension,
)
from pyconvert.utils.roi_harmonizer import ROIHarmonizer

__all__ = ["StructureSet", "Structure"]

logger = logging.getLogger(__name__)

SourceFormat = Literal["dicom", "nifti"]


def _load_structure_worker(struct_args, geometry_args):
    """Worker function for parallel structure loading."""
    (
        original_name,
        canonical_name,
        number,
        roi_type,
        material,
        physical_properties,
        rtstruct,
    ) = struct_args
    input_volume_size, input_voxel_size, image_positions = geometry_args
    try:
        raw_mask = rtstruct.get_roi_mask_by_name(original_name)
        structure = Structure.from_dicom(
            name=canonical_name,
            mask=raw_mask,
            rtstruct=rtstruct,
            input_volume_size=input_volume_size,
            input_voxel_size=input_voxel_size,
            image_positions=image_positions,
            number=number,
            roi_type=roi_type,
            material=material,
            physical_properties=physical_properties,
        )
        return canonical_name, structure, None
    except Exception as e:
        return original_name, None, str(e)


class StructureSet(AbstractType):
    """
    Handles the extraction, processing, and organization of structure set (ROI) data.

    The StructureSetHandler class is responsible for extracting, processing, and organizing
    structure set (ROI) information from DICOM RT Structure Set files or NIfTI mask files as part of
    the preprocessing pipeline. It integrates with RTSTRUCTBuilder and RTSTRUCT utilities (for
    DICOM) to generate masks for relevant ROIs (e.g., PTV, bladder, rectum, femoral heads, body) and
    constructs 3D grid data representations for further analysis or model input.

    Use factory methods to create instances:
        - StructureSet.from_dicom(): Load from DICOM files
        - StructureSet.from_nifti(): Load from NIfTI mask files

    Attributes:
        rt_struct_path (str): Path to the RT Structure Set file (DICOM mode only).
        rtstruct (RTSTRUCT): RTSTRUCT object for mask extraction (DICOM mode only).
        roi_name_map (dict): Mapping {original_roi_name: canonical_roi_name}.
        roi_number_map (dict): Mapping {ROINumber: original_roi_name} (DICOM ingest only).
        structures (dict): Dictionary mapping ROI number to Structure objects.
        source_format (str): Either "dicom" or "nifti" indicating the data source.
    """

    def __init__(self):
        """Initialize a StructureSet instance. Use factory methods to create instances."""
        super().__init__()
        self.data_path: Path | None = (
            None  # Path to original data (RTStruct file or NIfTI mask directory)
        )
        self.source_format: SourceFormat | None = None

        self.roi_config_path: Path | None = None
        self.roi_name_map: dict[str, str] = {}
        # {ROINumber: original_roi_name}, populated from the RTSTRUCT on DICOM ingest.
        # Keyed by ROINumber because ROINames are not guaranteed unique.
        self.roi_number_map: dict[int, str] = {}
        # Keyed by ROI number (ROINumber for DICOM; header-provided or assigned
        # for NIfTI, see Structure.number).
        self.roi_type_map: dict[int, str] = {}
        # {ROINumber: MaterialID / material name}, populated from RTROIObservationsSequence
        # on DICOM ingest.
        self.roi_material_map: dict[int, str] = {}
        # {ROINumber: physical_properties dict}, populated from ROIPhysicalPropertiesSequence.
        self.roi_physical_properties_map: dict[int, dict[str, Any]] = {}
        # Keyed by ROI number, mapping to Structure objects.
        self.structures: dict[int, Any] = {}

        # Geometry attributes
        self.input_volume_size: np.ndarray | None = None
        self.input_voxel_size: np.ndarray | None = None
        self.image_positions: list[
            np.ndarray
        ] = []  # List of mask positions for each slice (z dimension)

        # DICOM specific attributes
        self.dicom_series_path: Path | None = None
        self.rtstruct: RTSTRUCT | None = None

        # NiFTI-specific attributes
        self._nifti_affine: np.ndarray | None = None

    def _extract_referenced_uids(self, dcm) -> None:
        """Extract referenced UIDs from RTSTRUCT DICOM dataset.

        RTSTRUCT references:
        - ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID
        - ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
            .RTReferencedSeriesSequence[0].SeriesInstanceUID
        """
        try:
            ref_for_seq = getattr(dcm, "ReferencedFrameOfReferenceSequence", None)
            if ref_for_seq and len(ref_for_seq) > 0:
                # Get FrameOfReferenceUID from the referenced sequence
                ref_for_uid = getattr(ref_for_seq[0], "FrameOfReferenceUID", None)
                if ref_for_uid:
                    self.referenced_uids["ReferencedFrameOfReferenceUID"] = str(ref_for_uid)

                # Get SeriesInstanceUID of the referenced image series
                rt_ref_study_seq = getattr(ref_for_seq[0], "RTReferencedStudySequence", None)
                if rt_ref_study_seq and len(rt_ref_study_seq) > 0:
                    rt_ref_series_seq = getattr(
                        rt_ref_study_seq[0], "RTReferencedSeriesSequence", None
                    )
                    if rt_ref_series_seq and len(rt_ref_series_seq) > 0:
                        ref_series_uid = getattr(rt_ref_series_seq[0], "SeriesInstanceUID", None)
                        if ref_series_uid:
                            self.referenced_uids["ReferencedSeriesInstanceUID"] = str(
                                ref_series_uid
                            )
        except (AttributeError, IndexError, TypeError):
            # Present but malformed sequence: log the dropped RTSTRUCT->image link at
            # debug level. An absent sequence short-circuits above.
            logger.debug(
                "Dropped RTSTRUCT image reference: malformed "
                "ReferencedFrameOfReferenceSequence on RTSTRUCT dataset",
                exc_info=True,
            )

    @classmethod
    def from_dicom(
        cls,
        dicom_series_path: Path,
        roi_config_path: Path | None = None,
        referenced_image: Optional["AbstractType"] = None,
    ) -> list["StructureSet"]:
        """
        Create StructureSet instances for all RT Structure Set files in a DICOM directory.

        Each RT Structure Set file becomes a separate StructureSet handler.

        Args:
            dicom_series_path (Path): Path to directory containing both the DICOM series which the
                RT Structure Set references and the RT Structure Set files.
            roi_config_path (Optional[Path]): Path to ROI harmonization config JSON.
                If None, no harmonization is applied.
            referenced_image (Optional[AbstractType]): Preloaded reference image handler (e.g. CT)
                whose slices and geometry can be reused directly to avoid redundant disk reads.

        Returns:
            List of StructureSet instances, one per RT Structure Set file.
        """
        # TODO: SHould this be checked before already?
        dicom_series_path = Path(dicom_series_path)

        # Read all DICOM files and store structure set files/paths in reader
        reader = DataReader(dicom_series_path, DICOM_module="RT Structure Set Storage")

        if not reader.dcm_files:
            logger.warning(
                "No DICOM RT Structure Set files found in %s. Returning empty list.",
                dicom_series_path,
            )
            return []

        # Create one handler per structure set file
        handlers = []
        for dcm_path, dcm_file in zip(reader.dcm_paths, reader.dcm_files, strict=False):
            instance = cls()
            instance.data_path = dcm_path
            instance.dicom_series_path = dicom_series_path
            instance.source_format = "dicom"

            ref_series_data = None
            # Set only when the RTSTRUCT references this image series; a non-None
            # ``ref_image`` means its geometry is reused.
            ref_image: AbstractType | None = None
            if (
                referenced_image is not None
                and getattr(referenced_image, "uid_set", None) is not None
            ):
                instance.extract_uids_from_dicom(dcm_file)
                instance._extract_referenced_uids(dcm_file)
                ref_series_uid = instance.referenced_uids.get("ReferencedSeriesInstanceUID")
                if ref_series_uid == referenced_image.uid_set.series_instance_uid:
                    ref_series_data = getattr(referenced_image, "dicom_files", None)
                    ref_image = referenced_image

            instance._load_dicom_file(
                dcm_file, roi_config_path, dicom_series_path, series_data=ref_series_data
            )
            if (
                ref_image is not None
                and ref_image.input_volume_size is not None
                and ref_image.input_voxel_size is not None
                and len(ref_image.image_positions) > 0
            ):
                instance.input_volume_size = ref_image.input_volume_size.copy()
                instance.input_voxel_size = ref_image.input_voxel_size.copy()
                instance.image_positions = [p.copy() for p in ref_image.image_positions]
            else:
                instance.set_geometry_from_image_series(dicom_series_path)
            instance.structures = instance._load_structures()
            handlers.append(instance)

        return handlers

    def _load_dicom_file(
        self,
        rt_struct_file: FileDataset,
        roi_config_path: Path | None,
        dicom_series_path: Path,
        series_data: list[Any] | None = None,
    ) -> None:
        """
        Load structure set from a specific DICOM file.

        Args: rt_struct_file: The RT Structure Set DICOM file. roi_config_path: Path to ROI
        harmonization config JSON. If None, no harmonization is applied. dicom_series_path: Path to
        the DICOM series directory for loading related images.
        """
        # Use DICOM dataset to extract UIDs
        self.extract_uids_from_dicom(rt_struct_file)
        self._extract_referenced_uids(rt_struct_file)

        self.rtstruct = self.make_struct(dicom_series_path, series_data=series_data)

        # Preserve the DICOM ROINumber for each ROI (the plan links prescriptions by
        # ReferencedROINumber). Maps ROINumber -> original (un-harmonized) ROIName,
        # the name self.rtstruct mask queries use.
        self.roi_number_map = {
            int(roi.ROINumber): str(roi.ROIName) for roi in self.rtstruct.ds.StructureSetROISequence
        }
        # Extract RTROIInterpretedType, MaterialID, and ROIPhysicalPropertiesSequence
        # from RTROIObservationsSequence (keyed by ROINumber)
        self.roi_type_map = {}
        self.roi_material_map = {}
        self.roi_physical_properties_map = {}
        for obs in getattr(self.rtstruct.ds, "RTROIObservationsSequence", []) or []:
            ref_num = getattr(obs, "ReferencedROINumber", None)
            if ref_num is None:
                continue
            ref_roi_num = int(ref_num)
            interp_type = getattr(obs, "RTROIInterpretedType", None)
            if interp_type:
                self.roi_type_map[ref_roi_num] = str(interp_type)

            material = getattr(obs, "MaterialID", None)
            if material:
                material = str(material).strip()

            phys_props: dict[str, Any] = {}
            phys_prop_seq = getattr(obs, "ROIPhysicalPropertiesSequence", None)
            if phys_prop_seq:
                for prop_item in phys_prop_seq:
                    prop_type = getattr(prop_item, "ROIPhysicalProperty", None)
                    prop_val = getattr(prop_item, "ROIPhysicalPropertyValue", None)
                    if prop_type:
                        val: Any = prop_val
                        if prop_val is not None:
                            try:
                                val = float(prop_val)
                                if val.is_integer():
                                    val = int(val)
                            except (ValueError, TypeError):
                                val = str(prop_val)
                        prop_type_str = str(prop_type)
                        phys_props[prop_type_str] = val
                        if not material and prop_type_str.upper() in (
                            "PHYSICAL_MATERIAL",
                            "MATERIAL",
                        ):
                            material = str(prop_val).strip()

                    elem_seq = getattr(prop_item, "ROIElementalCompositionSequence", None)
                    if elem_seq:
                        composition = []
                        for elem_item in elem_seq:
                            z = getattr(elem_item, "ROIElementalCompositionAtomicNumber", None)
                            frac = getattr(
                                elem_item, "ROIElementalCompositionAtomicMassFraction", None
                            )
                            composition.append(
                                {
                                    "atomic_number": int(z) if z is not None else None,
                                    "atomic_mass_fraction": float(frac)
                                    if frac is not None
                                    else None,
                                }
                            )
                        phys_props["elemental_composition"] = composition

            if material:
                self.roi_material_map[ref_roi_num] = material
            if phys_props:
                self.roi_physical_properties_map[ref_roi_num] = phys_props

        # and why/how it works differently for DICOM and NIfTI
        if roi_config_path:
            self.roi_config_path = roi_config_path
            # Apply ROI name harmonization using the provided config
            harmonizer = ROIHarmonizer(dictionary_path=str(roi_config_path))
            orig_roi_names = self.rtstruct.get_roi_names()
            # Exact lookup in the ROI map; two ROIs for one canonical name raise.
            self.roi_name_map, unmapped = harmonizer.map_names(orig_roi_names)
            if unmapped:
                logger.info(
                    "%d of %d ROIs are not in the ROI map %s and are left out: %s",
                    len(unmapped),
                    len(orig_roi_names),
                    roi_config_path,
                    unmapped,
                )
        else:
            # No harmonization - use original names as canonical names
            self.roi_name_map = {name: name for name in self.rtstruct.get_roi_names()}

    def set_geometry_from_image_series(self, dicom_series_path: Path) -> None:
        """Extract geometry information from the referenced image series."""
        series_uid = self.referenced_uids.get("ReferencedSeriesInstanceUID")

        if series_uid is None:
            logger.warning(
                "No ReferencedSeriesInstanceUID found in RTSTRUCT %s. Cannot set geometry.",
                self.data_path,
            )
            return

        dcm_candidates = [
            os.path.join(dicom_series_path, file)
            for file in os.listdir(dicom_series_path)
            if file.endswith(".dcm")
        ]
        if len(dcm_candidates) <= 1:
            dicom_files = []
            for file_path in dcm_candidates:
                ds = dcmread(file_path)
                if ds.SeriesInstanceUID == series_uid:
                    dicom_files.append(ds)
        else:
            max_workers = min(32, (os.cpu_count() or 4) * 4, len(dcm_candidates))

            def _read_matching(path: str):
                try:
                    ds = dcmread(path)
                    if ds.SeriesInstanceUID == series_uid:
                        return ds
                except Exception:
                    pass
                return None

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                dicom_files = [
                    ds for ds in executor.map(_read_matching, dcm_candidates) if ds is not None
                ]

        # Sort by SliceLocation or ImagePositionPatient (if SliceLocation not available) to ensure correct order  # noqa: E501
        if all(hasattr(dicom, "SliceLocation") for dicom in dicom_files):
            dicom_files.sort(key=lambda s: float(s.SliceLocation))
        elif all(hasattr(dicom, "ImagePositionPatient") for dicom in dicom_files):
            dicom_files.sort(key=lambda s: float(s.ImagePositionPatient[2]))

        # Every slice on the first slice's grid, as in the image reader.
        validate_series_slices(dicom_files, context=f"referenced series {series_uid}")

        # Same rule as the image handler: one spacing over the full stack extent, and a
        # missing slice or variable spacing raises.
        slice_spacing = compute_uniform_slice_spacing(
            [float(dicom.ImagePositionPatient[2]) for dicom in dicom_files],
            context=f"referenced series {series_uid}",
        )
        # DICOM PixelSpacing is (row spacing, column spacing): for an axial image the first
        # value is the y step and the second the x step. Voxel sizes here are (x, y, z).
        self.input_voxel_size = np.array(
            [dicom_files[0].PixelSpacing[1], dicom_files[0].PixelSpacing[0], slice_spacing],
            dtype=np.float32,
        )
        rows, columns = dicom_files[0].Rows, dicom_files[0].Columns
        self.input_volume_size = np.array([columns, rows, len(dicom_files)], dtype=np.int32)

        for dcm_slice in dicom_files:
            self.image_positions.append(np.array(dcm_slice.ImagePositionPatient, dtype="float64"))

    @classmethod
    def from_nifti(
        cls,
        mask_dir: Path,
        roi_config_path: Path,
        image_nifti_path: Path | None = None,
        referenced_image: Optional["AbstractType"] = None,
    ) -> "StructureSet":
        """
        Create a StructureSet instance from NIfTI mask files.

        Args:
            mask_dir (Path): Directory containing NIfTI mask files.
            roi_config_path (Path): Path to ROI harmonization config JSON.
            image_nifti_path (Optional[Path]): Path to reference image NIfTI for geometry
                extraction. If None, geometry is extracted from the first mask.
            referenced_image (Optional[AbstractType]): Image handler this structure set references.
                                                       Used to establish UID references when loading
                                                       NIfTI files without embedded UIDs.

        Returns:
            StructureSet: A StructureSet instance loaded from NIfTI masks.
        """
        instance = cls()
        instance.data_path = Path(mask_dir)
        instance.source_format = "nifti"
        instance.roi_config_path = roi_config_path

        harmonizer = ROIHarmonizer(dictionary_path=str(roi_config_path))
        file_names = [f.name for f in mask_dir.iterdir() if f.is_file()]
        # Exact lookup in the ROI map; two mask files for one canonical name raise. Files that
        # are not in the map (the image, the dose, other masks) are not part of this set.
        instance.roi_name_map, _not_in_map = harmonizer.map_names(sorted(file_names))

        # Resolve interpreted ROI type and material from config
        roi_type_by_canonical: dict[str, str] = {}
        roi_material_by_canonical: dict[str, str] = {}
        try:
            with open(roi_config_path, encoding="utf-8") as f:
                config_data = json.load(f)
            for entry in config_data.get("roi_definitions", []):
                cname = entry.get("canonical_name")
                rtype = entry.get("interpreted_type") or entry.get("roi_type")
                mat = entry.get("material") or entry.get("roi_material")
                if cname:
                    roi_type_by_canonical[cname] = str(rtype) if rtype else "Undefined"
                    if mat:
                        roi_material_by_canonical[cname] = str(mat)
        except Exception:
            logger.debug("Could not read roi_type from config %s", roi_config_path, exc_info=True)

        # Load structures from NIfTI files, keeping the source mask filename so the
        # provisional numbering below is filename-deterministic.
        loaded: list[tuple[str, Structure]] = []
        for original_name, canonical_name in instance.roi_name_map.items():
            mask_path = mask_dir / original_name
            if not mask_path.exists():
                logger.warning("Mask file not found for %s: %s", original_name, mask_path)
                continue

            roi_type = roi_type_by_canonical.get(canonical_name, "Undefined")
            roi_material = roi_material_by_canonical.get(canonical_name)
            try:
                struct = Structure.from_nifti(
                    mask_path, canonical_name, roi_type=roi_type, material=roi_material
                )
            except TypeError:
                struct = Structure.from_nifti(mask_path, canonical_name)
                struct.roi_type = roi_type
                struct.material = roi_material
            loaded.append((original_name, struct))

        if len(loaded) == 0:
            raise ValueError(
                f"No valid mask files found in {mask_dir} matching ROI names in config."
            )

        return cls._finish_nifti_load(
            instance,
            loaded,
            image_nifti_path,
            [mask_dir / name for name in instance.roi_name_map],
            referenced_image,
        )

    @classmethod
    def from_nifti_headers(
        cls,
        mask_paths: list[Path],
        image_nifti_path: Path | None = None,
        referenced_image: Optional["AbstractType"] = None,
    ) -> "StructureSet":
        """Create a StructureSet from pipeline-written NIfTI masks, without an ROI config.

        Each mask's name, ROI number, ROI type and material are taken from its PYCONVERT_ROI_META_V1
        header (written by :meth:`Structure.save_nifti`). Masks without a name in that header
        cannot be identified this way; load them with :meth:`from_nifti` and an ROI config.

        Args:
            mask_paths (list[Path]): The mask NIfTI files of one structure set.
            image_nifti_path (Optional[Path]): Reference image NIfTI for geometry; if None, the
                first mask's geometry is used.
            referenced_image (Optional[AbstractType]): Image handler this structure set references.

        Returns:
            StructureSet: A StructureSet instance loaded from the masks.

        Raises:
            ValueError: If no masks are given or a mask has no ROI name in its header.
        """
        if not mask_paths:
            raise ValueError("No mask files given.")
        mask_paths = sorted(Path(p) for p in mask_paths)
        instance = cls()
        instance.data_path = mask_paths[0].parent
        instance.source_format = "nifti"

        loaded: list[tuple[str, Structure]] = []
        roi_names: dict[str, str] = {}
        for mask_path in mask_paths:
            name = read_roi_meta_dict(mask_path).get("name")
            if not name:
                raise ValueError(
                    f"Mask {mask_path.name} has no ROI name in its header; load it with an ROI "
                    "config (StructureSet.from_nifti / Case.from_nifti(roi_config_path=...))."
                )
            loaded.append((mask_path.name, Structure.from_nifti(mask_path, str(name))))
            roi_names[mask_path.name] = str(name)
        instance.roi_name_map = roi_names

        return cls._finish_nifti_load(
            instance, loaded, image_nifti_path, mask_paths, referenced_image
        )

    @staticmethod
    def _finish_nifti_load(
        instance: "StructureSet",
        loaded: list[tuple[str, "Structure"]],
        image_nifti_path: Path | None,
        mask_paths: list[Path],
        referenced_image: Optional["AbstractType"],
    ) -> "StructureSet":
        """Number the loaded structures, set geometry and UIDs (shared by both NIfTI loaders).

        Args:
            instance: The StructureSet being built.
            loaded: ``(source filename, Structure)`` pairs.
            image_nifti_path: Reference image NIfTI for geometry, or None (first mask).
            mask_paths: The mask files, searched in order for an embedded UID header.
            referenced_image: Image handler this structure set references.

        Returns:
            StructureSet: ``instance``, completed.
        """
        # Assign ROI numbers:
        #   * A number from a PYCONVERT_ROI_META_V1 header (set by Structure.from_nifti)
        #     is kept as-is.
        #   * Header-less masks get the smallest positive integers not already used,
        #     in filename-sorted order (deterministic, never written back to the input).
        # Plan-reference resolution is checked in Case.check_roi_number_references.
        loaded.sort(key=lambda item: item[0])  # deterministic (filename) order
        used_numbers = {s.number for _fn, s in loaded if s.number is not None}
        mint_counter = 1
        for _filename, structure in loaded:
            if structure.number is None:
                while mint_counter in used_numbers:
                    mint_counter += 1
                structure.number = mint_counter
                used_numbers.add(mint_counter)
            instance.structures[structure.number] = structure

        # Store reference geometry (the reference image's, else the first mask's; all masks are
        # assumed to share it), converted back to DICOM LPS like the masks themselves.
        ref_structure = next(iter(instance.structures.values()))
        assert ref_structure.mask is not None  # set by Structure.from_nifti
        if image_nifti_path is not None:
            ref_affine = cast(nib.Nifti1Image, nib.load(image_nifti_path)).affine
            voxel_size, origin, _flip = nifti_affine_to_lps(ref_affine, ref_structure.mask.shape)
        else:
            # Structure.from_nifti stores its (LPS-derived) affine in the pipeline convention
            assert ref_structure._nifti_affine is not None
            voxel_size, origin, _flip = nifti_affine_to_lps(
                ref_structure._nifti_affine, ref_structure.mask.shape
            )
        instance._nifti_affine = create_nifti_affine(voxel_size, origin)
        # Store as an int32 array to match every other loader (the DICOM path and
        # Structure.from_nifti), so input_volume_size is always an ndarray regardless of source.
        instance.input_volume_size = np.array(ref_structure.mask.shape, dtype=np.int32)
        instance.input_voxel_size = voxel_size

        # Generate image positions for each slice (z dimension)
        num_slices = ref_structure.mask.shape[2]  # z dimension after transpose
        for i in range(num_slices):
            pos = np.array([origin[0], origin[1], origin[2] + i * voxel_size[2]], dtype="float64")
            instance.image_positions.append(pos)

        # Load UIDs from the first mask file or generate new ones
        # For StructureSet, we check for UIDs in any of the mask files
        uid_loaded = False
        for mask_path in mask_paths:
            if mask_path.exists():
                uid_set, referenced_uids = read_uid_extension(mask_path)
                if uid_set is not None:
                    instance.uid_set = uid_set
                    instance.referenced_uids = referenced_uids
                    uid_loaded = True
                    break

        if not uid_loaded:
            # No embedded UID header: mint Series/SOP only; the owning Case assigns
            # the shared Study + Frame (Case._assign_case_identity).
            instance.generate_instance_uids()

        # Establish references from provided handlers (warns if conflicting)
        instance.set_reference(referenced_image=referenced_image)

        return instance

    def set_reference(
        self,
        referenced_image: Optional["AbstractType"] = None,
    ) -> None:
        """Set references to other handlers, with warnings for conflicts.

        Args:
            referenced_image: Image this structure set references.
        """
        if referenced_image is not None and referenced_image.uid_set is not None:
            # Handle Series reference
            existing_series = self.referenced_uids.get("ReferencedSeriesInstanceUID")
            new_series = referenced_image.uid_set.series_instance_uid
            if existing_series and existing_series != new_series:
                warnings.warn(
                    f"StructureSet already references Series {existing_series}, "
                    f"overwriting with {new_series}",
                    UserWarning,
                    stacklevel=2,
                )
            if new_series:
                self.referenced_uids["ReferencedSeriesInstanceUID"] = new_series

            # Handle FrameOfReference reference
            existing_for = self.referenced_uids.get("ReferencedFrameOfReferenceUID")
            new_for = referenced_image.uid_set.frame_of_reference_uid
            if existing_for and existing_for != new_for:
                warnings.warn(
                    f"StructureSet already references FrameOfReference {existing_for}, "
                    f"overwriting with {new_for}",
                    UserWarning,
                    stacklevel=2,
                )
            if new_for:
                self.referenced_uids["ReferencedFrameOfReferenceUID"] = new_for

    def make_struct(
        self, dicom_series_path: Path, series_data: list[Any] | None = None
    ) -> RTSTRUCT:
        """
        Create the RTSTRUCT object from the DICOM series.

        Returns:
            RTSTRUCT: The created RTSTRUCT object.
        """
        assert self.data_path is not None  # set by the from_dicom factory before make_struct
        rtbuilder = RTSTRUCTBuilder()
        rtstruct = rtbuilder.create_from(
            dicom_series_path=str(dicom_series_path),
            rt_struct_path=str(self.data_path),
            series_data=series_data,
        )
        return rtstruct

    def get_struct(self, name: str) -> "Structure":
        """Return the single Structure whose ``name`` matches ``name``.

        ``self.structures`` is keyed by ROI number, so callers that identify a
        structure by name look it up here. ROI names are not guaranteed unique, so
        an ambiguous name raises.

        Args:
            name: The (canonical) ROI name to search for.

        Returns:
            Structure: The uniquely matching structure.

        Raises:
            KeyError: If no structure has that name.
            ValueError: If more than one structure has that name (ambiguous).
        """
        matches = [s for s in self.structures.values() if s.name == name]
        if not matches:
            raise KeyError(f"No structure named '{name}' in StructureSet")
        if len(matches) > 1:
            numbers = sorted(s.number for s in matches if s.number is not None)
            raise ValueError(
                f"ROI name '{name}' is ambiguous: {len(matches)} structures match "
                f"(ROI numbers {numbers}). Look up by number instead."
            )
        return matches[0]

    def get_mask(self, roi_name: str) -> np.ndarray:
        """Compatibility wrapper. Return the raw mask for an ROI (transposed to z,y,x).

        Kept for backward compatibility with older callers.
        """
        mask = self.get_struct(roi_name).mask
        assert mask is not None  # a Structure always carries its mask
        return mask

    def _number_ordered_rois(self) -> list[tuple[int, str, str]]:
        """Return ``(ROINumber, original_name, canonical_name)`` for each ROI to load.

        Iterates the number-keyed ``roi_number_map`` (ROINumber is the unique DICOM
        identity) and keeps only ROIs whose original name survived harmonization
        (``roi_name_map``). Ordered by ROINumber. Two ROIs sharing an ROIName are
        each kept under their own number.

        Returns:
            list[tuple[int, str, str]]: One (number, original_name, canonical_name)
            triple per ROI to load.
        """
        triples: list[tuple[int, str, str]] = []
        for number in sorted(self.roi_number_map):
            original_name = self.roi_number_map[number]
            canonical_name = self.roi_name_map.get(original_name)
            if canonical_name is None:
                # Dropped by harmonization (unmatched in config, or a duplicate canonical).
                continue
            triples.append((number, original_name, canonical_name))
        return triples

    def _load_structures(self, num_workers: int | None = None) -> dict[int, "Structure"]:
        """Create `Structure` objects for the harmonized ROIs, keyed by ROINumber.

        Uses ``_number_ordered_rois`` (number-keyed source of truth) so each
        Structure carries and is keyed by its preserved DICOM ROINumber.

        Args:
            num_workers (int | None): Number of parallel workers. Defaults to CPU count.
        """
        roi_items = self._number_ordered_rois()

        # Serial fallback for small workloads
        if len(roi_items) <= 1:
            # rtstruct is always set by make_struct before the DICOM factory calls
            # _load_structures; geometry may be None (set_geometry can return early)
            # and is passed through unchanged, as in the parallel path below.
            assert self.rtstruct is not None
            structures: dict[int, Structure] = {}
            for number, original_name, canonical_name in roi_items:
                raw_mask = self.rtstruct.get_roi_mask_by_name(original_name)
                roi_type = self.roi_type_map.get(number, "Undefined")
                material = self.roi_material_map.get(number)
                phys_props = self.roi_physical_properties_map.get(number)
                structures[number] = Structure.from_dicom(
                    name=canonical_name,
                    mask=raw_mask,
                    rtstruct=self.rtstruct,
                    input_volume_size=self.input_volume_size,
                    input_voxel_size=self.input_voxel_size,
                    image_positions=self.image_positions,
                    number=number,
                    roi_type=roi_type,
                    material=material,
                    physical_properties=phys_props,
                )
            return structures

        # Parallel processing for multiple ROIs (geometry is the same for all structures)
        max_avail = os.cpu_count() or 4
        num_workers = num_workers if num_workers is not None else min(max_avail, len(roi_items))
        args_list = [
            (
                original_name,
                canonical_name,
                number,
                self.roi_type_map.get(number, "Undefined"),
                self.roi_material_map.get(number),
                self.roi_physical_properties_map.get(number),
                self.rtstruct,
            )
            for number, original_name, canonical_name in roi_items
        ]
        geometry_args = (self.input_volume_size, self.input_voxel_size, self.image_positions)

        structures = {}
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = executor.map(
                _load_structure_worker, args_list, [geometry_args] * len(args_list)
            )
            for canonical_name, structure, error in results:
                if error:
                    raise RuntimeError(f"Failed to load structure '{canonical_name}': {error}")
                assert structure is not None and structure.number is not None
                structures[structure.number] = structure

        return structures

    def load_masks(self):
        """Stack all structure masks into a single array.

        Returns:
            np.ndarray: Array of shape (N, H, W, D) containing binary masks for all N structures.
        """
        masks = [s.mask for s in self.structures.values()]
        return np.stack(masks, axis=0)

    def get_com(
        self, roi: str, voxel_size: np.ndarray | None = None, voxel_origin: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return center of mass of structure `roi` in relative and absolute coordinates.

        Delegates to the per-Structure compute_com implementation.
        Needs geometry information from corresponding Image to compute absolute COM,
        otherwise returns None for absolute COM.
        Returns a tuple (com_relative, com_absolute).
        """
        structure = self.get_struct(roi)
        com_relative, com_absolute = structure.compute_com(voxel_size, voxel_origin)
        return com_relative, com_absolute

    def preprocess(  # type: ignore[override]  # base AbstractType.preprocess uses **kwargs
        self,
        isocenter: np.ndarray,
        output_volume_size: np.ndarray,
        output_voxel_size: np.ndarray,
    ):
        """Preprocess all structures sequentially.

        Args:
            isocenter (np.ndarray | None): Isocenter coordinates.
            output_image_size (np.ndarray | None): Size of the output image volume.
            output_resolution (np.ndarray | None): Voxel resolution of the output image.
        """
        # TODO: note in docs that this would be overwritten by preprocessing again (for all modalities)  # noqa: E501
        # Store voxel origin and resolution of the output grid (i.e. after resampling)
        # This is not the same as the original image_voxel_origin from the primary image
        self.output_volume_size = output_volume_size
        self.output_voxel_size = output_voxel_size
        self.output_voxel_origin = compute_voxel_origin(
            isocenter, output_volume_size, output_voxel_size
        )

        # Call structures again with full geometry info so that they can be used separately
        if len(self.structures) <= 1:
            for structure in self.structures.values():
                structure.preprocess(
                    isocenter=isocenter,
                    output_volume_size=output_volume_size,
                    output_voxel_size=output_voxel_size,
                )
        else:
            max_workers = min(os.cpu_count() or 4, len(self.structures))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                list(
                    executor.map(
                        lambda s: s.preprocess(
                            isocenter=isocenter,
                            output_volume_size=output_volume_size,
                            output_voxel_size=output_voxel_size,
                        ),
                        self.structures.values(),
                    )
                )

    def resample_to_reference(self, reference: AbstractType):
        """Resample all structures to the geometry of the reference handler."""
        if len(self.structures) <= 1:
            for structure in self.structures.values():
                structure.resample_to_reference(reference)
        else:
            max_workers = min(os.cpu_count() or 4, len(self.structures))
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                list(
                    executor.map(
                        lambda s: s.resample_to_reference(reference),
                        self.structures.values(),
                    )
                )

    def propagate_original(self):
        """
        Propagate original masks to grid_data for all structures and set output geometry.
        This allows working with the data in its native grid without resampling.
        """
        assert self.input_volume_size is not None
        assert self.input_voxel_size is not None
        assert len(self.image_positions) > 0

        self.output_volume_size = self.input_volume_size.copy()
        self.output_voxel_size = self.input_voxel_size.copy()
        self.output_voxel_origin = self.image_positions[0].copy()

        for structure in self.structures.values():
            structure.propagate_original()

    def save_npy(self, save_path: Path, save_uids: bool = False, save_original: bool = False):
        """Save all structures as NPY files.

        Args:
            save_path (Path): Directory to save files to.
            save_uids (bool): Whether to include UIDs in the saved file names.
        """
        for structure in self.structures.values():
            structure.save_npy(
                save_path, save_uids=save_uids, uid_set=self.uid_set, save_original=save_original
            )

    def save_nifti(self, save_path: Path, save_uids: bool = False, save_original: bool = False):
        """Save all structures as NIfTI files (manual affine).

        Args:
            save_path (Path): Directory to save files to.
            save_uids (bool): Whether to include UIDs in the saved file names.
        """
        for structure in self.structures.values():
            structure.save_nifti(
                save_path,
                save_uids=save_uids,
                uid_set=self.uid_set,
                referenced_uids=self.referenced_uids,
                save_original=save_original,
            )


class Structure:
    """Container for a single structure (ROI).

    Attributes
    ----------
    name : str
        ROI name.
    number : int | None
        ROI number (the DICOM ROINumber, preserved at ingest; or a
        header-provided / assigned number for NIfTI). The plan links
        prescriptions to it via ReferencedROINumber.
    roi_type : str
        Interpreted ROI type (e.g. "PTV", "ORGAN", "EXTERNAL", "Undefined").
    material : str | None
        Overridden material name (e.g. "Water") if overridden in the TPS, else None.
    physical_properties : dict[str, Any] | None
        Physical properties (e.g. REL_MASS_DENSITY, REL_ELEC_DENSITY) if present, else None.
    mask : np.ndarray
        Raw mask in (z, y, x) voxel order as uint8.
    rtstruct : RTSTRUCT
        Reference to RTSTRUCT for advanced queries (optional, DICOM mode only).
    GridData : GridData | None
        Resampled GridData after `resample` is called.
    source_format : str
        Either "dicom" or "nifti" indicating the data source.
    """

    def __init__(self) -> None:
        self.name: str | None = None
        self.number: int | None = None
        self.roi_type: str = "Undefined"
        self.material: str | None = None
        self.physical_properties: dict[str, Any] | None = None
        self.mask: np.ndarray | None = None
        self.grid_data: GridData | None = None
        self.source_format: str | None = None

        # Geometry attributes
        self.input_volume_size: np.ndarray | None = None
        self.input_voxel_size: np.ndarray | None = None
        self.image_positions: list[
            np.ndarray
        ] = []  # List of mask positions for each slice (z dimension)

        # DICOm specific attributes
        self.rtstruct: RTSTRUCT | None = None

        # NIfTI specific attributes
        self._nifti_affine: np.ndarray | None = None

    @property
    def roi_material(self) -> str | None:
        """Alias for material."""
        return self.material

    @roi_material.setter
    def roi_material(self, value: str | None) -> None:
        self.material = value

    @classmethod
    def from_dicom(
        cls,
        name: str,
        mask: np.ndarray,
        rtstruct: RTSTRUCT,
        input_volume_size: np.ndarray | None,
        input_voxel_size: np.ndarray | None,
        image_positions: list[np.ndarray],
        number: int | None = None,
        roi_type: str | None = None,
        material: str | None = None,
        physical_properties: dict[str, Any] | None = None,
    ) -> "Structure":
        """Create a Structure instance from DICOM RTSTRUCT data.

        Args:
            name: Canonical (harmonized) ROI name.
            mask: Raw mask in (z, y, x) voxel order.
            rtstruct: RTSTRUCT object for advanced queries.
            input_volume_size: Volume size of the referenced image series.
            input_voxel_size: Voxel size of the referenced image series.
            image_positions: Per-slice ImagePositionPatient of the referenced series.
            number: The preserved DICOM ROINumber for this ROI.
            roi_type: Interpreted ROI type from DICOM RTROIObservationsSequence
                (e.g. "PTV", "ORGAN", "EXTERNAL", "Undefined").
            material: Overridden material name (e.g. "Water") if present.
            physical_properties: Physical properties dict if present.

        Returns:
            Structure: The constructed structure.
        """
        instance = cls()
        instance.name = name
        instance.number = number
        instance.roi_type = str(roi_type) if roi_type else "Undefined"
        instance.material = str(material) if material else None
        instance.physical_properties = physical_properties
        instance.mask = mask.astype(np.uint8)
        instance.mask.flags.writeable = False
        instance.rtstruct = rtstruct
        instance.source_format = "dicom"

        instance.input_volume_size = input_volume_size
        instance.input_voxel_size = input_voxel_size
        instance.image_positions = image_positions

        return instance

    @classmethod
    def from_nifti(
        cls,
        nifti_path: Path,
        roi_name: str,
        roi_type: str | None = None,
        material: str | None = None,
        physical_properties: dict[str, Any] | None = None,
    ) -> "Structure":
        """
        Create a Structure instance from a NIfTI mask file.

        Args:
            nifti_path (Path): Path to the NIfTI mask file (.nii or .nii.gz).
            roi_name (str): Name to assign to this ROI/structure.
            roi_type (str | None): Interpreted ROI type from config (defaults to "Undefined").
            material (str | None): Overridden material name (e.g. "Water") if present.
            physical_properties (dict[str, Any] | None): Physical properties dict if present.

        Returns:
            Structure: A Structure instance loaded from NIfTI data.
        """
        nifti_img = cast(nib.Nifti1Image, nib.load(nifti_path))
        affine = nifti_img.affine
        # Load mask data - NIfTI masks are (i, j, k) = (x, y, z)
        mask_data = np.asarray(nifti_img.dataobj, dtype=np.uint8)

        # Create instance
        instance = cls()
        instance.name = roi_name
        # ROI metadata from the PYCONVERT_ROI_META_V1 header when present; otherwise left
        # None here and assigned by StructureSet.from_nifti (never written to the input).
        meta_dict = read_roi_meta_dict(nifti_path)
        header_type = meta_dict.get("roi_type")
        instance.roi_type = str(header_type or roi_type or "Undefined")
        header_number, _header_name = read_roi_meta_extension(nifti_path)
        instance.number = header_number
        instance.material = meta_dict.get("material") or (str(material) if material else None)
        instance.physical_properties = meta_dict.get("physical_properties") or physical_properties
        # Geometry in DICOM LPS with positive voxel sizes (the inverse of the LPS->RAS
        # conversion applied when writing NIfTI); reversed axes are flipped to match.
        voxel_size, origin, flip_axes = nifti_affine_to_lps(affine, mask_data.shape)
        if flip_axes:
            mask_data = np.flip(mask_data, axis=flip_axes).copy()
        instance.mask = mask_data
        instance.mask.flags.writeable = False
        instance.source_format = "nifti"
        instance._nifti_affine = create_nifti_affine(voxel_size, origin)
        instance.input_volume_size = np.array(instance.mask.shape, dtype=np.int32)
        instance.input_voxel_size = voxel_size

        # Generate image positions for each slice (z dimension)
        num_slices = instance.mask.shape[2]  # z dimension after transpose
        for i in range(num_slices):
            pos = np.array([origin[0], origin[1], origin[2] + i * voxel_size[2]], dtype="float64")
            instance.image_positions.append(pos)

        return instance

    def compute_com(
        self, voxel_size: np.ndarray | None = None, voxel_origin: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Compute center of mass for this structure in relative and absolute coordinates (return
        in this order).

        Returns (com_relative, com_absolute)
        """
        x_inds, y_inds, z_inds = np.where(self.mask == 1)
        if len(x_inds) == 0:
            # empty mask
            com_relative = np.array([0, 0, 0], dtype=int)
        else:
            center_x = int(np.mean(x_inds))
            center_y = int(np.mean(y_inds))
            center_z = int(np.mean(z_inds))
            com_relative = np.array([center_x, center_y, center_z], dtype=int)

        if voxel_size is None or voxel_origin is None:
            # TODO: Use warning or print or logging? General question
            # Cannot compute absolute COM without geometry, return voxel COM only
            return com_relative, None

        com_absolute = voxel_origin + (com_relative * voxel_size)
        return com_relative, com_absolute

    def preprocess(
        self,
        isocenter: np.ndarray,
        output_volume_size: np.ndarray,
        output_voxel_size: np.ndarray,
    ) -> GridData:
        """Preprocess this structure's mask with the provided transformer and cache the GridData."""
        # Store voxel origin and resolution of the output grid (i.e. after resampling)
        # This is not the same as the original image_voxel_origin from the primary image
        self.output_volume_size = output_volume_size
        self.output_voxel_size = output_voxel_size
        # TODO: Note in docs that we actually only need the isocenter to get the origin,
        # but requiring isocenter instead of the output origin directly is more intuitive
        self.output_voxel_origin = compute_voxel_origin(
            isocenter, output_volume_size, output_voxel_size
        )

        assert self.mask is not None and self.input_voxel_size is not None  # set at construction
        self.grid_data = GridData(
            data=self.mask, voxel_size=self.input_voxel_size, voxel_origin=self.image_positions[0]
        )

        transformer = TransformGrid(
            output_volume_size=self.output_volume_size,
            output_voxel_size=self.output_voxel_size,
            output_voxel_origin=self.output_voxel_origin,
        )
        transformer.set_interpolator(mode="nearest")

        self.grid_data = transformer(self.grid_data)
        return self.grid_data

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
            mask_voxel_size (np.ndarray): The voxel size of the original mask before resampling.
            mask_voxel_origin (np.ndarray): The voxel origin of the original mask before resampling.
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
            default_pixel_value=0,  # For masks, we want to fill missing areas with 0 (background)
        )
        Transformer.set_interpolator(mode="nearest")

        # Load GridData with original image and geometry, then transform
        assert self.mask is not None and self.input_voxel_size is not None  # set at construction
        self.grid_data = GridData(
            data=self.mask,
            voxel_size=self.input_voxel_size,
            voxel_origin=self.image_positions[0],
        )
        self.grid_data = Transformer(self.grid_data)

    def propagate_original(self):
        """
        Populate grid_data with the original mask and set output geometry to original geometry.
        This allows working with the data in its native grid without resampling.
        """
        assert self.mask is not None
        assert self.input_volume_size is not None
        assert self.input_voxel_size is not None
        assert len(self.image_positions) > 0

        self.output_volume_size = self.input_volume_size.copy()
        self.output_voxel_size = self.input_voxel_size.copy()
        self.output_voxel_origin = self.image_positions[0].copy()

        self.grid_data = GridData(
            data=self.mask.copy(),
            voxel_size=self.input_voxel_size.copy(),
            voxel_origin=self.image_positions[0].copy(),
        )

    def save_npy(
        self,
        save_path: Path,
        save_uids: bool = False,
        uid_set: "UIDSet | None" = None,
        save_original: bool = False,
    ):
        """Save the structure mask as a NumPy .npy file.

        Args:
            save_path (Path): Directory in which to write the file.
            save_uids (bool, optional): Append the SOP Instance UID to the filename. Defaults to
                False.
            uid_set (UIDSet | None, optional): UID set to source the SOP Instance UID from; required
                when save_uids is True.
            save_original (bool, optional): Save the original (un-resampled) mask. Defaults to
                False.

        Raises:
            ValueError: If save_uids is True and uid_set is None.
            ValueError: If save_original is False and preprocess() has not been called yet.
        """
        if save_uids and uid_set is None:
            raise ValueError("UIDSet must be provided if save_uids is True")

        if not save_original and self.grid_data is None:
            raise ValueError(
                "Object has not yet been preprocessed, cannot save resampled version. Call preprocess() before saving the resampled version."  # noqa: E501
            )

        os.makedirs(save_path, exist_ok=True)

        if not save_uids:
            file_name = f"mask_{self.name}.npy"
        else:
            assert uid_set is not None  # guaranteed by the guard above
            file_name = f"mask_{self.name}_{uid_set.sop_instance_uid}.npy"
        if not save_original and self.grid_data is not None:
            np.save(save_path / file_name, self.grid_data.data.astype(np.uint8))
        else:
            assert self.mask is not None  # a Structure always carries its mask
            np.save(save_path / file_name, self.mask.astype(np.uint8))

    def save_nifti(
        self,
        save_path: Path,
        save_uids: bool = False,
        uid_set: "UIDSet | None" = None,
        referenced_uids: dict | None = None,
        save_original: bool = False,
    ):
        """Save the structure mask as a NIfTI .nii.gz file.

        Args:
            save_path (Path): Directory in which to write the file.
            save_uids (bool, optional): Append the SOP Instance UID to the filename. Defaults to
                False.
            uid_set (UIDSet | None, optional): UID set to source the SOP Instance UID from; required
                when save_uids is True.
            referenced_uids (dict | None, optional): Referenced UIDs to embed in the NIfTI header.
                Defaults to None.
            save_original (bool, optional): Save the original (un-resampled) mask. Defaults to
                False.

        Raises:
            ValueError: If save_uids is True and uid_set is None.
            ValueError: If save_original is False and preprocess() has not been called yet.
        """
        if save_uids and uid_set is None:
            raise ValueError("UIDSet must be provided if save_uids is True")

        os.makedirs(save_path, exist_ok=True)

        if not save_original and self.grid_data is None:
            raise ValueError(
                "Object has not yet been preprocessed, cannot save resampled version. Call preprocess() before saving the resampled version."  # noqa: E501
            )

        # Convert data to uint8, only binary data
        if not save_original:
            assert self.grid_data is not None  # guaranteed by the guard above
            mask_data = self.grid_data.data.astype(np.uint8)
            affine = create_nifti_affine(self.output_voxel_size, self.output_voxel_origin)
        else:
            # mask and input_voxel_size are set at construction
            assert self.mask is not None and self.input_voxel_size is not None
            mask_data = self.mask.astype(np.uint8)
            affine = (
                self._nifti_affine
                if self._nifti_affine is not None
                else create_nifti_affine(self.input_voxel_size, self.image_positions[0])
            )

        nifti_img = nib.Nifti1Image(mask_data, affine)

        # Code = 1 means RAH+ coordinate system from scanner
        nifti_img.header.set_qform(affine, code=1)
        nifti_img.header.set_sform(affine, code=1)
        nifti_img.header.set_data_dtype(np.uint8)

        if not save_uids:
            file_name = f"mask_{self.name}.nii.gz"
        else:
            assert uid_set is not None  # guaranteed by the guard above
            file_name = f"mask_{self.name}_{uid_set.sop_instance_uid}.nii.gz"
        nib.save(nifti_img, save_path / file_name)

        # Write UIDs to NIfTI extension if provided
        if uid_set is not None:
            write_uid_extension(
                save_path / file_name,
                uid_set,
                nifti_img,
                referenced_uids or {},
                object_info={"Modality": "RTSTRUCT"},
            )

        # Write ROI number/name/material to a separate header extension (PYCONVERT_ROI_META_V1)
        # so the ROI identity round-trips; the UID extension is left intact.
        if self.material is not None or self.physical_properties is not None:
            try:
                write_roi_meta_extension(
                    save_path / file_name,
                    self.number,
                    self.name,
                    nifti_img,
                    material=self.material,
                    physical_properties=self.physical_properties,
                    roi_type=self.roi_type,
                )
            except TypeError:
                write_roi_meta_extension(save_path / file_name, self.number, self.name, nifti_img)
        else:
            write_roi_meta_extension(
                save_path / file_name, self.number, self.name, nifti_img, roi_type=self.roi_type
            )
