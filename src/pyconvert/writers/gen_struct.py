"""Reverse-path writer: build an RTSTRUCT from a processed StructureSet.

Part of the DICOM reverse path (``pyconvert.writers``).
``create_rtstruct_from_structures`` writes a preprocessed
:class:`~pyconvert.handlers.structure_set.StructureSet` back to an RTSTRUCT via the
vendored :mod:`pyconvert.rt_utils` builder. It references the written CT series (from
which it inherits patient identity/demographics) and preserves each ROI's number.
"""

import json
import logging
import random
from pathlib import Path

import numpy as np
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from pyconvert.handlers.image import CT
from pyconvert.handlers.structure_set import StructureSet
from pyconvert.rt_utils.rtstruct_builder import RTSTRUCTBuilder

logger = logging.getLogger(__name__)


def _generate_random_color(seed: str | int | None = None) -> list[int]:
    """Generate a random RGB color in [50, 255] for visual distinction."""
    rng = random.Random(seed) if seed is not None else random
    return [rng.randint(50, 255), rng.randint(50, 255), rng.randint(50, 255)]


def create_rtstruct_from_structures(
    structure_set: StructureSet,
    ct_dicom_dir: str,
    output_path: str | Path,
) -> None:
    """
    Create a DICOM RT Structure Set file from a preprocessed StructureSet.

    Args:
        structure_set (StructureSet): Preprocessed StructureSet with GridData populated.
        ct_dicom_dir (str): Path to directory containing the reference CT DICOM series.
        output_path (str): Path where the RTSTRUCT file will be saved.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Use RTSTRUCTBuilder to populate from CT and add ROI data
    rtbuilder = RTSTRUCTBuilder()
    rtstruct = rtbuilder.create_new(dicom_series_path=ct_dicom_dir)

    color_map: dict[str, list[int]] = {}
    if structure_set.roi_config_path is not None:
        with open(structure_set.roi_config_path, encoding="utf-8") as f:
            roi_config = json.load(f)
        # A display colour is optional in an ROI config (NIfTI-style configs carry none);
        # ROIs without one get a name-derived colour below.
        color_map = {
            roi_dict["canonical_name"]: roi_dict["color"]
            for roi_dict in roi_config.get("roi_definitions", [])
            if roi_dict.get("color") is not None
        }

    # structures is keyed by ROI number. Writing each Structure's own number (instead
    # of letting rt_utils number by insertion order) keeps the plan's
    # ReferencedROINumber resolvable.
    for structure in structure_set.structures.values():
        roi_name = structure.name
        assert roi_name is not None  # a Structure always carries its name after construction
        if structure.grid_data is None:
            logger.warning("%s has no GridData, skipping", roi_name)
            continue

        mask = structure.grid_data.data.astype(np.uint8)
        # This flips from (x,y,z) to (y,x,z) = (rows,cols,slices) which is what add_roi needs
        mask_rt = np.transpose(mask, (1, 0, 2)) > 0  # Ensure boolean mask

        try:
            color = color_map.get(roi_name)
            if color is None:
                color = _generate_random_color(roi_name)

            rtstruct.add_roi(mask=mask_rt, color=color, name=roi_name, roi_number=structure.number)

            # Set ROI interpreted type from structure, defaulting to UNDEFINED (uppercase for VR CS)
            roi_type = (structure.roi_type or "UNDEFINED").upper()
            obs = rtstruct.ds.RTROIObservationsSequence[-1]
            obs.RTROIInterpretedType = roi_type

            if structure.material:
                obs.MaterialID = str(structure.material)

            if structure.physical_properties:
                prop_seq = Sequence()
                for prop_name, prop_val in structure.physical_properties.items():
                    if prop_name == "elemental_composition":
                        continue
                    item = Dataset()
                    item.ROIPhysicalProperty = str(prop_name)
                    item.ROIPhysicalPropertyValue = str(prop_val)
                    if (
                        prop_name == "ELEM_FRACTION"
                        and "elemental_composition" in structure.physical_properties
                    ):
                        elem_seq = Sequence()
                        for comp in structure.physical_properties["elemental_composition"]:
                            elem_item = Dataset()
                            if comp.get("atomic_number") is not None:
                                elem_item.ROIElementalCompositionAtomicNumber = int(
                                    comp["atomic_number"]
                                )
                            if comp.get("atomic_mass_fraction") is not None:
                                elem_item.ROIElementalCompositionAtomicMassFraction = float(
                                    comp["atomic_mass_fraction"]
                                )
                            elem_seq.append(elem_item)
                        item.ROIElementalCompositionSequence = elem_seq
                    prop_seq.append(item)
                obs.ROIPhysicalPropertiesSequence = prop_seq

            logger.info(
                "Added ROI: %s (type: %s, material: %s)", roi_name, roi_type, structure.material
            )
        except Exception as e:
            logger.warning("Error adding ROI %s: %s", roi_name, e)

    # Save the RTSTRUCT file
    rtstruct.save(str(output_path))
    logger.info("RTSTRUCT file saved to %s", output_path)


# Example usage
if __name__ == "__main__":
    # Use example patient data
    data_path = "tests/example_data/dicom/MrAlderson"
    ct_dicom_dir = "tests/example_data/tmp/GeneAlderson"  # This should match the output_dir used in create_ct_series_dicom  # noqa: E501

    # StructureSet depends on CT for preprocessing
    ct_handler = CT.from_dicom(
        dicom_path=Path(data_path),
    )[0]

    structure_handler = StructureSet.from_dicom(
        Path(data_path),
        roi_config_path=Path("src/pyconvert/configs/dcm_roi_config.json"),
    )[0]

    # Preprocess using manually set parameters from example patient plan.
    # StructureSet.preprocess derives the input geometry from the reference image.
    structure_handler.preprocess(
        isocenter=np.array([5.149291, -174.8227, -608.7299]),
        output_volume_size=np.array([128, 128, 128]),
        output_voxel_size=np.array([3.125, 3.125, 3.125]),
    )

    # structure_handler.save_nifti(save_path=Path("tests/example_data/tmp"))

    # Generate RTSTRUCT file
    create_rtstruct_from_structures(
        structure_set=structure_handler,
        ct_dicom_dir=ct_dicom_dir,
        output_path="tests/example_data/tmp/GeneAlderson/generated_rtstruct.dcm",
    )
