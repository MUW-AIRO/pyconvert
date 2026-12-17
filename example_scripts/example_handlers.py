"""
Examples for using individual modality handlers (CT, Dose, StructureSet, Plan).
Run from the repository root, e.g.:
    python example_scripts/example_handlers.py
"""

from pathlib import Path

import numpy as np

DATA_PATH = Path("tests/example_data/dicom/MrAlderson/Case1")
CONFIG_PATH = Path("src/pyconvert/configs/config_small.json")
ROI_CONFIG_PATH = Path("src/pyconvert/configs/dcm_roi_config.json")
OUTPUT_PATH = Path("tests/example_data/tmp/")

ISOCENTER = np.array([5.149291, -174.8227, -608.7299])
OUTPUT_SIZE = np.array([128, 128, 128])
OUTPUT_VOXEL_SIZE = np.array([3.125, 3.125, 3.125])


def example_ct_dicom():
    from pyconvert.handlers.image import CT

    ct_handler = CT.from_dicom(dicom_path=DATA_PATH)[0]
    ct_handler.preprocess(
        isocenter=ISOCENTER,
        output_volume_size=OUTPUT_SIZE,
        output_voxel_size=OUTPUT_VOXEL_SIZE,
    )
    ct_handler.save_nifti(save_path=OUTPUT_PATH)


def example_ct_nifti():
    # Replace path with your actual NIfTI file
    from pyconvert.handlers.image import CT

    ct_handler = CT.from_nifti(nifti_path=Path("/path/to/nifti/case/image.nii.gz"))
    ct_handler.preprocess(
        isocenter=ISOCENTER,
        output_volume_size=OUTPUT_SIZE,
        output_voxel_size=OUTPUT_VOXEL_SIZE,
    )
    ct_handler.save_nifti(save_path=OUTPUT_PATH)


def example_dose_dicom():
    from pyconvert.handlers.dose import Dose

    dose_handler = Dose.from_dicom(dicom_path=DATA_PATH)[0]
    dose_handler.preprocess(
        isocenter=ISOCENTER,
        output_volume_size=OUTPUT_SIZE,
        output_voxel_size=OUTPUT_VOXEL_SIZE,
    )
    dose_handler.save_nifti(save_path=OUTPUT_PATH)


def example_dose_nifti():
    # Replace path with your actual NIfTI file
    from pyconvert.handlers.dose import Dose

    dose_handler = Dose.from_nifti(nifti_path=Path("/path/to/nifti/case/dose.nii.gz"))
    dose_handler.preprocess(
        isocenter=ISOCENTER,
        output_volume_size=OUTPUT_SIZE,
        output_voxel_size=OUTPUT_VOXEL_SIZE,
    )
    dose_handler.save_nifti(save_path=OUTPUT_PATH)


def example_structureset_dicom():
    from pyconvert.handlers.structure_set import StructureSet

    structure_handler = StructureSet.from_dicom(
        dicom_series_path=DATA_PATH,
        roi_config_path=ROI_CONFIG_PATH,
    )[0]
    structure_handler.preprocess(
        isocenter=ISOCENTER,
        output_volume_size=OUTPUT_SIZE,
        output_voxel_size=OUTPUT_VOXEL_SIZE,
    )
    structure_handler.save_nifti(save_path=OUTPUT_PATH)


def example_structureset_nifti():
    # Replace paths with your actual data directory
    from pyconvert.handlers.image import CT
    from pyconvert.handlers.structure_set import StructureSet

    ct_handler = CT.from_nifti(nifti_path=Path("/path/to/nifti/case/image.nii.gz"))
    structure_handler = StructureSet.from_nifti(
        mask_dir=Path("/path/to/nifti/case"),
        roi_config_path=Path("src/pyconvert/configs/nifti_roi_config.json"),
    )
    isocenter = structure_handler.get_com(
        roi="PTV",
        voxel_size=ct_handler.input_voxel_size,
        voxel_origin=ct_handler.image_positions[0],
    )[1]
    structure_handler.preprocess(
        isocenter=isocenter,
        output_volume_size=OUTPUT_SIZE,
        output_voxel_size=OUTPUT_VOXEL_SIZE,
    )
    structure_handler.save_nifti(save_path=OUTPUT_PATH)


def example_plan_dicom():
    from pyconvert.handlers.plan.plan_handler import Plan

    plan_handler = Plan.from_dicom(DATA_PATH)[0]
    # Optional: interpolate VMAT control points onto a uniform native-angle grid.
    # Here a 2-degree angular spacing; other sampling knobs are num_points=<N>,
    # angles=[...], a pinned start_angle/stop_angle window, and
    # neutralize_inactive_cps. Omit interpolate for the raw (default) control points.
    plan_handler.preprocess(config_path=CONFIG_PATH, interpolate=True, spacing_deg=2.0)
    plan_handler.save_json(OUTPUT_PATH)


if __name__ == "__main__":
    example_ct_dicom()
    example_dose_dicom()
    example_structureset_dicom()
    example_plan_dicom()
