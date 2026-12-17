"""
Preprocessing examples for a single Case or a full batch via Preprocessor.

Edit the CONFIG section below to enable the scenarios you want to run, then:
    python example_scripts/preprocess_patient.py
"""

from pathlib import Path

from pyconvert.case import Case
from pyconvert.preprocess import Preprocessor

# =============================================================================
# CONFIG: edit this section
# =============================================================================

# --- paths -------------------------------------------------------------------
DICOM_PATH = Path("tests/example_data/dicom/MrAlderson/Case1")
NIFTI_PATH = Path("/path/to/your/nifti/data")  # replace before use
OUTPUT_PATH = Path("tests/example_data/tmp/")
DCM_ROI_CONFIG = Path("src/pyconvert/configs/dcm_roi_config.json")
NIFTI_ROI_CONFIG = Path("src/pyconvert/configs/nifti_roi_config.json")
CONFIG_SMALL = Path("src/pyconvert/configs/config_small.json")
CONFIG_LARGE = Path("src/pyconvert/configs/config_large.json")

MODALITIES = ["CT", "RTDOSE", "RTSTRUCT", "RTPLAN"]
ISOCENTER = "plan"  # "plan" | "PTV" | np.array([x, y, z])

# --- enable/disable scenarios ------------------------------------------------
RUN_SINGLE_DICOM = True
RUN_SINGLE_NIFTI = False
RUN_BATCH_DICOM_SMALL = False
RUN_BATCH_DICOM_LARGE = False
RUN_BATCH_NIFTI = False

# =============================================================================


def single_dicom():
    """Preprocess one patient from DICOM and save as NIfTI."""
    case = Case.from_dicom(
        dicom_path=DICOM_PATH,
        modalities=MODALITIES,
        roi_config_path=DCM_ROI_CONFIG,
    )
    case.preprocess_all(config_path=CONFIG_SMALL, isocenter=ISOCENTER)
    case.save_all_nifti(save_path=OUTPUT_PATH / DICOM_PATH.parent.name / DICOM_PATH.name, save_uids=True)
    print(f"Saved to {OUTPUT_PATH / DICOM_PATH.parent.name / DICOM_PATH.name}")


def single_nifti():
    """Preprocess one patient from NIfTI and save as NIfTI."""
    case = Case.from_nifti(
        nifti_path=NIFTI_PATH,
        roi_config_path=NIFTI_ROI_CONFIG,
        auto_reference=True,
    )
    case.preprocess_all(config_path=CONFIG_SMALL, isocenter=ISOCENTER)
    case.save_all_nifti(save_path=OUTPUT_PATH / NIFTI_PATH.name, save_uids=True)
    print(f"Saved to {OUTPUT_PATH / NIFTI_PATH.name}")


def batch_dicom(config_path: Path):
    """Preprocess all DICOM patients in DICOM_PATH with the given config."""
    preproc = Preprocessor(input_folder=DICOM_PATH.parent.parent, source_format="dicom")
    preproc.process_all_cases(
        output_folder=OUTPUT_PATH,
        config_path=config_path,
        isocenter=ISOCENTER,
        modalities=MODALITIES,
        roi_config_path=DCM_ROI_CONFIG,
        save_format="nifti",
    )
    _print_errors(preproc)


def batch_nifti():
    """Preprocess all NIfTI patients in NIFTI_PATH."""
    preproc = Preprocessor(input_folder=NIFTI_PATH, source_format="nifti")
    preproc.process_all_cases(
        output_folder=OUTPUT_PATH,
        config_path=CONFIG_SMALL,
        isocenter=ISOCENTER,
        roi_config_path=NIFTI_ROI_CONFIG,
        save_format="nifti",
    )
    _print_errors(preproc)


def _print_errors(preproc: Preprocessor):
    if preproc.errors:
        print(f"\n{len(preproc.errors)} error(s):")
        for case_name, error in preproc.errors:
            print(f"  {case_name}: {error}")
    else:
        print("All cases processed successfully.")


if __name__ == "__main__":
    if RUN_SINGLE_DICOM:
        print("--- Single case (DICOM) ---")
        single_dicom()

    if RUN_SINGLE_NIFTI:
        print("--- Single case (NIfTI) ---")
        single_nifti()

    if RUN_BATCH_DICOM_SMALL:
        print("--- Batch DICOM (small config) ---")
        batch_dicom(CONFIG_SMALL)

    if RUN_BATCH_DICOM_LARGE:
        print("--- Batch DICOM (large config) ---")
        batch_dicom(CONFIG_LARGE)

    if RUN_BATCH_NIFTI:
        print("--- Batch NIfTI ---")
        batch_nifti()
