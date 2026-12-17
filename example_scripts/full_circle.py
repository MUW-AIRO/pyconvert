"""Full-circle reverse-path demo: DICOM -> Case -> preprocess -> DICOM.

Reads the committed MrAlderson phantom, preprocesses it onto the small grid, and
writes the whole case back to DICOM as one coherent case via ``write_case_dicom``.
Run manually from the repo root (``python example_scripts/full_circle.py``); it is
not a test.
"""

from pyconvert.case import Case
from pyconvert.writers.reverse_case import write_case_dicom

# Same output directory as the ``__main__`` demos of the four gen_*.py writers.
# It lives under the gitignored tests/example_data/tmp/.
OUTPUT_DIR = "tests/example_data/tmp/GeneAlderson"


def main():
    """Run the DICOM -> Case -> preprocess -> DICOM circle on MrAlderson."""
    case = Case.from_dicom(
        dicom_path="tests/example_data/dicom/MrAlderson/Case1",
        roi_config_path="src/pyconvert/configs/dcm_roi_config.json",
        modalities=["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"],
    )

    case.preprocess_all(config_path="src/pyconvert/configs/config_small.json", isocenter="plan")
    write_case_dicom(case, OUTPUT_DIR, mode="generate")


if __name__ == "__main__":
    main()
