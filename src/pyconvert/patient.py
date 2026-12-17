"""
Patient module for representing a patient with one or more treatment cases.

A Patient is a container for one or more Cases. Each Case represents a single
treatment episode (e.g., initial treatment, recurrence, re-planning).

Classes:
    - Patient: Container for multiple treatment cases.

Typical usage example::

    # Single case (most common)
    patient = Patient(patient_id="Patient001")
    patient.add_case(Case.from_dicom(Path("data/Patient001")))

    # Multiple cases
    patient = Patient(patient_id="Patient002")
    patient.add_case(Case.from_dicom(Path("data/Patient002/initial")), case_id="initial")
    patient.add_case(Case.from_dicom(Path("data/Patient002/recurrence")), case_id="recurrence")

    # Process all cases
    patient.preprocess_all()
    patient.save_all_npy(Path("output/Patient002"))
"""

import logging
from pathlib import Path
from typing import Any

import numpy as np

from pyconvert.case import Case

__all__ = ["Patient"]

logger = logging.getLogger(__name__)


class Patient:
    """
    Container for one or more treatment cases belonging to a single patient.

    A Patient can have multiple Cases over time (e.g., initial treatment and
    recurrence). Each Case contains a set of modalities (CT, MRI, Image, Dose,
    RTSTRUCT, RTPLAN) for that treatment episode.

    Attributes:
        patient_id (str): Unique identifier for this patient.
        cases (Dict[str, Case]): Dictionary mapping case_id to Case instances.
    """

    def __init__(self, patient_id: str):
        """
        Initialize a Patient.

        Args:
            patient_id (str): Unique identifier for this patient.
        """
        self.patient_id = patient_id
        self.cases: dict[str, Case] = {}

    def add_case(self, case: Case, case_id: str | None = None):
        """
        Add a Case to this patient.

        Args:
            case (Case): The Case instance to add.
            case_id (Optional[str]): Identifier for this case.
                                     Defaults to case.case_id.
        """
        case_id = case_id or case.case_id

        if case_id in self.cases:
            raise ValueError(f"Case '{case_id}' already exists for this patient.")

        # Update case's patient_id to match this patient
        case.patient_id = self.patient_id
        self.cases[case_id] = case

    def get_case(self, case_id: str) -> Case | None:
        """
        Get a specific case by ID.

        Args:
            case_id (str): The case identifier.

        Returns:
            Case: The case instance, or None if not found.
        """
        return self.cases.get(case_id)

    @property
    def case_ids(self) -> list[str]:
        """Get list of all case IDs."""
        return list(self.cases.keys())

    @property
    def num_cases(self) -> int:
        """Get the number of cases."""
        return len(self.cases)

    @classmethod
    def from_dicom(
        cls,
        dicom_path: Path,
        modalities: list[str] | None = None,
        roi_config_path: Path | None = None,
        patient_id: str | None = None,
    ) -> "Patient":
        """
        Create a Patient with a single Case from DICOM files.

        This is a convenience method for the common single-case scenario.

        Args:
            dicom_path (Path): Path to directory containing DICOM files.
            patient_id (Optional[str]): Patient identifier. Defaults to folder name.
            modalities (Optional[List[str]]): Modalities to load.
            roi_config_path (Optional[Path]): Path to ROI configuration file.
        Returns:
            Patient: A Patient instance with one Case.
        """
        dicom_path = Path(dicom_path)
        patient_id = patient_id or dicom_path.name

        patient = cls(patient_id=patient_id)
        case = Case.from_dicom(
            dicom_path=dicom_path,
            modalities=modalities,
            patient_id=patient_id,
            roi_config_path=roi_config_path,
        )
        patient.add_case(case)

        return patient

    @classmethod
    def from_nifti(
        cls,
        nifti_path: Path,
        roi_config_path: Path,
        patient_id: str | None = None,
    ) -> "Patient":
        """
        Create a Patient with a single Case from NIfTI files.

        This is a convenience method for the common single-case scenario.

        Args:
            nifti_path (Path): Path to directory containing NIfTI files.
            roi_config_path (Path): Path to ROI configuration file.
            patient_id (Optional[str]): Patient identifier. Defaults to folder name.

        Returns:
            Patient: A Patient instance with one Case.
        """
        nifti_path = Path(nifti_path)
        patient_id = patient_id or nifti_path.name

        patient = cls(patient_id=patient_id)
        case = Case.from_nifti(
            nifti_path=nifti_path,
            roi_config_path=roi_config_path,
            patient_id=patient_id,
        )
        patient.add_case(case)

        return patient

    def preprocess_all(
        self,
        config_path: Path | None = None,
        isocenter: np.ndarray | str | None = None,
        interpolate_plan: bool | None = None,
        **plan_kwargs: Any,
    ):
        """
        Preprocess all cases for this patient.

        Args:
            config_path (Path, optional): Path to configuration file.
            isocenter: Isocenter specification (np.ndarray, "plan", structure name, or None).
            interpolate_plan (bool | None): Whether to perform interpolation of control points for
                VMAT beams in RTPLAN. If None, resolved from the configuration file
                (defaults to False).
            **plan_kwargs: Additional keyword arguments forwarded to case.preprocess_all().
        """
        kwargs: dict[str, Any] = {
            "config_path": config_path,
            "isocenter": isocenter,
        }
        if interpolate_plan is not None:
            kwargs["interpolate_plan"] = interpolate_plan
        kwargs.update(plan_kwargs)

        for case_id, case in self.cases.items():
            logger.info("Preprocessing case: %s", case_id)
            case.preprocess_all(**kwargs)

    preprocess = preprocess_all

    def save_all_npy(self, save_path: Path):
        """
        Save all cases as NumPy files.

        For single-case patients, saves directly to save_path.
        For multi-case patients, saves each case to save_path/case_id/.

        Args:
            save_path (Path): Base directory to save files to.
        """
        save_path = Path(save_path)
        for case_id, case in self.cases.items():
            case_save_path = save_path / case_id
            case.save_all_npy(case_save_path)

    def save_all_nifti(self, save_path: Path, save_uids: bool = True):
        """
        Save all cases as NIfTI files with manual affine.

        Args:
            save_path (Path): Base directory to save files to.
            save_uids (bool): Whether to include UIDs in filenames. Defaults to True.
        """
        save_path = Path(save_path)

        for case_id, case in self.cases.items():
            case_save_path = save_path / case_id
            case.save_all_nifti(case_save_path, save_uids=save_uids)

    def get_patient_metadata(self) -> dict:
        """
        Get metadata for this patient and all cases.

        Returns:
            dict: Dictionary containing patient and case metadata.
        """
        return {
            "patient_id": self.patient_id,
            "num_cases": self.num_cases,
            "cases": {case_id: case.get_case_metadata() for case_id, case in self.cases.items()},
        }

    def __repr__(self) -> str:
        return f"Patient(patient_id='{self.patient_id}', num_cases={self.num_cases})"

    def __iter__(self):
        """Iterate over cases."""
        return iter(self.cases.values())

    def __getitem__(self, case_id: str) -> Case:
        """Get a case by ID using bracket notation."""
        if case_id not in self.cases:
            raise KeyError(f"Case '{case_id}' not found.")
        return self.cases[case_id]


if __name__ == "__main__":
    # Example usage - DICOM
    data_path = "tests/example_data/dicom/MrAlderson"
    patient = Patient.from_dicom(
        dicom_path=Path(data_path), modalities=["CT", "RTDOSE", "RTSTRUCT", "RTPLAN"]
    )

    patient.preprocess_all(config_path=None, isocenter="plan")  # Default is config_small.json
    patient.save_all_nifti(save_path=Path("tests/example_data/processed_small/"), save_uids=False)

    patient.preprocess_all(
        config_path=Path("src/pyconvert/configs/config_large.json"), isocenter="plan"
    )
    patient.save_all_nifti(save_path=Path("tests/example_data/processed_large/"), save_uids=False)

    # Example usage - NIfTI
    # data_path = "/path/to/nifti/data"
    # patient = Patient.from_nifti(
    #     nifti_path=data_path,
    #     roi_config_path="src/pyconvert/configs/nifti_roi_config.json"
    #     )

    # patient.preprocess_all(config_path=None, isocenter="PTV")  # Default is config_small.json
    # patient.save_all_nifti(save_path=Path("tests/example_data/tmp/processed_small/"))
