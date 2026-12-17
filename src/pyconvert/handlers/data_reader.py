"""
DataReader module for reading and distributing DICOM RT files.

This module defines the DataReader class, which is responsible for reading DICOM RT files from a
patient directory and distributing them to the appropriate reader classes based on their DICOM
module type (CT, RT Dose, RT Plan, RT Structure Set). It provides utility methods for reading DICOM
files, checking their module type, and organizing them for further processing.

Typical usage example::

    patient_path = Path("/path/to/patient/dicom/folder")
    data_reader = DataReader(patient_path)

Classes:
  - DataReader: Reads and distributes DICOM RT files to the appropriate readers.
  - AbstractTypeReader: Base class for specific DICOM module readers.
  - DoseReader: Reader for RT Dose Storage files.
  - CTReader: Reader for CT Image Storage files.
  - PlanReader: Reader for RT Plan Storage files.
  - StructureSetReader: Reader for RT Structure Set Storage files.
"""

from pathlib import Path

import pydicom
from pydicom.dataset import FileDataset

__all__ = [
    "DataReader",
]


class DataReader:
    """
    Reads and distributes DICOM RT files to the appropriate reader classes.

    The DataReader class is responsible for reading DICOM RT files from a patient directory and
    distributing them to the appropriate reader classes based on their DICOM module type (CT, RT
    Dose, RT Plan, RT Structure Set). It provides utility methods for reading DICOM files, checking
    their module type, and organizing them for further processing.

    Attributes:
        patient_path (Path): Path to the directory containing the DICOM files for a patient.
        CTReader (CTReader): Reader for CT Image Storage files.
        PlanReader (PlanReader): Reader for RT Plan Storage files.
        DoseReader (DoseReader): Reader for RT Dose Storage files.
        StructureSetReader (StructureSetReader): Reader for RT Structure Set Storage files.
        Readers (list): List of all reader instances.
    """

    def __init__(self, patient_path: Path, DICOM_module: str):
        """
        Initialize the DataReader with a patient path and set up the Readers for the specific types
        of DICOM RT files.

        Args:
            patient_path (Path): Path to the directory containing the DICOM files for a patient.
        """
        self.patient_path = patient_path
        self.DICOM_module = DICOM_module

        self.dcm_files: list[FileDataset] = []
        self.dcm_paths: list[Path] = []

        # Get the dicom files
        self.read_files()

    def __repr__(self) -> str:
        """
        String representation of the DataReader instance, summarizing the DICOM module and file
        count.

        Returns:
            str: A string representation of the DataReader instance.
        """

        return f"Dataset: {self.DICOM_module} with {len(self.dcm_files)} files."

    def get_files(self) -> list[Path]:
        """
        Get all DICOM files in the patient directory.

        Returns:
            list: List of Path objects representing the DICOM files in the patient directory.
        """
        return [f for f in self.patient_path.glob("*") if f.is_file()]

    def read_dicom(self, dcm_path: Path) -> FileDataset:
        """
        Read a DICOM file and return a FileDataset object for which different tags can be accessed.

        Args:
            dcm_path (Path): Path to the DICOM file to be read.

        Returns:
            FileDataset: A FileDataset object containing the DICOM data read from the file.
        """
        return pydicom.dcmread(dcm_path, force=True)

    def check_module(self, ds: FileDataset, module: str) -> bool:
        """
        Check if the DICOM dataset belongs to the specified module.

        Args:
            ds (FileDataset): DICOM dataset to check.
            module (str): DICOM module name to check against.

        Returns:
            bool: True if the dataset belongs to the specified module, False otherwise.
        """
        try:
            return ds[0x0008, 0x0016].repval == module
        except (KeyError, AttributeError):
            return False

    def read_files(self):
        """
        Read all DICOM files in the patient directory and distribute them to the appropriate Readers
        based on their DICOM module.
        """
        files = self.get_files()
        if len(files) <= 1:
            for file in files:
                ds = self.read_dicom(file)
                if self.check_module(ds, self.DICOM_module):
                    self.dcm_files.append(ds)
                    self.dcm_paths.append(file)
            return

        import os
        from concurrent.futures import ThreadPoolExecutor

        max_workers = min(32, (os.cpu_count() or 4) * 4, len(files))

        def _read_and_check(file_path):
            ds = self.read_dicom(file_path)
            matches = self.check_module(ds, self.DICOM_module)
            return file_path, ds, matches

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for file_path, ds, matches in executor.map(_read_and_check, files):
                if matches:
                    self.dcm_files.append(ds)
                    self.dcm_paths.append(file_path)
