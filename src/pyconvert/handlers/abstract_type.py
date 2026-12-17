"""
AbstractType module for DICOM/NIfTI data handling.

This module defines the AbstractType class, which provides an abstract base class for
data handlers in the preprocessing pipeline. It serves as a base class for specific
handler implementations (CT, Dose, StructureSet), enforcing method implementation
and providing common functionality.

Classes:
  - AbstractType: Abstract base class defining required methods for data handlers.

Typical usage example::

    class CTHandler(AbstractType):
        def preprocess(self, **kwargs):
            # Implement specific preprocessing logic for CT data
            pass

        def save_npy(self, save_path: Path):
            # Implement saving logic
            pass
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydicom.uid import generate_uid

from pyconvert.uid.set import UIDSet

if TYPE_CHECKING:
    from pyconvert.handlers.data_reader import DataReader

__all__ = ["AbstractType"]


# TODO: extend this class or remove it? What is best practice?
class AbstractType(ABC):
    """
    Abstract base class defining required methods for data handlers.

    All modality handlers (CT, Dose, StructureSet) must inherit from this class
    and implement the abstract methods. This ensures a consistent interface
    across all handlers.

    Attributes:
        info (dict): Dictionary to store extracted information from data files.
        reader: Data reader object (may be None for NIfTI sources).
        uid_set (UIDSet): Container for DICOM UIDs identifying this object.
        referenced_uids (dict): Dictionary of reference UIDs (e.g.,
            ReferencedSeriesInstanceUID, ReferencedStructureSetSOPInstanceUID).
    """

    # Geometry attributes carried by the image-like handlers (Image/Dose/StructureSet).
    # Annotation only, so code using a generic ``AbstractType`` type-checks; not every
    # subclass sets them.
    input_volume_size: "np.ndarray | None"
    input_voxel_size: "np.ndarray | None"
    image_positions: "list[np.ndarray]"

    def __init__(self):
        """
        Initialize the handler with an empty info dictionary and UID containers.
        """
        self.info: dict = {}
        self.uid_set: UIDSet = UIDSet()
        # Most reference tags are single-valued (str); ReferencedDoseSOPInstanceUID may
        # hold a list[str] (multi-dose); that case is handled in PlanHandler and
        # uid.graph.UIDNode.
        self.referenced_uids: dict[str, str] = {}
        self.reader: DataReader | None = None

    def extract_uids_from_dicom(self, dcm) -> None:
        """
        Extract standard UIDs from a DICOM dataset and populate uid_set.

        This method extracts SOPInstanceUID, SeriesInstanceUID, StudyInstanceUID,
        and FrameOfReferenceUID from a pydicom Dataset object.

        Args:
            dcm: A pydicom Dataset object.
        """
        self.uid_set = UIDSet(
            sop_instance_uid=getattr(dcm, "SOPInstanceUID", None),
            series_instance_uid=getattr(dcm, "SeriesInstanceUID", None),
            study_instance_uid=getattr(dcm, "StudyInstanceUID", None),
            frame_of_reference_uid=getattr(dcm, "FrameOfReferenceUID", None),
        )

    def generate_uids(self, prefix: str | None = None) -> None:
        """
        Generate a full independent UID set for this object.

        Mints Series, SOP, Study and FrameOfReference. Use for standalone objects
        that own their case identity. On the NIfTI/JSON ingest path a file with no
        embedded UID header should instead use :meth:`generate_instance_uids`, so
        the owning ``Case`` can assign one shared Study + Frame across the case.

        Args:
            prefix: Optional UID prefix for generation.
        """
        self.uid_set = UIDSet.generate_new(prefix=prefix)

    def generate_instance_uids(self, prefix: str | None = None) -> None:
        """
        Generate instance-level UIDs (Series + SOP) without a Study or Frame.

        Used on the NIfTI/JSON ingest path when a file carries no embedded UID
        extension. ``StudyInstanceUID`` and ``FrameOfReferenceUID`` are left unset
        so that ``Case._assign_case_identity`` can assign one shared Study + Frame
        to the whole case.

        Args:
            prefix: Optional UID prefix for generation.
        """
        self.uid_set = UIDSet(
            sop_instance_uid=generate_uid(prefix),
            series_instance_uid=generate_uid(prefix),
        )

    def get_data(self) -> list:
        """
        Get the data from the reader.

        Returns:
            list: List of DICOM data read by the reader.

        Raises:
            AttributeError: If Reader is not initialized (e.g., NIfTI source).
        """
        if self.reader is None:
            raise AttributeError("Reader not available for this data source.")
        return self.reader.dcm_files

    @abstractmethod
    def preprocess(self, **kwargs) -> None:
        """
        Preprocess the data.

        This method must be implemented by subclasses to define specific
        preprocessing logic for each modality.

        Args:
            **kwargs: Preprocessing parameters (isocenter, image_size, resolution, etc.)
        """
        pass

    @abstractmethod
    def save_npy(self, save_path: Path) -> None:
        """
        Save the processed data to disk.

        This method must be implemented by subclasses to define specific
        saving logic for each modality.

        Args:
            save_path (Path): Directory path to save the data.
        """
        pass

    @abstractmethod
    def save_nifti(self, save_path: Path) -> None:
        """
        Save the processed data to disk as NIfTI.

        This method must be implemented by subclasses to define specific
        saving logic for each modality.

        Args:
            save_path (Path): Directory path to save the data.
        """
        pass
