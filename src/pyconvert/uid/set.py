"""UID generation and management for DICOM RT objects.

This module provides utilities for generating DICOM-compliant UIDs and
managing UID sets for RT objects. It wraps pydicom's UID generation
with additional validation and convenience features.
"""

from collections.abc import Iterable
from enum import Enum

from pydicom.uid import generate_uid


class UIDType(Enum):
    """DICOM UID types relevant for RT data linking."""

    STUDY_INSTANCE_UID = "StudyInstanceUID"
    SERIES_INSTANCE_UID = "SeriesInstanceUID"
    SOP_INSTANCE_UID = "SOPInstanceUID"
    FRAME_OF_REFERENCE_UID = "FrameOfReferenceUID"


class UIDSet:
    """Container for all UIDs associated with a single DICOM object.

    This class holds the standard UIDs that identify and locate a DICOM
    object within the DICOM hierarchy. Not all UIDs are required for
    all object types.

    Attributes:
        sop_instance_uid: Unique identifier for this specific object.
        series_instance_uid: Identifies the series this object belongs to.
        study_instance_uid: Identifies the study this object belongs to.
        frame_of_reference_uid: Identifies the spatial coordinate system.
    """

    def __init__(
        self,
        sop_instance_uid: str | None = None,
        series_instance_uid: str | None = None,
        study_instance_uid: str | None = None,
        frame_of_reference_uid: str | None = None,
    ):
        self.sop_instance_uid = sop_instance_uid
        self.series_instance_uid = series_instance_uid
        self.study_instance_uid = study_instance_uid
        self.frame_of_reference_uid = frame_of_reference_uid

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UIDSet):
            return NotImplemented
        return (
            self.sop_instance_uid == other.sop_instance_uid
            and self.series_instance_uid == other.series_instance_uid
            and self.study_instance_uid == other.study_instance_uid
            and self.frame_of_reference_uid == other.frame_of_reference_uid
        )

    def __repr__(self) -> str:
        return (
            f"UIDSet(sop_instance_uid={self.sop_instance_uid!r}, "
            f"series_instance_uid={self.series_instance_uid!r}, "
            f"study_instance_uid={self.study_instance_uid!r}, "
            f"frame_of_reference_uid={self.frame_of_reference_uid!r})"
        )

    def to_dict(self) -> dict[str, str | None]:
        """Convert to dictionary for JSON serialization."""
        return {
            "SOPInstanceUID": self.sop_instance_uid,
            "SeriesInstanceUID": self.series_instance_uid,
            "StudyInstanceUID": self.study_instance_uid,
            "FrameOfReferenceUID": self.frame_of_reference_uid,
        }

    @classmethod
    def from_dict(cls, data: dict[str, str | None]) -> "UIDSet":
        """Create UIDSet from dictionary."""
        return cls(
            sop_instance_uid=data.get("SOPInstanceUID"),
            series_instance_uid=data.get("SeriesInstanceUID"),
            study_instance_uid=data.get("StudyInstanceUID"),
            frame_of_reference_uid=data.get("FrameOfReferenceUID"),
        )

    @classmethod
    def generate_new(
        cls,
        prefix: str | None = None,
        include_frame_of_reference: bool = True,
    ) -> "UIDSet":
        """Generate a new UIDSet with fresh UIDs.

        Args:
            prefix: Optional UID prefix for generation.
            include_frame_of_reference: Whether to generate a FrameOfReferenceUID.

        Returns:
            UIDSet with newly generated UIDs.
        """
        return cls(
            sop_instance_uid=generate_uid(prefix),
            series_instance_uid=generate_uid(prefix),
            study_instance_uid=generate_uid(prefix),
            frame_of_reference_uid=generate_uid(prefix) if include_frame_of_reference else None,
        )

    def is_complete(self) -> bool:
        """Check if all standard UIDs are present."""
        return all(
            [
                self.sop_instance_uid,
                self.series_instance_uid,
                self.study_instance_uid,
            ]
        )


def generate_case_uidsets(
    keys: Iterable[str],
    prefix: str | None = None,
) -> dict[str, UIDSet]:
    """Generate per-object UIDSets that share one Study and one Frame of Reference.

    Mints a single ``StudyInstanceUID`` and ``FrameOfReferenceUID``, then builds one
    :class:`UIDSet` per key with its own ``SeriesInstanceUID`` and ``SOPInstanceUID``.
    Used by the reverse path ("generate" mode) so all written objects share one case
    identity.

    Args:
        keys: The object keys to build UIDSets for (e.g. modality names like
            ``"CT"``, ``"RTSTRUCT"``, ``"RTPLAN"``, ``"RTDOSE"``).
        prefix: Optional UID prefix passed to every ``generate_uid`` call.

    Returns:
        A dict mapping each key to a ``UIDSet`` whose ``study_instance_uid`` and
        ``frame_of_reference_uid`` are identical across all entries and whose
        ``series_instance_uid`` / ``sop_instance_uid`` are unique per entry.
    """
    study_instance_uid = generate_uid(prefix)
    frame_of_reference_uid = generate_uid(prefix)
    return {
        key: UIDSet(
            sop_instance_uid=generate_uid(prefix),
            series_instance_uid=generate_uid(prefix),
            study_instance_uid=study_instance_uid,
            frame_of_reference_uid=frame_of_reference_uid,
        )
        for key in keys
    }
