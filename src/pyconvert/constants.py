"""
Constants and enumerations for the pyconvert package.

This module defines shared constants and type-safe enumerations used
throughout the preprocessing pipeline.
"""

from enum import StrEnum

__all__ = ["Modality", "SourceFormat"]


class Modality(StrEnum):
    """
    Supported DICOM modality types.

    Subclassing StrEnum (Python 3.11+) allows direct string comparison and
    serialization, e.g., Modality.CT == "CT" evaluates to True and
    str(Modality.CT) == "CT". Strings are adapted from the DICOM standard and
    common radiotherapy modalities.
    """

    CT = "CT"
    MR = "MR"
    RTDOSE = "RTDOSE"
    RTSTRUCT = "RTSTRUCT"
    RTPLAN = "RTPLAN"
    RTIMAGE = "RTIMAGE"

    @classmethod
    def image_modalities(cls) -> list["Modality"]:
        """Return modalities that are image types (CT, MRI, Image)."""
        return [cls.CT, cls.MR, cls.RTIMAGE]

    @classmethod
    def all(cls) -> list["Modality"]:
        """Return all supported modalities."""
        return list(cls)

    @classmethod
    def values(cls) -> list[str]:
        """Return all modality values as strings."""
        return [m.value for m in cls]


class SourceFormat(StrEnum):
    """
    Supported input data source formats.

    Subclassing StrEnum (Python 3.11+) allows direct string comparison and
    serialization, e.g., SourceFormat.DICOM == "dicom" evaluates to True and
    str(SourceFormat.DICOM) == "dicom". This is a distinct concept from Modality:
    it describes the input file format the data is read from, not the RT data type.
    """

    DICOM = "dicom"
    NIFTI = "nifti"

    @classmethod
    def all(cls) -> list["SourceFormat"]:
        """Return all supported source formats."""
        return list(cls)

    @classmethod
    def values(cls) -> list[str]:
        """Return all source-format values as strings."""
        return [f.value for f in cls]


BANK_NAME_LEFT = "Left"
BANK_NAME_RIGHT = "Right"
CUMULATIVE_METERSET_WEIGHTS = "CumulativeMetersetWeights"
ENERGY_MODE_NOMINAL_BEAM_ENERGY = "NominalBeamEnergy"
EPSILON: float = 1e-4
GANTRY_ANGLES = "GantryAngles"
IS_ACTIVE = "IsActive"
LEAF_PAIRS = "LeafPairs"
LEAF_MLCX = "MLCX"
LEAF_MLCY = "MLCY"
METERSET = "Meterset"
BEAM_METERSET = "BeamMeterset"

JAW_ASYMX = "ASYMX"
JAW_ASYMY = "ASYMY"
JAW_X = "X"
JAW_Y = "Y"

# Canonical DICOM beam-limiting-device (BLD) types, in a fixed serialization order.
# Every processed beam carries all six keys: a device present in the beam serializes
# to a per-CP position list, an absent device to ``None`` (no silent loss; a stable ML
# schema). Order matches ``RTBeamLimitingDeviceType`` grouping: MLC banks, then jaws.
CANONICAL_BLD_TYPES = (LEAF_MLCX, LEAF_MLCY, JAW_ASYMX, JAW_ASYMY, JAW_X, JAW_Y)

#: Beam accessories the plan model does not hold: ``(name, count keyword, sequence keyword)``
#: of the RT Beams module (PS3.3 C.8.8.14). A plan carrying one is loaded and written without
#: it, with a warning (they are dropped, not refused).
BEAM_ACCESSORIES = (
    ("wedge", "NumberOfWedges", "WedgeSequence"),
    ("compensator", "NumberOfCompensators", "CompensatorSequence"),
    ("bolus", "NumberOfBoli", "ReferencedBolusSequence"),
    ("block", "NumberOfBlocks", "BlockSequence"),
)

KEY_ACTIVE_MASK = "active_mask"
KEY_ASYMX = "asymx"
KEY_ASYMY = "asymy"
KEY_CUMULATIVE_METERSET = "cumulative_meterset"
KEY_ENERGY = "energy"
KEY_GANTRY_ANGLES = "gantry_angles"
KEY_IS_ACTIVE = "is_active"
KEY_LEAF_PAIRS = "leaf_pairs"
KEY_LEAF_MLCX = "leaf_mlcx"
KEY_METERSET = "meterset"

SECONDS_IN_MINUTE = 60
