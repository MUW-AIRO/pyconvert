"""Tests for UID generation and management utilities."""

import pytest
from pydicom.uid import generate_uid

from pyconvert.uid.set import (
    UIDSet,
    UIDType,
    generate_case_uidsets,
)


class TestGenerateUID:
    """Tests for generate_uid function."""

    def test_generate_default_uid(self):
        uid = generate_uid()
        assert uid is not None
        # pydicom uses its registered root by default
        assert uid.startswith("1.2.826.0.1.3680043.8.498.")

    def test_generate_with_custom_prefix(self):
        prefix = "1.2.840.10008.1."
        uid = generate_uid(prefix=prefix)
        assert uid.startswith(prefix)

    def test_generate_with_prefix_no_trailing_dot(self):
        prefix = "1.2.840"
        with pytest.raises(ValueError, match="not valid for use with a UID"):
            generate_uid(prefix=prefix)

    def test_generate_invalid_prefix_raises(self):
        with pytest.raises(ValueError, match="not valid for use with a UID"):
            generate_uid(prefix="invalid.prefix.abc")

    def test_generate_unique_uids(self):
        uids = [generate_uid() for _ in range(100)]
        assert len(set(uids)) == 100, "Generated UIDs should be unique"

    def test_generated_uid_max_length(self):
        # Ensure generated UIDs don't exceed max length
        for _ in range(50):
            uid = generate_uid()
            assert len(uid) <= 64


class TestUIDSet:
    """Tests for UIDSet dataclass."""

    def test_create_empty_uidset(self):
        uid_set = UIDSet()
        assert uid_set.sop_instance_uid is None
        assert uid_set.series_instance_uid is None
        assert uid_set.study_instance_uid is None
        assert uid_set.frame_of_reference_uid is None

    def test_create_with_values(self):
        uid_set = UIDSet(
            sop_instance_uid="1.2.3.4",
            series_instance_uid="1.2.3.5",
            study_instance_uid="1.2.3.6",
            frame_of_reference_uid="1.2.3.7",
        )
        assert uid_set.sop_instance_uid == "1.2.3.4"
        assert uid_set.series_instance_uid == "1.2.3.5"

    def test_to_dict(self):
        uid_set = UIDSet(
            sop_instance_uid="1.2.3.4",
            series_instance_uid="1.2.3.5",
        )
        d = uid_set.to_dict()
        assert d["SOPInstanceUID"] == "1.2.3.4"
        assert d["SeriesInstanceUID"] == "1.2.3.5"
        assert d["StudyInstanceUID"] is None

    def test_from_dict(self):
        data = {
            "SOPInstanceUID": "1.2.3.4",
            "SeriesInstanceUID": "1.2.3.5",
            "StudyInstanceUID": "1.2.3.6",
            "FrameOfReferenceUID": "1.2.3.7",
        }
        uid_set = UIDSet.from_dict(data)
        assert uid_set.sop_instance_uid == "1.2.3.4"
        assert uid_set.frame_of_reference_uid == "1.2.3.7"

    def test_dict_roundtrip(self):
        original = UIDSet(
            sop_instance_uid="1.2.3.4",
            series_instance_uid="1.2.3.5",
            study_instance_uid="1.2.3.6",
            frame_of_reference_uid="1.2.3.7",
        )
        restored = UIDSet.from_dict(original.to_dict())
        assert original == restored

    def test_generate_new(self):
        uid_set = UIDSet.generate_new()
        assert uid_set.sop_instance_uid is not None
        assert uid_set.series_instance_uid is not None
        assert uid_set.study_instance_uid is not None
        assert uid_set.frame_of_reference_uid is not None
        assert uid_set.is_complete() is True

    def test_generate_new_with_prefix(self):
        uid_set = UIDSet.generate_new(prefix="1.2.840.")
        assert uid_set.sop_instance_uid.startswith("1.2.840.")
        assert uid_set.series_instance_uid.startswith("1.2.840.")

    def test_generate_new_without_frame_of_reference(self):
        uid_set = UIDSet.generate_new(include_frame_of_reference=False)
        assert uid_set.sop_instance_uid is not None
        assert uid_set.frame_of_reference_uid is None

    def test_is_complete(self):
        # Complete (core 3 UIDs present)
        uid_set = UIDSet(
            sop_instance_uid="1.2.3.4",
            series_instance_uid="1.2.3.5",
            study_instance_uid="1.2.3.6",
        )
        assert uid_set.is_complete() is True

        # Incomplete
        uid_set2 = UIDSet(sop_instance_uid="1.2.3.4")
        assert uid_set2.is_complete() is False

    def test_repr_includes_uid_fields(self):
        uid_set = UIDSet(
            sop_instance_uid="1.2.3.4",
            series_instance_uid="1.2.3.5",
        )

        text = repr(uid_set)
        assert "sop_instance_uid='1.2.3.4'" in text
        assert "series_instance_uid='1.2.3.5'" in text


class TestGenerateCaseUIDSets:
    """Tests for generate_case_uidsets (shared Study+Frame, distinct Series/SOP)."""

    def test_shares_one_study_and_frame(self):
        keys = ["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"]
        sets = generate_case_uidsets(keys)

        assert set(sets) == set(keys)
        studies = {s.study_instance_uid for s in sets.values()}
        frames = {s.frame_of_reference_uid for s in sets.values()}
        assert len(studies) == 1 and None not in studies
        assert len(frames) == 1 and None not in frames

    def test_distinct_series_and_sop_per_object(self):
        sets = generate_case_uidsets(["CT", "RTSTRUCT", "RTPLAN", "RTDOSE"])

        sops = [s.sop_instance_uid for s in sets.values()]
        series = [s.series_instance_uid for s in sets.values()]
        assert len(set(sops)) == 4
        assert len(set(series)) == 4
        # Every set is complete (core 3 UIDs present).
        assert all(s.is_complete() for s in sets.values())

    def test_prefix_applied_to_all_uids(self):
        sets = generate_case_uidsets(["CT", "RTPLAN"], prefix="1.2.840.")
        for s in sets.values():
            assert s.study_instance_uid.startswith("1.2.840.")
            assert s.frame_of_reference_uid.startswith("1.2.840.")
            assert s.series_instance_uid.startswith("1.2.840.")
            assert s.sop_instance_uid.startswith("1.2.840.")

    def test_empty_keys_returns_empty(self):
        assert generate_case_uidsets([]) == {}


class TestUIDType:
    """Tests for UIDType enum."""

    def test_uid_type_values(self):
        assert UIDType.STUDY_INSTANCE_UID.value == "StudyInstanceUID"
        assert UIDType.SERIES_INSTANCE_UID.value == "SeriesInstanceUID"
        assert UIDType.SOP_INSTANCE_UID.value == "SOPInstanceUID"
        assert UIDType.FRAME_OF_REFERENCE_UID.value == "FrameOfReferenceUID"
