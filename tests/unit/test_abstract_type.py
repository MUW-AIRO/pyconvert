"""Tests for AbstractType base class UID functionality."""

from unittest.mock import MagicMock

import pytest

from pyconvert.handlers.abstract_type import AbstractType
from pyconvert.uid.set import UIDSet


class ConcreteHandler(AbstractType):
    """Concrete implementation for testing."""

    def preprocess(self, **kwargs):
        pass

    def save_npy(self, save_path):
        pass

    def save_nifti(self, save_path):
        pass


class TestAbstractTypeUIDs:
    """Tests for UID-related functionality in AbstractType."""

    def test_init_creates_empty_uid_set(self):
        handler = ConcreteHandler()
        assert isinstance(handler.uid_set, UIDSet)
        assert handler.uid_set.sop_instance_uid is None
        assert handler.uid_set.series_instance_uid is None

    def test_init_creates_empty_referenced_uids(self):
        handler = ConcreteHandler()
        assert handler.referenced_uids == {}

    def test_extract_uids_from_dicom(self):
        handler = ConcreteHandler()

        # Create mock DICOM dataset
        dcm = MagicMock()
        dcm.SOPInstanceUID = "1.2.3.4"
        dcm.SeriesInstanceUID = "1.2.3.5"
        dcm.StudyInstanceUID = "1.2.3.6"
        dcm.FrameOfReferenceUID = "1.2.3.7"

        handler.extract_uids_from_dicom(dcm)

        assert handler.uid_set.sop_instance_uid == "1.2.3.4"
        assert handler.uid_set.series_instance_uid == "1.2.3.5"
        assert handler.uid_set.study_instance_uid == "1.2.3.6"
        assert handler.uid_set.frame_of_reference_uid == "1.2.3.7"

    def test_extract_uids_handles_missing_attributes(self):
        handler = ConcreteHandler()

        # DICOM dataset with only some UIDs
        dcm = MagicMock(spec=["SOPInstanceUID"])
        dcm.SOPInstanceUID = "1.2.3.4"

        handler.extract_uids_from_dicom(dcm)

        assert handler.uid_set.sop_instance_uid == "1.2.3.4"
        assert handler.uid_set.series_instance_uid is None
        assert handler.uid_set.frame_of_reference_uid is None

    def test_generate_uids(self):
        handler = ConcreteHandler()
        handler.generate_uids()

        assert handler.uid_set.sop_instance_uid is not None
        assert handler.uid_set.series_instance_uid is not None
        assert handler.uid_set.study_instance_uid is not None
        assert handler.uid_set.frame_of_reference_uid is not None

    def test_generate_uids_with_prefix(self):
        handler = ConcreteHandler()
        handler.generate_uids(prefix="1.2.840.")

        assert handler.uid_set.sop_instance_uid.startswith("1.2.840.")
        assert handler.uid_set.series_instance_uid.startswith("1.2.840.")

    def test_referenced_uids_can_be_set(self):
        handler = ConcreteHandler()
        handler.referenced_uids["ReferencedSeriesInstanceUID"] = "1.2.3.100"
        handler.referenced_uids["ReferencedFrameOfReferenceUID"] = "1.2.3.200"

        assert handler.referenced_uids["ReferencedSeriesInstanceUID"] == "1.2.3.100"
        assert len(handler.referenced_uids) == 2

    def test_get_data_returns_reader_files(self):
        handler = ConcreteHandler()
        handler.reader = MagicMock(dcm_files=["a", "b"])

        assert handler.get_data() == ["a", "b"]

    def test_get_data_raises_when_reader_missing(self):
        handler = ConcreteHandler()
        handler.reader = None

        with pytest.raises(AttributeError, match="Reader not available"):
            handler.get_data()

    def test_abstract_type_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            AbstractType()

    def test_info_defaults_to_empty_dict(self):
        handler = ConcreteHandler()
        assert handler.info == {}
