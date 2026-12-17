import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from pyconvert.case import Case
from pyconvert.constants import Modality
from pyconvert.handlers.dose import Dose
from pyconvert.uid.set import UIDSet


def _struct_handler_with_numbers(*numbers: int) -> MagicMock:
    """A mock RTSTRUCT handler whose structures carry the given ROI numbers."""
    handler = MagicMock()
    sop = f"struct.{'-'.join(map(str, numbers))}"
    handler.uid_set = UIDSet(sop_instance_uid=sop, series_instance_uid=f"{sop}.series")
    handler.referenced_uids = {}
    handler.structures = {n: SimpleNamespace(number=n) for n in numbers}
    return handler


class TestCaseRoiNumberReferences:
    def test_case_roi_numbers_unions_all_structures(self):
        case = Case(case_path=Path("/tmp/case"))
        case.add_handler(Modality.RTSTRUCT, _struct_handler_with_numbers(2, 3, 4))

        assert case.case_roi_numbers() == {2, 3, 4}

    def test_check_roi_number_references_warns_on_unresolved(self):
        case = Case(case_path=Path("/tmp/case"))
        case.add_handler(Modality.RTSTRUCT, _struct_handler_with_numbers(2, 3))

        with pytest.warns(UserWarning, match="Referenced ROI number 99 does not resolve"):
            unresolved = case.check_roi_number_references([3, 99])

        assert unresolved == {99}

    def test_check_roi_number_references_all_resolved_no_warning(self):
        case = Case(case_path=Path("/tmp/case"))
        case.add_handler(Modality.RTSTRUCT, _struct_handler_with_numbers(2, 3))

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # any warning becomes an error
            unresolved = case.check_roi_number_references([2, 3])

        assert unresolved == set()


class TestCaseCore:
    def test_add_handler_registers_and_indexes(self):
        case = Case(case_path=Path("/tmp/case"))

        handler = MagicMock()
        handler.uid_set = UIDSet(sop_instance_uid="1.2.3", series_instance_uid="1.2.3.4")
        handler.referenced_uids = {}

        uid = case.add_handler(Modality.CT, handler)

        assert uid == "1.2.3"
        assert Modality.CT in case.modalities
        assert case.get_handler(Modality.CT) is handler
        assert case.get_handler_uids(Modality.CT) == ["1.2.3"]

    def test_get_handler_accepts_str_and_enum(self):
        """A handler registered under a Modality member is retrievable by both the
        member and the equivalent plain str."""
        case = Case(case_path=Path("/tmp/case"))

        handler = MagicMock()
        handler.uid_set = UIDSet(sop_instance_uid="9.9.9", series_instance_uid="9.9.9.1")
        handler.referenced_uids = {}

        case.add_handler(Modality.RTDOSE, handler)

        # Enum-in, then retrieve via the member and via the equivalent plain str.
        assert case.get_handler(Modality.RTDOSE) is handler
        assert case.get_handler("RTDOSE") is handler
        assert case.get_handlers(Modality.RTDOSE) == [handler]
        assert case.get_handlers("RTDOSE") == [handler]
        assert case.get_handler_uids(Modality.RTDOSE) == ["9.9.9"]
        assert case.get_handler_uids("RTDOSE") == ["9.9.9"]

    def test_add_handler_missing_uid_raises(self):
        case = Case(case_path=Path("/tmp/case"))

        handler = MagicMock()
        handler.uid_set = UIDSet()
        handler.referenced_uids = {}

        with pytest.raises(ValueError, match="sop_instance_uid"):
            case.add_handler(Modality.CT, handler)

    def test_add_handler_duplicate_uid_propagates(self):
        """A colliding SOPInstanceUID is a data-integrity error and must surface."""
        case = Case(case_path=Path("/tmp/case"))

        first = MagicMock()
        first.uid_set = UIDSet(sop_instance_uid="1.2.3", series_instance_uid="1.2.3.4")
        first.referenced_uids = {}

        second = MagicMock()
        second.uid_set = UIDSet(sop_instance_uid="1.2.3", series_instance_uid="1.2.3.9")
        second.referenced_uids = {}

        case.add_handler(Modality.CT, first)

        # A duplicate UID must raise rather than overwrite the first handler.
        with pytest.raises(ValueError, match="Duplicate SOPInstanceUID"):
            case.add_handler(Modality.MR, second)

    def test_add_handler_distinct_uids_succeed(self):
        """Distinct SOPInstanceUIDs both register without error."""
        case = Case(case_path=Path("/tmp/case"))

        first = MagicMock()
        first.uid_set = UIDSet(sop_instance_uid="1.2.3", series_instance_uid="1.2.3.4")
        first.referenced_uids = {}

        second = MagicMock()
        second.uid_set = UIDSet(sop_instance_uid="4.5.6", series_instance_uid="4.5.6.7")
        second.referenced_uids = {}

        assert case.add_handler(Modality.CT, first) == "1.2.3"
        assert case.add_handler(Modality.MR, second) == "4.5.6"

    def test_validate_modalities_rejects_unknown(self):
        case = Case(case_path=Path("/tmp/case"))
        with pytest.raises(ValueError, match="Unsupported modality"):
            case._validate_modalities(["NOT_A_MODALITY"])

    def test_validate_modalities_normalises_mixed_str_and_enum(self):
        """A mixed str/Modality list is converted to Modality members, preserving order."""
        case = Case(case_path=Path("/tmp/case"))

        result = case._validate_modalities(["CT", Modality.RTDOSE, "RTSTRUCT"])

        assert result == [Modality.CT, Modality.RTDOSE, Modality.RTSTRUCT]
        assert all(isinstance(m, Modality) for m in result)

    def test_from_dicom_rejects_unknown_modality_at_boundary(self, tmp_path):
        """A bad modality raises at the from_dicom ingest boundary (before any
        handler is loaded), naming the bad value."""
        with pytest.raises(ValueError, match="Unsupported modality: BOGUS"):
            Case.from_dicom(dicom_path=tmp_path, modalities=["BOGUS"])

    def test_get_available_modalities_nifti_returns_ordered_enums(self, tmp_path):
        """_get_available_modalities_nifti returns Modality members in a fixed order.

        file_mapping lists RTDOSE before CT, yet the result is CT before RTDOSE; RTIMAGE
        points at a missing file and is filtered out.
        """
        (tmp_path / "ct.nii.gz").write_bytes(b"")
        (tmp_path / "dose.nii.gz").write_bytes(b"")

        case = Case(case_path=tmp_path, source_format="nifti")
        case._file_mapping = {
            "RTDOSE": "dose.nii.gz",
            "CT": "ct.nii.gz",
            "RTIMAGE": "missing.nii.gz",  # file absent -> excluded
        }
        case._roi_mapping = [{"name": "PTV"}]  # non-empty -> RTSTRUCT available

        result = case._get_available_modalities_nifti()

        assert result == [Modality.CT, Modality.RTDOSE, Modality.RTSTRUCT]
        assert all(isinstance(m, Modality) for m in result)

    def test_resolve_isocenter_none_and_array(self):
        case = Case(case_path=Path("/tmp/case"))

        assert case._resolve_isocenter(None) is None

        coords = np.array([1.0, 2.0, 3.0])
        resolved = case._resolve_isocenter(coords)
        assert np.array_equal(resolved, coords)

    def test_resolve_isocenter_plan_missing_handler_raises(self):
        case = Case(case_path=Path("/tmp/case"))
        with pytest.raises(ValueError, match="RTPLAN not loaded"):
            case._resolve_isocenter("plan")

    def test_resolve_isocenter_invalid_type_raises(self):
        case = Case(case_path=Path("/tmp/case"))
        with pytest.raises(ValueError, match="Invalid isocenter type"):
            case._resolve_isocenter(42)

    def test_get_case_metadata_nifti_includes_structures(self):
        case = Case(case_path=Path("/tmp/case"), source_format="nifti")
        case._file_mapping = {
            "CT": "CT",
            "RTDOSE": "RTDOSE",
            "MyStruct": "PTV",
        }

        metadata = case.get_case_metadata()

        assert metadata["source_format"] == "nifti"
        assert "structures" in metadata
        assert "PTV" in metadata["structures"]

    def test_build_uid_graph_contains_added_nodes(self):
        case = Case(case_path=Path("/tmp/case"))

        ct_handler = MagicMock()
        ct_handler.uid_set = UIDSet(
            sop_instance_uid="1.2.3", series_instance_uid="1.2.3.1", frame_of_reference_uid="9.9"
        )
        ct_handler.referenced_uids = {}

        dose_handler = MagicMock()
        dose_handler.uid_set = UIDSet(
            sop_instance_uid="1.2.4", series_instance_uid="1.2.4.1", frame_of_reference_uid="9.9"
        )
        dose_handler.referenced_uids = {"ReferencedRTPlanSOPInstanceUID": "1.2.5"}

        case.add_handler(Modality.CT, ct_handler)
        case.add_handler(Modality.RTDOSE, dose_handler)

        graph = case.build_uid_graph()

        assert graph.get_node("1.2.3") is not None
        assert graph.get_node("1.2.4") is not None


class TestCasePreprocessNoAutoFractionation:
    """The forward pipeline does not divide the dose by the number of fractions."""

    def test_preprocess_all_preserves_total_dose_no_plan_division(self):
        """``preprocess_all`` keeps the total dose magnitude.

        A constant 60 Gy dose field is preprocessed while the plan carries
        ``Fractions=20``; the resampled dose stays at ~60 Gy, not ~3 Gy.
        """
        case = Case(case_path=Path("/tmp/case"))

        # Real Dose handler: constant 60 Gy over a coarse grid that spans the
        # 128 x 3.125 mm output cube centred on the isocenter below.
        dose = Dose()
        dose.dose_distributions = {0: np.full((40, 40, 40), 60.0, dtype=np.float64)}
        dose.input_voxel_size = np.array([12.0, 12.0, 12.0], dtype=np.float64)
        dose.image_positions = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]
        dose.uid_set = UIDSet(sop_instance_uid="dose.sop", series_instance_uid="dose.series")
        dose.referenced_uids = {}

        # Mock primary CT (geometry source only) and plan (carries Fractions=20, which
        # must be ignored).
        ct = MagicMock()
        ct.uid_set = UIDSet(sop_instance_uid="ct.sop", series_instance_uid="ct.series")
        ct.referenced_uids = {}
        ct.input_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        ct.image_positions = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]

        plan = MagicMock()
        plan.uid_set = UIDSet(sop_instance_uid="plan.sop", series_instance_uid="plan.series")
        plan.referenced_uids = {}
        plan.plan_info = {"Fractions": 20}

        case.add_handler(Modality.CT, ct)
        case.add_handler(Modality.RTDOSE, dose)
        case.add_handler(Modality.RTPLAN, plan)

        # Explicit-array isocenter => no plan lookup for geometry; centred in the dose grid.
        case.preprocess_all(isocenter=np.array([234.0, 234.0, 234.0], dtype=np.float64))

        preprocessed_max = float(dose.grid_data_dict[0].data.max())
        assert preprocessed_max > 30.0, (
            f"Dose appears fractionated (max={preprocessed_max:.3f}); expected total ~60 Gy"
        )
        assert preprocessed_max == pytest.approx(60.0, abs=1.0)


class TestCaseIdentity:
    """_assign_case_identity: one Study + one FrameOfReference + one PatientID per case."""

    @staticmethod
    def _handler(sop, series, study, frame, referenced=None):
        handler = MagicMock()
        handler.uid_set = UIDSet(
            sop_instance_uid=sop,
            series_instance_uid=series,
            study_instance_uid=study,
            frame_of_reference_uid=frame,
        )
        handler.referenced_uids = referenced or {}
        return handler

    def test_headerless_case_gets_one_shared_identity(self):
        """Header-less handlers (no Study/Frame) all adopt one minted shared identity."""
        case = Case(case_path=Path("/tmp/case"), source_format="nifti")

        # No embedded header -> Study/Frame None, only Series/SOP (generate_instance_uids).
        ct = self._handler("ct.sop", "ct.series", None, None)
        dose = self._handler("dose.sop", "dose.series", None, None)
        struct = self._handler("struct.sop", "struct.series", None, None)

        case.add_handler(Modality.CT, ct)
        case.add_handler(Modality.RTDOSE, dose)
        case.add_handler(Modality.RTSTRUCT, struct)

        case._assign_case_identity()

        # All handlers now share one minted Study and one minted Frame (both non-None).
        studies = {h.uid_set.study_instance_uid for h in (ct, dose, struct)}
        frames = {h.uid_set.frame_of_reference_uid for h in (ct, dose, struct)}
        assert len(studies) == 1 and None not in studies
        assert len(frames) == 1 and None not in frames

        # Each handler keeps its own distinct Series/SOP.
        assert len({h.uid_set.sop_instance_uid for h in (ct, dose, struct)}) == 3
        assert len({h.uid_set.series_instance_uid for h in (ct, dose, struct)}) == 3
        assert ct.uid_set.sop_instance_uid == "ct.sop"
        assert dose.uid_set.sop_instance_uid == "dose.sop"

        # The frame-indexed graph links all three under the shared minted frame.
        shared_frame = ct.uid_set.frame_of_reference_uid
        assert len(case.uid_graph.get_nodes_by_frame_of_reference(shared_frame)) == 3

    def test_embedded_uid_headers_are_never_overwritten(self):
        """Handlers whose UIDs came from an embedded header keep their own Study/Frame."""
        case = Case(case_path=Path("/tmp/case"), source_format="nifti")

        # Both carry embedded headers with (distinct) Study/Frame -> authoritative.
        ct = self._handler("ct.sop", "ct.series", "ct.study", "ct.frame")
        dose = self._handler("dose.sop", "dose.series", "dose.study", "dose.frame")

        case.add_handler(Modality.CT, ct)
        case.add_handler(Modality.RTDOSE, dose)

        case._assign_case_identity()

        # Neither embedded identity is clobbered (no silent data loss).
        assert (ct.uid_set.study_instance_uid, ct.uid_set.frame_of_reference_uid) == (
            "ct.study",
            "ct.frame",
        )
        assert (dose.uid_set.study_instance_uid, dose.uid_set.frame_of_reference_uid) == (
            "dose.study",
            "dose.frame",
        )

    def test_headerless_handler_adopts_headered_anchor(self):
        """A mixed case: a header-less handler inherits the headered handler's identity."""
        case = Case(case_path=Path("/tmp/case"), source_format="nifti")

        ct = self._handler("ct.sop", "ct.series", "ct.study", "ct.frame")  # embedded header
        plan = self._handler("plan.sop", "plan.series", None, None)  # header-less

        case.add_handler(Modality.CT, ct)
        case.add_handler(Modality.RTPLAN, plan)

        case._assign_case_identity()

        # CT (headered) unchanged; plan (header-less) adopts CT's Study + Frame.
        assert ct.uid_set.study_instance_uid == "ct.study"
        assert ct.uid_set.frame_of_reference_uid == "ct.frame"
        assert plan.uid_set.study_instance_uid == "ct.study"
        assert plan.uid_set.frame_of_reference_uid == "ct.frame"
        # The header-less handler keeps its own Series/SOP.
        assert plan.uid_set.sop_instance_uid == "plan.sop"
        assert plan.uid_set.series_instance_uid == "plan.series"

    def test_coherent_case_preserved(self):
        """A case whose handlers already share identity is left unchanged (no-op)."""
        case = Case(case_path=Path("/tmp/case"), source_format="nifti")

        ct = self._handler("ct.sop", "ct.series", "shared.study", "shared.frame")
        dose = self._handler("dose.sop", "dose.series", "shared.study", "shared.frame")

        case.add_handler(Modality.CT, ct)
        case.add_handler(Modality.RTDOSE, dose)

        def snapshot():
            return [
                (
                    h.uid_set.sop_instance_uid,
                    h.uid_set.series_instance_uid,
                    h.uid_set.study_instance_uid,
                    h.uid_set.frame_of_reference_uid,
                )
                for h in (ct, dose)
            ]

        before = snapshot()
        case._assign_case_identity()

        assert snapshot() == before

    def test_missing_series_is_generated(self):
        """A header-less handler lacking a SeriesInstanceUID gets one minted."""
        case = Case(case_path=Path("/tmp/case"), source_format="nifti")

        ct = self._handler("ct.sop", None, None, None)
        case.add_handler(Modality.CT, ct)

        case._assign_case_identity()

        assert ct.uid_set.series_instance_uid is not None
        assert ct.uid_set.study_instance_uid is not None
        assert ct.uid_set.frame_of_reference_uid is not None
