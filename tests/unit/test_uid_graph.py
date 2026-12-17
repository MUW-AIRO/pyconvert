"""Tests for UIDGraph relationship tracking."""

import pytest

from pyconvert.constants import Modality
from pyconvert.uid.graph import UIDGraph, UIDNode
from pyconvert.uid.set import UIDSet


class TestUIDNode:
    """Tests for UIDNode class."""

    def test_create_node(self):
        uid_set = UIDSet(
            sop_instance_uid="1.2.3.4",
            series_instance_uid="1.2.3.5",
            frame_of_reference_uid="1.2.3.6",
        )
        node = UIDNode(uid_set=uid_set, modality=Modality.CT)

        assert node.sop_instance_uid == "1.2.3.4"
        assert node.series_instance_uid == "1.2.3.5"
        assert node.frame_of_reference_uid == "1.2.3.6"
        assert node.modality == Modality.CT

    def test_node_with_references(self):
        uid_set = UIDSet(sop_instance_uid="1.2.3.4")
        node = UIDNode(
            uid_set=uid_set,
            modality=Modality.RTSTRUCT,
            referenced_uids={
                "ReferencedFrameOfReferenceUID": "1.2.3.6",
                "ReferencedSeriesInstanceUID": "1.2.3.5",
            },
        )

        assert node.referenced_uids["ReferencedFrameOfReferenceUID"] == "1.2.3.6"

    def test_references_single_uid(self):
        uid_set = UIDSet(sop_instance_uid="1.2.3.4")
        node = UIDNode(
            uid_set=uid_set,
            modality=Modality.RTSTRUCT,
            referenced_uids={"ReferencedSeriesInstanceUID": "1.2.3.5"},
        )

        assert node.references("1.2.3.5") is True
        assert node.references("1.2.3.999") is False

    def test_references_list_of_uids(self):
        uid_set = UIDSet(sop_instance_uid="1.2.3.4")
        node = UIDNode(
            uid_set=uid_set,
            modality=Modality.RTSTRUCT,
            referenced_uids={
                "ReferencedSeriesSequence": ["1.2.3.5", "1.2.3.6"],
            },
        )

        assert node.references("1.2.3.5") is True
        assert node.references("1.2.3.6") is True
        assert node.references("1.2.3.7") is False

    def test_nifti_path_str_modality_is_normalised(self):
        """A plain-str modality such as ``"CT"`` is normalised to a ``Modality``.

        The NIfTI construction path passes a bare ``str``; ``__repr__`` and ``.value``
        must work on such a node.
        """
        uid_set = UIDSet(sop_instance_uid="1.2.3.4")
        node = UIDNode(uid_set=uid_set, modality="CT")

        # Accessors that assume a Modality must not raise on a str-origin node.
        assert repr(node) == "UIDNode(modality=CT, sop='1.2.3.4')"
        assert node.modality.value == "CT"
        assert isinstance(node.modality, Modality)
        # StrEnum equality is preserved for bare-str inputs.
        assert node.modality == Modality.CT


class TestUIDGraph:
    """Tests for UIDGraph class."""

    def test_add_and_get_node(self):
        graph = UIDGraph()
        uid_set = UIDSet(
            sop_instance_uid="1.2.3.4",
            series_instance_uid="1.2.3.5",
        )
        node = UIDNode(uid_set=uid_set, modality=Modality.CT)

        graph.add_node(node)

        retrieved = graph.get_node("1.2.3.4")
        assert retrieved is node

    def test_add_node_without_sop_raises(self):
        graph = UIDGraph()
        uid_set = UIDSet(series_instance_uid="1.2.3.5")  # No SOP
        node = UIDNode(uid_set=uid_set, modality=Modality.CT)

        with pytest.raises(ValueError, match="must have a SOPInstanceUID"):
            graph.add_node(node)

    def test_add_duplicate_sop_raises(self):
        graph = UIDGraph()
        uid_set = UIDSet(sop_instance_uid="1.2.3.4")
        node1 = UIDNode(uid_set=uid_set, modality=Modality.CT)
        node2 = UIDNode(uid_set=uid_set, modality=Modality.CT)

        graph.add_node(node1)
        with pytest.raises(ValueError, match="Duplicate SOPInstanceUID"):
            graph.add_node(node2)

    def test_get_nodes_by_series(self):
        graph = UIDGraph()
        series_uid = "1.2.3.100"

        # Add 3 CT slices in same series
        for i in range(3):
            uid_set = UIDSet(
                sop_instance_uid=f"1.2.3.{i}",
                series_instance_uid=series_uid,
            )
            graph.add_node(UIDNode(uid_set=uid_set, modality=Modality.CT))

        nodes = graph.get_nodes_by_series(series_uid)
        assert len(nodes) == 3

    def test_get_nodes_by_modality(self):
        graph = UIDGraph()

        # Add CT
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.1"),
                modality=Modality.CT,
            )
        )
        # Add RTSTRUCT
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.2"),
                modality=Modality.RTSTRUCT,
            )
        )
        # Add another CT
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.3"),
                modality=Modality.CT,
            )
        )

        ct_nodes = graph.get_nodes_by_modality(Modality.CT)
        assert len(ct_nodes) == 2

        struct_nodes = graph.get_nodes_by_modality(Modality.RTSTRUCT)
        assert len(struct_nodes) == 1

    def test_get_nodes_by_frame_of_reference(self):
        graph = UIDGraph()
        for_uid = "1.2.3.100"

        # Add nodes sharing frame of reference
        for i in range(2):
            uid_set = UIDSet(
                sop_instance_uid=f"1.2.3.{i}",
                frame_of_reference_uid=for_uid,
            )
            graph.add_node(UIDNode(uid_set=uid_set, modality=Modality.CT))

        nodes = graph.get_nodes_by_frame_of_reference(for_uid)
        assert len(nodes) == 2

    def test_get_series_uids(self):
        graph = UIDGraph()

        # Add nodes in different series
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.1", series_instance_uid="1.2.3.100"),
                modality=Modality.CT,
            )
        )
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.2", series_instance_uid="1.2.3.100"),
                modality=Modality.CT,
            )
        )
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.3", series_instance_uid="1.2.3.200"),
                modality=Modality.MR,
            )
        )

        all_series = graph.get_series_uids()
        assert len(all_series) == 2
        assert "1.2.3.100" in all_series
        assert "1.2.3.200" in all_series

        ct_series = graph.get_series_uids(modality=Modality.CT)
        assert ct_series == ["1.2.3.100"]


class TestUIDGraphRTQueries:
    """Tests for RT-specific query methods."""

    @pytest.fixture
    def rt_graph(self):
        """Create a graph with typical RT data relationships.

        In this package, images are 3D volumes (one SOP per volume).
        All RT objects share the same FrameOfReferenceUID for spatial alignment,
        but RTSTRUCT uses SeriesInstanceUID to identify the specific image.
        """
        graph = UIDGraph()

        # Shared frame of reference (spatial coordinate system)
        for_uid = "1.2.3.200"
        # CT series UID (identifies the specific image volume)
        ct_series_uid = "1.2.3.100"

        # CT volume (single 3D object, not slices)
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.10",
                    series_instance_uid=ct_series_uid,
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.CT,
            )
        )

        # RTSTRUCT referencing CT via SeriesInstanceUID (primary) and FOR (spatial)
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.20",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.RTSTRUCT,
                referenced_uids={
                    "ReferencedSeriesInstanceUID": ct_series_uid,
                    "ReferencedFrameOfReferenceUID": for_uid,
                },
            )
        )

        # RTPLAN referencing RTSTRUCT
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.30",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.RTPLAN,
                referenced_uids={
                    "ReferencedStructureSetSOPInstanceUID": "1.2.3.20",
                },
            )
        )

        # RTDOSE referencing RTPLAN
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.40",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.RTDOSE,
                referenced_uids={
                    "ReferencedRTPLANSOPInstanceUID": "1.2.3.30",
                },
            )
        )

        return graph

    def test_get_structures_for_frame_of_reference(self, rt_graph):
        structs = rt_graph.get_structures_for_frame_of_reference("1.2.3.200")
        assert len(structs) == 1
        assert structs[0].sop_instance_uid == "1.2.3.20"

    def test_get_structures_for_series(self, rt_graph):
        structs = rt_graph.get_structures_for_series("1.2.3.100")
        assert len(structs) == 1
        assert structs[0].sop_instance_uid == "1.2.3.20"

    def test_get_image_for_structure(self, rt_graph):
        image = rt_graph.get_image_for_structure("1.2.3.20")
        assert image is not None
        assert image.sop_instance_uid == "1.2.3.10"
        assert image.modality == Modality.CT

    def test_get_plans_for_structure(self, rt_graph):
        plans = rt_graph.get_plans_for_structure("1.2.3.20")
        assert len(plans) == 1
        assert plans[0].sop_instance_uid == "1.2.3.30"

    def test_get_structure_for_plan(self, rt_graph):
        struct = rt_graph.get_structure_for_plan("1.2.3.30")
        assert struct is not None
        assert struct.sop_instance_uid == "1.2.3.20"

    def test_get_doses_for_plan(self, rt_graph):
        doses = rt_graph.get_doses_for_plan("1.2.3.30")
        assert len(doses) == 1
        assert doses[0].sop_instance_uid == "1.2.3.40"

    def test_get_plan_for_dose(self, rt_graph):
        plan = rt_graph.get_plan_for_dose("1.2.3.40")
        assert plan is not None
        assert plan.sop_instance_uid == "1.2.3.30"

    def test_get_doses_for_plan_supports_alternate_reference_key(self):
        graph = UIDGraph()
        for_uid = "1.2.3.200"

        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.30",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.RTPLAN,
            )
        )

        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.41",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.RTDOSE,
                referenced_uids={
                    "ReferencedRTPlanSOPInstanceUID": "1.2.3.30",
                },
            )
        )

        doses = graph.get_doses_for_plan("1.2.3.30")
        assert len(doses) == 1
        assert doses[0].sop_instance_uid == "1.2.3.41"

    def test_get_plan_for_dose_supports_alternate_reference_key(self):
        graph = UIDGraph()
        for_uid = "1.2.3.200"

        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.30",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.RTPLAN,
            )
        )

        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.41",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.RTDOSE,
                referenced_uids={
                    "ReferencedRTPlanSOPInstanceUID": "1.2.3.30",
                },
            )
        )

        plan = graph.get_plan_for_dose("1.2.3.41")
        assert plan is not None
        assert plan.sop_instance_uid == "1.2.3.30"

    def test_get_all_by_frame_of_reference(self, rt_graph):
        result = rt_graph.get_all_by_frame_of_reference("1.2.3.200")
        assert "CT" in result
        assert len(result["CT"]) == 1
        assert "RTSTRUCT" in result
        assert "RTPLAN" in result
        assert "RTDOSE" in result

    def test_get_rt_chain_from_image(self, rt_graph):
        chain = rt_graph.get_rt_chain("1.2.3.10")
        assert len(chain["images"]) == 1
        assert len(chain["structures"]) == 1
        assert len(chain["plans"]) == 1
        assert len(chain["doses"]) == 1

    def test_get_rt_chain_from_dose(self, rt_graph):
        chain = rt_graph.get_rt_chain("1.2.3.40")
        assert len(chain["images"]) == 1
        assert len(chain["doses"]) == 1

    def test_get_image_for_structure_with_multiple_images_same_for(self):
        """Test that SeriesInstanceUID disambiguates when multiple images share FOR."""
        graph = UIDGraph()
        for_uid = "1.2.3.200"

        # Two images with same FOR (e.g., registered CT and MRI)
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.10",
                    series_instance_uid="1.2.3.100",  # CT series
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.CT,
            )
        )
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.11",
                    series_instance_uid="1.2.3.101",  # MR series
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.MR,
            )
        )

        # Struct contoured on CT (references CT series specifically)
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.20"),
                modality=Modality.RTSTRUCT,
                referenced_uids={
                    "ReferencedSeriesInstanceUID": "1.2.3.100",  # Points to CT
                    "ReferencedFrameOfReferenceUID": for_uid,
                },
            )
        )

        image = graph.get_image_for_structure("1.2.3.20")
        assert image is not None
        assert image.sop_instance_uid == "1.2.3.10"  # CT, not MR
        assert image.modality == Modality.CT

    def test_get_image_for_structure_fallback_to_for(self):
        """Test fallback to FOR when SeriesInstanceUID not specified."""
        graph = UIDGraph()
        for_uid = "1.2.3.200"

        # Single image
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.10",
                    series_instance_uid="1.2.3.100",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.CT,
            )
        )

        # Struct with only FOR reference (legacy or simplified case)
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.20",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.RTSTRUCT,
                referenced_uids={
                    "ReferencedFrameOfReferenceUID": for_uid,
                },
            )
        )

        image = graph.get_image_for_structure("1.2.3.20")
        assert image is not None
        assert image.sop_instance_uid == "1.2.3.10"

    def test_get_image_for_structure_ambiguous_returns_none(self):
        """Test that ambiguous FOR (multiple images, no series ref) returns None."""
        graph = UIDGraph()
        for_uid = "1.2.3.200"

        # Two images with same FOR
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.10",
                    series_instance_uid="1.2.3.100",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.CT,
            )
        )
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.11",
                    series_instance_uid="1.2.3.101",
                    frame_of_reference_uid=for_uid,
                ),
                modality=Modality.MR,
            )
        )

        # Struct without SeriesInstanceUID - ambiguous!
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.20"),
                modality=Modality.RTSTRUCT,
                referenced_uids={
                    "ReferencedFrameOfReferenceUID": for_uid,
                },
            )
        )

        image = graph.get_image_for_structure("1.2.3.20")
        assert image is None  # Cannot determine which image


class TestUIDGraphValidation:
    """Tests for validation methods."""

    def test_validate_valid_graph(self):
        graph = UIDGraph()

        # CT series
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.10",
                    series_instance_uid="1.2.3.100",
                ),
                modality=Modality.CT,
            )
        )

        # RTSTRUCT referencing existing series
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.20"),
                modality=Modality.RTSTRUCT,
                referenced_uids={"ReferencedSeriesInstanceUID": "1.2.3.100"},
            )
        )

        issues = graph.validate()
        assert len(issues) == 0

    def test_validate_missing_series_reference(self):
        graph = UIDGraph()

        # RTSTRUCT referencing non-existent series
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.20"),
                modality=Modality.RTSTRUCT,
                referenced_uids={"ReferencedSeriesInstanceUID": "1.2.3.999"},
            )
        )

        issues = graph.validate()
        assert len(issues) == 1
        assert "missing Series" in issues[0]

    def test_validate_missing_sop_reference(self):
        graph = UIDGraph()

        # RTPLAN referencing non-existent RTSTRUCT
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.30"),
                modality=Modality.RTPLAN,
                referenced_uids={"ReferencedStructureSetSOPInstanceUID": "1.2.3.999"},
            )
        )

        issues = graph.validate()
        assert len(issues) == 1
        assert "missing SOP" in issues[0]

    def test_get_orphaned_nodes(self):
        graph = UIDGraph()

        # CT (root, not orphan)
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.10"),
                modality=Modality.CT,
            )
        )

        # RTSTRUCT not referenced by anything (orphan)
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.20"),
                modality=Modality.RTSTRUCT,
            )
        )

        orphans = graph.get_orphaned_nodes()
        assert len(orphans) == 1
        assert orphans[0].sop_instance_uid == "1.2.3.20"


class TestUIDGraphSerialization:
    """Tests for serialization/deserialization."""

    def test_to_dict(self):
        graph = UIDGraph()
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.10",
                    series_instance_uid="1.2.3.100",
                ),
                modality=Modality.CT,
                metadata={"description": "Test CT"},
            )
        )

        data = graph.to_dict()

        assert "nodes" in data
        assert len(data["nodes"]) == 1
        assert data["nodes"][0]["modality"] == "CT"
        assert data["nodes"][0]["uid_set"]["SOPInstanceUID"] == "1.2.3.10"

    def test_from_dict(self):
        data = {
            "nodes": [
                {
                    "uid_set": {
                        "SOPInstanceUID": "1.2.3.10",
                        "SeriesInstanceUID": "1.2.3.100",
                        "StudyInstanceUID": None,
                        "FrameOfReferenceUID": None,
                    },
                    "modality": "CT",
                    "referenced_uids": {},
                    "metadata": {},
                }
            ]
        }

        graph = UIDGraph.from_dict(data)

        assert len(graph) == 1
        node = graph.get_node("1.2.3.10")
        assert node is not None
        assert node.modality == Modality.CT

    def test_roundtrip(self):
        graph = UIDGraph()

        # Add CT
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(
                    sop_instance_uid="1.2.3.10",
                    series_instance_uid="1.2.3.100",
                    frame_of_reference_uid="1.2.3.200",
                ),
                modality=Modality.CT,
            )
        )

        # Add RTSTRUCT with references
        graph.add_node(
            UIDNode(
                uid_set=UIDSet(sop_instance_uid="1.2.3.20"),
                modality=Modality.RTSTRUCT,
                referenced_uids={
                    "ReferencedSeriesInstanceUID": "1.2.3.100",
                    "ReferencedFrameOfReferenceUID": "1.2.3.200",
                },
            )
        )

        # Roundtrip
        data = graph.to_dict()
        restored = UIDGraph.from_dict(data)

        assert len(restored) == 2

        # Verify relationships preserved
        structs = restored.get_structures_for_series("1.2.3.100")
        assert len(structs) == 1


class TestModality:
    """Tests for Modality enum."""

    def test_modality_values(self):
        assert Modality.CT.value == "CT"
        assert Modality.RTSTRUCT.value == "RTSTRUCT"
        assert Modality.RTPLAN.value == "RTPLAN"
        assert Modality.RTDOSE.value == "RTDOSE"
