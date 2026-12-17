"""UID-based relationship graph for DICOM RT objects.

This module provides the UIDGraph class which tracks relationships
between DICOM objects using their UIDs. This enables proper linking
of RT data (e.g., which StructureSet references which CT series,
which Dose references which Plan).
"""

import logging

from pyconvert.constants import Modality
from pyconvert.uid.set import UIDSet

logger = logging.getLogger(__name__)


class UIDNode:
    """A node in the UID graph representing a single DICOM object.

    Attributes:
        uid_set: The UIDs identifying this object.
        modality: The DICOM modality type. Always a ``Modality`` after
            construction (a bare-str input is normalised in ``__init__``).
        referenced_uids: Dict mapping reference type to referenced UID(s).
            Keys are DICOM reference tag names like "ReferencedFrameOfReferenceUID",
            "ReferencedSOPInstanceUID", "ReferencedSeriesInstanceUID".
        metadata: Optional dict for additional object metadata.
    """

    def __init__(
        self,
        uid_set: UIDSet,
        modality: Modality | str,
        referenced_uids: dict[str, str | list[str]] | None = None,
        metadata: dict | None = None,
    ):
        self.uid_set = uid_set
        # Normalise to a Modality: the NIfTI path passes a bare str (e.g. "CT"), which
        # has no .value. Modality is a StrEnum, so enum inputs are unchanged.
        self.modality = modality if isinstance(modality, Modality) else Modality(modality)
        self.referenced_uids = referenced_uids or {}
        self.metadata = metadata or {}

    @property
    def sop_instance_uid(self) -> str | None:
        """Primary identifier for this node."""
        return self.uid_set.sop_instance_uid

    @property
    def series_instance_uid(self) -> str | None:
        """Series this object belongs to."""
        return self.uid_set.series_instance_uid

    @property
    def frame_of_reference_uid(self) -> str | None:
        """Coordinate system this object is in."""
        return self.uid_set.frame_of_reference_uid

    def references(self, uid: str) -> bool:
        """Check if this node references the given UID."""
        for ref_value in self.referenced_uids.values():
            if isinstance(ref_value, list):
                if uid in ref_value:
                    return True
            elif ref_value == uid:
                return True
        return False

    def __repr__(self) -> str:
        return f"UIDNode(modality={self.modality.value}, sop={self.sop_instance_uid!r})"


def _as_single_uid(value: str | list[str] | None) -> str | None:
    """Return a single UID from a referenced-UID value.

    Referenced-UID entries are ``str`` for single-valued references and ``list[str]``
    for multi-valued ones (e.g. multiple doses). The lookups here concern
    single-valued reference tags, so a str is returned unchanged and a list is
    reduced to its first element (or None if empty).

    Args:
        value: A referenced-UID entry: a str, a list of str, or None.

    Returns:
        The single UID string, or None.
    """
    if isinstance(value, list):
        return value[0] if value else None
    return value


class UIDGraph:
    """Graph structure tracking relationships between DICOM objects via UIDs.

    NOTE: This package stores images as 3D volumes, not individual DICOM slices.
    Each image (CT, MR, etc.) is a single object with one SOPInstanceUID, unlike
    standard DICOM where each slice has its own SOP.

    UID structure in this package:

        Study Instance UID (shared by all objects in a case)
        │
        ├── Image Volume (CT/MR/PET)
        │   ├── SOP Instance UID (one per 3D volume)
        │   ├── Series Instance UID (unique identifier for this volume)
        │   └── Frame of Reference UID (spatial coordinate system)
        │
        ├── Structure Set
        │   ├── SOP Instance UID
        │   ├── Frame of Reference UID (same spatial space as image)
        │   └── Referenced Series Instance UID > identifies which image
        │
        ├── RT Plan
        │   ├── SOP Instance UID
        │   ├── Frame of Reference UID
        │   ├── Referenced Structure Set SOP > links to struct
        │   └── Dose Reference UID (forward ref to expected dose)
        │
        └── RT Dose
            ├── SOP Instance UID
            ├── Frame of Reference UID
            └── Referenced RT Plan SOP > links to plan

    Key concepts:
        - FrameOfReferenceUID indicates objects are in the same spatial coordinate
          system. Multiple images can share the same FOR (e.g., registered CT and MRI).
        - SeriesInstanceUID uniquely identifies a specific image volume.
        - RTSTRUCT uses SeriesInstanceUID to reference the specific image it was
          contoured on, while FrameOfReferenceUID indicates spatial alignment.
        - RTPLAN references RTSTRUCT SOP and may forward-reference Dose.
        - RTDOSE references the RTPLAN it was computed from.
    """

    def __init__(self):
        # Primary storage: SOPInstanceUID > UIDNode
        self._nodes: dict[str, UIDNode] = {}

        # Index: SeriesInstanceUID > Set of SOPInstanceUIDs
        self._series_index: dict[str, set[str]] = {}

        # Index: FrameOfReferenceUID > Set of SOPInstanceUIDs
        self._for_index: dict[str, set[str]] = {}

        # Index: Modality > Set of SOPInstanceUIDs
        self._modality_index: dict[Modality, set[str]] = {}

    def add_node(self, node: UIDNode) -> None:
        """Add a node to the graph.

        Args:
            node: The UIDNode to add.

        Raises:
            ValueError: If node has no SOPInstanceUID or if duplicate SOP found.
        """
        sop_uid = node.sop_instance_uid
        if not sop_uid:
            raise ValueError("Node must have a SOPInstanceUID")

        if sop_uid in self._nodes:
            raise ValueError(f"Duplicate SOPInstanceUID: {sop_uid}")

        # Add to primary storage
        self._nodes[sop_uid] = node

        # Update series index
        if node.series_instance_uid:
            if node.series_instance_uid not in self._series_index:
                self._series_index[node.series_instance_uid] = set()
            self._series_index[node.series_instance_uid].add(sop_uid)

        # Update frame of reference index
        if node.frame_of_reference_uid:
            if node.frame_of_reference_uid not in self._for_index:
                self._for_index[node.frame_of_reference_uid] = set()
            self._for_index[node.frame_of_reference_uid].add(sop_uid)

        # Update modality index
        if node.modality not in self._modality_index:
            self._modality_index[node.modality] = set()
        self._modality_index[node.modality].add(sop_uid)

    def get_node(self, sop_instance_uid: str) -> UIDNode | None:
        """Get a node by its SOPInstanceUID."""
        return self._nodes.get(sop_instance_uid)

    def get_nodes_by_series(self, series_instance_uid: str) -> list[UIDNode]:
        """Get all nodes belonging to a series."""
        sop_uids = self._series_index.get(series_instance_uid, set())
        return [self._nodes[sop] for sop in sop_uids]

    def get_nodes_by_modality(self, modality: Modality) -> list[UIDNode]:
        """Get all nodes of a specific modality."""
        sop_uids = self._modality_index.get(modality, set())
        return [self._nodes[sop] for sop in sop_uids]

    def get_nodes_by_frame_of_reference(self, frame_of_reference_uid: str) -> list[UIDNode]:
        """Get all nodes sharing a frame of reference."""
        sop_uids = self._for_index.get(frame_of_reference_uid, set())
        return [self._nodes[sop] for sop in sop_uids]

    def get_series_uids(self, modality: Modality | None = None) -> list[str]:
        """Get all unique SeriesInstanceUIDs, optionally filtered by modality."""
        if modality is None:
            return list(self._series_index.keys())

        series_uids = set()
        for node in self.get_nodes_by_modality(modality):
            if node.series_instance_uid:
                series_uids.add(node.series_instance_uid)
        return list(series_uids)

    # ========================
    # RT-specific query methods
    # ========================

    def get_structures_for_series(self, series_instance_uid: str) -> list[UIDNode]:
        """Get RTSTRUCT nodes that reference the given image series.

        Note: In this package, structures primarily link via FrameOfReferenceUID.
        This method is provided for compatibility with DICOM workflows where
        the series reference is explicitly stored.

        Args:
            series_instance_uid: The SeriesInstanceUID of the image volume.

        Returns:
            List of RTSTRUCT nodes referencing this series.
        """
        result = []
        for node in self.get_nodes_by_modality(Modality.RTSTRUCT):
            ref_series = node.referenced_uids.get("ReferencedSeriesInstanceUID")
            if ref_series == series_instance_uid:
                result.append(node)
        return result

    def get_structures_for_frame_of_reference(self, frame_of_reference_uid: str) -> list[UIDNode]:
        """Get RTSTRUCT nodes that reference the given frame of reference."""
        result = []
        for node in self.get_nodes_by_modality(Modality.RTSTRUCT):
            ref_for = node.referenced_uids.get("ReferencedFrameOfReferenceUID")
            if ref_for == frame_of_reference_uid:
                result.append(node)
        return result

    def get_plans_for_structure(self, rtstruct_sop_uid: str) -> list[UIDNode]:
        """Get RTPLAN nodes that reference the given RTSTRUCT.

        Args:
            rtstruct_sop_uid: SOPInstanceUID of the RTSTRUCT.

        Returns:
            List of RTPLAN nodes referencing this structure set.
        """
        result = []
        for node in self.get_nodes_by_modality(Modality.RTPLAN):
            ref_struct = node.referenced_uids.get("ReferencedStructureSetSOPInstanceUID")
            if ref_struct == rtstruct_sop_uid:
                result.append(node)
        return result

    def get_doses_for_plan(self, rtplan_sop_uid: str) -> list[UIDNode]:
        """Get RTDOSE nodes that reference the given RTPLAN.

        Args:
            rtplan_sop_uid: SOPInstanceUID of the RTPLAN.

        Returns:
            List of RTDOSE nodes referencing this plan.
        """
        result = []
        for node in self.get_nodes_by_modality(Modality.RTDOSE):
            ref_plan = node.referenced_uids.get(
                "ReferencedRTPLANSOPInstanceUID"
            ) or node.referenced_uids.get("ReferencedRTPlanSOPInstanceUID")
            if ref_plan == rtplan_sop_uid:
                result.append(node)
        return result

    def get_plan_for_dose(self, rtdose_sop_uid: str) -> UIDNode | None:
        """Get the RTPLAN referenced by the given RTDOSE.

        Args:
            rtdose_sop_uid: SOPInstanceUID of the RTDOSE.

        Returns:
            The RTPLAN node, or None if not found.
        """
        dose_node = self.get_node(rtdose_sop_uid)
        if not dose_node:
            return None
        ref_plan = _as_single_uid(
            dose_node.referenced_uids.get("ReferencedRTPLANSOPInstanceUID")
            or dose_node.referenced_uids.get("ReferencedRTPlanSOPInstanceUID")
        )
        if ref_plan:
            return self.get_node(ref_plan)
        return None

    def get_image_series_for_structure(self, rtstruct_sop_uid: str) -> str | None:
        """Get the SeriesInstanceUID of the image referenced by an RTSTRUCT.

        Note: In this package, the primary link is via FrameOfReferenceUID.
        Use get_image_for_structure() for the preferred lookup method.

        Args:
            rtstruct_sop_uid: SOPInstanceUID of the RTSTRUCT.

        Returns:
            SeriesInstanceUID, or None if not found.
        """
        node = self.get_node(rtstruct_sop_uid)
        if not node:
            return None
        return _as_single_uid(node.referenced_uids.get("ReferencedSeriesInstanceUID"))

    def get_image_for_structure(self, rtstruct_sop_uid: str) -> UIDNode | None:
        """Get the image volume that an RTSTRUCT is contoured on.

        Uses SeriesInstanceUID as the primary link (identifies specific image),
        with FrameOfReferenceUID as fallback (if only one image in that space).

        Args:
            rtstruct_sop_uid: SOPInstanceUID of the RTSTRUCT.

        Returns:
            The image node, or None if not found.
        """
        struct_node = self.get_node(rtstruct_sop_uid)
        if not struct_node:
            return None

        # Primary: use ReferencedSeriesInstanceUID
        ref_series = _as_single_uid(struct_node.referenced_uids.get("ReferencedSeriesInstanceUID"))
        if ref_series:
            nodes = self.get_nodes_by_series(ref_series)
            if nodes:
                return nodes[0]  # Return first (should be only one for 3D volume)

        # Fallback: use FrameOfReferenceUID (only if unambiguous)
        for_uid = struct_node.referenced_uids.get("ReferencedFrameOfReferenceUID")
        if not for_uid:
            for_uid = struct_node.frame_of_reference_uid
        if not for_uid:
            return None

        # Find images with matching FOR
        image_nodes = []
        for modality in Modality.image_modalities():
            for node in self.get_nodes_by_modality(modality):
                if node.frame_of_reference_uid == for_uid:
                    image_nodes.append(node)

        # Only return if unambiguous (one image in this FOR)
        if len(image_nodes) == 1:
            return image_nodes[0]

        return None  # Ambiguous or not found

    def get_structure_for_plan(self, rtplan_sop_uid: str) -> UIDNode | None:
        """Get the RTSTRUCT referenced by the given RTPLAN.

        Args:
            rtplan_sop_uid: SOPInstanceUID of the RTPLAN.

        Returns:
            The RTSTRUCT node, or None if not found.
        """
        plan_node = self.get_node(rtplan_sop_uid)
        if not plan_node:
            return None
        ref_struct = _as_single_uid(
            plan_node.referenced_uids.get("ReferencedStructureSetSOPInstanceUID")
        )
        if ref_struct:
            return self.get_node(ref_struct)
        return None

    def get_referenced_dose_from_plan(self, rtplan_sop_uid: str) -> str | None:
        """Get the DoseReferenceUID specified in an RTPLAN (forward reference).

        This is the expected dose that the plan references, not doses computed
        from the plan. Use get_doses_for_plan() for backward references.

        Args:
            rtplan_sop_uid: SOPInstanceUID of the RTPLAN.

        Returns:
            DoseReferenceUID, or None if not specified.
        """
        plan_node = self.get_node(rtplan_sop_uid)
        if not plan_node:
            return None
        return _as_single_uid(plan_node.referenced_uids.get("DoseReferenceUID"))

    def get_all_by_frame_of_reference(
        self, frame_of_reference_uid: str
    ) -> dict[str, list[UIDNode]]:
        """Get all RT objects sharing a frame of reference, grouped by modality.

        Args:
            frame_of_reference_uid: The FrameOfReferenceUID.

        Returns:
            Dict mapping modality name to list of nodes.
        """
        result: dict[str, list[UIDNode]] = {}
        for node in self.get_nodes_by_frame_of_reference(frame_of_reference_uid):
            # node.modality is normalised to a Modality in UIDNode.__init__.
            modality_name = node.modality.value
            if modality_name not in result:
                result[modality_name] = []
            result[modality_name].append(node)
        return result

    def get_rt_chain(self, start_uid: str) -> dict[str, list[UIDNode]]:
        """Traverse the RT reference chain starting from any object.

        Given any RT object (image, struct, plan, or dose), find all related
        objects by following FrameOfReferenceUID and explicit references.

        Args:
            start_uid: SOPInstanceUID to start from.

        Returns:
            Dict with keys 'images', 'structures', 'plans', 'doses' containing
            all related nodes.
        """
        result: dict[str, list[UIDNode]] = {
            "images": [],
            "structures": [],
            "plans": [],
            "doses": [],
        }

        node = self.get_node(start_uid)
        if not node:
            return result

        # Get frame of reference to find all co-registered objects
        for_uid = node.frame_of_reference_uid
        if not for_uid:
            for_uid = _as_single_uid(node.referenced_uids.get("ReferencedFrameOfReferenceUID"))

        if for_uid:
            # Get all objects sharing this frame of reference
            for n in self.get_nodes_by_frame_of_reference(for_uid):
                if n.modality in Modality.image_modalities():
                    result["images"].append(n)
                elif n.modality == Modality.RTSTRUCT:
                    result["structures"].append(n)
                elif n.modality == Modality.RTPLAN:
                    result["plans"].append(n)
                elif n.modality == Modality.RTDOSE:
                    result["doses"].append(n)
        else:
            # Fallback: follow explicit references
            visited = set()
            to_visit = [start_uid]

            while to_visit:
                uid = to_visit.pop()
                if uid in visited:
                    continue
                visited.add(uid)

                chain_node = self.get_node(uid)
                if not chain_node:
                    continue

                # Categorize
                if chain_node.modality in Modality.image_modalities():
                    result["images"].append(chain_node)
                elif chain_node.modality == Modality.RTSTRUCT:
                    result["structures"].append(chain_node)
                    for plan in self.get_plans_for_structure(uid):
                        if plan.sop_instance_uid is not None:
                            to_visit.append(plan.sop_instance_uid)
                elif chain_node.modality == Modality.RTPLAN:
                    result["plans"].append(chain_node)
                    struct = self.get_structure_for_plan(uid)
                    if struct and struct.sop_instance_uid is not None:
                        to_visit.append(struct.sop_instance_uid)
                    for dose in self.get_doses_for_plan(uid):
                        if dose.sop_instance_uid is not None:
                            to_visit.append(dose.sop_instance_uid)
                elif chain_node.modality == Modality.RTDOSE:
                    result["doses"].append(chain_node)
                    dose_plan = self.get_plan_for_dose(uid)
                    if dose_plan and dose_plan.sop_instance_uid is not None:
                        to_visit.append(dose_plan.sop_instance_uid)

        return result

    # ========================
    # Validation methods
    # ========================

    def validate(self) -> list[str]:
        """Validate the graph for referential integrity.

        Returns:
            List of warning/error messages. Empty list means valid.
        """
        issues = []

        for sop_uid, node in self._nodes.items():
            # Check referenced objects exist (for internal references)
            for ref_type, ref_value in node.referenced_uids.items():
                ref_uids = [ref_value] if isinstance(ref_value, str) else ref_value

                for ref_uid in ref_uids:
                    # Check if it's a SOP reference
                    if "SOPInstance" in ref_type:
                        if ref_uid not in self._nodes:
                            issues.append(
                                f"{node.modality.value} ({sop_uid[:20]}...) "
                                f"references missing SOP {ref_uid[:20]}..."
                            )

                    # Check if it's a Series reference
                    elif "Series" in ref_type:
                        if ref_uid not in self._series_index:
                            issues.append(
                                f"{node.modality.value} ({sop_uid[:20]}...) "
                                f"references missing Series {ref_uid[:20]}..."
                            )

                    # Check if it's a FrameOfReference reference
                    elif "FrameOfReference" in ref_type:
                        if ref_uid not in self._for_index:
                            issues.append(
                                f"{node.modality.value} ({sop_uid[:20]}...) "
                                f"references missing FrameOfReference {ref_uid[:20]}..."
                            )

        return issues

    def get_orphaned_nodes(self) -> list[UIDNode]:
        """Find nodes that are not referenced by any other node.

        Note: Image series are expected to be "roots" and won't be flagged.

        Returns:
            List of orphaned nodes.
        """
        # Collect all referenced UIDs
        referenced_sops = set()
        referenced_series = set()

        for node in self._nodes.values():
            for ref_type, ref_value in node.referenced_uids.items():
                ref_uids = [ref_value] if isinstance(ref_value, str) else ref_value
                for ref_uid in ref_uids:
                    if "SOPInstance" in ref_type:
                        referenced_sops.add(ref_uid)
                    elif "Series" in ref_type:
                        referenced_series.add(ref_uid)

        orphans = []
        for node in self._nodes.values():
            # Skip image modalities - they are expected roots
            if node.modality in Modality.image_modalities():
                continue

            is_referenced = (
                node.sop_instance_uid in referenced_sops
                or node.series_instance_uid in referenced_series
            )

            if not is_referenced:
                orphans.append(node)

        return orphans

    # ========================
    # Utility methods
    # ========================

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, sop_instance_uid: str) -> bool:
        return sop_instance_uid in self._nodes

    def __iter__(self):
        return iter(self._nodes.values())

    def to_dict(self) -> dict:
        """Serialize graph to dictionary for JSON export."""
        return {
            "nodes": [
                {
                    "uid_set": node.uid_set.to_dict(),
                    "modality": node.modality.value,
                    "referenced_uids": node.referenced_uids,
                    "metadata": node.metadata,
                }
                for node in self._nodes.values()
            ]
        }

    @classmethod
    def from_dict(cls, data: dict) -> "UIDGraph":
        """Deserialize graph from dictionary."""
        graph = cls()
        for node_data in data.get("nodes", []):
            node = UIDNode(
                uid_set=UIDSet.from_dict(node_data["uid_set"]),
                modality=Modality(node_data["modality"]),
                referenced_uids=node_data.get("referenced_uids", {}),
                metadata=node_data.get("metadata", {}),
            )
            graph.add_node(node)
        return graph
