"""
Case module for representing a single radiotherapy treatment case.

A Case represents a single treatment episode containing image data (CT, MRI, or
generic Image), Dose, RTSTRUCT, and RTPLAN data. This is distinct from a
Patient, who may have multiple Cases over time (e.g., initial treatment and
recurrence).

The Case class can be instantiated from different data sources:
    - DICOM files: Case.from_dicom(folder_path)
    - NIfTI files: Case.from_nifti(folder_path)

Classes:
    - Case: Represents a single radiotherapy treatment case.

Typical usage example::

    # Load from DICOM
    case = Case.from_dicom(
        dicom_path=Path("data/Patient001/Study_2023"),
        modalities=["CT", "RTDOSE", "RTSTRUCT", "RTPLAN"]
    )

    # Load from NIfTI
    case = Case.from_nifti(
        nifti_path=Path("data/patient_001/case_1"),
        roi_mapping={"PTV": "mask_PTVT_427.nii.gz", ...}
    )

    # Process and save
    case.preprocess_all()
    case.save_all_npy(save_path=Path("output/Patient001"))
"""

import json
import logging
import os
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import numpy as np
from pydicom.uid import generate_uid

from pyconvert.constants import Modality, SourceFormat
from pyconvert.uid.graph import UIDGraph
from pyconvert.uid.set import UIDSet
from pyconvert.utils.load_config import load_config

logger = logging.getLogger(__name__)

__all__ = ["Case"]

# Known modality names (everything else in file_mapping is a structure)
_KNOWN_MODALITIES = {"CT", "MR", "RTIMAGE", "RTDOSE", "RTSTRUCT", "RTPLAN"}


class Case:
    """
    Represents a single radiotherapy treatment case.

    A Case contains modalities (CT, MRI, Image, Dose, RTSTRUCT, RTPLAN)
    for a single treatment episode. Multiple Cases can belong to one Patient.

    Use factory methods to create instances:
        - Case.from_dicom(): Load from DICOM files
        - Case.from_nifti(): Load from NIfTI files

    Attributes:
        case_id (str): Unique identifier for this case (typically folder name).
        case_path (Path): Path to the directory containing data files.
        patient_id (Optional[str]): Patient identifier.
        source_format (SourceFormat): Data source format ("dicom" or "nifti").
        modalities (list[Modality]): List of loaded modalities.
        modality_handlers (Dict): Dictionary mapping Modality enum to dict of handlers
            keyed by SOPInstanceUID. Use get_handler()/get_handlers() for access.
        uid_graph (UIDGraph): Graph tracking UID relationships between handlers.
    """

    def __init__(
        self,
        case_path: Path,
        case_id: str | None = None,
        patient_id: str | None = None,
        source_format: str | SourceFormat = SourceFormat.DICOM,
    ):
        """
        Initialize a Case (prefer using factory methods from_dicom/from_nifti).

        Args:
            case_path (Path): Path to directory containing data files.
            case_id (Optional[str]): Unique identifier for this case.
                                     Defaults to the folder name.
            patient_id (Optional[str]): Patient identifier.
            source_format (str | SourceFormat): Data source format, as a str
                ("dicom"/"nifti") or a SourceFormat member; normalised to SourceFormat.
        """

        self.case_path = Path(case_path)
        self.case_id = case_id or self.case_path.name
        self._patient_id = patient_id
        self.source_format: SourceFormat = SourceFormat(source_format)
        self.modalities: list[Modality] = []
        # Keyed by Modality; StrEnum members double as their str value, so a plain
        # str such as "CT" still resolves to the same key transparently.
        self.modality_handlers: dict[Modality, dict[str, Any]] = {}
        self.uid_graph: UIDGraph = UIDGraph()
        self.roi_config_path: Path | None = None

        # NIfTI-specific attributes
        self._file_mapping: dict[str, str] | None = None
        self._roi_mapping: list[dict[str, Any]] | None = None

    @classmethod
    def from_dicom(
        cls,
        dicom_path: Path,
        roi_config_path: Path | None = None,
        modalities: list[str | Modality] | None = None,
        case_id: str | None = None,
        patient_id: str | None = None,
    ) -> "Case":
        """
        Create a Case by loading DICOM files from a directory.

        Args:
            dicom_path (Path): Path to directory containing DICOM files.
            roi_config_path (Optional[Path]): Path to ROI configuration file for structure naming.
            modalities (list[str | Modality] | None): Modalities to load, as plain
                strings (e.g. "CT") or Modality members. Validated and normalised to
                Modality at this ingest boundary. None loads no modalities.
            case_id (Optional[str]): Unique identifier for this case.
            patient_id (Optional[str]): Patient identifier (extracted from DICOM if not set).

        Returns:
            Case: Loaded case instance.

        Raises:
            ValueError: If any requested modality is not a supported Modality value.
        """
        case = cls(
            case_path=dicom_path,
            case_id=case_id,
            patient_id=patient_id,
            source_format=SourceFormat.DICOM,
        )

        # Normalise to Modality members and raise on any unknown value before loading
        # any handler.
        for modality in case._validate_modalities(modalities or []):
            case._add_modality_dicom(modality, roi_config_path=roi_config_path)

        return case

    @classmethod
    def from_nifti(
        cls,
        nifti_path: Path,
        roi_config_path: Path | None = None,
        case_id: str | None = None,
        patient_id: str | None = None,
        auto_reference: bool = False,
    ) -> "Case":
        """
        Create a Case by loading NIfTI files.

        Two ways to find the files:

        * **With** ``roi_config_path``: the config's ``file_mapping`` maps filenames to their
          target (modality or structure name). Known modalities are: "CT", "RTDOSE", "RTPLAN";
          any other value is treated as a structure name. Only files that exist in the directory
          are loaded. Use this for NIfTI data not written by pyconvert.
        * **Without** it: every ``*.nii``/``*.nii.gz`` file is classified by the ``object_info``
          in its pyconvert UID header (CT/MR image, RTDOSE plan/beam dose, RTSTRUCT mask; masks
          also carry their ROI name, number and type), and a ``*.json`` file holding a
          ``BeamSequence`` is loaded as the plan. Plan and beam dose files of one plan are merged
          into one dose handler. A NIfTI file without such a header raises ``ValueError`` - pass
          a config for it.

        Case identity limitation:
            A NIfTI/JSON case folder is treated as one case with a single
            ``StudyInstanceUID`` and ``FrameOfReferenceUID`` shared by every
            modality; multiple frames of reference per folder are unsupported.
            Files without an embedded UID extension get one shared Study + Frame
            minted for the whole case (see ``_assign_case_identity``).

        Args:
            nifti_path (Path): Path to directory containing NIfTI files.
            roi_config_path (Optional[Path]): ROI configuration with ``file_mapping`` and
                ``roi_definitions``; if None, the files are identified from their headers.
            case_id (Optional[str]): Unique identifier for this case.
            patient_id (Optional[str]): Patient identifier.
            auto_reference (bool): If True, automatically establish UID references
                between modalities assuming a single chain: Image > StructureSet > Plan <> Dose.
                Only use this when you have at most one of each modality type.
                Default is False.

        Returns:
            Case: Loaded case instance.
        """
        nifti_path = Path(nifti_path)
        if not nifti_path.exists():
            raise FileNotFoundError(f"Directory not found: {nifti_path}")

        case = cls(
            case_path=nifti_path,
            case_id=case_id,
            patient_id=patient_id,
            source_format=SourceFormat.NIFTI,
        )

        if roi_config_path is None:
            case._load_nifti_from_headers()
            modalities_to_load = []
        else:
            # Use provided mapping
            # TODO: note in docs how the harmonization is different for NIfTI and DICOM
            case.roi_config_path = roi_config_path
            with open(roi_config_path, encoding="utf-8") as f:
                roi_config = json.load(f)
            case._file_mapping = roi_config["file_mapping"]
            case._roi_mapping = roi_config["roi_definitions"]

            # Determine which modalities to load based on existing files
            modalities_to_load = case._get_available_modalities_nifti()

        for modality in modalities_to_load:
            case._add_modality_nifti(modality)

        # Make the case coherent: one Study + one Frame of Reference + one
        # PatientID across all handlers (no-op when identity is already coherent,
        # e.g. embedded-UID NIfTI or DICOM re-read).
        case._assign_case_identity()

        # Auto-reference if requested
        if auto_reference:
            case._auto_reference_modalities()

        return case

    def _assign_case_identity(self) -> None:
        """Assign one shared Study + Frame + PatientID to header-less handlers only.

        A NIfTI/JSON file without an embedded UID extension yields a handler with
        no ``StudyInstanceUID``/``FrameOfReferenceUID`` (only Series + SOP are
        minted), which would leave the case without a shared study/frame.

        The anchor identity is taken from the first handler that already carries
        one, otherwise a new Study + Frame is minted once. Identities read from an
        embedded header are never overwritten; if two headers disagree, both are
        kept and the mismatch is logged at debug level. The method is idempotent,
        and the frame-indexed ``uid_graph`` is rebuilt afterwards.

        Note:
            ``UIDSet`` does not carry ``PatientID``; the single case PatientID is
            threaded separately via ``self._patient_id`` (resolved from the plan or
            the ``from_nifti`` argument by the ``patient_id`` property).
        """
        handlers = [
            handler
            for handlers_dict in self.modality_handlers.values()
            for handler in handlers_dict.values()
            if handler is not None
        ]
        if not handlers:
            return

        # Anchor = the identity of the first handler that already has one (i.e. read
        # it from an embedded header); else mint one shared Study + Frame once.
        anchor_study: str | None = None
        anchor_frame: str | None = None
        for handler in handlers:
            uid_set = handler.uid_set
            if uid_set is None:
                continue
            if anchor_study is None and uid_set.study_instance_uid is not None:
                anchor_study = uid_set.study_instance_uid
            if anchor_frame is None and uid_set.frame_of_reference_uid is not None:
                anchor_frame = uid_set.frame_of_reference_uid

        if anchor_study is None or anchor_frame is None:
            fresh = UIDSet.generate_new()
            if anchor_study is None:
                anchor_study = fresh.study_instance_uid
            if anchor_frame is None:
                anchor_frame = fresh.frame_of_reference_uid

        # Assign the shared Study + Frame only where the handler has none (header-less
        # ingest); never overwrite an identity that came from an embedded header.
        for handler in handlers:
            uid_set = handler.uid_set
            if uid_set is None:
                uid_set = UIDSet()
                handler.uid_set = uid_set
            if uid_set.study_instance_uid is None:
                uid_set.study_instance_uid = anchor_study
            elif uid_set.study_instance_uid != anchor_study:
                logger.debug(
                    "Case %s: handler Study %s differs from anchor %s; keeping the "
                    "embedded value (one-Study-per-case limitation).",
                    self.case_id,
                    uid_set.study_instance_uid,
                    anchor_study,
                )
            if uid_set.frame_of_reference_uid is None:
                uid_set.frame_of_reference_uid = anchor_frame
            elif uid_set.frame_of_reference_uid != anchor_frame:
                logger.debug(
                    "Case %s: handler Frame %s differs from anchor %s; keeping the "
                    "embedded value (one-Frame-per-case limitation).",
                    self.case_id,
                    uid_set.frame_of_reference_uid,
                    anchor_frame,
                )
            if uid_set.series_instance_uid is None:
                uid_set.series_instance_uid = generate_uid()
            if uid_set.sop_instance_uid is None:
                uid_set.sop_instance_uid = generate_uid()

        # Resolve and cache the single case PatientID (property reads plan/arg).
        self._patient_id = self.patient_id

        # Frames may have changed; rebuild the frame-indexed graph so cross-modality
        # linking reflects the assigned identity.
        self.uid_graph = self.build_uid_graph()

    def _auto_reference_modalities(self) -> None:
        """Automatically establish UID references between loaded modalities.

        Assumes a single chain: Image > StructureSet > Plan <> Dose
        Warns if multiple handlers of the same type exist (future: naming convention).
        """
        # Find image handler (CT, MRI, or generic Image)
        image_handler = None
        for mod in [Modality.CT, Modality.MR, Modality.RTIMAGE]:
            handlers = self.get_handlers(mod)
            if handlers:
                if image_handler is not None:
                    warnings.warn(
                        "Multiple image modalities found for auto_reference. "
                        "Using first found. Consider manual referencing or naming convention.",
                        UserWarning,
                        stacklevel=2,
                    )
                elif len(handlers) > 1:
                    warnings.warn(
                        f"Multiple {mod} handlers found for auto_reference. "
                        "Using first handler. Consider manual referencing.",
                        UserWarning,
                        stacklevel=2,
                    )
                if image_handler is None:
                    image_handler = handlers[0]

        struct_handlers = self.get_handlers(Modality.RTSTRUCT)
        plan_handlers = self.get_handlers(Modality.RTPLAN)
        dose_handlers = self.get_handlers(Modality.RTDOSE)

        struct_handler = struct_handlers[0] if struct_handlers else None
        plan_handler = plan_handlers[0] if plan_handlers else None
        dose_handler = dose_handlers[0] if dose_handlers else None

        if len(struct_handlers) > 1 or len(plan_handlers) > 1 or len(dose_handlers) > 1:
            warnings.warn(
                "Multiple handlers found for auto_reference. "
                "Using first handler of each type. Consider manual referencing.",
                UserWarning,
                stacklevel=2,
            )

        # Build reference chain: Image < StructureSet < Plan < Dose
        # Also: Plan <> Dose (bidirectional)

        # StructureSet > Image
        if struct_handler is not None and image_handler is not None:
            struct_handler.set_reference(referenced_image=image_handler)

        # Plan > StructureSet
        if plan_handler is not None and struct_handler is not None:
            plan_handler.set_reference(referenced_structure_set=struct_handler)

        # Dose > Plan
        if dose_handler is not None and plan_handler is not None:
            dose_handler.set_reference(referenced_plan=plan_handler)

        # Plan > Dose (bidirectional link)
        if plan_handler is not None and dose_handler is not None:
            plan_handler.set_reference(referenced_dose=dose_handler)

    def _load_nifti_from_headers(self) -> None:
        """Load a pipeline-written NIfTI/JSON case by reading each file's header (no config).

        Raises:
            ValueError: If the folder holds no NIfTI files, a NIfTI file has no pyconvert
                modality header, or there is more than one image of a modality or plan JSON.
        """
        from pyconvert.handlers.dose import Dose
        from pyconvert.handlers.image import CT, MRI
        from pyconvert.handlers.plan.plan_handler import Plan
        from pyconvert.handlers.structure_set import StructureSet
        from pyconvert.uid.nifti import read_object_info

        files = sorted(p for p in self.case_path.iterdir() if p.is_file())
        nifti_files = [p for p in files if p.name.endswith((".nii", ".nii.gz"))]
        if not nifti_files:
            raise ValueError(f"No NIfTI files in {self.case_path}.")

        images: dict[str, list[Path]] = {}
        dose_paths: list[Path] = []
        mask_paths: list[Path] = []
        unidentified: list[str] = []
        for path in nifti_files:
            modality = read_object_info(path).get("Modality")
            if modality in ("CT", "MR"):
                images.setdefault(str(modality), []).append(path)
            elif modality == "RTDOSE":
                dose_paths.append(path)
            elif modality == "RTSTRUCT":
                mask_paths.append(path)
            else:
                unidentified.append(path.name)
        if unidentified:
            raise ValueError(
                f"{len(unidentified)} NIfTI file(s) in {self.case_path} carry no pyconvert "
                f"modality header (e.g. {unidentified[:3]}); load this case with "
                "roi_config_path=<config with file_mapping and roi_definitions>."
            )
        for modality, paths in images.items():
            if len(paths) > 1:
                raise ValueError(f"More than one {modality} image in {self.case_path}: {paths}")

        image_path: Path | None = None
        if "CT" in images:
            image_path = images["CT"][0]
            self.add_handler(Modality.CT, CT.from_nifti(image_path))
        if "MR" in images:
            image_path = image_path or images["MR"][0]
            self.add_handler(Modality.MR, MRI.from_nifti(images["MR"][0]))

        # One dose handler per referenced plan: plan dose + its beam doses.
        doses_by_plan: dict[str, list[Dose]] = {}
        for path in dose_paths:
            dose = Dose.from_nifti(path)
            plan_uid = dose.referenced_uids.get("ReferencedRTPlanSOPInstanceUID", "")
            doses_by_plan.setdefault(plan_uid, []).append(dose)
        for doses in doses_by_plan.values():
            self.add_handler(Modality.RTDOSE, Dose.merge_nifti(doses))

        if mask_paths:
            self.add_handler(
                Modality.RTSTRUCT,
                StructureSet.from_nifti_headers(mask_paths, image_nifti_path=image_path),
            )

        plan_paths = []
        for path in files:
            if path.suffix != ".json":
                continue
            try:
                with open(path, encoding="utf-8") as f:
                    content = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(content, dict) and "BeamSequence" in content:
                plan_paths.append(path)
        if len(plan_paths) > 1:
            raise ValueError(f"More than one plan JSON in {self.case_path}: {plan_paths}")
        if plan_paths:
            self.add_handler(Modality.RTPLAN, Plan.from_json(plan_paths[0]))

    def _get_available_modalities_nifti(self) -> list[Modality]:
        """Determine which modalities are available based on file_mapping and existing files.

        Returns:
            list[Modality]: The available modalities as Modality members, in a fixed
            order.
        """
        available: set[str] = set()

        # Both are populated by from_nifti before this NIfTI-only helper is called.
        assert self._file_mapping is not None
        assert self._roi_mapping is not None
        for filename, target in self._file_mapping.items():
            filepath = self.case_path / target
            if not filepath.exists():
                continue

            if filename in _KNOWN_MODALITIES:
                available.add(filename)

        if len(self._roi_mapping) > 0:
            available.add("RTSTRUCT")

        # TODO: is this smart? We get UID errors if we do this
        # Always include RTPLAN (we create empty if not found)
        # available.add("RTPLAN")

        # Return in a fixed order (StrEnum members compare equal to their str value).
        order = [
            Modality.CT,
            Modality.MR,
            Modality.RTIMAGE,
            Modality.RTDOSE,
            Modality.RTSTRUCT,
            Modality.RTPLAN,
        ]
        return [m for m in order if m in available]

    @property
    def patient_id(self) -> str | None:
        """Get the patient ID, extracting from DICOM if not set."""
        if self._patient_id is None:
            plan_handler = self.get_handler(Modality.RTPLAN)
            if plan_handler is not None:
                if hasattr(plan_handler, "plan_info") and "PatientID" in plan_handler.plan_info:
                    self._patient_id = plan_handler.plan_info["PatientID"]
        return self._patient_id

    @patient_id.setter
    def patient_id(self, value: str):
        """Set the patient ID."""
        self._patient_id = value

    def get_handler(self, modality: str | Modality, uid: str | None = None) -> Any | None:
        """
        Get a specific modality handler.

        Args:
            modality (str | Modality): The modality (e.g., "CT", Modality.RTDOSE). A
                plain str is accepted because Modality is a StrEnum, so it resolves to
                the same registry key.
            uid (Optional[str]): SOPInstanceUID of the specific handler to get.
                If None, returns the first (or only) handler for this modality.

        Returns:
            The modality handler instance, or None if not found.
        """
        # A plain str is a valid key for the Modality-keyed dict (StrEnum hashing);
        # cast only satisfies mypy. Unknown modalities return None.
        handlers_dict = self.modality_handlers.get(cast(Modality, modality), {})
        if not handlers_dict:
            return None

        if uid is not None:
            return handlers_dict.get(uid)

        # Return first handler if uid not specified
        return next(iter(handlers_dict.values()), None)

    def get_handlers(self, modality: str | Modality) -> list[Any]:
        """
        Get all handlers for a modality.

        Args:
            modality (str | Modality): The modality (e.g., "CT", Modality.RTDOSE). A
                plain str is accepted because Modality is a StrEnum, so it resolves to
                the same registry key.

        Returns:
            List of all handler instances for this modality.
        """
        # cast bridges str | Modality to the Modality key type; see get_handler.
        handlers_dict = self.modality_handlers.get(cast(Modality, modality), {})
        return list(handlers_dict.values())

    def get_handler_uids(self, modality: str | Modality) -> list[str]:
        """
        Get all SOPInstanceUIDs for handlers of a modality.

        Args:
            modality (str | Modality): The modality (e.g., "CT", Modality.RTDOSE). A
                plain str is accepted because Modality is a StrEnum, so it resolves to
                the same registry key.

        Returns:
            List of SOPInstanceUIDs.
        """
        # cast bridges str | Modality to the Modality key type; see get_handler.
        handlers_dict = self.modality_handlers.get(cast(Modality, modality), {})
        return list(handlers_dict.keys())

    def case_roi_numbers(self) -> set[int]:
        """Return the set of ROI numbers across all RTSTRUCT handlers in the case.

        The union of every structure's number, which is the DICOM ROINumber when
        ingested from DICOM (or a header-provided / assigned number for NIfTI,
        see ``StructureSet``). This is the resolution target a plan's
        ``ReferencedROINumber`` links to.

        Returns:
            set[int]: All ROI numbers present in the case's structure sets.
        """
        numbers: set[int] = set()
        for struct_handler in self.get_handlers(Modality.RTSTRUCT):
            numbers.update(
                s.number for s in struct_handler.structures.values() if s.number is not None
            )
        return numbers

    def check_roi_number_references(self, referenced_numbers: Iterable[int]) -> set[int]:
        """Warn for referenced ROI numbers that no structure in the case resolves.

        Unresolved references (e.g. a header-less plan referencing header-less
        external masks) are reported as a warning; no match is guessed.

        Args:
            referenced_numbers: ROI numbers a plan (or other object) references.

        Returns:
            set[int]: The subset of ``referenced_numbers`` that no structure in the
            case resolves (empty when every reference resolves).
        """
        available = self.case_roi_numbers()
        unresolved = {n for n in referenced_numbers if n not in available}
        for number in sorted(unresolved):
            warnings.warn(
                f"Referenced ROI number {number} does not resolve to any structure in "
                f"case {self.case_id!r} (available: {sorted(available)}). Not fabricating "
                f"a match.",
                UserWarning,
                stacklevel=2,
            )
        return unresolved

    def add_handler(self, modality: Modality, handler: Any) -> str:
        """
        Add a handler for a modality.

        Args:
            modality (Modality): The modality to register the handler under.
            handler: The handler instance to add.

        Returns:
            The SOPInstanceUID used as the key.

        Raises:
            ValueError: If handler has no uid_set or sop_instance_uid.
        """
        from pyconvert.uid.graph import UIDNode

        if handler.uid_set is None or handler.uid_set.sop_instance_uid is None:
            raise ValueError("Handler must have uid_set with sop_instance_uid to add to Case")

        uid = handler.uid_set.sop_instance_uid

        # Initialize dict for this modality if needed
        if modality not in self.modality_handlers:
            self.modality_handlers[modality] = {}

        self.modality_handlers[modality][uid] = handler

        # Add to modalities list if first handler of this type
        if modality not in self.modalities:
            self.modalities.append(modality)

        # Add to UID graph
        node = UIDNode(
            uid_set=handler.uid_set,
            # modality may be a bare str here (Modality is a StrEnum); UIDNode
            # normalises it to a Modality at construction.
            modality=modality,
            referenced_uids=handler.referenced_uids,
        )
        # A duplicate SOPInstanceUID is a data-integrity error; let add_node raise.
        self.uid_graph.add_node(node)

        return uid

    def add_modality(self, modality: str | Modality):
        """
        Add and load a modality for this case.

        Args:
            modality (str | Modality): The modality to add, as a plain str (e.g. "CT")
                or a Modality member. Validated and normalised at this boundary.

        Raises:
            ValueError: If ``modality`` is not a supported Modality value.
        """
        (modality_enum,) = self._validate_modalities([modality])
        if self.source_format == "dicom":
            self._add_modality_dicom(modality_enum)
        else:
            self._add_modality_nifti(modality_enum)

    def _add_modality_dicom(self, modality: Modality, roi_config_path: Path | None = None):
        """Add a modality from DICOM files.

        Uses from_dicom() to discover and load all matching files, creating
        separate handlers for each unique series/file. ``modality`` is already
        validated by ``_validate_modalities``.
        """
        handlers: list[Any] = []
        if modality == Modality.CT:
            from pyconvert.handlers.image import CT

            handlers = CT.from_dicom(self.case_path)
        elif modality == Modality.MR:
            from pyconvert.handlers.image import MRI

            handlers = MRI.from_dicom(self.case_path)
        elif modality == Modality.RTIMAGE:
            from pyconvert.handlers.image import Image

            handlers = Image.from_dicom(self.case_path)
        elif modality == Modality.RTDOSE:
            from pyconvert.handlers.dose import Dose

            handlers = Dose.from_dicom(self.case_path)
        elif modality == Modality.RTSTRUCT:
            from pyconvert.handlers.structure_set import StructureSet

            primary_image = self._get_primary_image()
            handlers = StructureSet.from_dicom(
                self.case_path, roi_config_path=roi_config_path, referenced_image=primary_image
            )
        elif modality == Modality.RTPLAN:
            from pyconvert.handlers.plan.plan_handler import Plan

            handlers = Plan.from_dicom(self.case_path)

        for handler in handlers:
            self.add_handler(modality, handler)

    def _add_modality_nifti(self, modality: Modality):
        """Add a modality from NIfTI files.

        ``modality`` is already validated by ``_validate_modalities`` (or comes from
        ``_get_available_modalities_nifti``).
        """
        assert self._file_mapping is not None  # set by from_nifti before this runs
        handler: Any = None
        if modality == Modality.CT:
            from pyconvert.handlers.image import CT

            ct_path = self._file_mapping.get("CT")
            if ct_path is not None:
                handler = CT.from_nifti(self.case_path / ct_path)
        elif modality == Modality.MR:
            from pyconvert.handlers.image import MRI

            mri_path = self._file_mapping.get("MR")
            if mri_path is not None:
                handler = MRI.from_nifti(self.case_path / mri_path)
        elif modality == Modality.RTIMAGE:
            from pyconvert.handlers.image import Image as GenericImage

            img_path = self._file_mapping.get("RTIMAGE")
            if img_path is not None:
                handler = GenericImage.from_nifti(self.case_path / img_path)
        elif modality == Modality.RTDOSE:
            from pyconvert.handlers.dose import Dose

            dose_path = self._file_mapping.get("RTDOSE")
            if dose_path is not None:
                handler = Dose.from_nifti(self.case_path / dose_path)
        elif modality == Modality.RTSTRUCT:
            from pyconvert.handlers.structure_set import StructureSet

            ct_path = self._file_mapping.get("CT")
            # RTSTRUCT-from-NIfTI needs both a reference CT and the ROI config; both
            # are guaranteed set by from_nifti when this branch is reached.
            assert self.roi_config_path is not None
            assert ct_path is not None
            handler = StructureSet.from_nifti(
                mask_dir=self.case_path,
                roi_config_path=self.roi_config_path,
                image_nifti_path=self.case_path / ct_path,
            )
        elif modality == Modality.RTPLAN:
            from pyconvert.handlers.plan.plan_handler import Plan

            plan_path = self._file_mapping.get("RTPLAN")
            if plan_path is not None:
                handler = Plan.from_json(self.case_path / plan_path)
            else:
                handler = Plan.empty(patient_id=self.case_id)

        if handler is not None:
            self.add_handler(modality, handler)

    def _validate_modalities(self, modalities: list[str | Modality]) -> list[Modality]:
        """Convert modalities to Modality members, raising on any unknown value.

        This is the single place where requested modalities are validated. Input
        order is preserved.

        Args:
            modalities (list[str | Modality]): Requested modalities, as plain strings
                (e.g. "CT") or Modality members.

        Returns:
            list[Modality]: The input normalised to Modality members, same order.

        Raises:
            ValueError: If any element is not a supported Modality value.
        """
        normalised: list[Modality] = []
        for modality in modalities:
            try:
                normalised.append(Modality(modality))
            except ValueError:
                raise ValueError(
                    f"Unsupported modality: {modality}. Supported: {Modality.values()}"
                ) from None
        return normalised

    def get_case_metadata(self) -> dict:
        """
        Get metadata for this case.

        Returns:
            dict: Dictionary containing case metadata.
        """
        metadata: dict[str, Any] = {
            "case_id": self.case_id,
            "patient_id": self.patient_id,
            "case_path": str(self.case_path),
            "source_format": self.source_format,
            "modalities": self.modalities,
        }

        # Add NIfTI-specific metadata
        if self.source_format == "nifti":
            if self._file_mapping is not None:
                # Extract structure names from file_mapping
                structures = [
                    target
                    for target in self._file_mapping.values()
                    if target not in _KNOWN_MODALITIES
                ]
            else:
                # Header-loaded case: names come from the loaded structures
                structures = [
                    structure.name
                    for handler in self.get_handlers(Modality.RTSTRUCT)
                    for structure in handler.structures.values()
                ]
            metadata["structures"] = structures

        return metadata

    def build_uid_graph(self) -> "UIDGraph":
        """Build a UIDGraph from all loaded modalities.

        Returns:
            UIDGraph: Graph containing all modality UIDs and their references.
        """
        from pyconvert.uid.graph import UIDGraph, UIDNode

        graph = UIDGraph()

        for mod_enum, handlers_dict in self.modality_handlers.items():
            for _uid, handler in handlers_dict.items():
                if handler is None or handler.uid_set is None:
                    continue

                node = UIDNode(
                    uid_set=handler.uid_set,
                    # mod_enum may be a modality-name str; UIDNode normalises it to
                    # a Modality at construction.
                    modality=mod_enum,
                    referenced_uids=handler.referenced_uids,
                )
                graph.add_node(node)

        return graph

    def print_uid_references(self) -> None:
        """Log a summary of UID references between modalities at INFO level."""
        logger.info("=== Case %s UID References ===", self.case_id)

        for mod_enum, handlers_dict in self.modality_handlers.items():
            for uid, handler in handlers_dict.items():
                if handler is None or handler.uid_set is None:
                    continue

                logger.info("%s [%s...]:", mod_enum, uid[:8])
                logger.info("  SOPInstanceUID: %s", handler.uid_set.sop_instance_uid)
                logger.info("  SeriesInstanceUID: %s", handler.uid_set.series_instance_uid)

                if handler.referenced_uids:
                    logger.info("  References:")
                    for key, value in handler.referenced_uids.items():
                        logger.info("    %s: %s", key, value)

    def _get_primary_image(self):
        """
        Return the first available image handler (CT > MRI > Image).

        Used to obtain geometry information (pixel spacing, image positions,
        affine) when a reference image is needed.
        """
        for mod in Modality.image_modalities():
            handler = self.get_handler(mod)
            if handler is not None:
                return handler
        return None

    def compute_isocenter_from_structure(self, structure_name: str = "PTV") -> np.ndarray | None:
        """
        Compute isocenter from the center of mass of a structure (typically PTV).

        Useful for NIfTI-sourced cases that don't have plan data with isocenter.

        Args:
            structure_name (str): Name of the structure to use (default: "PTV").

        Returns:
            np.ndarray: Isocenter coordinates [x, y, z], or None if structure not found.
        """
        struct_handler = self.get_handler(Modality.RTSTRUCT)
        primary_image = self._get_primary_image()

        if struct_handler is None or primary_image is None:
            logger.warning("StructureSet or image not loaded, cannot compute isocenter.")
            return None

        com_rel, com_abs = struct_handler.get_com(
            roi=structure_name,
            voxel_size=primary_image.input_voxel_size,
            voxel_origin=primary_image.image_positions[0],
        )

        return com_abs

    def preprocess_all(
        self,
        config_path: Path | None = None,
        isocenter: np.ndarray | str | None = None,
        uid: str | None = None,
        interpolate_plan: bool | None = None,
        **plan_kwargs: Any,
    ):
        """
        Preprocess all modalities for this case.

        Can be called repeatedly on the same loaded ``Case`` (for example with different
        grid configurations); each call produces the same output as loading a fresh
        ``Case.from_dicom`` and calling ``preprocess_all`` once.

        The isocenter determines the center of the resampled volume. It can be:
            - A numpy array [x, y, z] with explicit coordinates
            - A structure name (e.g., "PTV") to compute center of mass
            - "plan" to extract from RTPLAN BeamSequence
            - None to skip resampling (keeps native resolution)

        Args:
            config_path (Path, optional): Path to configuration file.
                                          Defaults to config_small.json.
            isocenter (np.ndarray | str, optional): Isocenter specification.
                - np.ndarray: Explicit [x, y, z] coordinates
                - str: "plan" to extract from RTPLAN, or structure name (e.g., "PTV")
                - None: Skip resampling, keep native resolution
            uid (Optional[str]): SOPInstanceUID of the specific plan handler to preprocess.
                                If None, preprocesses data for the the first (or only) handler.
            interpolate_plan (bool | None): Whether to perform interpolation of control points for
                VMAT beams in RTPLAN. If None, resolved from config ``INTERPOLATE_PLAN`` (defaults
                to False). Explicit True or False overrides the configuration.
            **plan_kwargs: Additional keyword arguments forwarded to plan_handler.preprocess().
        """
        # TODO: this function is currently preprocesses everything according to one isocenter
        # To preprocess only specific modalities, one has to get them individually, which is
        # a bit clunky. Future: include more advanced UID logic to correctly preprocess everything
        # load_config(None) loads the default config_small.json.
        config = load_config(config_path)

        resolved_interpolate_plan = (
            bool(config.get("INTERPOLATE_PLAN", False))
            if interpolate_plan is None
            else bool(interpolate_plan)
        )

        output_volume_size = np.array(config["OUTPUT_SIZE"])
        output_voxel_size = np.array(config["VOXEL_SIZE"])

        # Convert resolution from cm to mm for NIfTI data
        if self.source_format == "nifti":
            primary_image = self._get_primary_image()

        for plan_handler in self.get_handlers(Modality.RTPLAN):
            plan_handler.preprocess(
                config_path=config_path,
                interpolate=resolved_interpolate_plan,
                **plan_kwargs,
            )

        # Resolve isocenter
        isocenter_coords = self._resolve_isocenter(isocenter, uid=uid)

        if isocenter_coords is None:
            logger.warning("No isocenter provided. Keeping native resolution (no resampling).")
            return

        # Dose is kept at its native (total) magnitude. Per-fraction scaling is opt-in
        # via Dose.preprocess(..., fractions=N) and is not taken from the plan here.

        # Store original primary image geometry before preprocessing
        # (needed for structure resampling)
        input_voxel_size, input_voxel_origin = None, None
        primary_image = self._get_primary_image()
        if primary_image is not None:
            input_voxel_size = primary_image.input_voxel_size.copy()
            input_voxel_origin = primary_image.image_positions[0].copy()

        # Preprocess all image modalities (CT, MRI, Image)
        for mod in Modality.image_modalities():
            img_handlers = self.get_handlers(mod)
            for img_handler in img_handlers:
                img_handler.preprocess(
                    isocenter=isocenter_coords,
                    output_volume_size=output_volume_size,
                    output_voxel_size=output_voxel_size,
                )

        # Preprocess Dose
        dose_handlers = self.get_handlers(Modality.RTDOSE)
        for dose_handler in dose_handlers:
            dose_handler.preprocess(
                isocenter=isocenter_coords,
                output_volume_size=output_volume_size,
                output_voxel_size=output_voxel_size,
            )

        # Preprocess structures using original image geometry
        struct_handlers = self.get_handlers(Modality.RTSTRUCT)
        if input_voxel_origin is None or input_voxel_size is None:
            raise ValueError(
                "An image modality (CT/MRI/Image) is required for structure preprocessing (need geometry info)."  # noqa: E501
            )
        for struct_handler in struct_handlers:
            struct_handler.preprocess(
                isocenter=isocenter_coords,
                output_volume_size=output_volume_size,
                output_voxel_size=output_voxel_size,
            )

    preprocess = preprocess_all

    def _resolve_isocenter(
        self, isocenter: np.ndarray | str | None, uid: str | None = None
    ) -> np.ndarray | None:
        """
        Resolve isocenter specification to coordinates.

        Args:
            isocenter: One of:
                - np.ndarray: Return as-is
                - "plan": Extract from RTPLAN BeamSequence
                - str: Compute center of mass from structure with that name
                - None: Return None uid: Optional SOPInstanceUID to specify which plan handler to
                    use when extracting isocenter from plan.

        Returns:
            np.ndarray with [x, y, z] coordinates, or None.
        """
        if isocenter is None:
            return None

        if isinstance(isocenter, np.ndarray):
            return isocenter

        if isinstance(isocenter, (list, tuple)):
            return np.array(isocenter)

        if isinstance(isocenter, str):
            if isocenter.lower() == "plan":
                # Extract from RTPLAN
                plan_handler = self.get_handler(Modality.RTPLAN, uid=uid)
                if plan_handler is None:
                    raise ValueError("Cannot extract isocenter from plan: RTPLAN not loaded.")
                plan_info = plan_handler.processed_plan_info
                if "BeamSequence" not in plan_info or len(plan_info["BeamSequence"]) == 0:
                    raise ValueError("Cannot extract isocenter from plan: No BeamSequence found.")

                # TODO: is there a more robust or best practice wayto handle this?
                isocenters = set()
                for beam in plan_info["BeamSequence"]:
                    if "Isocenter" in beam:
                        isocenters.add(tuple(beam["Isocenter"]))
                if len(isocenters) == 0:
                    raise ValueError(
                        "Cannot extract isocenter from plan: No isocenter found in any beam."
                    )
                if len(isocenters) > 1:
                    raise ValueError(
                        "Multiple different isocenters found in plan beams. Cannot determine which to use."  # noqa: E501
                    )
                return np.array(list(isocenters)[0])
            else:
                # Treat as structure name
                coords = self.compute_isocenter_from_structure(isocenter)
                if coords is None:
                    raise ValueError(f"Cannot compute isocenter from structure '{isocenter}'.")
                return coords

        raise ValueError(
            f"Invalid isocenter type: {type(isocenter)}. Expected np.ndarray, str, or None."
        )

    def save_all_npy(self, save_path: Path):
        """
        Save all modalities as NumPy files.

        Args:
            save_path (Path): Directory to save files to.
        """
        os.makedirs(save_path, exist_ok=True)

        for _modality, handlers_dict in self.modality_handlers.items():
            for _uid, handler in handlers_dict.items():
                handler.save_npy(save_path, save_uids=True)

    def save_all_nifti(self, save_path: Path, save_uids: bool = True):
        """
        Save all modalities as NIfTI files with manual affine (LPH+ to RAH+ conversion).

        Args:
            save_path (Path): Directory to save files to.
            save_uids (bool): Whether to include SOPInstanceUIDs in filenames for uniqueness.
        """
        os.makedirs(save_path, exist_ok=True)

        for _modality, handlers_dict in self.modality_handlers.items():
            for _uid, handler in handlers_dict.items():
                handler.save_nifti(save_path, save_uids=save_uids)

    def __repr__(self) -> str:
        return f"Case(case_id='{self.case_id}', modalities={self.modalities})"
