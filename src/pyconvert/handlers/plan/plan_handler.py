"""
PlanHandler module for extracting and organizing information from DICOM RT Plan files.

This module defines the Plan class, which is responsible for extracting, validating,
and formatting machine parameters and beam information from DICOM RT Plan files as part of the
preprocessing pipeline. The Plan class loads valid plans, extracts relevant information, and saves
plan statistics. Also supports creating an empty Plan object for datasets without plan data.

Classes:
  - Plan: Saves machine parameters and beam information from a DICOM RT Plan.

Typical usage example::

    # From DICOM
    plan_handler = Plan.from_dicom(data_path)

    # From previously saved JSON
    plan_handler = Plan.from_json("output/patient/plan.json")

    # Empty plan (for datasets without plan data)
    plan_handler = Plan.empty()
"""

import json
import logging
import os
from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path
from typing import Literal, Optional

from pydicom.dataset import FileDataset

from pyconvert.constants import CANONICAL_BLD_TYPES
from pyconvert.handlers.abstract_type import AbstractType
from pyconvert.handlers.data_reader import DataReader
from pyconvert.handlers.plan.beam import Beam
from pyconvert.handlers.plan.interpolation import InterpolationSpec
from pyconvert.utils.load_config import load_config

__all__ = ["Plan"]

logger = logging.getLogger(__name__)


SourceFormat = Literal["dicom", "json", "empty"]


def _build_interpolation_spec(
    config: dict,
    *,
    num_points: int | None,
    spacing_deg: float | None,
    angles: Sequence[float] | None,
    start_angle: float | None,
    stop_angle: float | None,
    neutralize_inactive_cps: bool | None,
) -> InterpolationSpec:
    """Resolve an ``InterpolationSpec`` from explicit kwargs and optional config keys.

    Sampling mode: an explicit ``num_points`` / ``spacing_deg`` / ``angles`` kwarg wins;
    otherwise the config's optional ``SPACING_DEG``, else its ``NUM_POINTS``. The pinned
    window (``start_angle`` / ``stop_angle``) and ``neutralize_inactive_cps`` resolve
    independently: an explicit kwarg overrides the matching optional config key
    (``START_ANGLE`` / ``STOP_ANGLE`` / ``NEUTRALIZE_INACTIVE``).

    Args:
        config (dict): Loaded preprocessing config.
        num_points (int | None): Explicit count override (``None`` -> defer to config).
        spacing_deg (float | None): Explicit spacing override (``None`` -> defer to config).
        angles (Sequence[float] | None): Explicit angle list (kwarg only; no config key).
        start_angle (float | None): Explicit pinned-window start (``None`` -> config).
        stop_angle (float | None): Explicit pinned-window stop (``None`` -> config).
        neutralize_inactive_cps (bool | None): Explicit neutralize flag (``None`` -> config).

    Returns:
        InterpolationSpec: The validated sampling specification.
    """
    start = start_angle if start_angle is not None else config.get("START_ANGLE")
    stop = stop_angle if stop_angle is not None else config.get("STOP_ANGLE")
    neutralize = (
        neutralize_inactive_cps
        if neutralize_inactive_cps is not None
        else bool(config.get("NEUTRALIZE_INACTIVE", False))
    )

    if num_points is not None or spacing_deg is not None or angles is not None:
        # An explicit sampling-mode kwarg was given; InterpolationSpec enforces
        # that exactly one mode is set.
        return InterpolationSpec(
            num_points=num_points,
            spacing_deg=spacing_deg,
            angles=angles,
            start_angle=start,
            stop_angle=stop,
            neutralize_inactive_cps=neutralize,
        )
    if config.get("SPACING_DEG") is not None:
        return InterpolationSpec(
            spacing_deg=float(config["SPACING_DEG"]),
            start_angle=start,
            stop_angle=stop,
            neutralize_inactive_cps=neutralize,
        )
    return InterpolationSpec(
        num_points=int(config["NUM_POINTS"]),
        start_angle=start,
        stop_angle=stop,
        neutralize_inactive_cps=neutralize,
    )


class Plan(AbstractType):
    """
    Extracts and organizes information from DICOM RT Plan files.

    Use factory methods to create instances:
        - Plan.from_dicom(): Load from DICOM files
        - Plan.from_json(): Load from previously saved JSON file
        - Plan.empty(): Create an empty plan for datasets without plan data

    Attributes:
        data_path (Path): Path to the data source (DICOM directory, JSON file, or None).
        source_format (str): "dicom", "json", or "empty" indicating the data source.
        Reader (DataReader): DataReader instance (DICOM mode only).
        DCM_Plan (FileDataset): The DICOM plan dataset (DICOM mode only).
        PlanInfo (dict): Dictionary containing plan information.
        ProcessedPlanInfo (dict): Dictionary containing processed plan information after
            preprocessing.
        BeamSequence (list): List of Beam objects (DICOM mode only).
    """

    def __init__(self):
        """Initialize a Plan instance. Use factory methods to create instances."""
        super().__init__()
        self.data_path: Path | None = None
        self.source_format: SourceFormat | None = None
        self.reader = None
        self.dcm_plan: FileDataset | None = None
        self.plan_info: dict = {}
        self.processed_plan_info: dict = {}
        self.beam_sequence: list = []
        self.processed = False

    @classmethod
    def from_dicom(cls, dicom_path: Path) -> list["Plan"]:
        """
        Create Plan instances for ALL RT Plans in a DICOM directory.

        Each RT Plan file becomes a separate Plan handler.

        Args:
            dicom_path (Path): Path to directory containing RT Plan DICOM files.

        Returns:
            List of Plan instances, one per RT Plan file.
        """
        dicom_path = Path(dicom_path)

        # Read all plan files
        reader = DataReader(dicom_path, DICOM_module="RT Plan Storage")

        if not reader.dcm_files:
            return []

        # Create one handler per plan file
        handlers = []
        for dcm_file in reader.dcm_files:
            instance = cls()
            instance.data_path = dicom_path
            instance.source_format = "dicom"
            instance._load_dicom_file(dcm_file)
            handlers.append(instance)

        return handlers

    def _load_dicom_file(self, dcm: FileDataset) -> None:
        """
        Load plan data from a single DICOM dataset.

        Args:
            dcm: A pydicom FileDataset containing RT Plan data.
        """
        self.dcm_plan = dcm

        # Extract UIDs
        self.extract_uids_from_dicom(dcm)
        self._extract_referenced_uids(dcm)

        # Load beam sequence. Each treatment beam's meterset is resolved through
        # BeamNumber <-> ReferencedBeamNumber, not by list position: the order of
        # FractionGroupSequence[0].ReferencedBeamSequence need not match BeamSequence.
        if hasattr(dcm, "BeamSequence") and hasattr(dcm, "FractionGroupSequence"):
            metersets = self._beam_metersets_by_number(dcm)
            self.beam_sequence = []
            for beam in dcm.BeamSequence:
                if beam.TreatmentDeliveryType != "TREATMENT":
                    continue
                beam_number = int(beam.BeamNumber)
                if beam_number not in metersets:
                    raise ValueError(
                        f"RTPLAN treatment beam {beam_number} has no BeamMeterset in "
                        "FractionGroupSequence[0].ReferencedBeamSequence; cannot resolve "
                        "its meterset."
                    )
                self.beam_sequence.append(
                    Beam.from_dicom(BeamFile=beam, Meterset=metersets[beam_number])
                )
        else:
            self.beam_sequence = []

        self.save_info()

    @staticmethod
    def _beam_metersets_by_number(dcm: FileDataset) -> dict[int, float]:
        """Map each referenced beam number to its meterset in the first fraction group.

        Reads ``FractionGroupSequence[0].ReferencedBeamSequence`` and keys every entry
        that carries a ``BeamMeterset`` by its ``ReferencedBeamNumber``. Entries without
        a ``BeamMeterset`` (typically setup beams) are left out. Only the first fraction
        group is read, consistent with the rest of this handler (``Fractions`` is taken
        from the same group).

        Args:
            dcm (FileDataset): The RT Plan dataset.

        Returns:
            dict[int, float]: ``ReferencedBeamNumber`` -> ``BeamMeterset``. Empty when the
            fraction group references no beam with a meterset.
        """
        metersets: dict[int, float] = {}
        referenced_beams = getattr(dcm.FractionGroupSequence[0], "ReferencedBeamSequence", None)
        for ref_beam in referenced_beams or []:
            meterset = getattr(ref_beam, "BeamMeterset", None)
            if meterset is None:
                continue
            metersets[int(ref_beam.ReferencedBeamNumber)] = meterset
        return metersets

    @classmethod
    def empty(cls, patient_id: str = "Unknown") -> "Plan":
        """
        Create an empty Plan object for datasets without plan data. which we might want to use for
        inference.

        Args:
            patient_id (str): Patient identifier to store in PlanInfo.

        Returns:
            Plan: An empty Plan instance with no beam data.
        """
        instance = cls()
        instance.source_format = "empty"

        # Initialize empty PlanInfo with placeholders
        instance.plan_info = {
            "Planname": "No Plan Available",
            "PatientID": patient_id,
            "Fractions": None,
            "Prescriptions": [],
            "Arcs": 0,
            "BeamSequence": [],
            "MachineModel": None,
            "Note": "Empty plan - no DICOM RT Plan data available for this dataset",
        }

        return instance

    @classmethod
    def from_json(
        cls,
        json_path: Path | None = None,
        plan_dict: dict | None = None,
        referenced_structure_set: Optional["AbstractType"] = None,
        referenced_dose: Optional["AbstractType"] = None,
    ) -> "Plan":
        """
        Create a Plan instance from a previously saved JSON file or a dictionary containing plan
        data.

        Args:
            json_path (Path): Path to the plan.json file.
            plan_dict (dict): Dictionary containing plan data.
            referenced_structure_set (Optional[AbstractType]): StructureSet handler this plan
                references. Used to establish UID references when loading files without embedded
                UIDs.
            referenced_dose (Optional[AbstractType]): Dose handler this plan references.
                                                      Used to establish UID references when loading
                                                      files without embedded UIDs.

        Returns:
            Plan: A Plan instance loaded from JSON data.

        Raises:
            ValueError: If neither json_path nor plan_dict is provided, or if both are provided.
            FileNotFoundError: If the JSON file does not exist.
            json.JSONDecodeError: If the file is not valid JSON.
        """

        if json_path is None and plan_dict is None:
            raise ValueError("Either json_path or plan_dict must be provided.")
        if json_path is not None and plan_dict is not None:
            raise ValueError("Only one of json_path or plan_dict should be provided.")

        if plan_dict is not None:
            data = plan_dict
            json_path = None
        else:
            # Reaching here means plan_dict is None, so json_path is set (the guard
            # above rejects both being None).
            assert json_path is not None
            json_path = Path(json_path)

            if not json_path.exists():
                raise FileNotFoundError(f"Plan JSON file not found: {json_path}")

            with open(json_path) as f:
                data = json.load(f)

        instance = cls()
        instance.data_path = json_path
        # Set source format to "json" for both loading from file and from dict,
        # since both represent JSON-like data
        instance.source_format = "json"

        # Check if JSON contains UID information (from previous save)
        if "_uid_set" in data and "_referenced_uids" in data:
            from pyconvert.uid.set import UIDSet

            instance.uid_set = UIDSet.from_dict(data["_uid_set"])
            instance.referenced_uids = data["_referenced_uids"]
            # Remove UID keys from PlanInfo
            instance.plan_info = {
                k: v for k, v in data.items() if k not in ("_uid_set", "_referenced_uids")
            }
        else:
            instance.plan_info = data
            # No embedded UID header: mint Series/SOP only; the owning Case assigns
            # the shared Study + Frame (Case._assign_case_identity).
            instance.generate_instance_uids()

        if "BeamSequence" in instance.plan_info:
            instance.beam_sequence = [
                Beam.from_json(beam_data, i)
                for i, beam_data in enumerate(instance.plan_info["BeamSequence"])
            ]
        else:
            instance.beam_sequence = []

        # Establish references from provided handlers (warns if conflicting)
        instance.set_reference(
            referenced_structure_set=referenced_structure_set, referenced_dose=referenced_dose
        )

        return instance

    @classmethod
    def from_dict(cls, plan_dict: dict) -> "Plan":
        """
        Load plan information from a dictionary.

        This can be used to populate a Plan instance with data from a JSON-like
        structure without reading from a file. This calls from_json() internally
        since the data format is the same.

        Args:
            plan_dict (dict): Dictionary containing plan information, typically from
                Plan.preprocess().
        """
        return cls.from_json(plan_dict=plan_dict)

    def _extract_referenced_uids(self, dcm) -> None:
        """Extract referenced UIDs from RTPLAN DICOM dataset.

        RTPLAN references:
        - ReferencedStructureSetSequence[0].ReferencedSOPInstanceUID > the RTSTRUCT
        - ReferencedDoseSequence[*].ReferencedSOPInstanceUID > the RTDOSE (can be multiple)
        """
        try:
            ref_struct_seq = getattr(dcm, "ReferencedStructureSetSequence", None)
            if ref_struct_seq and len(ref_struct_seq) > 0:
                ref_struct_sop = getattr(ref_struct_seq[0], "ReferencedSOPInstanceUID", None)
                if ref_struct_sop:
                    self.referenced_uids["ReferencedStructureSetSOPInstanceUID"] = str(
                        ref_struct_sop
                    )
        except (AttributeError, IndexError, TypeError):
            # Malformed sequence: log the dropped RTSTRUCT link at debug level.
            logger.debug(
                "Dropped RTSTRUCT reference: malformed ReferencedStructureSetSequence "
                "on RTPLAN dataset",
                exc_info=True,
            )

        # Extract referenced dose UIDs (can be multiple)
        try:
            ref_dose_seq = getattr(dcm, "ReferencedDoseSequence", None)
            if ref_dose_seq and len(ref_dose_seq) > 0:
                dose_uids = []
                for ref_dose in ref_dose_seq:
                    ref_dose_sop = getattr(ref_dose, "ReferencedSOPInstanceUID", None)
                    if ref_dose_sop:
                        dose_uids.append(str(ref_dose_sop))
                if dose_uids:
                    # Store as list if multiple, single string if one
                    if len(dose_uids) == 1:
                        self.referenced_uids["ReferencedDoseSOPInstanceUID"] = dose_uids[0]
                    else:
                        # Multi-dose stores a list; AbstractType.referenced_uids is dict[str, str]
                        # (uid.graph.UIDNode models the str|list[str] shape).
                        self.referenced_uids["ReferencedDoseSOPInstanceUID"] = dose_uids  # type: ignore[assignment]
        except (AttributeError, IndexError, TypeError):
            # Malformed sequence: log the dropped RTDOSE link at debug level. An absent
            # ReferencedDoseSequence (e.g. no dose calculated) is not an error.
            logger.debug(
                "Dropped RTDOSE reference: malformed ReferencedDoseSequence on RTPLAN dataset",
                exc_info=True,
            )

    def set_reference(
        self,
        referenced_structure_set: Optional["AbstractType"] = None,
        referenced_dose: Optional["AbstractType"] = None,
    ) -> None:
        """Set references to other handlers, with warnings for conflicts.

        Args:
            referenced_structure_set: StructureSet this plan references.
            referenced_dose: Dose this plan references (can also be a list).
        """
        import warnings

        # Handle structure set reference
        if referenced_structure_set is not None and referenced_structure_set.uid_set is not None:
            existing = self.referenced_uids.get("ReferencedStructureSetSOPInstanceUID")
            new_uid = referenced_structure_set.uid_set.sop_instance_uid
            if existing and existing != new_uid:
                warnings.warn(
                    f"Plan already references StructureSet {existing}, overwriting with {new_uid}",
                    UserWarning,
                    stacklevel=2,
                )
            if new_uid:
                self.referenced_uids["ReferencedStructureSetSOPInstanceUID"] = new_uid

        # Handle dose reference (can be single or list)
        if referenced_dose is not None:
            doses = [referenced_dose] if not isinstance(referenced_dose, list) else referenced_dose
            existing = self.referenced_uids.get("ReferencedDoseSOPInstanceUID")

            new_uids = []
            for dose in doses:
                if dose.uid_set and dose.uid_set.sop_instance_uid:
                    new_uids.append(dose.uid_set.sop_instance_uid)

            if new_uids:
                if existing:
                    existing_list = [existing] if isinstance(existing, str) else existing
                    # Warn about any conflicts
                    for uid in new_uids:
                        if uid not in existing_list:
                            warnings.warn(
                                f"Adding new dose reference {uid} to Plan. "
                                f"Existing: {existing_list}",
                                UserWarning,
                                stacklevel=2,
                            )
                    # Merge lists (see note above re: dict[str, str] vs str|list[str])
                    merged = list(set(existing_list + new_uids))
                    self.referenced_uids["ReferencedDoseSOPInstanceUID"] = (
                        merged[0] if len(merged) == 1 else merged  # type: ignore[assignment]
                    )
                else:
                    self.referenced_uids["ReferencedDoseSOPInstanceUID"] = (
                        new_uids[0] if len(new_uids) == 1 else new_uids  # type: ignore[assignment]
                    )

    def get_data(self) -> FileDataset:  # type: ignore[override]  # base returns a list of datasets
        """
        Get the DICOM RT Plan data from the reader.

        Returns:
            FileDataset: The first DICOM RT Plan dataset.

        Note:
            If multiple plans exist, returns only the first.
            Use from_dicom_all() to get all plans as separate handlers.
        """
        if self.source_format != "dicom":
            raise ValueError("getData() is only available for DICOM source format.")
        assert self.dcm_plan is not None  # set in DICOM mode
        return self.dcm_plan

    def save_info(self):
        """
        Save relevant information from the plan into the Info dictionary for later use.
        """
        self.plan_info = {}

        # General plan information
        self.plan_info["PlanLabel"] = (
            self.dcm_plan.RTPlanLabel if hasattr(self.dcm_plan, "RTPlanLabel") else "Unknown"
        )
        self.plan_info["PlanName"] = (
            self.dcm_plan.RTPlanName if hasattr(self.dcm_plan, "RTPlanName") else "Unknown"
        )
        self.plan_info["PatientID"] = (
            self.dcm_plan.PatientID if hasattr(self.dcm_plan, "PatientID") else "Unknown"
        )

        # Treatment plan information
        # Type 2 in DICOM: present but possibly empty. Not stated -> None.
        fractions = getattr(
            self.dcm_plan.FractionGroupSequence[0], "NumberOfFractionsPlanned", None
        )
        self.plan_info["Fractions"] = None if fractions in (None, "") else float(fractions)
        self.plan_info["Prescriptions"] = self.check_prescription()
        self.plan_info["Arcs"] = self.get_num_arcs()

        # Extract patient position for each beam and save in respective BeamInfo
        self.get_patient_position()

        # The treatment machine named by the first beam; None when the plan names none. The
        # plan's ManufacturerModelName describes the planning system, not the machine.
        self.plan_info["MachineModel"] = (
            self.beam_sequence[0].beam_info.get("TreatmentMachineName")
            if self.beam_sequence
            else None
        )

    def check_prescription(self) -> list[dict[str, int | str | float | None]]:
        """Extract the plan's TARGET prescriptions from the DICOM RT Plan.

        Builds one entry per ``DoseReferenceSequence`` item whose
        ``DoseReferenceType`` is ``"TARGET"`` (OAR constraints are out of scope),
        with these fields:

        - ``dose_reference_number``: ``DoseReferenceNumber`` (300A,0012, Type 1),
          the join key to the FractionGroup.
        - ``referenced_roi_number``: ``ReferencedROINumber`` (3006,0084, Type 1C),
          ``None`` for POINT/SITE references that carry no ROI.
        - ``structure_type``: ``DoseReferenceStructureType`` (300A,0014, Type 1).
        - ``dose``: ``TargetPrescriptionDose`` (300A,0026, Type 3), the prescribed
          dose to the reference (DICOM does not say whether mean, max or D95).

        The prescribed dose can live in two standard places, read in order: the
        ``DoseReferenceSequence`` item, else the matching
        ``FractionGroupSequence[*].ReferencedDoseReferenceSequence[*]`` linked by
        ``DoseReferenceNumber`` <-> ``ReferencedDoseReferenceNumber``. If neither
        carries it, ``dose`` is ``None`` and a warning is logged; the entry is still
        emitted.

        A missing or empty ``DoseReferenceSequence`` yields ``[]``. The
        ``referenced_roi_number`` is stored as is; it is checked against the case's
        ``StructureSet`` by ``Case.check_roi_number_references``.

        Returns:
            list[dict[str, int | str | float | None]]: One dict per TARGET dose
            reference with keys ``dose_reference_number``, ``referenced_roi_number``,
            ``structure_type``, and ``dose``. Empty when the plan has no target
            dose references.
        """
        prescriptions: list[dict[str, int | str | float | None]] = []

        # An empty plan, or a plan without dose references, has no prescriptions.
        dose_ref_seq = getattr(self.dcm_plan, "DoseReferenceSequence", None)
        if not dose_ref_seq:
            return prescriptions

        # Second dose source: FractionGroup references keyed by DoseReferenceNumber.
        fraction_group_doses = self._collect_fraction_group_prescription_doses()

        for dose_ref in dose_ref_seq:
            if getattr(dose_ref, "DoseReferenceType", None) != "TARGET":
                # Targets only; OAR constraints (ORGAN_AT_RISK) are out of scope.
                continue

            drn_raw = getattr(dose_ref, "DoseReferenceNumber", None)
            dose_reference_number = int(drn_raw) if drn_raw is not None else None

            roi_raw = getattr(dose_ref, "ReferencedROINumber", None)
            referenced_roi_number = int(roi_raw) if roi_raw is not None else None

            structure_type = getattr(dose_ref, "DoseReferenceStructureType", None)

            # Dose: prefer the item's TargetPrescriptionDose, else the FractionGroup
            # reference via the DoseReferenceNumber link, else None + warn.
            dose_raw = getattr(dose_ref, "TargetPrescriptionDose", None)
            if dose_raw is None and dose_reference_number is not None:
                dose_raw = fraction_group_doses.get(dose_reference_number)
            if dose_raw is None:
                logger.warning(
                    "No prescribed dose found for TARGET dose reference %s (roi %s); "
                    "recording dose=None.",
                    dose_reference_number,
                    referenced_roi_number,
                )
                dose = None
            else:
                dose = float(dose_raw)

            prescriptions.append(
                {
                    "dose_reference_number": dose_reference_number,
                    "referenced_roi_number": referenced_roi_number,
                    "structure_type": str(structure_type) if structure_type is not None else None,
                    "dose": dose,
                }
            )

        return prescriptions

    def _collect_fraction_group_prescription_doses(self) -> dict[int, float]:
        """Collect prescribed doses from the FractionGroup dose references.

        Reads ``FractionGroupSequence[*].ReferencedDoseReferenceSequence[*]``,
        mapping each ``ReferencedDoseReferenceNumber`` to its
        ``TargetPrescriptionDose`` (the second place a prescribed dose can be stated,
        see ``check_prescription``). Entries without a number or dose are skipped.

        Returns:
            dict[int, float]: Map from ``DoseReferenceNumber`` to the prescribed
            dose carried by the matching FractionGroup reference. Empty when no such
            dose is present.
        """
        doses: dict[int, float] = {}
        fg_seq = getattr(self.dcm_plan, "FractionGroupSequence", None)
        if not fg_seq:
            return doses

        for fg in fg_seq:
            rdr_seq = getattr(fg, "ReferencedDoseReferenceSequence", None)
            if not rdr_seq:
                continue
            for ref in rdr_seq:
                num_raw = getattr(ref, "ReferencedDoseReferenceNumber", None)
                dose_raw = getattr(ref, "TargetPrescriptionDose", None)
                if num_raw is None or dose_raw is None:
                    continue
                doses[int(num_raw)] = float(dose_raw)
        return doses

    def get_num_arcs(self) -> int:
        """
        This method counts the number of arcs in the DICOM RT Plan. It only counts
        beams that are actually used for treatment (i.e., those with
        TreatmentDeliveryType == "TREATMENT").

        Returns:
            int: The number of arcs in the plan.
        """
        num_arcs = len(self.beam_sequence)
        return num_arcs

    def get_patient_position(self) -> None:
        """
        This method extracts the patient positions from the DICOM RT Plan. These could differ
        between beams and thus are saved in the respective BeamInfo dictionaries.

        A beam's position is the ``PatientPosition`` of the patient setup it references. When
        the plan does not state one (no referenced setup, no setup with that number, or no
        ``PatientPosition`` in the setup), ``None`` is saved.
        """
        setups = getattr(self.dcm_plan, "PatientSetupSequence", None) or []
        for beam in self.beam_sequence:
            position: str | None = None
            setup_number = getattr(beam.beam_file, "ReferencedPatientSetupNumber", None)
            if setup_number is not None:
                for setup in setups:
                    if int(setup.PatientSetupNumber) == int(setup_number):
                        stated = getattr(setup, "PatientPosition", None)
                        position = str(stated) if stated not in (None, "") else None
                        break
            beam.beam_info["PatientPosition"] = position

    def preprocess(  # type: ignore[override]  # base AbstractType.preprocess uses **kwargs -> None
        self,
        config_path: Path | None = None,
        interpolate: bool | None = None,
        *,
        num_points: int | None = None,
        spacing_deg: float | None = None,
        angles: Sequence[float] | None = None,
        start_angle: float | None = None,
        stop_angle: float | None = None,
        neutralize_inactive_cps: bool | None = None,
    ) -> dict:
        """
        Preprocess the plan data.

        This method extracts relevant information from the plan and organizes it
        into a structured format. The processed data is stored in a separate attribute
        (ProcessedPlanInfo) to keep it distinct from the raw extracted data (PlanInfo).
        The processed data is also returned as a dictionary for immediate use, e.g. for
        storing in a separate Plan object or for manual saving to file.

        When interpolation is enabled (via ``interpolate`` or the config's ``INTERPOLATE_PLAN``),
        VMAT control points are resampled onto a native
        (RayStation / IEC / DICOM) gantry-angle grid. The sampling is controlled by the
        keyword-only arguments below (each overriding the matching optional config key),
        which resolve to an
        :class:`~pyconvert.handlers.plan.interpolation.InterpolationSpec`; without any of
        them the config's ``NUM_POINTS`` count is used.

        Args:
            config_path (Path): Optional path to a configuration file for preprocessing
                settings.
            interpolate (bool | None): Whether to perform interpolation of control points for
                VMAT beams. If None, resolved from config ``INTERPOLATE_PLAN`` (defaults to False).
            num_points (int | None): Equidistant control-point count (overrides the
                config ``NUM_POINTS``). Mutually exclusive with ``spacing_deg`` /
                ``angles``.
            spacing_deg (float | None): Equidistant angular step in degrees (overrides
                the config ``SPACING_DEG``). Mutually exclusive with ``num_points`` /
                ``angles``.
            angles (Sequence[float] | None): Explicit native target angles in
                ``[0, 360)``. Mutually exclusive with ``num_points`` / ``spacing_deg``.
            start_angle (float | None): Pinned absolute window start (overrides the
                config ``START_ANGLE``); set together with ``stop_angle``. ``None``
                uses each beam's true arc extent.
            stop_angle (float | None): Pinned absolute window stop (overrides the config
                ``STOP_ANGLE``); set together with ``start_angle``.
            neutralize_inactive_cps (bool | None): When True, blank inactive padding
                control points' apertures to a closed-leaf sentinel (overrides the
                config ``NEUTRALIZE_INACTIVE``; default behaviour is boundary copy).

        Returns:
            dict: A dictionary containing the processed plan information, including
                machine parameters and beam data.
        """
        # Handle empty plans
        if self.source_format == "empty":
            raise ValueError(
                "Preprocessing of empty plans is not possible. No beam data to process."
            )

        # load_config(None) loads the default config.
        config = load_config(config_path)

        do_interpolate = (
            bool(config.get("INTERPOLATE_PLAN", False))
            if interpolate is None
            else bool(interpolate)
        )

        if do_interpolate and not config_path:
            logger.warning(
                "Interpolation enabled but no config_path provided. Using default settings for interpolation."  # noqa: E501
            )

        # TODO: What do we want to happen if preprocess is called multiple times? Is self.processed even necessary or is self.processed_plan_info enough?  # noqa: E501
        if self.processed and self.processed_plan_info:
            logger.debug(
                "Plan data has already been processed. Overwriting existing ProcessedPlanInfo."
            )

        # Resolve the interpolation spec once (shared by every VMAT beam) from the
        # explicit knobs + optional config keys; only when interpolation is requested.
        interpolation_spec: InterpolationSpec | None = None
        if do_interpolate:
            interpolation_spec = _build_interpolation_spec(
                config,
                num_points=num_points,
                spacing_deg=spacing_deg,
                angles=angles,
                start_angle=start_angle,
                stop_angle=stop_angle,
                neutralize_inactive_cps=neutralize_inactive_cps,
            )

        self.processed_plan_info = deepcopy(self.plan_info)

        self.processed_plan_info["MachineModel"] = self.plan_info.get("MachineModel")
        self.processed_plan_info["BeamSequence"] = []
        for beam in self.beam_sequence:
            beamInfo = deepcopy(beam.beam_info)

            if do_interpolate and beam.plan_type == "VMAT":
                assert interpolation_spec is not None  # built above when do_interpolate is True
                iterCP = beam.interpolate(interpolation_spec)
                beamInfo["NumberOfControlPoints"] = len(iterCP)
            elif do_interpolate and beam.plan_type != "VMAT":
                logger.warning(
                    "Interpolation enabled but beam %s is not VMAT. Skipping interpolation for this beam.",  # noqa: E501
                    beam.beam_number,
                )
                iterCP = beam.control_points
            else:
                iterCP = beam.control_points
            beamInfo["IsInterpolated"] = do_interpolate

            beamInfo["GantryAngles"] = []
            beamInfo["SourceToSurfaceDistances"] = []
            beamInfo["CumulativeMetersetWeights"] = []

            # Serialize all six canonical beam-limiting devices: a per-CP position list for
            # a device present in the beam (all CPs share keys, so the first CP decides),
            # None for an absent one, so the schema is the same for every beam.
            present_bld = set(iterCP[0].position_data) if iterCP else set()
            for bld_type in CANONICAL_BLD_TYPES:
                beamInfo[bld_type] = [] if bld_type in present_bld else None

            beamInfo["IsActive"] = []  # False for inactive padding CPs

            for cp in iterCP:
                beamInfo["GantryAngles"].append(float(cp.gantry_angle))
                # None = the plan states no source-to-surface distance (optional tag).
                ssd = cp.source_to_surface_distance
                beamInfo["SourceToSurfaceDistances"].append(None if ssd is None else float(ssd))
                beamInfo["CumulativeMetersetWeights"].append(float(cp.cumulative_meterset_weight))
                beamInfo["IsActive"].append(bool(cp.is_active))
                for bld_type in CANONICAL_BLD_TYPES:
                    if beamInfo[bld_type] is not None:
                        beamInfo[bld_type].append(cp.position_data[bld_type].tolist())

            self.processed_plan_info["BeamSequence"].append(beamInfo)

        self.processed = True

        return self.processed_plan_info

    def save_json(
        self, save_path: Path, save_uids: bool = False, save_original: bool = False
    ) -> None:
        """
        Save the plan information to the specified path.

        Args:
            save_path (Path): The path to save the plan information.
            save_uids (bool): Whether to include UIDs in the saved file names.
            save_original (bool): Whether to save the original plan information.
        """
        os.makedirs(save_path, exist_ok=True)

        if not self.processed and not save_original:
            self.preprocess(interpolate=False)  # Ensure ProcessedPlanInfo is populated
        if save_original:
            output = dict(self.plan_info)
        else:
            output = dict(self.processed_plan_info)

        # Build output dict with UIDs included if they exist and save_uids is True
        if self.uid_set is not None:
            output["_uid_set"] = self.uid_set.to_dict()
            output["_referenced_uids"] = self.referenced_uids

        file_name = "plan.json" if not save_uids else f"plan_{self.uid_set.sop_instance_uid}.json"
        with open(save_path / file_name, "w") as f:
            json.dump(output, f, indent=4)

    def save_npy(
        self, save_path: Path, save_uids: bool = False, save_original: bool = False
    ) -> None:
        """
        Save the plan information (as JSON since plans don't have array data).

        This method satisfies the AbstractType interface. Plans are saved as JSON
        files rather than NumPy arrays since they contain structured metadata.

        Args:
            save_path (Path): The directory to save the plan.json file.
            save_uids (bool): Whether to include UIDs in the saved file names.
            save_original (bool): Whether to save the original plan information.
        """
        # TODO: can this overload be solved in a cleaner way? What is best practice?
        self.save_json(save_path, save_uids=save_uids, save_original=save_original)

    def save_nifti(
        self, save_path: Path, save_uids: bool = False, save_original: bool = False
    ) -> None:
        """
        Save the plan information (as JSON since plans don't have array data).

        This method satisfies the AbstractType interface. Plans are saved as JSON
        files rather than NIfTI since they contain structured metadata.

        Args:
            save_path (Path): The directory to save the plan.json file.
            save_uids (bool): Whether to include UIDs in the saved file names.
            save_original (bool): Whether to save the original plan information.
        """
        # TODO: can this overload be solved in a cleaner way? What is best practice?
        self.save_json(save_path, save_uids=save_uids, save_original=save_original)
