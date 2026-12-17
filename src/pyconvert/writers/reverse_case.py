"""Case-level reverse-path orchestrator: write a whole case back to DICOM.

The four ``gen_*`` writers (``gen_ct``, ``gen_struct``, ``gen_plan``, ``gen_dose``)
each write one modality and remain independently callable. This module drives them
in the required order (CT -> RTSTRUCT -> RTPLAN -> RTDOSE) with a single shared
case identity, so the written files form one DICOM case (one ``StudyInstanceUID``,
one ``FrameOfReferenceUID``, one ``PatientID``) that a TPS imports as a single case.

Two identity modes are offered:
    - ``"reuse"``: adopt the case's existing Study + Frame + Patient, read from the
      (coherent) handlers - typically after ``Case._assign_case_identity`` or DICOM
      ingest.
    - ``"generate"``: mint one fresh shared identity via
      :func:`pyconvert.uid.set.generate_case_uidsets` (one Study + one Frame shared
      across per-object Series/SOP).

In both modes every written series gets a new SeriesInstanceUID: the written objects are
new instances, and under a source series UID other systems would merge them into that
series.

The study date and time are one value for the whole written case: the time of writing for
a newly generated study; for a reused study the source study's own date and time, or empty
when the source is not at hand (a case loaded from NIfTI).
"""

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydicom.uid import generate_uid

from pyconvert.constants import Modality
from pyconvert.uid.set import generate_case_uidsets
from pyconvert.writers.gen_ct import create_ct_series_dicom
from pyconvert.writers.gen_dose import create_dose_dicom
from pyconvert.writers.gen_plan import create_dicom_plan
from pyconvert.writers.gen_struct import create_rtstruct_from_structures

if TYPE_CHECKING:
    from pyconvert.case import Case

__all__ = ["write_case_dicom"]

WriteMode = Literal["reuse", "generate"]

_RTSTRUCT_FILENAME = "generated_rtstruct.dcm"
_RTPLAN_FILENAME = "generated_rtplan.dcm"


def _source_patient_name(ct: Any) -> str | None:
    """Read the source ``PatientName`` from the CT anchor.

    Read from the CT handler's source DICOM (``ct.dicom_files[0]``), so the written case
    keeps the source patient name.

    Args:
        ct (Any): The CT handler (the case anchor); may expose source slices via
            ``dicom_files``.

    Returns:
        str | None: The source ``PatientName`` as a string, or None when the source
        is unavailable (e.g. a NIfTI-sourced case) or carries no name.
    """
    dicom_files = getattr(ct, "dicom_files", None)
    source = dicom_files[0] if dicom_files else None
    name = getattr(source, "PatientName", None) if source is not None else None
    return str(name) if name else None


def _source_study_date_time(ct: Any) -> tuple[str, str]:
    """Read the source study's ``StudyDate`` and ``StudyTime`` from the CT anchor.

    Used when the written case goes into the source study (``mode="reuse"``), whose
    date every written object must repeat.

    Args:
        ct (Any): The CT handler (the case anchor); may expose source slices via
            ``dicom_files``.

    Returns:
        tuple[str, str]: ``(study_date, study_time)`` as the source states them, each an
        empty string when the source is unavailable (e.g. a NIfTI-sourced case) or states
        none (both attributes are Type 2, so empty is valid).
    """
    dicom_files = getattr(ct, "dicom_files", None)
    source = dicom_files[0] if dicom_files else None
    if source is None:
        return "", ""
    return str(getattr(source, "StudyDate", "") or ""), str(getattr(source, "StudyTime", "") or "")


def _resolve_case_demographics(
    ct: Any, patient_sex: str | None, patient_birth_date: str | None
) -> tuple[str, str]:
    """Resolve the shared ``PatientSex`` + ``PatientBirthDate`` case anchor.

    Explicit arguments win; otherwise both are read from the CT handler's source
    DICOM (``ct.dicom_files[0]``), the case anchor. Falls back to empty strings when
    neither is available (e.g. a NIfTI-sourced case). Passing one value to every
    writer keeps the demographics consistent across CT, RTSTRUCT, RTPLAN and RTDOSE.

    Args:
        ct (Any): The CT handler (the case anchor); may expose source slices via
            ``dicom_files``.
        patient_sex (str | None): Explicit PatientSex override, or None to read the
            source.
        patient_birth_date (str | None): Explicit PatientBirthDate override, or None
            to read the source.

    Returns:
        tuple[str, str]: ``(patient_sex, patient_birth_date)``, each an empty string
        when unknown.
    """
    dicom_files = getattr(ct, "dicom_files", None)
    source = dicom_files[0] if dicom_files else None
    sex = patient_sex
    if sex is None:
        sex = str(getattr(source, "PatientSex", "")) if source is not None else ""
    birth_date = patient_birth_date
    if birth_date is None:
        birth_date = str(getattr(source, "PatientBirthDate", "")) if source is not None else ""
    return sex, birth_date


def write_case_dicom(
    case: "Case",
    output_dir: str | Path,
    mode: WriteMode = "reuse",
    patient_id: str | None = None,
    patient_name: str | None = None,
    patient_sex: str | None = None,
    patient_birth_date: str | None = None,
    write_beam_doses: bool = True,
) -> dict[str, Any]:
    """Write a whole case back to DICOM as one coherent case.

    Drives the four ``gen_*`` writers in order CT -> RTSTRUCT -> RTPLAN -> RTDOSE,
    threading the shared case identity and each object's cross-reference forward:
    the RTSTRUCT is rebuilt from the written CT directory (so it inherits the CT
    Study + Frame), the RTPLAN references the written RTSTRUCT, and the RTDOSE
    references the written RTPLAN. All files are written into ``output_dir``; the
    CT is the anchor and is required.

    Args:
        case (Case): The case to write. Must contain a CT handler (the anchor);
            RTSTRUCT/RTPLAN/RTDOSE are written when present (RTPLAN requires an
            RTSTRUCT, RTDOSE requires an RTPLAN).
        output_dir (str | Path): Directory to write all DICOM files into.
        mode (WriteMode): ``"reuse"`` adopts the case's existing Study + Frame from
            the (coherent) handlers; ``"generate"`` mints one fresh shared identity
            via :func:`generate_case_uidsets`.
        patient_id (str | None): PatientID to stamp; if None, resolved from the case
            (``case.patient_id`` then ``case.case_id``).
        patient_name (str | None): PatientName to stamp; if None, preserved from the
            source CT (the anchor), falling back to the resolved PatientID only when
            the source carries no name.
        patient_sex (str | None): PatientSex to stamp across every object; if None,
            read from the source CT.
        patient_birth_date (str | None): PatientBirthDate to stamp across every
            object; if None, read from the source CT.
        write_beam_doses (bool): If True and beam doses are present in the dose
            handler (``dose.grid_data_dict`` keys > 0), write out individual
            beam doses as ``generated_rtdose_beam_<n>.dcm``. Defaults to True.

    Returns:
        dict: A summary with the shared ``study_instance_uid`` /
        ``frame_of_reference_uid`` / ``patient_id`` / ``mode`` and a per-modality
        record (identity dict returned by each writer, plus written paths).
        When beam doses are written, their identities are returned under
        ``rtdose_beams``.

    Raises:
        ValueError: If no CT handler is present, if ``mode`` is unknown, or if
            ``mode="reuse"`` but the CT handler carries no Study/Frame identity.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ct = case.get_handler(Modality.CT)
    if ct is None:
        raise ValueError("write_case_dicom requires a CT handler (the case anchor).")

    struct = case.get_handler(Modality.RTSTRUCT)
    plan = case.get_handler(Modality.RTPLAN)
    dose = case.get_handler(Modality.RTDOSE)

    # Resolve the single case identity (Study + Frame shared across every object).
    ct_series: str | None
    dose_series: str | None
    if mode == "reuse":
        study_instance_uid = ct.uid_set.study_instance_uid
        frame_of_reference_uid = ct.uid_set.frame_of_reference_uid
        # New series inside the reused study: the written images and doses are new
        # instances and must not be merged into the source series.
        ct_series = generate_uid()
        dose_series = generate_uid() if dose is not None else None
        study_date, study_time = _source_study_date_time(ct)
        if study_instance_uid is None or frame_of_reference_uid is None:
            raise ValueError(
                "mode='reuse' requires the CT handler to carry a Study + Frame "
                "identity. Build the case via Case.from_dicom/from_nifti (which "
                "assigns one) or use mode='generate'."
            )
    elif mode == "generate":
        uidsets = generate_case_uidsets(
            [Modality.CT, Modality.RTSTRUCT, Modality.RTPLAN, Modality.RTDOSE]
        )
        study_instance_uid = uidsets[Modality.CT].study_instance_uid
        frame_of_reference_uid = uidsets[Modality.CT].frame_of_reference_uid
        ct_series = uidsets[Modality.CT].series_instance_uid
        dose_series = uidsets[Modality.RTDOSE].series_instance_uid
        # A study created by this call is dated by it.
        now = datetime.now()
        study_date, study_time = now.strftime("%Y%m%d"), now.strftime("%H%M%S.%f")
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'reuse' or 'generate'.")

    resolved_patient_id = patient_id or case.patient_id or case.case_id
    # PatientName: explicit arg -> source CT name -> PatientID.
    resolved_patient_name = patient_name or _source_patient_name(ct) or resolved_patient_id
    resolved_patient_sex, resolved_patient_birth_date = _resolve_case_demographics(
        ct, patient_sex, patient_birth_date
    )

    result: dict[str, Any] = {
        "mode": mode,
        "study_instance_uid": study_instance_uid,
        "frame_of_reference_uid": frame_of_reference_uid,
        "patient_id": resolved_patient_id,
    }

    # 1) CT, the anchor. Writes CT_slice_*.dcm into output_dir.
    result["ct"] = create_ct_series_dicom(
        ct_handler=ct,
        patient_id=resolved_patient_id,
        patient_name=resolved_patient_name,
        output_dir=str(output_dir),
        study_instance_uid=study_instance_uid,
        series_instance_uid=ct_series,
        frame_of_reference_uid=frame_of_reference_uid,
        patient_sex=resolved_patient_sex,
        patient_birth_date=resolved_patient_birth_date,
        study_date=study_date,
        study_time=study_time,
    )

    # 2) RTSTRUCT, rebuilt from the just-written CT directory, so it inherits the
    #    CT Study + Frame (at this point output_dir holds only the CT series).
    struct_path: Path | None = None
    if struct is not None:
        struct_path = output_dir / _RTSTRUCT_FILENAME
        create_rtstruct_from_structures(
            structure_set=struct,
            ct_dicom_dir=str(output_dir),
            output_path=str(struct_path),
        )
        result["rtstruct"] = {"path": str(struct_path)}

    # 3) RTPLAN: adopts the anchor identity and references the written RTSTRUCT.
    plan_path: Path | None = None
    if plan is not None and struct_path is not None:
        result["rtplan"] = create_dicom_plan(
            plan=plan,
            output_dir=str(output_dir),
            structure_set=str(struct_path),
            study_instance_uid=study_instance_uid,
            frame_of_reference_uid=frame_of_reference_uid,
            patient_id=resolved_patient_id,
            patient_name=resolved_patient_name,
            patient_sex=resolved_patient_sex,
            patient_birth_date=resolved_patient_birth_date,
            study_date=study_date,
            study_time=study_time,
        )
        plan_path = output_dir / _RTPLAN_FILENAME

    # 4) RTDOSE: adopts the anchor identity and references the written RTPLAN.
    if dose is not None and plan_path is not None:
        result["rtdose"] = create_dose_dicom(
            dose_handler=dose,
            beam_ref_number=0,
            rt_plan_path=str(plan_path),
            update_plan=True,  # plan_path is the RTPLAN written in step 3, not a source file
            output_dir=str(output_dir),
            study_instance_uid=study_instance_uid,
            series_instance_uid=dose_series,
            frame_of_reference_uid=frame_of_reference_uid,
            patient_id=resolved_patient_id,
            patient_name=resolved_patient_name,
            patient_sex=resolved_patient_sex,
            patient_birth_date=resolved_patient_birth_date,
        )

        if write_beam_doses:
            beam_keys = sorted(
                k for k in dose.grid_data_dict.keys() if isinstance(k, int) and k != 0
            )
            if beam_keys:
                result["rtdose_beams"] = {}
                for beam_num in beam_keys:
                    result["rtdose_beams"][beam_num] = create_dose_dicom(
                        dose_handler=dose,
                        beam_ref_number=beam_num,
                        rt_plan_path=str(plan_path),
                        output_dir=str(output_dir),
                        study_instance_uid=study_instance_uid,
                        series_instance_uid=dose_series,
                        frame_of_reference_uid=frame_of_reference_uid,
                        patient_id=resolved_patient_id,
                        patient_name=resolved_patient_name,
                        patient_sex=resolved_patient_sex,
                        patient_birth_date=resolved_patient_birth_date,
                    )

    return result
