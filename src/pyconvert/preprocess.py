"""Batch preprocessing pipeline over a patient directory tree.

Defines :class:`Preprocessor`, which walks a directory of patient/case folders,
builds a :class:`~pyconvert.case.Case` for each (DICOM or NIfTI), runs the forward
preprocessing pipeline, and writes ML-ready arrays plus a per-run summary.
"""

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from pyconvert.case import Case
from pyconvert.constants import Modality, SourceFormat


def _process_case_worker(args: tuple) -> tuple[str, bool, str | None]:
    """Worker function for concurrent case preprocessing across processes."""
    (
        input_folder,
        source_format,
        log_level,
        case_folder,
        output_folder,
        config_path,
        isocenter,
        modalities,
        roi_config_path,
        save_format,
        interpolate_plan,
        plan_kwargs,
    ) = args

    preproc = Preprocessor(
        input_folder=input_folder,
        source_format=source_format,
        log_level=log_level,
    )
    case_name = case_folder.relative_to(input_folder).as_posix()
    try:
        success = preproc.process_case(
            case_folder=case_folder,
            output_folder=output_folder,
            config_path=config_path,
            isocenter=isocenter,
            modalities=modalities,
            roi_config_path=roi_config_path,
            save_format=save_format,
            interpolate_plan=interpolate_plan,
            **plan_kwargs,
        )
        error_msg = preproc.errors[-1][1] if preproc.errors else None
        return case_name, success, error_msg
    except Exception as e:
        return case_name, False, str(e)


class Preprocessor:
    """
    Batch preprocessor for radiotherapy data.

    Supports both DICOM and NIfTI data sources.
    """

    def __init__(
        self,
        input_folder: Path,
        source_format: str | SourceFormat = SourceFormat.DICOM,
        log_level: int = logging.INFO,
    ):
        """
        Initialize the Preprocessor.

        Args:
            input_folder (Path): Path to the input directory containing case folders.
            source_format (str | SourceFormat): Format of the input data, as a str
                ("dicom"/"nifti") or a SourceFormat member. Validated and normalised at
                construction; an unknown value raises ValueError.
            log_level (int): Logging level (e.g., logging.INFO, logging.DEBUG).

        Raises:
            ValueError: If ``source_format`` is not a supported SourceFormat value.
        """
        self.input_folder = Path(input_folder)
        # Normalise str -> SourceFormat; an unknown value raises here.
        try:
            self.source_format: SourceFormat = SourceFormat(source_format)
        except ValueError:
            raise ValueError(
                f"Invalid source_format: {source_format}. Must be one of {SourceFormat.values()}."
            ) from None

        # TODO: Setup logging also for other classes? If yes, how?
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        self._validate_inputs()
        self.errors: list = []

    def _validate_inputs(self):
        if not self.input_folder.exists():
            raise ValueError(f"Input folder does not exist: {self.input_folder}")

        if not self.input_folder.is_dir():
            raise ValueError(f"Input path is not a directory: {self.input_folder}")
        # source_format is validated + normalised to SourceFormat in __init__.

    def get_case_folders(self) -> list[Path]:
        """Get all case folders in the input directory (expects Patient/Case hierarchy)."""
        case_folders = []
        for patient_folder in self.input_folder.iterdir():
            if patient_folder.is_dir() and not patient_folder.name.startswith("."):
                for case_folder in patient_folder.iterdir():
                    if case_folder.is_dir() and not case_folder.name.startswith("."):
                        case_folders.append(case_folder)

        self.logger.info(f"Found {len(case_folders)} case folders in {self.input_folder}")
        return sorted(case_folders)

    def _save_case(
        self, case: Case, output_folder: Path, save_format: Literal["numpy", "nifti"] = "nifti"
    ):
        """Save case data in the configured format."""
        os.makedirs(output_folder, exist_ok=True)

        if save_format == "numpy":
            case.save_all_npy(output_folder)
        elif save_format == "nifti":
            case.save_all_nifti(output_folder)

    def process_case(
        self,
        case_folder: Path,
        output_folder: Path,
        config_path: Path | None = None,
        isocenter=None,
        modalities: list[str | Modality] | None = None,
        roi_config_path: Path | None = None,
        save_format: Literal["numpy", "nifti"] = "nifti",
        interpolate_plan: bool | None = None,
        **plan_kwargs: Any,
    ) -> bool:
        """
        Process a single case folder.

        This unified method handles both DICOM and NIfTI sources.

        Args:
            case_folder (Path): Path to the case folder.
            output_folder (Path): Path to save the processed case data.
            config_path (Optional[Path]): Path to preprocessing configuration file.
            isocenter: Isocenter specification:
                - np.ndarray: Explicit [x, y, z] coordinates
                - "plan": Extract from RTPLAN BeamSequence
                - str: Structure name to compute center of mass (e.g., "PTV")
                - None: Skip resampling (keep native resolution)
            modalities (list[str | Modality] | None): Only DICOM (for NIfTI this comes
                from the ROI configuration file). Modalities to process, as plain
                strings (e.g. ["CT", "RTDOSE"]) or Modality members; validated and
                normalised to Modality at the Case.from_dicom ingest boundary.
            roi_config_path (Optional[Path]): Path to ROI configuration file for structure naming.
            save_format: Format to save processed data ("numpy" or "nifti").
            interpolate_plan (bool | None): Whether to perform interpolation of control points for
                VMAT beams in RTPLAN. If None, resolved from the configuration file
                (defaults to False).
            **plan_kwargs: Additional keyword arguments forwarded to case.preprocess_all().

        Returns:
            bool: True if successful, False otherwise.
        """
        case_name = case_folder.relative_to(self.input_folder).as_posix()

        self.logger.info(f"Processing case: {case_name}")
        try:
            # Modalities are validated by Case.from_dicom.
            if self.source_format == "dicom":
                case = Case.from_dicom(
                    dicom_path=case_folder,
                    modalities=modalities,
                    roi_config_path=roi_config_path,
                )
            elif self.source_format == "nifti":
                # NIfTI processing requires a ROI config (from_nifti loads it).
                assert roi_config_path is not None
                case = Case.from_nifti(
                    nifti_path=case_folder,
                    roi_config_path=roi_config_path,
                )
            else:
                raise ValueError(f"Unsupported source_format: {self.source_format}")

            if isocenter is not None:
                if isinstance(isocenter, str):
                    self.logger.info(f"  Isocenter source: {isocenter}")
                else:
                    self.logger.info(f"  Isocenter: {isocenter}")

            case_kwargs: dict[str, Any] = {
                "config_path": config_path,
                "isocenter": isocenter,
            }
            if interpolate_plan is not None:
                case_kwargs["interpolate_plan"] = interpolate_plan
            case_kwargs.update(plan_kwargs)

            case.preprocess_all(**case_kwargs)

            case_output_folder = output_folder / case_name
            self.logger.info(f"  Saving data in {save_format} format...")
            self._save_case(case, case_output_folder, save_format=save_format)

            self.logger.info(f"  Successfully processed {case_name}")
            return True

        except Exception as e:
            self.logger.error(f"  Error processing {case_name}: {str(e)}")
            self.logger.exception(e)
            self.errors.append((case_name, str(e)))
            return False

    def process_all_cases(
        self,
        output_folder: Path,
        config_path: Path | None = None,
        isocenter=None,
        modalities: list[str | Modality] | None = None,
        roi_config_path: Path | None = None,
        save_format: Literal["numpy", "nifti"] = "nifti",
        skip_errors: bool = True,
        interpolate_plan: bool | None = None,
        num_workers: int = 1,
        case_folders: list[Path] | None = None,
        **plan_kwargs: Any,
    ) -> dict[str, int]:
        """Preprocess all cases in the input directory.

        Args:
            output_folder (Path | None): Custom output directory. If None, uses default.
            config_path (Path | None): Path to configuration JSON file.
            isocenter: Isocenter calculation method.
            modalities: List of modalities to process.
            roi_config_path: Path to ROI configuration JSON.
            save_format (Literal["numpy", "nifti"]): Format to save processed data.
            skip_errors (bool): Whether to continue on errors.
            interpolate_plan (bool | None): Whether to perform interpolation of control points for
                VMAT beams in RTPLAN. If None, resolved from the configuration file
                (defaults to False).
            num_workers (int): Number of worker processes for batch preprocessing (default 1).
                Set to > 1 or -1 (CPU count) to process cases in parallel.
            case_folders (list[Path] | None): Optional explicit list of case folders to process.
                If None, all case folders in the input directory are processed.
            **plan_kwargs: Additional keyword arguments forwarded to process_case().

        Returns:
            dict: Summary with successful, failed, and total counts.
        """
        self.errors = []
        if case_folders is None:
            case_folders = self.get_case_folders()

        if not case_folders:
            self.logger.warning("No case folders found!")
            return {"successful": 0, "failed": 0, "total": 0}

        self.logger.info(f"Starting batch preprocessing of {len(case_folders)} cases...")
        self.logger.info(f"Source format: {self.source_format}")
        self.logger.info(f"Isocenter: {isocenter}")
        self.logger.info(f"Save format: {save_format}")
        self.logger.info(f"Output folder: {output_folder}")
        self.logger.info(f"Workers: {num_workers}")

        successful = 0
        failed = 0

        if num_workers <= 1:
            for i, case_folder in enumerate(case_folders, 1):
                self.logger.info(f"\n[{i}/{len(case_folders)}] Processing: {case_folder.name}")

                case_kwargs: dict[str, Any] = {
                    "case_folder": case_folder,
                    "output_folder": output_folder,
                    "config_path": config_path,
                    "isocenter": isocenter,
                    "save_format": save_format,
                    "modalities": modalities,
                    "roi_config_path": roi_config_path,
                }
                if interpolate_plan is not None:
                    case_kwargs["interpolate_plan"] = interpolate_plan
                case_kwargs.update(plan_kwargs)

                success = self.process_case(**case_kwargs)

                if success:
                    successful += 1
                else:
                    failed += 1
                    if not skip_errors:
                        self.logger.error("Stopping due to error (skip_errors=False)")
                        break
        else:
            actual_workers = os.cpu_count() or 4 if num_workers == -1 else num_workers
            actual_workers = min(actual_workers, len(case_folders))

            worker_args = [
                (
                    self.input_folder,
                    self.source_format,
                    self.logger.level,
                    case_folder,
                    output_folder,
                    config_path,
                    isocenter,
                    modalities,
                    roi_config_path,
                    save_format,
                    interpolate_plan,
                    plan_kwargs,
                )
                for case_folder in case_folders
            ]

            self.logger.info(f"Running multi-process batch with {actual_workers} workers...")
            with ProcessPoolExecutor(max_workers=actual_workers) as executor:
                futures = {
                    executor.submit(_process_case_worker, arg): arg[3] for arg in worker_args
                }
                for i, future in enumerate(as_completed(futures), 1):
                    case_folder = futures[future]
                    try:
                        case_name, success, error_msg = future.result()
                    except Exception as e:
                        case_name = case_folder.relative_to(self.input_folder).as_posix()
                        success = False
                        error_msg = str(e)

                    if success:
                        successful += 1
                        self.logger.info(f"[{i}/{len(case_folders)}] [OK] Finished {case_name}")
                    else:
                        failed += 1
                        self.logger.error(
                            f"[{i}/{len(case_folders)}] [FAIL] Failed {case_name}: {error_msg}"
                        )
                        self.errors.append((case_name, error_msg or "Unknown error"))
                        if not skip_errors:
                            self.logger.error(
                                "Stopping remaining cases due to error (skip_errors=False)"
                            )
                            executor.shutdown(wait=False, cancel_futures=True)
                            break

        # Print summary
        self.logger.info("\n" + "=" * 70)
        self.logger.info("PREPROCESSING SUMMARY")
        self.logger.info("=" * 70)
        self.logger.info(f"Total cases: {len(case_folders)}")
        self.logger.info(f"Successful: {successful}")
        self.logger.info(f"Failed: {failed}")
        self.logger.info(f"Success rate: {successful / len(case_folders) * 100:.1f}%")
        self.logger.info("=" * 70)

        return {"successful": successful, "failed": failed, "total": len(case_folders)}
