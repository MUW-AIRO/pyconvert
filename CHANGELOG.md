# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0]

Initial release.

### Added

#### Forward path (DICOM/NIfTI to ML-ready arrays)
- `Case.from_dicom()` / `Case.from_nifti()` load one treatment episode (CT or MR, RTDOSE,
  RTSTRUCT, RTPLAN); `Preprocessor` processes a directory of patients, optionally in parallel.
- Isocentric resampling centred on the plan isocenter, a structure's centre of mass, or
  explicit coordinates.
- ROI-name harmonisation by exact lookup in a JSON ROI map (canonical name, synonyms, file
  names). ROIs not in the map are left out and logged.
- Output as NumPy `.npy` or NIfTI `.nii.gz` arrays plus a JSON plan representation. NIfTI
  files carry their DICOM UIDs and ROI metadata (interpreted type, physical properties) in
  header extensions, so they load again without a config.
- Plan model (`Plan`, `Beam`, `ControlPoint`) with all six beam-limiting device types, leaf
  position boundaries, couch and collimator angles, fluence mode and prescriptions.
- Configurable VMAT control-point sampling: equidistant count, equidistant angular step or
  explicit angles, with an optional pinned start/stop window.
- `UIDGraph` for consistency checks of the UID references between modalities.

#### Reverse path (NIfTI/JSON to DICOM)
- `write_case_dicom` writes a case back as CT, RTSTRUCT, RTPLAN and RTDOSE (plus per-beam
  doses) that share one study, frame of reference and patient. `reuse` keeps the source
  UIDs, `generate` creates new ones; every written series gets its own SeriesInstanceUID.

#### Input checks
- Inconsistent input is refused with an error instead of being converted silently, for
  example missing slices, non-uniform slice spacing, slices on different in-plane grids,
  dose grids that do not match the plan dose, or beams without meterset or MLC.

#### Tooling
- Optional PySide6/PyQtGraph viewer (`viewer` extra): beam's-eye view, DVH and
  multi-planar CT/dose/structures.
- Example scripts: `example_handlers.py`, `preprocess_patient.py`, `resample_dataset.py`,
  `export_dataset.py`, `full_circle.py` (DICOM to `Case` to DICOM).
- Unit, integration and round-trip tests, and a reference-output smoke test on the bundled
  MrAlderson phantom. CI on Python 3.11 and 3.12.

### Known limitations
- Machine constraints (deliverability of a plan) are not checked.
- The RTPLAN round trip does not carry `DoseRateSet`, setup beams, per-control-point dose
  references, wedges, compensators, blocks or the per-beam bolus link; plans with them load
  and are written back without them, with a warning. Table top positions are written empty.
- Only `TARGET` dose references are carried (number, structure type, ROI number, prescribed
  dose).
- A collimator or couch angle that changes within a beam is refused.
- `KVP` and `PatientPosition` of the CT are kept only in pyconvert-written NIfTI headers,
  not in `.npy` output.

[0.1.0]: https://github.com/MUW-AIRO/pyconvert/releases/tag/v0.1.0
