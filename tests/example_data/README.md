# Example Data

This directory contains synthetic/phantom DICOM and NIfTI datasets used by the
automated test suite and example scripts to demonstrate PyConveRT's capabilities.

## Contents

### DICOM Phantom Suite (`dicom/`)

All 7 cases follow the `<Patient>/<Case>/` hierarchy expected by `Preprocessor`
and include coherent `CT`, `RTSTRUCT`, `RTPLAN`, and `RTDOSE` (plan + per-beam)
DICOM series.

| Directory | Plan & Dose | Anatomy / Features Showcased |
|---|---|---|
| `dicom/MrAlderson/Case1/` | 1-arc CW VMAT (`test_vmat`), 60 Gy | Baseline pelvic phantom (`Body`, `PTV`, `Bladder`, `Rectum`, `Femur_Head_L/R`) |
| `dicom/MrAlderson/Case2/` | 2-arc CW/CCW VMAT (`vmat_2arc`), 60 Gy, 2 distinct beam doses | Multi-case `Patient` workflow and multi-arc CW+CCW VMAT |
| `dicom/MrAlderson_Bariatric/Case1/` | 1-arc CW VMAT (`vmat_bariatric`), 60 Gy | Expanded body habitus (`-95 HU` subcutaneous fat, intact CT couch) |
| `dicom/MrAlderson_FullBladder/Case1/` | 1-arc CW VMAT (`vmat_fullbladder`), 60 Gy | Distended bladder (+135% vol), contracted rectum, posterior PTV shift |
| `dicom/MrAlderson_HipImplant/Case1/` | 3-beam static IMRT (`imrt_hipimplant`), 60 Gy, 3 distinct beam doses | Static IMRT with non-zero collimator angles (`0°/40°/20°`) + `+3000 HU` left hip prosthesis (`zMetal_Implant`, `AVOIDANCE`, `MaterialID="Titanium"`, `REL_MASS_DENSITY=4.54`) |
| `dicom/MrAlderson_PelvicNodes/Case1/` | 3-arc CW/CCW/CW VMAT (`vmat_3arc_pelvic`), 60 / 46 Gy SIB, 3 distinct beam doses | Dual-target SIB (`PTV` + `PTVn`) and 3-arc VMAT |
| `dicom/MrAlderson_RectalGas/Case1/` | 1-arc CW VMAT (`vmat_rectalgas`), 60 Gy | Dilated mid-rectum with `-1000 HU` air cavity, anterior PTV shift, plus identical water-overridden copy `zRectum_W` (`MaterialID="Water"`, `REL_MASS_DENSITY=1.0`) |

### Committed Golden References (`processed_small/`, `processed_large/`)

NIfTI + `plan.json` golden outputs for `MrAlderson/Case1` and `MrAlderson/Case2`
at the `config_small.json` (`128×128×128`, `3.125 mm` isotropic) and
`config_large.json` (`128×128×320`, `3.125×3.125×1.25 mm`) grids, regenerated via
`scripts/regenerate_reference.py`. The 5 anatomical `MrAlderson_*` variants are
verified dynamically by integration and smoke tests.

## License and Data Provenance

**The example data in this directory is synthetic / anonymised phantom data.**
It does not contain real patient information and is released under the same MIT
License as the rest of the project.

> [!NOTE]
> If you are adding new test data, please confirm it is either:
> (a) entirely synthetic, or
> (b) fully anonymised and covered by an appropriate data use agreement,
> before committing it to this repository.

## Confidential Datasets

Some tests are marked with `requires_lund` or `requires_sweden` and depend on
confidential clinical datasets that cannot be distributed. These tests are
automatically skipped if the corresponding data is not present. See
[TESTING.md](../../TESTING.md) for details.
