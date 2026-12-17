"""The .npy and the NIfTI output of one preprocessed case hold the same numbers.

Both are written from the same preprocessed arrays as float32. Writing ``.npy`` as float16
would make the outputs differ by up to half a float16 step (e.g. 0.016 Gy at 60 Gy, 1 HU at
3000 HU). Uses the session-scoped preprocessed MrAlderson phantom.
"""

import nibabel as nib
import numpy as np


def _only(folder, pattern: str):
    matches = sorted(folder.glob(pattern))
    assert len(matches) == 1, f"expected one {pattern} in {folder}, found {matches}"
    return matches[0]


def test_npy_and_nifti_of_one_case_are_identical(reverse_preprocessed_case, tmp_path):
    npy_dir, nifti_dir = tmp_path / "npy", tmp_path / "nifti"
    reverse_preprocessed_case.save_all_npy(npy_dir)
    reverse_preprocessed_case.save_all_nifti(nifti_dir)

    pairs = [("CT_*.npy", "CT_*.nii.gz")]
    pairs += [
        (path.name, path.name.replace(".npy", ".nii.gz"))
        for path in sorted(npy_dir.glob("Dose_*.npy"))
    ]
    assert len(pairs) >= 2, "the phantom has a CT and at least one dose"
    for npy_pattern, nifti_pattern in pairs:
        from_npy = np.load(_only(npy_dir, npy_pattern))
        nifti = nib.load(_only(nifti_dir, nifti_pattern))
        from_nifti = np.asarray(nifti.dataobj)

        assert from_npy.dtype == np.float32, npy_pattern
        assert nifti.get_data_dtype() == np.float32, nifti_pattern
        assert from_npy.shape == from_nifti.shape, npy_pattern
        assert np.array_equal(from_npy, from_nifti), f"{npy_pattern} differs from {nifti_pattern}"

    # The phantom dose has values float16 cannot represent, so a float16 write would be caught.
    dose = np.load(_only(npy_dir, "Dose_0_*.npy"))
    assert not np.array_equal(dose, dose.astype(np.float16).astype(np.float32))
