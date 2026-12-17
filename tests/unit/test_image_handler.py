from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyconvert.handlers.image import CT, MRI
from pyconvert.uid.set import UIDSet


class _FakeReader:
    def __init__(self, _path, DICOM_module):
        self.dcm_files = []


def _make_ct_slice(series_uid: str, sop_uid: str, slice_location: float, value: float):
    return SimpleNamespace(
        SeriesInstanceUID=series_uid,
        SOPInstanceUID=sop_uid,
        StudyInstanceUID="1.2.840.study",
        FrameOfReferenceUID="1.2.840.for",
        SliceLocation=slice_location,
        PixelSpacing=[1.0, 1.0],
        Rows=2,
        Columns=2,
        ImagePositionPatient=[0.0, 0.0, slice_location],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        RescaleSlope=2.0,
        RescaleIntercept=-1000.0,
        pixel_array=np.full((2, 2), value, dtype=np.float64),
    )


def test_ct_from_dicom_returns_empty_when_no_files(monkeypatch, tmp_path):
    monkeypatch.setattr("pyconvert.handlers.image.DataReader", _FakeReader)

    handlers = CT.from_dicom(tmp_path)

    assert handlers == []


def test_ct_from_dicom_groups_by_series_and_applies_rescale(monkeypatch, tmp_path):
    s1_a = _make_ct_slice("series-1", "1.2.3.1", 0.0, 10.0)
    s1_b = _make_ct_slice("series-1", "1.2.3.2", 1.0, 20.0)
    s2_a = _make_ct_slice("series-2", "1.2.4.1", 0.0, 30.0)
    s2_b = _make_ct_slice("series-2", "1.2.4.2", 1.0, 40.0)

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = [s1_b, s2_b, s1_a, s2_a]

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)

    handlers = CT.from_dicom(tmp_path)

    assert len(handlers) == 2

    series_to_handler = {h.uid_set.series_instance_uid: h for h in handlers}
    h1 = series_to_handler["series-1"]
    h2 = series_to_handler["series-2"]

    assert h1.image_array.shape == (2, 2, 2)
    assert h2.image_array.shape == (2, 2, 2)

    # After transpose, z slices are on axis 2; verify sorted SliceLocation order and rescale.
    assert np.allclose(h1.image_array[:, :, 0], 2.0 * 10.0 - 1000.0)
    assert np.allclose(h1.image_array[:, :, 1], 2.0 * 20.0 - 1000.0)


def test_image_load_dicom_sorts_by_image_position_when_no_slice_location(monkeypatch, tmp_path):
    s1 = SimpleNamespace(
        SeriesInstanceUID="series-1",
        SOPInstanceUID="1.2.3.1",
        StudyInstanceUID="1.2.3.study",
        FrameOfReferenceUID="1.2.3.for",
        PixelSpacing=[1.0, 1.0],
        Rows=2,
        Columns=2,
        ImagePositionPatient=[0.0, 0.0, 5.0],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        RescaleSlope=1.0,
        RescaleIntercept=0.0,
        pixel_array=np.full((2, 2), 5.0, dtype=np.float64),
    )
    s0 = SimpleNamespace(
        SeriesInstanceUID="series-1",
        SOPInstanceUID="1.2.3.0",
        StudyInstanceUID="1.2.3.study",
        FrameOfReferenceUID="1.2.3.for",
        PixelSpacing=[1.0, 1.0],
        Rows=2,
        Columns=2,
        ImagePositionPatient=[0.0, 0.0, 0.0],
        ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        RescaleSlope=1.0,
        RescaleIntercept=0.0,
        pixel_array=np.full((2, 2), 1.0, dtype=np.float64),
    )

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = [s1, s0]

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)

    handlers = CT.from_dicom(tmp_path)

    assert len(handlers) == 1
    assert np.allclose(handlers[0].image_array[:, :, 0], 1.0)
    assert np.allclose(handlers[0].image_array[:, :, 1], 5.0)


def test_image_load_dicom_requires_two_slices(monkeypatch, tmp_path):
    s0 = _make_ct_slice("series-1", "1.2.3.0", 0.0, 1.0)

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = [s0]

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)

    with pytest.raises(ValueError, match="at least 2 slices"):
        CT.from_dicom(tmp_path)


def test_image_load_dicom_rejects_non_axial_orientation(monkeypatch, tmp_path):
    s0 = _make_ct_slice("series-1", "1.2.3.0", 0.0, 1.0)
    s1 = _make_ct_slice("series-1", "1.2.3.1", 1.0, 2.0)
    # Simulate a gantry-tilted acquisition.
    s0.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 0.9659258262890683, 0.25881904510252074]
    s1.ImageOrientationPatient = s0.ImageOrientationPatient

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = [s0, s1]

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)

    with pytest.raises(ValueError, match="Non-axial ImageOrientationPatient"):
        CT.from_dicom(tmp_path)


def test_ct_from_nifti_loads_geometry_and_generates_uids_when_missing(monkeypatch, tmp_path):
    affine = np.array(
        [[1.0, 0.0, 0.0, 10.0], [0.0, 2.0, 0.0, 20.0], [0.0, 0.0, 3.0, 30.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    data = np.zeros((4, 5, 6), dtype=np.float32)

    fake_img = SimpleNamespace(affine=affine, dataobj=data)

    monkeypatch.setattr("pyconvert.handlers.image.nib.load", lambda _p: fake_img)
    monkeypatch.setattr("pyconvert.handlers.image.read_uid_extension", lambda _p: (None, {}))
    monkeypatch.setattr("pyconvert.handlers.image.read_object_info", lambda _p: {})

    ct = CT.from_nifti(tmp_path / "ct.nii.gz")

    assert ct.source_attributes == {}  # no pipeline header: nothing is carried, nothing guessed
    assert ct.image_array.shape == (4, 5, 6)
    assert np.array_equal(ct.input_voxel_size, np.array([1.0, 2.0, 3.0]))
    assert len(ct.image_positions) == 6
    assert ct.uid_set.sop_instance_uid is not None


def test_image_from_nifti_uses_uid_extension_when_present(monkeypatch, tmp_path):
    affine = np.eye(4, dtype=np.float64)
    data = np.zeros((2, 3, 4), dtype=np.float32)
    fake_img = SimpleNamespace(affine=affine, dataobj=data)
    uid_set = UIDSet(sop_instance_uid="9.9.9")

    monkeypatch.setattr("pyconvert.handlers.image.nib.load", lambda _p: fake_img)
    monkeypatch.setattr(
        "pyconvert.handlers.image.read_uid_extension", lambda _p: (uid_set, {"k": "v"})
    )
    monkeypatch.setattr(
        "pyconvert.handlers.image.read_object_info",
        lambda _p: {"Modality": "MR", "PatientPosition": "FFS"},
    )

    mri = MRI.from_nifti(tmp_path / "mri.nii.gz")

    assert mri.source_attributes == {"PatientPosition": "FFS"}

    assert mri.uid_set.sop_instance_uid == "9.9.9"
    assert mri.referenced_uids == {"k": "v"}


def test_image_preprocess_sets_output_geometry(monkeypatch):
    ct = CT()
    ct.image_array = np.ones((2, 2, 2), dtype=np.float64)
    ct.input_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    ct.image_positions = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]

    ct.preprocess(
        isocenter=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        output_volume_size=np.array([3, 3, 3]),
        output_voxel_size=np.array([2.0, 2.0, 2.0], dtype=np.float64),
    )

    assert ct.grid_data.data.shape == (3, 3, 3)
    assert np.array_equal(ct.output_voxel_size, np.array([2.0, 2.0, 2.0]))


def test_image_resample_to_reference_uses_default_pixel_value():
    ct = CT()
    ct.image_array = np.ones((2, 2, 2), dtype=np.float64)
    ct.input_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    ct.image_positions = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]

    reference = SimpleNamespace(
        input_volume_size=np.array([2, 2, 2]),
        input_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        image_positions=[np.array([100.0, 100.0, 100.0], dtype=np.float64)],
    )

    ct.resample_to_reference(reference)

    assert np.all(ct.grid_data.data == CT.default_pixel_value)


def test_save_npy_and_save_nifti_use_uid_suffix(monkeypatch, tmp_path):
    ct = CT()
    ct.uid_set = UIDSet(sop_instance_uid="1.2.3")
    ct.grid_data = SimpleNamespace(data=np.zeros((2, 2, 2), dtype=np.float32))
    ct.output_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    ct.output_voxel_origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ct.referenced_uids = {}

    saved_paths = []

    def _fake_nib_save(_img, path):
        saved_paths.append(Path(path))

    uid_extension_calls = {"count": 0}

    def _fake_write_uid_extension(path, uid_set, nifti_img, referenced_uids, object_info=None):
        uid_extension_calls["count"] += 1
        assert uid_set.sop_instance_uid == "1.2.3"
        assert object_info == {"Modality": "CT"}

    monkeypatch.setattr("pyconvert.handlers.image.nib.save", _fake_nib_save)
    monkeypatch.setattr("pyconvert.handlers.image.write_uid_extension", _fake_write_uid_extension)

    npy_dir = tmp_path / "npy"
    nifti_dir = tmp_path / "nifti"

    ct.save_npy(npy_dir, save_uids=True)
    ct.save_nifti(nifti_dir, save_uids=True)

    assert (npy_dir / "CT_1.2.3.npy").exists()
    assert len(saved_paths) == 1
    assert saved_paths[0].name == "CT_1.2.3.nii.gz"
    assert uid_extension_calls["count"] == 1


@pytest.mark.parametrize("missing", ["RescaleSlope", "RescaleIntercept"])
def test_ct_from_dicom_requires_rescale_tags(monkeypatch, tmp_path, missing):
    """A CT series without RescaleSlope/RescaleIntercept is rejected, never read as HU."""
    slices = [_make_ct_slice("series-1", f"1.2.3.{i}", float(i), 10.0) for i in range(2)]
    for ds in slices:
        delattr(ds, missing)

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = slices

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)

    with pytest.raises(ValueError, match="RescaleSlope/RescaleIntercept"):
        CT.from_dicom(tmp_path)


def test_ct_save_nifti_writes_modality_header(tmp_path):
    """CT NIfTI output carries Modality CT in the UID header's object_info."""
    from pyconvert.uid.nifti import read_object_info

    ct = CT()
    ct.image_array = np.zeros((2, 2, 2), dtype=np.float64)
    ct.input_voxel_size = np.array([1.0, 1.0, 2.0])
    ct.image_positions = [np.array([0.0, 0.0, float(z)]) for z in (0, 2)]
    ct.uid_set = UIDSet(sop_instance_uid="1.2.3.ct")
    ct.save_nifti(tmp_path, save_uids=True, save_original=True)

    assert read_object_info(tmp_path / "CT_1.2.3.ct.nii.gz") == {"Modality": "CT"}


def test_ct_from_nifti_flips_reversed_axis_into_lps_order(tmp_path):
    """A NIfTI whose X axis runs the other way is flipped so voxel order matches DICOM (LPS)."""
    import nibabel as nib

    data = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
    affine = np.diag([1.5, -1.0, 2.0, 1.0])  # LPS X spacing -1.5: stored reversed
    affine[:3, 3] = [-10.0, 20.0, 30.0]  # RAS translation = LPS origin (10, -20, 30)
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "ct.nii.gz")

    ct = CT.from_nifti(tmp_path / "ct.nii.gz")

    np.testing.assert_array_equal(ct.image_array, data[::-1, :, :])
    np.testing.assert_allclose(ct.input_voxel_size, [1.5, 1.0, 2.0])
    np.testing.assert_allclose(ct.image_positions[0], [10.0 - 1.5, -20.0, 30.0])


def _load_ct_from_slice_positions(monkeypatch, tmp_path, positions):
    """Load one CT series whose slices sit at the given z positions (mm)."""
    slices = [
        _make_ct_slice("series-1", f"1.2.3.{index}", z, float(index))
        for index, z in enumerate(positions)
    ]

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = slices

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)
    return CT.from_dicom(tmp_path)


def test_image_load_dicom_rejects_series_with_missing_slice(monkeypatch, tmp_path):
    # Slices at 0, 2, 4, 8 mm: the 6 mm slice is missing. Loading must not stack the
    # 8 mm slice at 6 mm.
    with pytest.raises(ValueError, match="Non-uniform slice spacing"):
        _load_ct_from_slice_positions(monkeypatch, tmp_path, [0.0, 2.0, 4.0, 8.0])


def test_image_load_dicom_slice_spacing_uses_full_stack_extent(monkeypatch, tmp_path):
    # Positions rounded to one decimal: first gap 1.2 mm, true spacing 1.25 mm.
    handlers = _load_ct_from_slice_positions(monkeypatch, tmp_path, [0.0, 1.2, 2.5, 3.8, 5.0])

    assert handlers[0].input_voxel_size[2] == pytest.approx(1.25)


def test_image_load_dicom_maps_pixel_spacing_row_col_to_y_x(monkeypatch, tmp_path):
    # PixelSpacing = (row spacing, column spacing): pixels 2 mm tall (y) and 3 mm wide (x).
    slices = [_make_ct_slice("series-1", f"1.2.3.{i}", float(z), 1.0) for i, z in enumerate((0, 2))]
    for ct_slice in slices:
        ct_slice.PixelSpacing = [2.0, 3.0]

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = slices

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)

    handler = CT.from_dicom(tmp_path)[0]

    assert handler.input_voxel_size.tolist() == [3.0, 2.0, 2.0]


# --- Acquisition attributes carried through the pipeline (CT: KVP) -------------------------


def _load_ct_with_kvp(monkeypatch, tmp_path, kvps: list):
    """Load a two-slice CT whose slices state the given KVP values (``...`` = tag absent)."""
    slices = []
    for index, kvp in enumerate(kvps):
        ct_slice = _make_ct_slice("series-1", f"1.2.3.{index}", float(index), 10.0)
        if kvp is not ...:
            ct_slice.KVP = kvp
        slices.append(ct_slice)

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = slices

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)
    return CT.from_dicom(tmp_path)[0]


@pytest.mark.parametrize(
    ("kvps", "carried"),
    [
        (["100", "100"], {"KVP": 100.0}),  # DICOM decimal strings, all slices agree
        ([120.0, "120"], {"KVP": 120.0}),  # the same value in two spellings
        (["100", "120"], {}),  # slices disagree: one value for the volume would be a guess
        (["100", ...], {}),  # not stated on every slice
        (["", ""], {}),  # Type 2 tag present but empty
        ([..., ...], {}),  # tag absent
    ],
)
def test_ct_carries_kvp_from_dicom_only_when_all_slices_agree(monkeypatch, tmp_path, kvps, carried):
    assert _load_ct_with_kvp(monkeypatch, tmp_path, kvps).source_attributes == carried


def _minimal_ct(source_attributes: dict) -> CT:
    ct = CT()
    ct.image_array = np.zeros((2, 2, 2), dtype=np.float64)
    ct.input_voxel_size = np.array([1.0, 1.0, 2.0])
    ct.image_positions = [np.array([0.0, 0.0, float(z)]) for z in (0, 2)]
    ct.uid_set = UIDSet(sop_instance_uid="1.2.3.ct")
    ct.source_attributes = dict(source_attributes)
    return ct


def test_ct_kvp_travels_through_the_nifti_header(tmp_path):
    """DICOM -> NIfTI -> handler: the tube voltage is in ``object_info`` and read back."""
    from pyconvert.uid.nifti import read_object_info

    _minimal_ct({"KVP": 100.0}).save_nifti(tmp_path, save_uids=True, save_original=True)
    nifti_file = tmp_path / "CT_1.2.3.ct.nii.gz"

    assert read_object_info(nifti_file) == {"Modality": "CT", "KVP": 100.0}
    reloaded = CT.from_nifti(nifti_file)
    assert reloaded.source_attributes == {"KVP": 100.0}
    assert isinstance(reloaded.source_attributes["KVP"], float)


def test_ct_without_a_known_kvp_writes_and_reads_none(tmp_path):
    from pyconvert.uid.nifti import read_object_info

    _minimal_ct({}).save_nifti(tmp_path, save_uids=True, save_original=True)
    nifti_file = tmp_path / "CT_1.2.3.ct.nii.gz"

    assert read_object_info(nifti_file) == {"Modality": "CT"}
    assert CT.from_nifti(nifti_file).source_attributes == {}


def test_each_image_class_declares_what_it_carries():
    """KVP is a CT attribute; the patient position applies to CT and MR alike."""
    assert CT.carried_attributes == {"KVP": float, "PatientPosition": str}
    assert MRI.carried_attributes == {"PatientPosition": str}


def _load_ct_with_positions(monkeypatch, tmp_path, positions: list):
    slices = []
    for index, position in enumerate(positions):
        ct_slice = _make_ct_slice("series-1", f"1.2.3.{index}", float(index), 10.0)
        ct_slice.KVP = "120"
        if position is not ...:
            ct_slice.PatientPosition = position
        slices.append(ct_slice)

    class ReaderWithFiles:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = slices

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", ReaderWithFiles)
    return CT.from_dicom(tmp_path)[0]


@pytest.mark.parametrize(
    ("positions", "carried"),
    [
        (["HFP", "HFP"], {"KVP": 120.0, "PatientPosition": "HFP"}),  # prone, not the HFS default
        (["FFS", "FFS"], {"KVP": 120.0, "PatientPosition": "FFS"}),
        (["HFS", "HFP"], {"KVP": 120.0}),  # slices disagree
        (["", ""], {"KVP": 120.0}),  # Type 2C tag present but empty
        ([..., ...], {"KVP": 120.0}),  # tag absent
    ],
)
def test_ct_carries_the_patient_position_from_dicom(monkeypatch, tmp_path, positions, carried):
    assert _load_ct_with_positions(monkeypatch, tmp_path, positions).source_attributes == carried


def test_patient_position_travels_through_the_nifti_header(tmp_path):
    from pyconvert.uid.nifti import read_object_info

    ct = _minimal_ct({"KVP": 100.0, "PatientPosition": "FFP"})
    ct.save_nifti(tmp_path, save_uids=True, save_original=True)
    nifti_file = tmp_path / "CT_1.2.3.ct.nii.gz"

    assert read_object_info(nifti_file) == {
        "Modality": "CT",
        "KVP": 100.0,
        "PatientPosition": "FFP",
    }
    assert CT.from_nifti(nifti_file).source_attributes == {"KVP": 100.0, "PatientPosition": "FFP"}


# --- Every slice is checked; the rescale is applied per slice -------------------------------


def _load_series(monkeypatch, tmp_path, slices) -> CT:
    class Reader:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = list(slices)

    monkeypatch.setattr("pyconvert.handlers.image.DataReader", Reader)
    (handler,) = CT.from_dicom(tmp_path)
    return handler


def _three_slices() -> list:
    return [_make_ct_slice("series-1", f"1.2.3.{z}", float(z), 100.0) for z in range(3)]


def test_ct_rescale_is_applied_with_each_slices_own_values(monkeypatch, tmp_path):
    """Stored 100 everywhere; slice 1 states slope 1 / intercept -1024, the others 2 / -1000.

    Applying the first slice's values to every slice would give -800 instead of -924 on slice 1.
    """
    slices = _three_slices()
    slices[1].RescaleSlope = 1.0
    slices[1].RescaleIntercept = -1024.0

    ct = _load_series(monkeypatch, tmp_path, slices)

    assert np.allclose(ct.image_array[:, :, 0], 2.0 * 100.0 - 1000.0)
    assert np.allclose(ct.image_array[:, :, 1], 100.0 - 1024.0)
    assert np.allclose(ct.image_array[:, :, 2], 2.0 * 100.0 - 1000.0)
    assert (ct.slope, ct.intercept) == (2.0, -1000.0)  # the first slice's, for the writer


@pytest.mark.parametrize("missing", ["RescaleSlope", "RescaleIntercept"])
def test_ct_slice_without_rescale_is_refused_also_when_it_is_not_the_first(
    monkeypatch, tmp_path, missing
):
    slices = _three_slices()
    delattr(slices[2], missing)

    with pytest.raises(
        ValueError, match=r"missing RescaleSlope/RescaleIntercept on slice\(s\) \[2\]"
    ):
        _load_series(monkeypatch, tmp_path, slices)


@pytest.mark.parametrize(
    ("attribute", "value", "named"),
    [
        ("ImagePositionPatient", [2.0, 0.0, 1.0], "in-plane position"),
        ("PixelSpacing", [1.0, 0.5], "PixelSpacing"),
        ("Columns", 3, "Columns"),
    ],
)
def test_ct_series_whose_later_slice_is_off_the_grid_is_refused(
    monkeypatch, tmp_path, attribute, value, named
):
    slices = _three_slices()
    setattr(slices[1], attribute, value)

    with pytest.raises(ValueError, match="Slice 1 in series series-1 differs from slice 0") as e:
        _load_series(monkeypatch, tmp_path, slices)
    assert named in str(e.value)


def test_ct_series_whose_later_slice_is_tilted_is_refused(monkeypatch, tmp_path):
    slices = _three_slices()
    slices[2].ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 0.98, -0.2]

    with pytest.raises(ValueError, match="Non-axial ImageOrientationPatient"):
        _load_series(monkeypatch, tmp_path, slices)


def test_phantom_ct_series_loads_with_one_rescale(dicom_filepath):
    """The phantom states one rescale on every slice, so per-slice rescale changes nothing."""
    import pydicom

    case_dir = dicom_filepath / "MrAlderson" / "Case1"
    headers = [
        pydicom.dcmread(p, stop_before_pixels=True) for p in sorted(case_dir.glob("CT*.dcm"))
    ]
    assert len({(float(h.RescaleSlope), float(h.RescaleIntercept)) for h in headers}) == 1

    (ct,) = CT.from_dicom(case_dir)

    assert (ct.slope, ct.intercept) == (
        float(headers[0].RescaleSlope),
        float(headers[0].RescaleIntercept),
    )


# --- .npy output keeps float32 precision -----------------------------------------------------

# Steps of float16 here: 1 HU at 1500, 2 HU at 3001, 16 HU at 20000. All are float32 values.
_HU_VALUES = np.array([[[1500.25, 3001.0], [-999.75, 20003.0]], [[0.5, -1024.0], [42.0, 1.0]]])


@pytest.mark.parametrize("save_original", [False, True])
def test_ct_save_npy_writes_float32_values_unrounded(tmp_path, save_original):
    """Values are written as float32: 3001 HU and 20003 HU are not rounded as in float16."""
    ct = CT()
    if save_original:
        ct.image_array = _HU_VALUES
    else:
        ct.grid_data = SimpleNamespace(data=_HU_VALUES)

    ct.save_npy(tmp_path, save_original=save_original)

    written = np.load(tmp_path / "CT.npy")
    assert written.dtype == np.float32
    assert np.array_equal(written, _HU_VALUES.astype(np.float32))
    assert float(np.float16(3001.0)) == 3000.0  # what float16 would have stored
