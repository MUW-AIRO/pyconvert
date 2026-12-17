import logging
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyconvert.handlers.structure_set import Structure, StructureSet
from pyconvert.uid.set import UIDSet
from pyconvert.utils.geometry import compute_voxel_origin


def _write_roi_config(path: Path):
    path.write_text(
        """
{
  "roi_definitions": [
    {
      "canonical_name": "PTV",
      "synonyms": [],
      "file_names": ["mask_ptv.nii.gz"]
    },
    {
      "canonical_name": "Body",
      "synonyms": [],
      "file_names": ["mask_body.nii.gz"]
    }
  ]
}
""".strip()
    )


def _make_structure(name: str, mask: np.ndarray, number: int | None = None) -> Structure:
    structure = Structure()
    structure.name = name
    structure.number = number
    structure.mask = mask
    return structure


def test_structureset_from_nifti_harmonizes_and_overwrites_conflicting_references(
    monkeypatch, tmp_path
):
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    (mask_dir / "mask_ptv.nii.gz").write_text("x")
    (mask_dir / "mask_body.nii.gz").write_text("x")

    roi_cfg = tmp_path / "roi_config.json"
    _write_roi_config(roi_cfg)

    def _fake_structure_from_nifti(_path, roi_name, roi_type=None):
        s = _make_structure(roi_name, np.ones((2, 2, 2), dtype=np.uint8))
        s.roi_type = roi_type or "Undefined"
        s.source_format = "nifti"
        s._nifti_affine = np.eye(4, dtype=np.float64)
        return s

    uid_set = UIDSet(sop_instance_uid="9.9.9")

    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.Structure.from_nifti", _fake_structure_from_nifti
    )
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.read_uid_extension",
        lambda _p: (
            uid_set,
            {
                "ReferencedSeriesInstanceUID": "series-old",
                "ReferencedFrameOfReferenceUID": "for-old",
            },
        ),
    )

    referenced_image = SimpleNamespace(
        uid_set=UIDSet(series_instance_uid="series-new", frame_of_reference_uid="for-new")
    )

    with pytest.warns(UserWarning) as warning_records:
        ss = StructureSet.from_nifti(
            mask_dir=mask_dir,
            roi_config_path=roi_cfg,
            referenced_image=referenced_image,
        )

    assert len(warning_records) == 2
    # structures is keyed by ROI number; compare the ROI names on the values.
    assert sorted(s.name for s in ss.structures.values()) == ["Body", "PTV"]
    assert ss.uid_set.sop_instance_uid == "9.9.9"
    assert ss.referenced_uids["ReferencedSeriesInstanceUID"] == "series-new"
    assert ss.referenced_uids["ReferencedFrameOfReferenceUID"] == "for-new"


def _from_nifti_with_header_numbers(monkeypatch, tmp_path, header_numbers):
    """Build a StructureSet.from_nifti where each ROI's header number is stubbed.

    Args:
        header_numbers: {canonical_name: number|None} - the header-authoritative
            number Structure.from_nifti would have read (None = header-less).
    """
    mask_dir = tmp_path / "masks"
    mask_dir.mkdir()
    (mask_dir / "mask_ptv.nii.gz").write_text("x")
    (mask_dir / "mask_body.nii.gz").write_text("x")

    roi_cfg = tmp_path / "roi_config.json"
    _write_roi_config(roi_cfg)

    def _fake_structure_from_nifti(_path, roi_name, roi_type=None):
        s = _make_structure(
            roi_name, np.ones((2, 2, 2), dtype=np.uint8), number=header_numbers.get(roi_name)
        )
        s.roi_type = roi_type or "Undefined"
        s.source_format = "nifti"
        s._nifti_affine = np.eye(4, dtype=np.float64)
        return s

    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.Structure.from_nifti", _fake_structure_from_nifti
    )
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.read_uid_extension",
        lambda _p: (UIDSet(sop_instance_uid="9.9.9"), {}),
    )
    return StructureSet.from_nifti(mask_dir=mask_dir, roi_config_path=roi_cfg)


def test_from_nifti_header_number_kept_and_mint_avoids_it(monkeypatch, tmp_path):
    """A header number is authoritative; a header-less ROI is minted without colliding."""
    ss = _from_nifti_with_header_numbers(monkeypatch, tmp_path, {"PTV": 1})

    assert ss.get_struct("PTV").number == 1  # header-authoritative, kept
    assert ss.get_struct("Body").number == 2  # minted, avoids the header's 1
    assert set(ss.structures) == {1, 2}


def test_from_nifti_headerless_mint_is_deterministic_filename_sorted(monkeypatch, tmp_path):
    """All header-less -> minted 1..N in filename-sorted order (mask_body < mask_ptv)."""
    ss = _from_nifti_with_header_numbers(monkeypatch, tmp_path, {})

    assert ss.get_struct("Body").number == 1
    assert ss.get_struct("PTV").number == 2


def test_structureset_preprocess_delegates_to_all_structures():
    calls = []

    class _FakeStructure:
        def preprocess(self, **kwargs):
            calls.append(kwargs)

    ss = StructureSet()
    ss.structures = {1: _FakeStructure(), 2: _FakeStructure()}

    isocenter = np.array([5.0, 6.0, 7.0], dtype=np.float64)
    output_volume_size = np.array([4, 4, 4], dtype=np.int64)
    output_voxel_size = np.array([2.0, 2.0, 2.0], dtype=np.float64)

    ss.preprocess(
        isocenter=isocenter,
        output_volume_size=output_volume_size,
        output_voxel_size=output_voxel_size,
    )

    assert len(calls) == 2
    assert np.array_equal(
        ss.output_voxel_origin,
        compute_voxel_origin(isocenter, output_volume_size, output_voxel_size),
    )


def test_structure_compute_com_relative_and_absolute():
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[1, 2, 3] = 1
    mask[3, 0, 1] = 1

    structure = _make_structure("PTV", mask)

    com_rel, com_abs = structure.compute_com(
        voxel_size=np.array([2.0, 3.0, 4.0], dtype=np.float64),
        voxel_origin=np.array([10.0, 20.0, 30.0], dtype=np.float64),
    )

    assert np.array_equal(com_rel, np.array([2, 1, 2]))
    assert np.array_equal(com_abs, np.array([14.0, 23.0, 38.0]))


def test_structure_save_with_uid_suffix(monkeypatch, tmp_path):
    structure = _make_structure("PTV", np.ones((2, 2, 2), dtype=np.uint8))
    structure.grid_data = SimpleNamespace(data=np.ones((2, 2, 2), dtype=np.float32))
    structure.output_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    structure.output_voxel_origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    uid_set = UIDSet(sop_instance_uid="1.2.3")

    saved_paths = []
    uid_calls = {"count": 0}
    roi_meta_calls = {"count": 0}

    def _fake_nib_save(_img, path):
        saved_paths.append(Path(path))

    def _fake_write_uid_extension(path, _uid_set, _nifti_img, _referenced_uids, object_info=None):
        uid_calls["count"] += 1
        assert Path(path).name == "mask_PTV_1.2.3.nii.gz"
        assert object_info == {"Modality": "RTSTRUCT"}

    def _fake_write_roi_meta_extension(path, number, name, _nifti_img, roi_type=None):
        roi_meta_calls["count"] += 1
        assert Path(path).name == "mask_PTV_1.2.3.nii.gz"
        assert name == "PTV"

    monkeypatch.setattr("pyconvert.handlers.structure_set.nib.save", _fake_nib_save)
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.write_uid_extension", _fake_write_uid_extension
    )
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.write_roi_meta_extension", _fake_write_roi_meta_extension
    )

    structure.save_npy(tmp_path / "npy", save_uids=True, uid_set=uid_set)
    structure.save_nifti(tmp_path / "nifti", save_uids=True, uid_set=uid_set, referenced_uids={})

    assert (tmp_path / "npy" / "mask_PTV_1.2.3.npy").exists()
    assert len(saved_paths) == 1
    assert saved_paths[0].name == "mask_PTV_1.2.3.nii.gz"
    assert uid_calls["count"] == 1
    assert roi_meta_calls["count"] == 1


def test_structure_save_requires_uidset_for_uid_suffix(tmp_path):
    structure = _make_structure("Body", np.zeros((2, 2, 2), dtype=np.uint8))
    structure.grid_data = SimpleNamespace(data=np.zeros((2, 2, 2), dtype=np.float32))
    structure.output_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    structure.output_voxel_origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match="UIDSet must be provided"):
        structure.save_npy(tmp_path, save_uids=True, uid_set=None)

    with pytest.raises(ValueError, match="UIDSet must be provided"):
        structure.save_nifti(tmp_path, save_uids=True, uid_set=None, referenced_uids={})


def test_structureset_from_dicom_returns_empty_when_no_files(monkeypatch, tmp_path):
    class ReaderEmpty:
        def __init__(self, _path, DICOM_module):
            self.dcm_files = []
            self.dcm_paths = []

    monkeypatch.setattr("pyconvert.handlers.structure_set.DataReader", ReaderEmpty)

    handlers = StructureSet.from_dicom(tmp_path)

    assert handlers == []


def test_structureset_load_structures_parallel_raises_on_error(monkeypatch):
    ss = StructureSet()
    ss.roi_name_map = {"PTV": "PTV", "Body": "Body"}
    ss.roi_number_map = {1: "PTV", 2: "Body"}

    class _RTStruct:
        def get_roi_mask_by_name(self, name):
            if name == "Body":
                raise RuntimeError("boom")
            return np.ones((2, 2, 2), dtype=np.uint8)

    ss.rtstruct = _RTStruct()

    with pytest.raises(RuntimeError, match="Failed to load structure"):
        ss._load_structures()


def test_structureset_load_masks_stacks_in_order():
    ss = StructureSet()
    ss.structures = {
        1: _make_structure("PTV", np.ones((2, 2, 2), dtype=np.uint8), number=1),
        2: _make_structure("Body", np.zeros((2, 2, 2), dtype=np.uint8), number=2),
    }

    stacked = ss.load_masks()

    assert stacked.shape == (2, 2, 2, 2)
    assert np.array_equal(stacked[0], np.ones((2, 2, 2), dtype=np.uint8))


def test_structureset_get_com_raises_for_missing_roi():
    ss = StructureSet()
    ss.structures = {}

    with pytest.raises(KeyError, match="No structure named 'PTV'"):
        ss.get_com("PTV")


def test_get_struct_returns_unique_match_by_name():
    ss = StructureSet()
    ptv = _make_structure("PTV", np.ones((2, 2, 2), dtype=np.uint8), number=7)
    body = _make_structure("Body", np.zeros((2, 2, 2), dtype=np.uint8), number=3)
    ss.structures = {7: ptv, 3: body}

    assert ss.get_struct("PTV") is ptv
    assert ss.get_struct("Body") is body


def test_get_struct_raises_on_missing_name():
    ss = StructureSet()
    ss.structures = {1: _make_structure("Body", np.zeros((2, 2, 2), dtype=np.uint8), number=1)}

    with pytest.raises(KeyError, match="No structure named 'PTV'"):
        ss.get_struct("PTV")


def test_get_struct_raises_on_ambiguous_name():
    """A name shared by two ROI numbers is ambiguous and must not silent-first-match."""
    ss = StructureSet()
    ss.structures = {
        1: _make_structure("PTV", np.ones((2, 2, 2), dtype=np.uint8), number=1),
        2: _make_structure("PTV", np.ones((2, 2, 2), dtype=np.uint8), number=2),
    }

    with pytest.raises(ValueError, match="ambiguous"):
        ss.get_struct("PTV")


def test_number_ordered_rois_keeps_duplicate_names_by_distinct_number():
    """Number-keyed ingest retains two same-named ROIs under distinct numbers.

    A name-keyed map would collapse them and silently drop one ROINumber; keying
    by ROINumber (the unique identity) keeps both.
    """
    ss = StructureSet()
    ss.roi_number_map = {1: "PTV", 2: "PTV"}
    ss.roi_name_map = {"PTV": "PTV"}

    triples = ss._number_ordered_rois()

    assert [(number, canonical) for number, _orig, canonical in triples] == [
        (1, "PTV"),
        (2, "PTV"),
    ]


def test_number_ordered_rois_skips_unharmonized_roi():
    """An ROI whose name did not survive harmonization is skipped (not loaded)."""
    ss = StructureSet()
    ss.roi_number_map = {1: "PTV", 2: "UnknownJunk"}
    ss.roi_name_map = {"PTV": "PTV"}  # UnknownJunk was dropped by the harmonizer

    triples = ss._number_ordered_rois()

    assert triples == [(1, "PTV", "PTV")]


def test_structure_compute_com_empty_mask_returns_none():
    structure = _make_structure("PTV", np.zeros((2, 2, 2), dtype=np.uint8))

    com_rel, com_abs = structure.compute_com()

    assert np.array_equal(com_rel, np.array([0, 0, 0]))
    assert com_abs is None


def test_structure_from_nifti_loads_geometry(monkeypatch, tmp_path):
    affine = np.array(
        [[1.0, 0.0, 0.0, 10.0], [0.0, 2.0, 0.0, 20.0], [0.0, 0.0, 3.0, 30.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    data = np.ones((2, 3, 4), dtype=np.uint8)
    fake_img = SimpleNamespace(affine=affine, dataobj=data)

    monkeypatch.setattr("pyconvert.handlers.structure_set.nib.load", lambda _p: fake_img)
    # from_nifti reads the ROI-meta header; the fake image has no real file, so stub
    # the reader to "no header" (number is minted by StructureSet.from_nifti).
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.read_roi_meta_extension", lambda _p: (None, None)
    )

    structure = Structure.from_nifti(tmp_path / "mask.nii.gz", "PTV")

    assert structure.input_volume_size.tolist() == [2, 3, 4]
    assert np.array_equal(structure.input_voxel_size, np.array([1.0, 2.0, 3.0]))
    assert len(structure.image_positions) == 4
    assert structure.number is None  # header-less: minting is deferred to StructureSet


def test_structure_resample_to_reference_uses_nearest():
    structure = _make_structure("PTV", np.zeros((2, 2, 2), dtype=np.uint8))
    structure.mask[0, 0, 0] = 1
    structure.input_voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    structure.image_positions = [np.array([0.0, 0.0, 0.0], dtype=np.float64)]

    reference = SimpleNamespace(
        input_volume_size=np.array([3, 3, 3]),
        input_voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float64),
        image_positions=[np.array([0.0, 0.0, 0.0], dtype=np.float64)],
    )

    structure.resample_to_reference(reference)

    assert structure.grid_data.data.shape == (3, 3, 3)
    assert structure.grid_data.data.max() == 1


def test_structureset_save_npy_and_nifti_delegate(monkeypatch, tmp_path):
    ss = StructureSet()
    ss.uid_set = UIDSet(sop_instance_uid="1.2.3")
    ss.referenced_uids = {}
    ss.structures = {
        1: _make_structure("PTV", np.ones((2, 2, 2), dtype=np.uint8), number=1),
        2: _make_structure("Body", np.zeros((2, 2, 2), dtype=np.uint8), number=2),
    }

    calls = {"npy": 0, "nifti": 0}

    def _fake_save_npy(self, save_path, save_uids=False, uid_set=None, save_original=False):
        calls["npy"] += 1

    def _fake_save_nifti(
        self, save_path, save_uids=False, uid_set=None, referenced_uids=None, save_original=False
    ):
        calls["nifti"] += 1

    monkeypatch.setattr(Structure, "save_npy", _fake_save_npy)
    monkeypatch.setattr(Structure, "save_nifti", _fake_save_nifti)

    ss.save_npy(tmp_path, save_uids=True)
    ss.save_nifti(tmp_path, save_uids=True)

    assert calls["npy"] == 2
    assert calls["nifti"] == 2


def test_structureset_set_geometry_rejects_non_axial_series(monkeypatch, tmp_path):
    ss = StructureSet()
    ss.referenced_uids = {"ReferencedSeriesInstanceUID": "series-1"}

    tilted_orientation = [1.0, 0.0, 0.0, 0.0, 0.9659258262890683, 0.25881904510252074]
    slices = {
        "a.dcm": SimpleNamespace(
            SeriesInstanceUID="series-1",
            SliceLocation=0.0,
            ImagePositionPatient=[0.0, 0.0, 0.0],
            ImageOrientationPatient=tilted_orientation,
            PixelSpacing=[1.0, 1.0],
            Rows=2,
            Columns=2,
        ),
        "b.dcm": SimpleNamespace(
            SeriesInstanceUID="series-1",
            SliceLocation=1.0,
            ImagePositionPatient=[0.0, 0.0, 1.0],
            ImageOrientationPatient=tilted_orientation,
            PixelSpacing=[1.0, 1.0],
            Rows=2,
            Columns=2,
        ),
    }

    monkeypatch.setattr(os, "listdir", lambda _path: list(slices.keys()))
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.dcmread",
        lambda path: slices[os.path.basename(path)],
    )

    with pytest.raises(ValueError, match="Non-axial ImageOrientationPatient"):
        ss.set_geometry_from_image_series(tmp_path)


def test_structureset_set_geometry_rejects_series_with_missing_slice(monkeypatch, tmp_path):
    ss = StructureSet()
    ss.referenced_uids = {"ReferencedSeriesInstanceUID": "series-1"}

    # Referenced series at 0, 1, 2, 4 mm: the 3 mm slice is missing.
    slices = {
        f"{name}.dcm": SimpleNamespace(
            SeriesInstanceUID="series-1",
            SliceLocation=z,
            ImagePositionPatient=[0.0, 0.0, z],
            ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            PixelSpacing=[1.0, 1.0],
            Rows=2,
            Columns=2,
        )
        for name, z in (("a", 0.0), ("b", 1.0), ("c", 2.0), ("d", 4.0))
    }

    monkeypatch.setattr(os, "listdir", lambda _path: list(slices.keys()))
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.dcmread",
        lambda path: slices[os.path.basename(path)],
    )

    with pytest.raises(ValueError, match="Non-uniform slice spacing"):
        ss.set_geometry_from_image_series(tmp_path)


def test_structureset_set_geometry_maps_pixel_spacing_row_col_to_y_x(monkeypatch, tmp_path):
    ss = StructureSet()
    ss.referenced_uids = {"ReferencedSeriesInstanceUID": "series-1"}

    # PixelSpacing = (row spacing, column spacing): pixels 2 mm tall (y) and 3 mm wide (x).
    slices = {
        f"{name}.dcm": SimpleNamespace(
            SeriesInstanceUID="series-1",
            SliceLocation=z,
            ImagePositionPatient=[0.0, 0.0, z],
            ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            PixelSpacing=[2.0, 3.0],
            Rows=4,
            Columns=5,
        )
        for name, z in (("a", 0.0), ("b", 1.0), ("c", 2.0))
    }

    monkeypatch.setattr(os, "listdir", lambda _path: list(slices.keys()))
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.dcmread",
        lambda path: slices[os.path.basename(path)],
    )

    ss.set_geometry_from_image_series(tmp_path)

    assert ss.input_voxel_size.tolist() == [3.0, 2.0, 1.0]
    assert ss.input_volume_size.tolist() == [5, 4, 3]


class _MalformedSeq:
    """A truthy, sized sequence-like object that raises when indexed.

    Models a present-but-malformed nested referenced sequence: the length check
    passes but element access fails, exercising the narrowed except.
    """

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index):
        raise IndexError("malformed nested referenced sequence")


def test_extract_referenced_uids_wellformed_nested():
    """A well-formed RTSTRUCT extracts the FrameOfReference and nested series UID."""
    ss = StructureSet()
    dcm = SimpleNamespace(
        ReferencedFrameOfReferenceSequence=[
            SimpleNamespace(
                FrameOfReferenceUID="1.2.for",
                RTReferencedStudySequence=[
                    SimpleNamespace(
                        RTReferencedSeriesSequence=[SimpleNamespace(SeriesInstanceUID="1.2.series")]
                    )
                ],
            )
        ]
    )

    ss._extract_referenced_uids(dcm)

    assert ss.referenced_uids["ReferencedFrameOfReferenceUID"] == "1.2.for"
    assert ss.referenced_uids["ReferencedSeriesInstanceUID"] == "1.2.series"


def test_extract_referenced_uids_malformed_nested_debug_logs(caplog):
    """A present-but-malformed nested study sequence debug-logs, does not crash."""
    ss = StructureSet()
    dcm = SimpleNamespace(
        ReferencedFrameOfReferenceSequence=[
            SimpleNamespace(
                FrameOfReferenceUID="1.2.for",
                RTReferencedStudySequence=_MalformedSeq(),
            )
        ]
    )

    with caplog.at_level(logging.DEBUG, logger="pyconvert.handlers.structure_set"):
        ss._extract_referenced_uids(dcm)

    # The outer FrameOfReferenceUID was read before the nested failure; the
    # series UID (past the malformed sequence) is dropped, not crashed.
    assert ss.referenced_uids["ReferencedFrameOfReferenceUID"] == "1.2.for"
    assert "ReferencedSeriesInstanceUID" not in ss.referenced_uids
    assert any(
        record.levelno == logging.DEBUG
        and "ReferencedFrameOfReferenceSequence" in record.getMessage()
        for record in caplog.records
    )


def test_extract_referenced_uids_absent_sequence_is_silent(caplog):
    """An absent ReferencedFrameOfReferenceSequence logs nothing and sets nothing."""
    ss = StructureSet()
    dcm = SimpleNamespace()  # no ReferencedFrameOfReferenceSequence

    with caplog.at_level(logging.DEBUG, logger="pyconvert.handlers.structure_set"):
        ss._extract_referenced_uids(dcm)

    assert ss.referenced_uids == {}
    assert caplog.records == []


def test_structureset_set_geometry_rejects_series_with_a_slice_off_the_grid(monkeypatch, tmp_path):
    """Every slice is checked, not only the first; slice 1 is shifted 2 mm in y."""
    ss = StructureSet()
    ss.referenced_uids = {"ReferencedSeriesInstanceUID": "series-1"}
    slices = {
        f"{index}.dcm": SimpleNamespace(
            SeriesInstanceUID="series-1",
            SliceLocation=float(index),
            ImagePositionPatient=[0.0, 2.0 if index == 1 else 0.0, float(index)],
            ImageOrientationPatient=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            PixelSpacing=[1.0, 1.0],
            Rows=2,
            Columns=2,
        )
        for index in range(3)
    }
    monkeypatch.setattr(os, "listdir", lambda _path: list(slices.keys()))
    monkeypatch.setattr(
        "pyconvert.handlers.structure_set.dcmread",
        lambda path: slices[os.path.basename(path)],
    )

    with pytest.raises(
        ValueError, match="Slice 1 in referenced series series-1 differs from slice 0"
    ) as e:
        ss.set_geometry_from_image_series(tmp_path)
    assert "in-plane position" in str(e.value)
