from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pyconvert.handlers.data_reader import DataReader


def test_get_files_returns_directory_children(tmp_path, monkeypatch):
    monkeypatch.setattr(DataReader, "read_files", lambda self: None)

    (tmp_path / "a.dcm").write_text("x", encoding="utf-8")
    (tmp_path / "b.dcm").write_text("x", encoding="utf-8")

    reader = DataReader(patient_path=tmp_path, DICOM_module="CT Image Storage")
    files = {p.name for p in reader.get_files()}

    assert files == {"a.dcm", "b.dcm"}


def test_read_files_collects_only_matching_module(tmp_path, monkeypatch):
    paths = [tmp_path / "ct1.dcm", tmp_path / "dose1.dcm", tmp_path / "ct2.dcm"]
    for p in paths:
        p.write_text("x", encoding="utf-8")

    modules = {
        "ct1.dcm": "CT Image Storage",
        "dose1.dcm": "RT Dose Storage",
        "ct2.dcm": "CT Image Storage",
    }

    monkeypatch.setattr(DataReader, "read_dicom", lambda self, path: modules[path.name])
    monkeypatch.setattr(DataReader, "check_module", lambda self, ds, module: ds == module)

    reader = DataReader(patient_path=tmp_path, DICOM_module="CT Image Storage")

    assert len(reader.dcm_files) == 2
    assert len(reader.dcm_paths) == 2
    assert {p.name for p in reader.dcm_paths} == {"ct1.dcm", "ct2.dcm"}


def test_check_module_true_and_false(monkeypatch):
    monkeypatch.setattr(DataReader, "read_files", lambda self: None)

    reader = DataReader(patient_path=Path("."), DICOM_module="CT Image Storage")

    ds = MagicMock()
    tag_obj = MagicMock()
    tag_obj.repval = "CT Image Storage"
    ds.__getitem__.return_value = tag_obj

    assert reader.check_module(ds, "CT Image Storage") is True
    assert reader.check_module(ds, "RT Dose Storage") is False


def test_check_module_handles_missing_tag(monkeypatch):
    monkeypatch.setattr(DataReader, "read_files", lambda self: None)

    reader = DataReader(patient_path=Path("."), DICOM_module="CT Image Storage")

    ds = MagicMock()
    ds.__getitem__.side_effect = KeyError("missing")

    assert reader.check_module(ds, "CT Image Storage") is False


def test_datareader_repr_includes_module_and_count(monkeypatch, tmp_path):
    monkeypatch.setattr(DataReader, "read_files", lambda self: None)
    reader = DataReader(patient_path=tmp_path, DICOM_module="RT Dose Storage")
    reader.dcm_files = [object(), object()]

    text = repr(reader)

    assert "RT Dose Storage" in text
    assert "2 files" in text


def test_read_files_propagates_read_errors(tmp_path, monkeypatch):
    (tmp_path / "bad.dcm").write_text("x", encoding="utf-8")

    monkeypatch.setattr(
        DataReader, "read_dicom", lambda self, path: (_ for _ in ()).throw(ValueError("bad"))
    )

    with pytest.raises(ValueError, match="bad"):
        DataReader(patient_path=tmp_path, DICOM_module="CT Image Storage")
