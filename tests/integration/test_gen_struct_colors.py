"""ROI display colours in the reverse RTSTRUCT writer (``writers.gen_struct``).

A display colour is optional in an ROI config (the NIfTI-style configs carry none).
Configured colours are written as given; without them the writer still produces a complete
RTSTRUCT whose ROIs get a deterministic name-derived colour.
"""

import json

import pydicom

from pyconvert.constants import Modality
from pyconvert.writers.gen_struct import _generate_random_color, create_rtstruct_from_structures


def _written_colors_by_name(rtstruct_path) -> dict[str, list[int]]:
    """Read ``ROIName -> ROIDisplayColor`` from a written RTSTRUCT."""
    ds = pydicom.dcmread(rtstruct_path)
    names = {int(roi.ROINumber): str(roi.ROIName) for roi in ds.StructureSetROISequence}
    return {
        names[int(contour.ReferencedROINumber)]: [int(v) for v in contour.ROIDisplayColor]
        for contour in ds.ROIContourSequence
    }


def test_gen_struct_writes_the_configured_colors(
    reverse_preprocessed_case, reverse_written_case_dirs, roi_config_path, tmp_path
):
    structure_set = reverse_preprocessed_case.get_handler(Modality.RTSTRUCT)
    out_path = tmp_path / "with_colors.dcm"

    create_rtstruct_from_structures(
        structure_set, str(reverse_written_case_dirs["reuse"]), str(out_path)
    )

    configured = {
        roi["canonical_name"]: roi["color"]
        for roi in json.loads(roi_config_path.read_text(encoding="utf-8"))["roi_definitions"]
    }
    written = _written_colors_by_name(out_path)
    assert set(written) == {s.name for s in structure_set.structures.values()}
    for name, color in written.items():
        assert color == configured[name]


def test_gen_struct_writes_all_rois_when_the_config_has_no_colors(
    reverse_preprocessed_case, reverse_written_case_dirs, roi_config_path, tmp_path, monkeypatch
):
    structure_set = reverse_preprocessed_case.get_handler(Modality.RTSTRUCT)
    config = json.loads(roi_config_path.read_text(encoding="utf-8"))
    for roi in config["roi_definitions"]:
        del roi["color"]
    colorless_config = tmp_path / "roi_config_without_colors.json"
    colorless_config.write_text(json.dumps(config), encoding="utf-8")
    # The case is a shared session fixture: point it at the colourless config for this test only.
    monkeypatch.setattr(structure_set, "roi_config_path", colorless_config)
    out_path = tmp_path / "without_colors.dcm"

    create_rtstruct_from_structures(
        structure_set, str(reverse_written_case_dirs["reuse"]), str(out_path)
    )

    written = _written_colors_by_name(out_path)
    assert set(written) == {s.name for s in structure_set.structures.values()}
    for name, color in written.items():
        assert color == _generate_random_color(name)
