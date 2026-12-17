import json

import pytest

from pyconvert.utils.roi_harmonizer import ROIConfigError, ROIConflictError, ROIHarmonizer


def test_harmonize_nifti_file_names_including_body(tmp_path):
    config = {
        "file_mapping": {
            "CT": "image.nii.gz",
        },
        "roi_definitions": [
            {
                "canonical_name": "PTV",
                "file_names": ["mask_PTVT_427.nii.gz"],
            },
            {
                "canonical_name": "Bladder",
                "file_names": ["mask_Bladder.nii.gz"],
            },
            {
                "canonical_name": "Body",
                "file_names": ["mask_BODY.nii.gz"],
            },
        ],
    }
    config_path = tmp_path / "roi_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    harmonizer = ROIHarmonizer(str(config_path))
    results = harmonizer.harmonize_list(
        [
            "mask_PTVT_427.nii.gz",
            "mask_Bladder.nii.gz",
            "mask_BODY.nii.gz",
        ]
    )

    by_original = {entry["original_name"]: entry for entry in results}
    assert by_original["mask_PTVT_427.nii.gz"]["harmonized_name"] == "PTV"
    assert by_original["mask_Bladder.nii.gz"]["harmonized_name"] == "Bladder"
    assert by_original["mask_BODY.nii.gz"]["harmonized_name"] == "Body"


def test_loads_file_mapping_from_json(tmp_path):
    config = {
        "file_mapping": {"CT": "image.nii.gz"},
        "roi_definitions": [],
    }
    config_path = tmp_path / "roi_config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    harmonizer = ROIHarmonizer(str(config_path))
    assert harmonizer.file_mapping == {"CT": "image.nii.gz"}


def test_missing_config_raises_roi_config_error():
    """A non-existent config path raises instead of being ignored."""
    with pytest.raises(ROIConfigError) as excinfo:
        ROIHarmonizer("/does/not/exist.json")

    # Original cause is chained (raise ... from e).
    assert isinstance(excinfo.value.__cause__, FileNotFoundError)
    # The offending path is named for traceability.
    assert "/does/not/exist.json" in str(excinfo.value)


def test_malformed_json_config_raises_roi_config_error(tmp_path):
    """A malformed config must raise, not fall back to an empty dictionary."""
    config_path = tmp_path / "roi_config.json"
    config_path.write_text("{ this is not valid json ", encoding="utf-8")

    with pytest.raises(ROIConfigError) as excinfo:
        ROIHarmonizer(str(config_path))

    assert isinstance(excinfo.value.__cause__, json.JSONDecodeError)
    assert str(config_path) in str(excinfo.value)


def test_roi_config_error_is_value_error():
    """ROIConfigError subclasses ValueError so existing callers still catch it."""
    assert issubclass(ROIConfigError, ValueError)


# --- Exact ROI map: a name is mapped only if the map lists it ------------------------------


def _harmonizer(tmp_path, definitions: list[dict]) -> ROIHarmonizer:
    config_path = tmp_path / "roi_map.json"
    config_path.write_text(json.dumps({"roi_definitions": definitions}), encoding="utf-8")
    return ROIHarmonizer(str(config_path))


_MAP = [
    {"canonical_name": "PTV", "synonyms": ["PTV_Prostata", "PTV_6000"]},
    {"canonical_name": "Bladder", "synonyms": ["Harnblase"]},
    {"canonical_name": "FemoralHead_L", "synonyms": []},
]


@pytest.mark.parametrize(
    ("raw_name", "canonical"),
    [
        ("PTV", "PTV"),  # the canonical name itself, without being listed as a synonym
        ("ptv", "PTV"),  # upper/lower case does not matter
        ("  PTV ", "PTV"),  # nor does surrounding whitespace (DICOM pads values)
        ("PTV_Prostata", "PTV"),
        ("ptv_PROSTATA", "PTV"),
        ("PTV_6000", "PTV"),
        ("Harnblase", "Bladder"),
        ("femoralhead_l", "FemoralHead_L"),
        ("Rectum", None),  # not in the map
        # Nothing else is normalised: another spelling is another name.
        ("PTV Prostata", None),
        ("PTV-Prostata", None),
        ("PTVProstata", None),
        ("PTV 6000", None),
        ("PTV6000", None),
        ("P.T.V", None),
        ("Femoral Head L", None),
    ],
)
def test_only_names_in_the_map_are_mapped(tmp_path, raw_name, canonical):
    result = _harmonizer(tmp_path, _MAP).harmonize_name(raw_name)

    assert result["harmonized_name"] == canonical
    assert result["status"] == ("EXACT_MATCH" if canonical else "NO_MATCH")
    assert "score" not in result


@pytest.mark.parametrize(
    "near_miss",
    ["Bladder1", "Bladder_new", "Blader", "PTV_Prostata_boost", "FemoralHead_R", "z_Bladder"],
)
def test_similar_names_are_not_mapped(tmp_path, near_miss):
    """Names that a similarity search would have accepted are left out: no guessing."""
    result = _harmonizer(tmp_path, _MAP).harmonize_name(near_miss)

    assert result == {"original_name": near_miss, "harmonized_name": None, "status": "NO_MATCH"}


def test_map_names_returns_the_mapping_and_what_is_left_out(tmp_path):
    mapping, unmapped = _harmonizer(tmp_path, _MAP).map_names(
        ["Harnblase", "Rectum", "PTV_Prostata", "Couch"]
    )

    assert mapping == {"Harnblase": "Bladder", "PTV_Prostata": "PTV"}
    assert unmapped == ["Rectum", "Couch"]


@pytest.mark.parametrize(
    "names",
    [
        ["PTV", "PTV_Prostata"],  # two different source ROIs for one canonical name
        ["Bladder", "bladder"],  # the same after normalisation
        ["PTV", "PTV"],  # one name occurring twice
    ],
)
def test_two_rois_for_one_canonical_name_raise(tmp_path, names):
    """Which ROI is meant is stated in the map, not decided by their order."""
    with pytest.raises(ROIConflictError, match="both map to"):
        _harmonizer(tmp_path, _MAP).map_names(names)


def test_a_map_listing_one_name_for_two_canonical_names_is_refused(tmp_path):
    definitions = [
        {"canonical_name": "PTV", "synonyms": ["Target"]},
        {"canonical_name": "CTV", "synonyms": ["target"]},
    ]

    with pytest.raises(ROIConfigError, match="listed for both 'PTV' and 'CTV'"):
        _harmonizer(tmp_path, definitions)
