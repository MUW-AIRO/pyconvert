import json

from pyconvert.constants import Modality, SourceFormat


def test_modality_string_identity_is_the_bare_value():
    # The codebase relies on a Modality serializing to its bare value ("CT"), never
    # "Modality.CT", for filenames, JSON plan fields, and string comparisons.
    assert Modality.CT == "CT"
    assert Modality.RTSTRUCT == "RTSTRUCT"
    assert Modality.CT.value == "CT"

    # Construction from the wire value round-trips to the member.
    assert Modality("CT") is Modality.CT

    # JSON serialization emits the bare value (str subclass), scalar and nested.
    assert json.dumps(Modality.CT) == '"CT"'
    assert json.dumps([Modality.CT, Modality.RTDOSE]) == '["CT", "RTDOSE"]'
    assert json.dumps({Modality.CT: 1}) == '{"CT": 1}'

    # Plain str()/format() yields the bare value (a str, Enum base would give "Modality.CT").
    assert str(Modality.CT) == "CT"
    assert f"{Modality.CT}" == "CT"
    assert "mask_" + Modality.CT == "mask_CT"


def test_modality_image_modalities_contains_expected_types():
    image_modalities = Modality.image_modalities()

    assert image_modalities == [Modality.CT, Modality.MR, Modality.RTIMAGE]


def test_modality_all_and_values_are_aligned():
    all_modalities = Modality.all()
    values = Modality.values()

    assert len(all_modalities) == len(values)
    assert [m.value for m in all_modalities] == values
    assert "RTDOSE" in values
    assert "RTPLAN" in values


def test_source_format_string_identity_and_construction():
    # SourceFormat is a StrEnum: members equal and serialize as their bare wire
    # value ("dicom"/"nifti"), and construction from that value round-trips to the
    # member, so comparisons such as source_format == "dicom" work.
    assert SourceFormat.DICOM == "dicom"
    assert SourceFormat.NIFTI == "nifti"
    assert SourceFormat.DICOM.value == "dicom"

    assert SourceFormat("dicom") is SourceFormat.DICOM
    assert SourceFormat("nifti") is SourceFormat.NIFTI

    assert str(SourceFormat.DICOM) == "dicom"
    assert json.dumps(SourceFormat.NIFTI) == '"nifti"'


def test_source_format_all_and_values_are_aligned():
    all_formats = SourceFormat.all()
    values = SourceFormat.values()

    assert len(all_formats) == len(values)
    assert [f.value for f in all_formats] == values
    assert values == ["dicom", "nifti"]
