from pathlib import Path
from unittest.mock import MagicMock

import pytest

from pyconvert.patient import Patient


class TestPatient:
    def test_add_case_and_lookup(self):
        patient = Patient(patient_id="P001")

        case = MagicMock()
        case.case_id = "CaseA"

        patient.add_case(case)

        assert patient.num_cases == 1
        assert patient.case_ids == ["CaseA"]
        assert patient.get_case("CaseA") is case
        assert case.patient_id == "P001"

    def test_add_case_duplicate_raises(self):
        patient = Patient(patient_id="P001")

        case = MagicMock()
        case.case_id = "CaseA"

        patient.add_case(case)
        with pytest.raises(ValueError, match="already exists"):
            patient.add_case(case)

    def test_getitem_missing_case_raises(self):
        patient = Patient(patient_id="P001")
        with pytest.raises(KeyError, match="not found"):
            _ = patient["missing"]

    def test_preprocess_all_forwards_arguments(self):
        patient = Patient(patient_id="P001")

        case_a = MagicMock()
        case_a.case_id = "A"
        case_b = MagicMock()
        case_b.case_id = "B"

        patient.add_case(case_a)
        patient.add_case(case_b)

        cfg = Path("config.json")
        patient.preprocess_all(config_path=cfg, isocenter="plan")

        case_a.preprocess_all.assert_called_once_with(config_path=cfg, isocenter="plan")
        case_b.preprocess_all.assert_called_once_with(config_path=cfg, isocenter="plan")

    def test_save_all_routes_into_case_subfolders(self, tmp_path):
        patient = Patient(patient_id="P001")

        case = MagicMock()
        case.case_id = "CaseA"
        patient.add_case(case)

        patient.save_all_npy(tmp_path)
        case.save_all_npy.assert_called_once_with(tmp_path / "CaseA")

        patient.save_all_nifti(tmp_path, save_uids=False)
        case.save_all_nifti.assert_called_once_with(tmp_path / "CaseA", save_uids=False)
