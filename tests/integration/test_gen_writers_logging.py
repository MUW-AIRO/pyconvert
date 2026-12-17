"""The gen_* writers report progress through their module loggers.

Callers can then route or silence the messages; a bare ``print`` would not show up in
``caplog``.
"""

import logging

from pyconvert.constants import Modality
from pyconvert.writers.gen_struct import create_rtstruct_from_structures


def test_gen_struct_uses_module_logger(
    reverse_preprocessed_case, reverse_written_case_dirs, tmp_path, caplog
):
    """gen_struct routes its ROI/save progress through pyconvert.writers.gen_struct."""
    structure_set = reverse_preprocessed_case.get_handler(Modality.RTSTRUCT)
    ct_dir = reverse_written_case_dirs["reuse"]
    out_path = tmp_path / "logging_probe_rtstruct.dcm"

    with caplog.at_level(logging.INFO, logger="pyconvert.writers.gen_struct"):
        create_rtstruct_from_structures(structure_set, str(ct_dir), str(out_path))

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "pyconvert.writers.gen_struct"
    ]
    assert any("Added ROI" in m for m in messages), (
        "gen_struct did not log ROI additions via its module logger"
    )
    assert any("RTSTRUCT file saved" in m for m in messages), (
        "gen_struct did not log the RTSTRUCT save via its module logger"
    )
