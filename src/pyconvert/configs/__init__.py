"""Default configuration files shipped with pyconvert.

* ``config_small.json`` / ``config_large.json``: output grid and plan options for
  :meth:`pyconvert.case.Case.preprocess_all` (``config_small.json`` is the default).
* ``dcm_roi_config.json``: ROI map for DICOM structure sets, onto TG-263 names.
* ``nifti_roi_config.json``: template for NIfTI data not written by pyconvert (file mapping).

:data:`CONFIG_DIR` is the folder holding them, so installed packages can locate them.
"""

from pathlib import Path

#: Folder holding the default configuration files.
CONFIG_DIR: Path = Path(__file__).resolve().parent
