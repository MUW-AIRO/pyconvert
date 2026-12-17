"""
Configuration loader for preprocessing parameters.

This module provides utility functions to load and access configuration parameters from a JSON file
used in the preprocessing pipeline. The configuration typically includes parameters such as the
number of control points, leaves, and other relevant settings for DICOM RT data processing.

Functions:
    load_config() -> dict:
        Reads the configuration from a JSON file and returns it as a dictionary.

Typical usage example::

    config = load_config()
    num_leaves = config.get("num_leaves")
"""

import json
from pathlib import Path

from pyconvert.configs import CONFIG_DIR

__all__ = ["load_config"]


def load_config(config_path: Path | None = None) -> dict:
    """
    Reads the configuration from a JSON file.

    Args:
        config_path (Path, optional): Path to the configuration JSON file. If None, defaults to
            'config_small.json' in :mod:`pyconvert.configs`.

    Returns: dict: Dictionary containing configuration parameters (number of control points, leaves,
    etc.).
    """
    if config_path is None:
        config_path = CONFIG_DIR / "config_small.json"

    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    return config
