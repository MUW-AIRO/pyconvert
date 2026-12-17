"""ROI name harmonisation against an explicit ROI map.

Loads a JSON ROI map and maps raw ROI names (from a DICOM RTSTRUCT or from NIfTI mask
filenames) onto canonical names. A raw name is mapped only when it equals the canonical name
or one of the names the map lists for it (``synonyms`` / ``file_names``), ignoring upper/lower
case and surrounding whitespace only. There is no similarity matching and no further
normalisation: a name that is not in the map is not mapped, and what is left out is reported
to the caller.

Two things raise an error:

* a missing, malformed or self-contradicting map (:class:`ROIConfigError`);
* two source ROIs of one structure set that map to the same canonical name
  (:class:`ROIConflictError`) - the map has to say which one is meant.
"""

import json
from typing import Any


class ROIConfigError(ValueError):
    """Raised when the ROI map cannot be loaded or parsed, or contradicts itself.

    Subclasses :class:`ValueError` so callers that catch ``ValueError`` still
    catch it.
    """


class ROIConflictError(ValueError):
    """Raised when two source ROIs of one structure set map to the same canonical name."""


class ROIHarmonizer:
    """Map ROI names onto canonical names by exact lookup in an ROI map."""

    def __init__(self, dictionary_path: str):
        """Load the ROI map.

        Args:
            dictionary_path: Path to the ROI map JSON (``roi_definitions`` entries with
                ``canonical_name`` and ``synonyms`` and/or ``file_names``).

        Raises:
            ROIConfigError: If the map cannot be loaded, or lists one name for two different
                canonical names.
        """
        self.dictionary: list = []
        self.file_mapping: dict = {}
        self._dictionary_path = str(dictionary_path)
        self._load_dictionary(dictionary_path)
        self._name_map = self._build_name_map()

    def _load_dictionary(self, path: str) -> None:
        """Load the ROI harmonisation dictionary from a JSON config file.

        Args:
            path: Path to the ROI harmonisation config JSON.

        Raises:
            ROIConfigError: If the config cannot be opened or parsed. The
                original exception is chained (``from e``).
        """
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            self.dictionary = data.get("roi_definitions", [])
            self.file_mapping = data.get("file_mapping", {}) if isinstance(data, dict) else {}
        except (FileNotFoundError, json.JSONDecodeError, TypeError) as e:
            raise ROIConfigError(
                f"Failed to load or parse ROI harmonisation config at {path}: {e}"
            ) from e

    def _entry_aliases(self, entry: dict[str, Any]) -> list[str]:
        """Return the names an entry lists for its canonical name (synonyms and file names)."""
        aliases = []
        aliases.extend(entry.get("synonyms", []))
        aliases.extend(entry.get("file_names", []))
        return [alias for alias in aliases if isinstance(alias, str) and alias]

    def _build_name_map(self) -> dict[str, str]:
        """Build the lookup of normalised name -> canonical name.

        Every canonical name maps to itself, and every listed name to its canonical name.

        Returns:
            dict[str, str]: Normalised name (see :func:`preprocess_roi_name`) -> canonical name.

        Raises:
            ROIConfigError: If one normalised name is listed for two different canonical
                names; the map would then decide by entry order.
        """
        name_map: dict[str, str] = {}
        for entry in self.dictionary:
            canonical_name = entry["canonical_name"]
            for name in [canonical_name, *self._entry_aliases(entry)]:
                processed = preprocess_roi_name(name)
                if not processed:
                    continue
                known = name_map.setdefault(processed, canonical_name)
                if known != canonical_name:
                    raise ROIConfigError(
                        f"ROI map {self._dictionary_path}: the name {name!r} is listed for both "
                        f"{known!r} and {canonical_name!r}."
                    )
        return name_map

    def harmonize_name(self, raw_name: str | None) -> dict[str, Any]:
        """Look one ROI name up in the map.

        Args:
            raw_name: The ROI name (or mask file name) as found in the data.

        Returns:
            dict: ``{"original_name", "harmonized_name", "status"}`` with status
            ``EXACT_MATCH`` (``harmonized_name`` is the canonical name), ``NO_MATCH`` or
            ``INVALID_INPUT`` (``harmonized_name`` is None).
        """
        if not raw_name or not isinstance(raw_name, str):
            return {"original_name": raw_name, "harmonized_name": None, "status": "INVALID_INPUT"}
        canonical_name = self._name_map.get(preprocess_roi_name(raw_name))
        return {
            "original_name": raw_name,
            "harmonized_name": canonical_name,
            "status": "EXACT_MATCH" if canonical_name else "NO_MATCH",
        }

    def harmonize_list(self, roi_inputs: list[Any]) -> list[dict[str, Any]]:
        """Look several ROI names up (``str`` items, or dicts with a ``name`` key)."""
        return [
            self.harmonize_name(item.get("name"))
            if isinstance(item, dict)
            else self.harmonize_name(str(item))
            for item in roi_inputs
        ]

    def map_names(self, names: list[str]) -> tuple[dict[str, str], list[str]]:
        """Map the ROI names of one structure set onto canonical names.

        Args:
            names: The ROI names (or mask file names) of one structure set, one entry per ROI.

        Returns:
            tuple: ``(mapping, unmapped)`` - original name -> canonical name for the names in
            the map, and the names that are not in the map (left out), in input order.

        Raises:
            ROIConflictError: If two of the given ROIs map to the same canonical name
                (including the same name occurring twice).
        """
        mapping: dict[str, str] = {}
        unmapped: list[str] = []
        sources: dict[str, str] = {}
        for name in names:
            canonical_name = self.harmonize_name(name)["harmonized_name"]
            if canonical_name is None:
                unmapped.append(name)
                continue
            if canonical_name in sources:
                raise ROIConflictError(
                    f"The ROIs {sources[canonical_name]!r} and {name!r} both map to "
                    f"{canonical_name!r} (ROI map {self._dictionary_path}). List only the one "
                    "that is meant in the map."
                )
            sources[canonical_name] = name
            mapping[name] = canonical_name
        return mapping, unmapped


def preprocess_roi_name(name: str) -> str:
    """Return the form of an ROI name that the lookup compares.

    Two names are the same name when they differ only in upper/lower case or in surrounding
    whitespace (DICOM pads values with spaces). Nothing else is normalised: ``PTV_60``,
    ``PTV 60`` and ``PTV60`` are three names, and each one that is meant has to be listed in
    the ROI map.

    Args:
        name: An ROI name or mask file name.

    Returns:
        str: The comparison key; ``""`` for a non-string.
    """
    if not isinstance(name, str):
        return ""
    return name.strip().casefold()
