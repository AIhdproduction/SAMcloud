# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Settings of a laser scan project (``acquisition.scan``): defaults and validation, without reading the E57 files."""

from __future__ import annotations

from importlib.util import find_spec
import os
from pathlib import Path
from typing import Any, Mapping

from samcloud.acquisition.video import CaptureValidationError
from samcloud.core.configuration import load_export_crs_presets

SCAN = "scan"
MODES = ("auto", "static", "slam")
SCENES = ("indoor", "outdoor")
GRID_LIMITS = (.001, 1.)  # metres, as in samcloud.scan.thinning.snap_grid
SCAN_DEFAULTS: dict[str, Any] = {
    "files": [], "mode": "auto", "scene": "auto", "stations": {}, "grid_indoor_m": .005, "grid_outdoor_m": .01,
    "crs": "auto"}
PYE57_MISSING = "The package pye57 is missing. Run setup.bat again."


def pye57_missing() -> bool:
    """True for an installation that was updated without setup.bat; start.bat installs nothing."""
    return find_spec("pye57") is None


class ScanError(CaptureValidationError):
    """A scan that cannot be used; ``key``/``params`` select the translated text of the form."""

    def __init__(self, key: str, message: str, **params: Any) -> None:
        super().__init__(message)
        self.key, self.params = key, params


def is_scan(project: Mapping[str, Any] | None) -> bool:
    return ((project or {}).get("acquisition") or {}).get("type") == SCAN


def scan_crs_keys() -> list[str]:
    """Coordinate systems a scan can be measured in: every metric export system (not longitude and latitude)."""
    return ["auto", "local", *(key for key in load_export_crs_presets() if key not in ("LOCAL", "EPSG:4326"))]


def _same_file(path: Path, other: str) -> bool:
    """Whether two paths name one file, also by a mapped drive, a network path or a link."""
    try:
        return os.path.samefile(path, other)
    except OSError:  # one of them is gone
        return os.path.normcase(path) == os.path.normcase(other)


def check_scan(settings: Mapping[str, Any], *, check_files: bool = True) -> dict[str, Any]:
    """The complete, normalised ``acquisition.scan`` block; raises ``ScanError`` for anything the import would refuse.

    ``check_files=False`` accepts files that are gone: a finished project keeps its other settings editable.
    """
    if check_files and pye57_missing():  # the files cannot be read
        raise ScanError("pye57_missing", PYE57_MISSING)
    scan = {**SCAN_DEFAULTS, **settings}
    files: list[str] = []
    for item in scan["files"]:
        text = str(item or "").strip().strip('"')
        if not text:
            continue
        path = Path(text)
        if path.suffix.lower() != ".e57":
            raise ScanError("suffix", f"Not an E57 file: {path}", path=text)
        if check_files and not path.is_file():
            raise ScanError("not_found", f"File not found: {path}", path=text)
        path = Path(os.path.abspath(path))
        if any(_same_file(path, other) for other in files):
            raise ScanError("duplicate", f"File listed twice: {path}", path=text)
        files.append(str(path))
    if not files:
        raise ScanError("no_files", "Select at least one E57 file")
    stations = {str(name): scene for name, scene in (scan["stations"] or {}).items()}
    crs = str(scan["crs"])
    if scan["mode"] not in MODES or scan["scene"] not in ("auto", *SCENES) or crs not in scan_crs_keys() \
            or not set(stations.values()) <= set(SCENES):
        raise ScanError("invalid", "Unsupported scan settings")
    grids = {}
    for name in ("grid_indoor_m", "grid_outdoor_m"):
        try:
            grids[name] = float(scan[name])
        except (TypeError, ValueError):
            grids[name] = 0.
        if not GRID_LIMITS[0] <= grids[name] <= GRID_LIMITS[1]:
            raise ScanError("grid", "The grid must be between 1 mm and 1 m")
    return {"files": files, "mode": scan["mode"], "scene": scan["scene"], "stations": stations, **grids, "crs": crs}


def export_crs(crs: str, detected: str | None) -> str:
    """Export CRS of a new scan project: the chosen system, for ``auto`` the one found in the files."""
    chosen = (detected or "LOCAL") if crs == "auto" else crs.upper()
    return chosen if chosen in load_export_crs_presets() else "LOCAL"
