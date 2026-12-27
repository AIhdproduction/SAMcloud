# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scan project marker, scan profile and the storey clouds every DXF/IFC step of a storey reads."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.core.configuration import CONFIG_OVERLAY_ENV
from samcloud.core.paths import CONFIG_DIRECTORY

SCAN_VIEWS = ("products", "scan_views.json")
CLOUDS = ("products", "scan_cad")
MANIFEST = "clouds.json"
OUTDOOR = "outdoor"  # manifest key and folder of the outdoor zone
SITE_STATE = "site_state.json"  # beside the manifest: what the site project was made from and what went wrong


def is_scan_project(project: Path | str) -> bool:
    return Path(project).joinpath(*SCAN_VIEWS).is_file()


def stations(project: Path | str, *, as_scanned: bool = False) -> list[dict[str, Any]]:
    """Stations of ``products/scan_views.json`` in the coordinates of the classified cloud, [] when it is missing or unreadable.

    ``as_scanned``: without the stations the last split moved outdoors, for everything a split itself depends on."""
    try:
        data = json.loads(Path(project).joinpath(*SCAN_VIEWS).read_text(encoding="utf-8"))
        items = [item for item in data["stations"] if isinstance(item, dict)]
    except (OSError, ValueError, KeyError, TypeError):
        return []
    open_air = set() if as_scanned else set(read_manifest(project).get("open_air_stations") or [])
    for item in items:
        if item.get("index") in open_air:
            item["scene"] = "outdoor"
    origin = _local_origin(project)
    if origin is not None:
        for item in items:
            for name in ("scanner_position", "camera_position"):
                if item.get(name):
                    item[name] = [float(a - b) for a, b in zip(item[name], origin)]
    return items


def _local_origin(project: Path | str) -> Any:
    """What the scan import subtracted from a scan in an unknown local system; it is planned in the reduced coordinates."""
    try:
        from samcloud.pointcloud.georeference import local_scan_origin
    except ImportError:  # shortcut: a tree without the scan import has no reduced clouds, import directly once both are merged
        return None
    return local_scan_origin(project)


def reduced_frame(project: Path | str, frame: Any) -> Any:
    """Plan ``frame`` for the files that keep the reduced coordinates of the import (``classified.ply``, ``instances.json``).

    The LAS of a scan in a known system has its real coordinates, and the plan is measured there."""
    if not is_scan_project(project):
        return frame
    try:
        georeference = json.loads((Path(project) / "products" / "georeference.json").read_text(encoding="utf-8"))
        origin = np.asarray(georeference["translation"], dtype=float) + (0.0, 0.0, float(georeference.get("height_offset_m", 0.0)))
    except (OSError, ValueError, KeyError, TypeError):
        return frame
    if georeference.get("method") != "scan_translation" or np.abs(frame.origin[:2] - origin[:2]).max() >= np.abs(frame.origin[:2]).max():
        return frame  # already reduced: a scan in an unknown system
    return replace(frame, origin=frame.origin - origin)


def activate_scan_profile(project: Path | str) -> bool:
    """Lay ``config/scan_profile.yaml`` over the global configuration of this process (a job process works on one project).

    An overlay the caller set already wins."""
    if not is_scan_project(project) or os.environ.get(CONFIG_OVERLAY_ENV):
        return False
    os.environ[CONFIG_OVERLAY_ENV] = str(CONFIG_DIRECTORY / "scan_profile.yaml")
    return True


def clouds_dir(project: Path | str) -> Path:
    return Path(project).joinpath(*CLOUDS)


def file_stamp(path: Path | str) -> list[int]:
    stat = Path(path).stat()
    return [int(stat.st_size), int(stat.st_mtime_ns)]


def same_stamp(stored: Any, stamp: list[int] | None) -> bool:
    """Is it the same file?  A copy on another drive or out of an archive keeps the time only to 2 s."""
    return isinstance(stored, list) and stamp is not None and len(stored) == 2 and stored[0] == stamp[0] and abs(stored[1] - stamp[1]) <= 2_000_000_000


def read_manifest(project: Path | str) -> dict[str, Any]:
    try:
        data = json.loads((clouds_dir(project) / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def is_combined(project: Path | str) -> bool:
    """A photo capture with an inside and an outside zone (:mod:`samcloud.engine.scene_zones`)."""
    return bool(read_manifest(project).get("interior"))


def read_site_state(project: Path | str) -> dict[str, Any]:
    try:
        data = json.loads((clouds_dir(project) / SITE_STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def site_problem(project: Path | str) -> str:
    """Why the surroundings of the building model are missing or incomplete, "" when they are fine."""
    return str(read_site_state(project).get("problem") or "")


class OutdatedZones(RuntimeError):
    """The classified cloud changed after it was split into inside and outside."""


def zones_current(project: Path | str) -> bool:
    """Are the two sides of a combined capture those of the present classified cloud?"""
    manifest, source = read_manifest(project), Path(project) / "products" / "classified" / "classified.ply"
    return bool(manifest.get("source_stamp")) and source.is_file() and (clouds_dir(project) / str(manifest["interior"])).is_file() and (
        file_stamp(source) == manifest["source_stamp"])


def interior_cloud(project: Path | str) -> Path | None:
    """The inside of a combined photo capture: what its storeys are measured from.  None for every other project.

    A split that no longer belongs to the classified cloud is refused: storeys measured from both sides look right and
    are wrong.  :func:`samcloud.engine.scene_zones.refresh_zones` splits again where that is possible."""
    if not is_combined(project):
        return None
    if not zones_current(project):
        raise OutdatedZones("The point cloud changed after it was split into inside and outside. Start the classification again.")
    return clouds_dir(project) / read_manifest(project)["interior"]


def storey_cloud(project: Path | str, level_id: str | None) -> Path | None:
    """The cloud of one storey, None without one (photo projects, or storeys that were not split yet).

    A cloud split from an older classified cloud or from another storey height is refused: a plan of mixed inputs would
    look right and be wrong."""
    manifest = read_manifest(project) if level_id else {}
    entry = (manifest.get("levels") or {}).get(str(level_id))
    if entry is None:
        return None
    from samcloud.dxf.state import load_state

    source, path = Path(manifest["source"]), clouds_dir(project) / entry["file"]
    level = next((item for item in load_state(project).levels if item.get("id") == level_id), None)
    if not path.is_file() or not source.is_file() or file_stamp(source) != manifest["source_stamp"] or (
        level is None or abs(float(level["floor_z"]) - float(entry["floor_z"])) > 0.01
    ):
        raise RuntimeError(f"The cloud of storey '{level_id}' is outdated; split the scan into storeys again.")
    return path


def set_map_reference(scene: Any, project: Path | str, frame: dict[str, Any]) -> None:
    """Real coordinates of the turned plan frame for the IfcMapConversion; the system is named in ``products/scan_origin.json``.

    Without a known coordinate system the scene is marked LOCAL, never given an assumed one."""
    from samcloud.bim.core.model import CrsInfo

    try:
        data = json.loads((Path(project) / "products" / "scan_origin.json").read_text(encoding="utf-8"))
        crs = str(data["crs"])
    except (OSError, ValueError, KeyError, TypeError):
        crs = "LOCAL"
    code = crs.upper().removeprefix("EPSG:")
    if not code.isdigit():
        scene.settings.crs = CrsInfo(name="LOCAL")
        return
    scene.settings.crs = CrsInfo(epsg=int(code), vertical_datum="LN02" if code == "2056" else None, source="input")
    scene.settings.origin_offset = tuple(float(value) for value in frame["origin"])  # the classified cloud has real coordinates
    rotation = frame["rotation"]
    scene.derived["samcloud_map_axis"] = [float(rotation[0][0]), float(rotation[0][1])]
