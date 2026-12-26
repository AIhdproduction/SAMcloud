# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Splat of a project as a static package: alone (own link) or as the folder ``splat/`` of a project share.

It holds the app's splat viewer unchanged (``samcloud/viewer/splat_viewer``), one splat file and a reduced
``splat_meta.json``; no photos, no training data and nothing about the training run.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from samcloud.core.paths import PROJECT_ROOT
from samcloud.share import export
from samcloud.splat.licence import licence_of
from samcloud.splat.meta import load_splat_meta, splat_directory
from samcloud.splat.settings import read_splat_settings

SPLAT_TEMPLATE_DIRECTORY = Path(__file__).resolve().parent / "splat_template"
SPLAT_VIEWER = PROJECT_ROOT / "samcloud" / "viewer" / "splat_viewer"
DEFAULT_FILE = "compact"
# everything else (training times, quality figures, trainer, notes, process data) stays in the project
_META_FIELDS = ("schema", "quality", "environment", "up", "coordinates", "bounds", "eye_height_m", "ground", "units_per_metre", "aerial")


def splat_share_available(project_dir: Path | str, project: dict[str, Any] | None = None) -> bool:
    """True when the project has a finished, current splat and the splat is switched on."""
    return bool(file_sizes(project_dir))


def splat_outdated(project_dir: Path | str) -> bool:
    """True when the point cloud is newer than the splat: it has other coordinates and is not offered for sharing."""
    return (load_splat_meta(project_dir) or {}).get("outdated_reason") == "source" and read_splat_settings(project_dir)["enabled"]


def unavailable_text(project_dir: Path | str) -> str:
    from samcloud.share.project import _text

    if splat_outdated(project_dir):
        return _text("share.splat.outdated", "Der Splat ist veraltet: Punktwolke oder Fotos haben sich geändert. Er kann erst nach dem Neuberechnen geteilt werden.")
    return _text("share.splat.unavailable_error", "Das Projekt hat keinen fertigen Splat.")


def file_sizes(project_dir: Path | str) -> dict[str, int]:
    """Size in bytes of every splat file of the project, smallest first (empty = none finished, outdated, or switched off)."""
    meta = load_splat_meta(project_dir)
    if meta is None or meta["outdated_reason"] == "source" or not read_splat_settings(project_dir)["enabled"]:
        return {}
    folder = splat_directory(project_dir)
    sizes = {key: (folder / entry["path"]).stat().st_size for key, entry in meta["files"].items()}
    return dict(sorted(sizes.items(), key=lambda item: item[1]))


def choose_file(sizes: dict[str, int], wanted: str, limit: int | None) -> str:
    """``wanted`` when the project has it and the provider takes it, else ``compact``, else the smallest file."""
    from samcloud.share.project import _text

    for key in (wanted, DEFAULT_FILE, *sizes):
        if key in sizes and (limit is None or sizes[key] <= limit):
            return key
    raise RuntimeError(_text("share.splat.too_large", "Der Splat ist zu gross für den Speicher: {size} MB, erlaubt sind {limit} MB pro Datei.",
                             size=round(min(sizes.values()) / 1e6), limit=round(limit / 1e6)))


def shared_meta(meta: dict[str, Any], key: str) -> dict[str, Any]:
    """``splat_meta.json`` of a share: only what the viewer reads, only the file ``key``."""
    entry = meta["files"][key]
    places = [{name: item[name] for name in ("position", "look_at", "label_de", "label_en") if name in item} for item in meta["start_views"]]
    floors = [{name: item[name] for name in ("z", "label_de", "label_en") if name in item} for item in meta.get("floors") or []]
    return {**{name: meta[name] for name in _META_FIELDS if name in meta},
            "files": {key: {name: entry[name] for name in ("path", "bytes", "splats", "sh_degree") if name in entry}},
            "default_file": key, "start_views": places, "floors": floors}


def add_splat(project_dir: Path | str, target: Path, wanted: str, *, limit: int | None = None, register: bool = False,
              check: Callable[[], None] = lambda: None) -> dict[str, Any]:
    """Write the splat page into ``target``; returns the included file (``fallback``: another one than ``wanted``)."""
    directory = Path(project_dir)
    meta, sizes = load_splat_meta(directory), file_sizes(directory)
    if meta is None or not sizes:
        raise RuntimeError(unavailable_text(directory))
    key = choose_file(sizes, wanted, limit)
    reduced = shared_meta(meta, key)

    export._copy_tree(SPLAT_TEMPLATE_DIRECTORY, target)
    export.copy_look(target)
    export._copy_tree(SPLAT_VIEWER, target / "viewer")
    page = target / "index.html"
    export.set_start_language(page, export.share_language())
    if register:
        export.add_project_bar(page, "splat")
    check()
    path = reduced["files"][key]["path"]
    (target / "data" / path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(splat_directory(directory) / path, target / "data" / path)
    check()
    splats = int(reduced["files"][key].get("splats") or 0)
    name = re.sub(r"[\x00-\x1f]", " ", str(export._load_project(directory).get("project", {}).get("name") or directory.name))[:120]
    page_data = {"project_name": name, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "splats": splats, "generator": "SAMcloud",
                 "non_commercial": licence_of(directory, meta)["commercial"] is False}
    for file_name, data in (("splat_meta.json", reduced), ("share.json", page_data)):
        (target / "data" / file_name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return {"file": key, "size_mb": round(sizes[key] / 1e6, 1), "splats": splats, "fallback": key != wanted}


def build_splat_package(project_dir: Path | str, package_dir: Path | str, *, config: dict[str, Any],
                        progress_for_phase: Callable[[int], Callable[[float, str], None]], check: Callable[[], None],
                        max_points: int = 0, converter: Path | None = None, splat: str = DEFAULT_FILE) -> dict[str, Any]:
    """The splat alone (``max_points`` and ``converter`` belong to the point cloud kinds)."""
    progress = progress_for_phase(0)
    info = add_splat(project_dir, Path(package_dir), splat, limit=config.get("max_file_bytes"), check=check)
    progress(1.0, "")
    return {"points": info["splats"], "splat": info}
