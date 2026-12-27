# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Display helpers of the project workflow panel: camera counts of steps 1 and 2, AprilTag status of the control-point step."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from samcloud.acquisition.panorama import CUBEMAP_FACE_NAMES
from samcloud.acquisition.recordings import EQUIRECTANGULAR, PHOTOS, project_recordings, recording_files
from samcloud.acquisition.scan import is_scan
from samcloud.acquisition.video import expected_frame_count, find_videos, video_extensions
from samcloud.app.components.splat_section import number
from samcloud.app.i18n import t
from samcloud.colmap.capture_sources import COMPLETE_SHARE
from samcloud.core.sparse_model import resolve_sparse_model

# apriltag_report.json snapshots by path: (file signature, parsed content). Only valid reports are cached.
_REPORT_CACHE: dict[str, tuple[tuple[int, int], dict]] = {}

# Display kinds of the control-point step: "completed" highlights the step, "neutral" does not.
KIND_NEUTRAL = "neutral"
KIND_COMPLETED = "completed"

# Counts read from project files: (path, what) -> (file signature, value).
_COUNT_CACHE: dict[tuple[str, str], tuple[tuple[int, int], int | None]] = {}
# Counts of the source files: key -> (time of the count, (count, approximate)). Subfolders do not change the folder's
# own time, so a count is repeated after a while.
_SOURCE_CACHE: dict[tuple, tuple[float, tuple[int, bool] | None]] = {}
_SOURCE_SECONDS = 60.0


def _file_count(path: Path, what: str, read: Callable[[Path], int | None]) -> int | None:
    """``read(path)``, repeated only when the file changed; None when it is missing, unreadable or counts nothing."""
    try:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = _COUNT_CACHE.get((str(path), what))
        if cached is None or cached[0] != signature:
            cached = _COUNT_CACHE[(str(path), what)] = (signature, read(path) or None)
        return cached[1]
    except (OSError, ValueError):
        return None


def _listed_cameras(project: Mapping[str, Any], directory: Path) -> int | None:
    """Cameras given to the alignment (``products/image_list.txt``); the six cube faces of a panorama are one camera."""
    panorama = (project.get("acquisition") or {}).get("type") == "panorama_360"

    def read(path: Path) -> int:
        names = {line.strip() for line in path.read_text(encoding="utf-8").splitlines()} - {""}
        if panorama:
            names = {rest if root in CUBEMAP_FACE_NAMES else name
                     for name in names for root, _, rest in [name.partition("/")]}
        return len(names)

    return _file_count(directory / "products" / "image_list.txt", "panoramas" if panorama else "images", read)


def _first_number(path: Path) -> int:
    with path.open("rb") as file:
        raw = file.read(8)
    if len(raw) != 8:
        raise ValueError(f"Unreadable COLMAP file: {path}")
    return int.from_bytes(raw, "little")


def aligned_cameras(project: Mapping[str, Any], directory: Path) -> tuple[int, int] | None:
    """(aligned cameras, cameras given to that alignment); None when they are not known.

    A COLMAP frame is one shot of a rig: a panorama with any number of aligned faces, or one ordinary image. Its number
    is the first value of ``frames.bin``. An image list younger than the model belongs to a new run that has not
    replaced the model yet (it works in ``products/alignment_new``), so the old model says nothing about it.
    """
    total = _listed_cameras(project, directory)
    model = resolve_sparse_model(directory / "products" / "sparse")
    if total is None or model is None:
        return None
    counted = model / "frames.bin"
    if not counted.is_file():  # model of an older COLMAP, which knows no rigs
        if (project.get("acquisition") or {}).get("type") == "panorama_360":
            return None
        counted = model / "images.bin"
    registered = _file_count(counted, "registered", _first_number)
    try:
        if (directory / "products" / "image_list.txt").stat().st_mtime_ns > counted.stat().st_mtime_ns:
            return None
    except OSError:
        return None
    return (registered, total) if registered is not None and registered <= total else None


def _source_cameras(project: Mapping[str, Any]) -> tuple[int, bool] | None:
    """(cameras, approximate) of the selected photos and videos before they are prepared; None when one is unreadable."""
    acquisition = project.get("acquisition") or {}
    capture_type = str(acquisition.get("type") or "drone_gps")
    settings = acquisition.get("panorama" if capture_type == "panorama_360" else "video") or {}
    interval = float(settings.get("frame_interval_seconds") or 1.0)
    recordings = project_recordings(project)

    def modified(path: str) -> int | None:
        try:
            return Path(path).stat().st_mtime_ns
        except OSError:
            return None

    key = (capture_type, interval, *((item["type"], item["projection"], item["path"], modified(item["path"]))
                                     for item in recordings))
    cached = _SOURCE_CACHE.get(key)
    if cached is not None and time.monotonic() - cached[0] < _SOURCE_SECONDS:
        return cached[1]
    total, approximate = 0, False
    try:
        for item in recordings:
            if item["type"] == PHOTOS:
                count = len(recording_files(item))
            else:
                files = (recording_files(item) if item["projection"] == EQUIRECTANGULAR
                         else find_videos(item["path"], video_extensions(capture_type)))
                count, approximate = expected_frame_count(files, interval), True
            if not count:
                total = 0
                break
            total += count
    except OSError:
        total = 0
    result = (total, approximate) if total else None
    _SOURCE_CACHE[key] = (time.monotonic(), result)
    return result


def _scan_stations(directory: Path) -> int | None:
    """Scanner stations found by the check of the E57 files; a mobile scan has none."""
    def read(path: Path) -> int | None:
        found = json.loads(path.read_text(encoding="utf-8"))
        return len(found.get("stations") or []) if isinstance(found, dict) and found.get("mode") == "static" else None

    return _file_count(directory / "scan_inspection.json", "stations", read)


def _counted(kind: str, count: int) -> str:
    return t(f"home.count.{kind}_one") if count == 1 else t(f"home.count.{kind}_many", count=number(count))


def camera_step_display(project: Mapping[str, Any] | None, directory: Path | None, step: str, status: str,
                        status_text: str) -> tuple[str, bool] | None:
    """(text, warning) of step 1 with the number of cameras or stations, of step 2 with the number of aligned cameras.

    None when the number is not known: the step keeps its normal text.
    """
    if project is None or directory is None:
        return None
    if step == "alignment":
        found = aligned_cameras(project, directory) if status == "completed" and not is_scan(project) else None
        if found is None:
            return None
        registered, total = found
        return (t("home.count.aligned", registered=number(registered), total=number(total)),
                registered < COMPLETE_SHARE * total)
    if step != "acquisition":
        return None
    if is_scan(project):
        stations = _scan_stations(directory)
        text = _counted("stations", stations) if stations else None
    else:
        # While images are prepared, the list on the disk still is that of the run before.
        count, approximate = None if status == "running" else _listed_cameras(project, directory), False
        if count is None and (project.get("workflow") or {}).get("alignment") != "completed":
            count, approximate = _source_cameras(project) or (None, False)
        text = _counted("cameras", count) if count else None
        if text and approximate:
            text = t("home.count.approximate", text=text)
    return (f"{status_text[:1].upper()}{status_text[1:]} · {text}", False) if text else None


def load_apriltag_report(path: Path) -> tuple[dict | None, float | None]:
    """Parsed apriltag_report.json and its mtime; (None, None) when missing, half written or malformed.

    An unchanged file is not read again; a broken one is retried on every call until it parses.
    """
    key = str(path)
    try:
        stat = path.stat()
    except OSError:
        return None, None
    signature = (stat.st_mtime_ns, stat.st_size)
    cached = _REPORT_CACHE.get(key)
    if cached is not None and cached[0] == signature:
        return cached[1], stat.st_mtime
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(data, dict) or not isinstance(data.get("tags"), list):
        return None, None
    _REPORT_CACHE[key] = (signature, data)
    return data, stat.st_mtime


def apriltag_found_text(report: dict) -> tuple[str, str] | None:
    """(status text, kind) of a finished search that found tags; None when no tag was found."""
    tags = [tag for tag in report.get("tags", []) if isinstance(tag, dict)]
    if not tags:
        return None
    found = t("home.apriltag.found_one") if len(tags) == 1 else t("home.apriltag.found_many", count=len(tags))
    mode = report.get("mode")
    if mode == "georef":
        suffix, kind = t("home.apriltag.georeferenced"), KIND_COMPLETED
    elif mode == "scale" and report.get("scale_applied"):
        suffix, kind = t("home.apriltag.scale_set"), KIND_COMPLETED
    else:
        suffix, kind = t("home.apriltag.no_scale"), KIND_NEUTRAL
    text = f"{found} · {suffix}"
    rejected = sum(1 for tag in tags if tag.get("status") != "ok")
    if rejected:
        text += " " + t("home.apriltag.rejected", count=rejected)
    return text, kind


def apriltag_step_display(
    project_directory: Path | None,
    *,
    enabled: bool,
    alignment_running: bool,
    past_search: bool,
    run_started_at: float | None,
) -> tuple[str, str] | None:
    """Status text and kind of the control-point step in AprilTag projects without control points.

    Returns None when the step keeps its normal text ("skipped (no control points)"): AprilTags off,
    nothing found, or the search ended without a usable report. While the alignment of the current run
    is still going, a report older than the run belongs to an earlier run and is ignored.
    """
    if not enabled or project_directory is None:
        return None
    report, modified = load_apriltag_report(Path(project_directory) / "reports" / "apriltag_report.json")
    if report is not None and alignment_running and run_started_at is not None and modified is not None \
            and modified < run_started_at - 2.0:
        report = None
    if report is not None:
        return apriltag_found_text(report)
    if alignment_running and not past_search:
        return t("home.apriltag.pending"), KIND_NEUTRAL
    return None
