# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Persistent SAMcloud project folders and project metadata."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

from samcloud.acquisition import validate_capture_configuration
from samcloud.acquisition.recordings import apply_recordings, check_recordings, project_recordings, single_source_fields
from samcloud.acquisition.scan import SCAN, ScanError, check_scan, export_crs
from samcloud.classification.custom import PROJECT_CLASSES_RELATIVE, is_customized, normalize_customization, write_project_classes
from samcloud.core.configuration import load_global_config, load_yaml
from samcloud.core.paths import PROJECTS_DIRECTORY, ensure_workspace_directories
from samcloud.control_points.repository import (
    APRILTAG_CSV_NAME, read_apriltag_coordinates, read_control_points, write_apriltag_coordinates, write_control_points,
)
from samcloud.core.storage import DEFAULT_STORAGE

LOGGER = logging.getLogger(__name__)

LOCAL_CRS_GPS_MESSAGE = "Lokale Koordinaten sind nur für AprilTag-Projekte ohne GPS möglich"


PROJECT_FILENAME = "project.samcloud.yml"
RECENT_PROJECTS_FILENAME = "recent_projects.json"
PROJECT_SUBDIRECTORIES = (
    "inputs",
    "control_points",
    "colmap",
    "products/sparse",
    "products/dense",
    "products/classified",
    "products/viewer",
    "reports",
)


def project_class_set(scene: str, capture_type: str) -> str:
    """Class set a project starts with; an automatic choice is settled by the run."""
    return scene if scene in ("indoor", "outdoor") else "outdoor" if scene == "auto" and capture_type == "drone_gps" else "indoor"


def default_splat(capture_type: str, engine: str, defaults: dict[str, Any]) -> bool:
    """Only new SAM3 photo projects use the configured default. FlurSeg remains opt-in."""
    return capture_type != SCAN and engine == "sam3" and bool(defaults.get("splat", {}).get("enabled"))


class CoordinateSystemMismatch(ValueError):
    """Surveyed tags and ground control points share a single project CRS."""


class ProjectManager:
    """Create, find, load, and save reusable local projects."""

    def __init__(self, projects_directory: Path | None = None) -> None:
        self.projects_directory = projects_directory or PROJECTS_DIRECTORY

    def create_project(
        self,
        name: str,
        image_directory: str = "",
        *,
        capture_type: str = "drone_gps",
        class_set: str = "outdoor",
        classification_engine: str = "sam3",
        custom_classes: dict | None = None,
        panorama_image_directory: str = "",
        panorama_video_path: str = "",
        video_path: str = "",
        frame_interval_seconds: float | None = None,
        rtk_enabled: bool = False,
        control_points_mode: str = "auto",
        control_points_csv: str | Path | bytes | None = None,
        control_points_crs: str | None = None,
        storage: dict | None = None,
        apriltags_enabled: bool | None = None,
        apriltag_coordinates_csv: str | Path | None = None,
        apriltag_crs: str | None = None,
        auto_dxf: bool = True,
        splat_enabled: bool | None = None,
        recordings: list[dict] | None = None,
        scan: dict | None = None,
        scan_inspection: dict | None = None,
    ) -> Path:
        """Create a self-contained project folder without copying source images.

        ``control_points_csv`` accepts a file path or the original bytes from the upload preview.
        ``recordings`` (camera and 360 degree projects) is the list of videos and photo folders that are aligned
        together; it replaces the single source arguments. ``scan`` (type ``scan``) is the block ``acquisition.scan``,
        ``scan_inspection`` the check of its files that is stored as ``scan_inspection.json``.
        """
        normalized_name = self._normalize_name(name)
        project_directory = self.projects_directory / normalized_name
        if project_directory.exists():
            raise FileExistsError(f"A project named '{normalized_name}' already exists")

        if recordings is not None:
            if frame_interval_seconds is None:
                frame_interval_seconds = 1.0
            recordings = check_recordings(capture_type, recordings, frame_interval_seconds)
            fields = single_source_fields(capture_type, recordings)
            if fields is not None:
                image_directory, video_path = fields["image_directory"], fields["video_path"]
                panorama_image_directory = fields["panorama_image_directory"]
                panorama_video_path = fields["panorama_video_path"]
        if capture_type == SCAN:
            scan = check_scan(scan or {})
            if scan_inspection and not scan_inspection.get("importable"):
                raise ScanError("not_importable", "The scan cannot be imported")
            # Alignment, dense stereo, control points and tags do not exist for a scan; FlurSeg needs photo projects.
            classification_engine, control_points_mode, apriltags_enabled = "sam3", "none", False
        points = None
        if control_points_csv is not None and control_points_mode != "none":
            points = read_control_points(control_points_csv)
            if apriltag_coordinates_csv and apriltag_crs and control_points_crs and apriltag_crs != control_points_crs:
                raise CoordinateSystemMismatch("Ground control points and AprilTags must use the same coordinate system")
        tag_points = None
        if apriltag_coordinates_csv and str(apriltag_crs or "").upper() == "LOCAL" and capture_type == "drone_gps":
            raise ValueError(LOCAL_CRS_GPS_MESSAGE)
        if apriltag_coordinates_csv:
            tag_points = read_apriltag_coordinates(Path(apriltag_coordinates_csv))
            if tag_points.empty:
                raise ValueError("Die AprilTag-Koordinatendatei enthält keine Punkte")

        project = self._new_project_data(
            normalized_name,
            image_directory,
            capture_type=capture_type,
            class_set=class_set,
            classification_engine=classification_engine,
            custom_classes=custom_classes,
            panorama_image_directory=panorama_image_directory,
            panorama_video_path=panorama_video_path,
            video_path=video_path,
            frame_interval_seconds=frame_interval_seconds,
            rtk_enabled=rtk_enabled,
            control_points_mode=control_points_mode,
            storage=storage,
            apriltags_enabled=apriltags_enabled,
            auto_dxf=auto_dxf,
            splat_enabled=splat_enabled,
            recordings=recordings,
        )
        if scan is not None and capture_type == SCAN:
            project["acquisition"].update(capture=SCAN, scan=scan)
            project["settings"]["coordinate_systems"]["export_crs"] = export_crs(
                scan["crs"], ((scan_inspection or {}).get("precheck") or {}).get("crs"))
            # Nothing is filled in for a scan.
            project["settings"].setdefault("refinement", {}).update(depth_model="off", depth_fill=False)
            project["workflow"].update(alignment="skipped", dense_cloud="skipped")

        ensure_workspace_directories()
        project_directory.mkdir(parents=True)
        for relative_directory in PROJECT_SUBDIRECTORIES:
            (project_directory / relative_directory).mkdir(parents=True, exist_ok=True)

        if capture_type == SCAN and scan_inspection:
            from samcloud.scan.inspector import write_inspection

            write_inspection(project_directory, scan_inspection)
        write_project_classes(project_directory, project_class_set(class_set, capture_type),
                              project["settings"]["classification"].get("custom_classes"))
        # Both save paths below publish the project. Write the surveyed points first.
        if points is not None:
            write_control_points(points, project_directory / "control_points" / "control_points.csv")
            if control_points_crs:
                project["settings"]["control_points"]["crs"] = control_points_crs
        if tag_points is not None:
            set_apriltag_coordinates(project_directory, project, tag_points, apriltag_crs)
        else:
            self.save(project_directory, project)
        mark_project_opened(project_directory)
        return project_directory

    def extend_project(self, project_directory: Path, name: str, extra: list[dict]) -> Path:
        """Create a new project from an existing one plus further recordings; the old project and its result stay.

        Settings, classes and coordinate files are taken over. Everything is computed again, because all recordings
        are aligned together.
        """
        project = self.load(project_directory)
        acquisition = project["acquisition"]
        capture_type = str(acquisition.get("type"))
        interval = float((acquisition.get("panorama" if capture_type == "panorama_360" else "video") or {}).get(
            "frame_interval_seconds", 1.0))
        recordings = check_recordings(capture_type, [*project_recordings(project), *extra], interval)
        normalized_name = self._normalize_name(name)
        target = self.projects_directory / normalized_name
        if target.exists():
            raise FileExistsError(f"A project named '{normalized_name}' already exists")

        now = datetime.now(timezone.utc).isoformat()
        control_points_mode = (project.get("workflow") or {}).get("control_points_mode", "auto")
        project = {key: project[key] for key in ("project", "paths", "acquisition", "settings")}
        project["project"] = {**project["project"], "name": normalized_name, "created_at": now, "updated_at": now}
        project["workflow"] = self._new_workflow(control_points_mode)
        acquisition["locked"] = False
        if "prepared" in (acquisition.get("panorama") or {}):
            acquisition["panorama"]["prepared"] = dict.fromkeys(acquisition["panorama"]["prepared"], 0)
        apply_recordings(project, recordings)

        target.mkdir(parents=True)
        for relative_directory in PROJECT_SUBDIRECTORIES:
            (target / relative_directory).mkdir(parents=True, exist_ok=True)
        classes = Path(project_directory) / PROJECT_CLASSES_RELATIVE
        if classes.is_file():
            (target / PROJECT_CLASSES_RELATIVE).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(classes, target / PROJECT_CLASSES_RELATIVE)
        for coordinates in (Path(project_directory) / "control_points").glob("*.csv"):
            shutil.copy2(coordinates, target / "control_points" / coordinates.name)
        self.save(target, project)
        mark_project_opened(target)
        return target

    def discover_projects(self) -> list[Path]:
        """Return all valid project folders, most recently opened first.

        Order: projects opened in this app by last opening time (newest first), then never opened projects by
        ``project.updated_at`` (or the mtime of ``project.samcloud.yml``, newest first), then by name.
        """
        if not self.projects_directory.exists():
            return []
        directories = [path.parent for path in self.projects_directory.glob(f"*/{PROJECT_FILENAME}")]
        return order_projects_by_recent(directories)

    def load(self, project_directory: Path) -> dict[str, Any]:
        """Load an existing project metadata file."""
        project_file = project_directory / PROJECT_FILENAME
        if not project_file.exists():
            raise FileNotFoundError(f"No SAMcloud project file found in {project_directory}")
        return load_yaml(project_file)

    def save(self, project_directory: Path, project: dict[str, Any]) -> None:
        """Persist project metadata and update its modification timestamp."""
        project["project"]["updated_at"] = datetime.now(timezone.utc).isoformat()
        project_file = project_directory / PROJECT_FILENAME
        with project_file.open("w", encoding="utf-8") as file:
            yaml.safe_dump(project, file, sort_keys=False, allow_unicode=True)

    def set_workflow_status(
        self, project_directory: Path, project: dict[str, Any], stage: str, status: str
    ) -> None:
        """Update a workflow stage and lock acquisition once processing starts."""
        if stage not in project["workflow"]:
            raise ValueError(f"Unsupported workflow stage: {stage}")
        project["workflow"][stage] = status
        if status in {"running", "completed"}:
            project.setdefault("acquisition", {})["locked"] = True
        self.save(project_directory, project)

    @staticmethod
    def _normalize_name(name: str) -> str:
        normalized_name = "-".join(name.strip().split()).lower()
        if not normalized_name:
            raise ValueError("Project name must not be empty")
        if any(character in normalized_name for character in '<>:"/\\|?*'):
            raise ValueError("Project name contains unsupported filename characters")
        return normalized_name

    @staticmethod
    def _new_project_data(
        name: str,
        image_directory: str,
        *,
        capture_type: str,
        class_set: str,
        panorama_image_directory: str,
        classification_engine: str = "sam3",
        custom_classes: dict | None = None,
        panorama_video_path: str,
        frame_interval_seconds: float | None,
        rtk_enabled: bool,
        control_points_mode: str,
        storage: dict | None = None,
        apriltags_enabled: bool | None = None,
        auto_dxf: bool = True,
        splat_enabled: bool | None = None,
        video_path: str = "",
        recordings: list[dict] | None = None,
    ) -> dict[str, Any]:
        defaults = deepcopy(load_global_config("defaults.yml"))
        panorama_defaults = defaults.get("acquisition", {}).get("panorama", {})
        video_defaults = defaults.get("acquisition", {}).get("video", {})
        if frame_interval_seconds is None:
            frame_interval_seconds = float(
                (video_defaults if video_path else panorama_defaults).get(
                    "frame_interval_seconds", 1.0
                )
            )
        if class_set not in {"outdoor", "indoor", "both", "auto"}:
            raise ValueError("Select whether the capture shows the inside, the outside or both")
        if control_points_mode not in {"none", "after_alignment", "automatic", "auto"}:
            raise ValueError("Select whether control points should be used after alignment")
        if capture_type != SCAN and (
                recordings is None or single_source_fields(capture_type, recordings) is not None):
            validate_capture_configuration(
                capture_type,
                image_directory=image_directory,
                panorama_image_directory=panorama_image_directory,
                panorama_video_path=panorama_video_path,
                frame_interval_seconds=frame_interval_seconds,
                video_path=video_path,
            )
        if classification_engine not in {"sam3", "flurseg"}:
            raise ValueError("Select a supported classification model")
        # scene = the user's choice; class_set = the classes the project works with, settled by the run for "auto"
        if capture_type != SCAN:  # a scan has its own choice per project and station (acquisition.scan)
            defaults["classification"]["scene"] = class_set
        class_set = project_class_set(class_set, capture_type)
        defaults["classification"]["class_set"] = class_set
        # FlurSeg is an outdoor model; indoor projects always classify with SAM3.
        defaults["classification"]["engine"] = classification_engine if class_set == "outdoor" else "sam3"
        if splat_enabled is None:
            splat_enabled = default_splat(capture_type, defaults["classification"]["engine"], defaults)
        defaults["splat"]["enabled"] = capture_type != SCAN and bool(splat_enabled)
        # Only SAM3 classifies with text prompts; FlurSeg's 11 classes are fixed by its training.
        if defaults["classification"]["engine"] == "sam3" and is_customized(custom_classes):
            defaults["classification"]["custom_classes"] = normalize_customization(custom_classes, class_set)
        # DXF/IFC exist only for SAM3 projects (default ON there); FlurSeg delivers point clouds only.
        defaults["workflow"]["auto_dxf"] = bool(auto_dxf) and defaults["classification"]["engine"] != "flurseg"
        defaults["workflow"]["control_points_enabled"] = control_points_mode in {"after_alignment", "automatic", "auto"}
        tag_settings = defaults.setdefault("apriltags", {})
        tag_settings.setdefault("outlier_pct", 3.0)
        tag_settings.setdefault("last_printed_id", -1)
        tag_settings["enabled"] = default_apriltags(capture_type) if apriltags_enabled is None else bool(apriltags_enabled)
        defaults["storage"] = {**DEFAULT_STORAGE, **(storage or {})}
        coordinates = defaults["coordinate_systems"]
        is_gps_capture = capture_type == "drone_gps"
        if not is_gps_capture:
            coordinates["input_crs"] = "LOCAL"
            coordinates["working_crs"] = "LOCAL"
            coordinates["export_crs"] = "LOCAL"
        now = datetime.now(timezone.utc).isoformat()
        project = {
            "project": {
                "schema_version": 2,
                "name": name,
                "created_at": now,
                "updated_at": now,
            },
            "paths": {
                "image_directory": image_directory,
                "image_storage": "external_reference",
            },
            "acquisition": {
                "type": capture_type,
                "locked": False,
                "sources": {
                    "image_directory": image_directory,
                    "panorama_image_directory": panorama_image_directory,
                    "panorama_video_path": panorama_video_path,
                    "video_path": video_path,
                },
                "video": {
                    "frame_interval_seconds": float(frame_interval_seconds),
                    "frame_directory": "inputs/video_frames",
                },
                "panorama": {
                    "frame_interval_seconds": frame_interval_seconds,
                    "cubemap_face_size": int(panorama_defaults.get("cubemap_face_size", 0) or 0),
                    "frame_directory": "inputs/panorama_frames",
                    "cubemap_directory": "inputs/cubemap",
                    "manifest_path": "inputs/panorama_manifest.json",
                    "prepared": {
                        "panorama_count": 0,
                        "video_frame_count": 0,
                        "cubemap_image_count": 0,
                    },
                },
                "georeferencing": {
                    "mode": "gps" if is_gps_capture else "local",
                    "rtk_enabled": bool(rtk_enabled and is_gps_capture and not video_path),
                },
            },
            "settings": defaults,
            "workflow": ProjectManager._new_workflow(control_points_mode),
        }
        if recordings is not None:
            apply_recordings(project, recordings)
        return project

    @staticmethod
    def _new_workflow(control_points_mode: str) -> dict[str, str]:
        return {
            "alignment": "not_started",
            "control_points": "not_started" if control_points_mode in {"after_alignment", "automatic", "auto"} else "skipped",
            "dense_cloud": "not_started",
            "classification": "not_started",
            "refinement": "not_started",
            "export": "not_started",
            "control_points_mode": control_points_mode,
        }


def set_apriltag_coordinates(project_directory: Path, project: dict, points: Any, crs: str | None = None) -> None:
    """Store surveyed tag centres, record their CRS and save the project.

    For non-GPS captures the export CRS follows the tag CRS (input/working stay LOCAL) so the
    LAS/DXF export transforms through georeference.json. LOCAL tag coordinates (own survey system in
    metres) keep the export CRS LOCAL; they are rejected for GPS captures.
    """
    georeferencing = (project.get("acquisition") or {}).get("georeferencing") or {}
    if str(crs or "").upper() == "LOCAL" and georeferencing.get("mode") == "gps":
        raise ValueError(LOCAL_CRS_GPS_MESSAGE)
    write_apriltag_coordinates(points, Path(project_directory) / "control_points" / APRILTAG_CSV_NAME)
    settings = project.setdefault("settings", {})
    control = settings.setdefault("control_points", {})
    if crs:
        control["crs"] = crs
    else:
        control.setdefault("crs", "EPSG:2056+5728")
    if georeferencing.get("mode") != "gps":
        settings.setdefault("coordinate_systems", {})["export_crs"] = control["crs"]
    ProjectManager().save(Path(project_directory), project)


def default_apriltags(capture_type: str) -> bool:
    """Camera captures can use tags for scale both indoors and outdoors."""
    return capture_type not in {"drone_gps", "scan"}


def apriltags_enabled(project: dict) -> bool:
    """Whether the project searches AprilTags for scale (missing block -> False)."""
    block = (project.get("settings") or {}).get("apriltags")
    return bool(block.get("enabled", False)) if isinstance(block, dict) else False


# --- Recently opened projects (user config dir, never inside the project) -------------------------------------------


def recent_projects_file() -> Path:
    """``<user config dir>/recent_projects.json``: absolute project path -> ISO time of the last opening."""
    from samcloud.core import secretfile

    return secretfile.config_dir() / RECENT_PROJECTS_FILENAME


def _path_key(project_directory: Path | str) -> str:
    return os.path.normcase(os.path.abspath(str(project_directory)))


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str) and value.strip():
        try:
            moment = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment


def read_recent_projects() -> dict[str, datetime]:
    """Last opening per project (normalised path key). A missing or broken file counts as empty."""
    try:
        raw = json.loads(recent_projects_file().read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, RuntimeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    result: dict[str, datetime] = {}
    for path, value in raw.items():
        moment = _parse_time(value)
        if isinstance(path, str) and path and moment is not None:
            key = _path_key(path)
            if key not in result or moment > result[key]:
                result[key] = moment
    return result


def mark_project_opened(project_directory: Path | str, when: datetime | None = None) -> None:
    """Remember that a project was opened (or created) now. Never raises; the project file stays untouched.

    Each write also drops the entries of project folders that no longer exist."""
    try:
        target = recent_projects_file()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            raw = {}
        entries = {path: value for path, value in raw.items() if isinstance(path, str)} if isinstance(raw, dict) else {}
        moment = _parse_time(when) if when is not None else datetime.now(timezone.utc)
        if moment is None:
            moment = datetime.now(timezone.utc)
        key = _path_key(project_directory)
        # entries of project folders that no longer exist are dropped (only the JSON entry; no folder is touched)
        entries = {path: value for path, value in entries.items()
                   if _path_key(path) != key and os.path.isdir(path)}
        if when is None:
            # Coarse clocks can return the same instant twice: the project opened last must still sort first.
            newest = max((m for v in entries.values() if (m := _parse_time(v))), default=None)
            if newest is not None and moment <= newest:
                moment = newest + timedelta(microseconds=1)
        entries[os.path.abspath(str(project_directory))] = moment.isoformat()
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".recent_projects_", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(entries, file, indent=2, ensure_ascii=False)
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
    except Exception:  # noqa: BLE001 - remembering the order must never break opening a project
        LOGGER.info("could not record the recently opened project", exc_info=True)


def _fallback_time(project_directory: Path) -> float:
    project_file = project_directory / PROJECT_FILENAME
    try:
        data = load_yaml(project_file)
        moment = _parse_time((data.get("project") or {}).get("updated_at")) if isinstance(data, dict) else None
        if moment is not None:
            return moment.timestamp()
    except Exception:  # noqa: BLE001 - a broken project file falls back to its mtime
        pass
    try:
        return project_file.stat().st_mtime
    except OSError:
        return 0.0


def order_projects_by_recent(project_directories: Iterable[Path]) -> list[Path]:
    """Opened projects newest first, then never opened ones by updated_at/mtime newest first, then by name."""
    recent = read_recent_projects()
    opened: list[tuple[datetime, Path]] = []
    never: list[tuple[float, Path]] = []
    for directory in sorted(project_directories, key=lambda path: (path.name.lower(), path.name)):
        moment = recent.get(_path_key(directory))
        if moment is not None:
            opened.append((moment, directory))
        else:
            never.append((_fallback_time(directory), directory))
    # Stable sorts on top of the name order: the name decides only between equal times.
    opened.sort(key=lambda item: item[0], reverse=True)
    never.sort(key=lambda item: item[0], reverse=True)
    return [directory for _, directory in opened] + [directory for _, directory in never]
