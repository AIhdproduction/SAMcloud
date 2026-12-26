# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""List of recordings ("Aufnahmen") of one project: videos and photo folders that are aligned together.

``acquisition.recordings`` in the project file is a list of
``{id, type: video|photos, projection: perspective|equirectangular, path, count, width, height}``.
One source (and the classic 360 pair "one video + one photo folder") is also written to the older
``acquisition.sources`` fields and runs exactly like before. Every other list is a *combined* project: all images
get one COLMAP image root (``inputs/combined``, or ``inputs/cubemap`` next to the cube faces) with one folder per
recording, and ``products/capture_sources.json`` records which image belongs to which recording.

Image names repeat across recordings (``frame_000000.jpg``, ``IMG_0001.jpg``) and some consumers group by file name
(360 faces), so combined files carry the recording id in their name: names AND stems are unique in the project.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from samcloud.acquisition.video import (
    CAMERA_VIDEO_EXTENSIONS,
    PANORAMA_VIDEO_EXTENSIONS,
    CaptureValidationError,
    ProgressCallback,
    expected_frame_count,
    extract_frames,
    find_videos,
    notify_progress,
)

VIDEO, PHOTOS = "video", "photos"
PERSPECTIVE, EQUIRECTANGULAR = "perspective", "equirectangular"
PHOTO_EXTENSIONS = (".jpg", ".jpeg", ".tif", ".tiff", ".png")
PANORAMA_PHOTO_EXTENSIONS = (".jpg", ".jpeg")
COMBINED_DIRECTORY = "inputs/combined"
CUBEMAP_DIRECTORY = "inputs/cubemap"
MANIFEST_NAME = "capture_sources.json"
RECORDING_CAPTURE_TYPES = ("camera", "panorama_360")


class RecordingError(CaptureValidationError):
    """A recording that cannot be used; ``key``/``params`` select the translated text of the form."""

    def __init__(self, key: str, message: str, **params: Any) -> None:
        super().__init__(message)
        self.key, self.params = key, params


# ----------------------------------------------------------------------------------------- project data


def project_recordings(project: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The recordings of a project; projects saved before the list existed are read from their source fields."""
    acquisition = project.get("acquisition") or {}
    stored = acquisition.get("recordings")
    if stored:
        return [dict(item) for item in stored]
    sources = acquisition.get("sources") or {}
    image_directory = sources.get("image_directory") or (project.get("paths") or {}).get("image_directory")
    if acquisition.get("type") == "panorama_360":
        found = [(PHOTOS, EQUIRECTANGULAR, sources.get("panorama_image_directory")),
                 (VIDEO, EQUIRECTANGULAR, sources.get("panorama_video_path"))]
    elif sources.get("video_path"):
        found = [(VIDEO, PERSPECTIVE, sources["video_path"])]
    else:
        found = [(PHOTOS, PERSPECTIVE, image_directory)]
    return with_ids([{"type": kind, "projection": projection, "path": str(path), "count": None, "width": None,
                      "height": None} for kind, projection, path in found if path])


def with_ids(recordings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Number the recordings by position (``video_01``, ``photos_02``): folder and file-name prefix of their images."""
    return [{**item, "id": f"{item['type']}_{index:02d}"} for index, item in enumerate(recordings, start=1)]


def single_source_fields(capture_type: str, recordings: Sequence[Mapping[str, Any]]) -> dict[str, str] | None:
    """The older ``acquisition.sources`` fields when they can express the list, else None (= combined project)."""
    fields = {"image_directory": "", "panorama_image_directory": "", "panorama_video_path": "", "video_path": ""}
    panorama = capture_type == "panorama_360"
    if not panorama and len(recordings) > 1:
        return None
    for item in recordings:
        if (item["projection"] == EQUIRECTANGULAR) != panorama:
            return None
        if panorama:
            key = "panorama_video_path" if item["type"] == VIDEO else "panorama_image_directory"
        else:
            key = "video_path" if item["type"] == VIDEO else "image_directory"
        if fields[key]:
            return None
        fields[key] = str(item["path"])
    return fields


def is_combined(project: Mapping[str, Any]) -> bool:
    acquisition = project.get("acquisition") or {}
    recordings = acquisition.get("recordings")
    return bool(recordings) and single_source_fields(str(acquisition.get("type")), recordings) is None


def combined_directory(capture_type: str) -> str:
    """Project-relative COLMAP image root of a combined project."""
    return CUBEMAP_DIRECTORY if capture_type == "panorama_360" else COMBINED_DIRECTORY


def apply_recordings(project: dict[str, Any], recordings: Sequence[Mapping[str, Any]]) -> None:
    """Store the list and keep the source fields every other part of the application reads in step."""
    acquisition = project.setdefault("acquisition", {})
    capture_type = str(acquisition.get("type"))
    acquisition["recordings"] = with_ids(recordings)
    fields = single_source_fields(capture_type, recordings)
    acquisition.setdefault("sources", {}).update(
        fields or dict.fromkeys(("image_directory", "panorama_image_directory", "panorama_video_path", "video_path"), ""))
    project.setdefault("paths", {})["image_directory"] = (
        fields["image_directory"] if fields else combined_directory(capture_type))


# ------------------------------------------------------------------------------------------- validation


def recording_files(recording: Mapping[str, Any]) -> list[Path]:
    """Videos or photos behind a recording (sorted, empty when nothing usable is there)."""
    panorama = recording.get("projection") == EQUIRECTANGULAR
    location = Path(str(recording["path"]))
    if recording["type"] == VIDEO:
        return find_videos(location, PANORAMA_VIDEO_EXTENSIONS if panorama else CAMERA_VIDEO_EXTENSIONS)
    allowed = PANORAMA_PHOTO_EXTENSIONS if panorama else PHOTO_EXTENSIONS
    return sorted(item for item in location.rglob("*") if item.is_file() and item.suffix.lower() in allowed)


def _pixel_size(recording: Mapping[str, Any], file: Path) -> tuple[int, int]:
    if recording["type"] == PHOTOS:
        from PIL import Image

        try:
            with Image.open(file) as image:
                return int(image.size[0]), int(image.size[1])
        except OSError as error:
            raise RecordingError("unreadable", f"File cannot be read: {file}", path=str(file)) from error
    from samcloud.acquisition.preflight import read_video_info

    info = read_video_info(str(file), CAMERA_VIDEO_EXTENSIONS)
    if info.status != "ok":
        raise RecordingError("unreadable", f"File cannot be read: {file}", path=str(file))
    return info.width, info.height


def is_equirectangular(width: int, height: int) -> bool:
    return height > 0 and abs(width / height - 2.0) <= 0.03


def check_recordings(capture_type: str, recordings: Sequence[Mapping[str, Any]], interval_seconds: float) -> list[dict[str, Any]]:
    """Validate the list against the files on disk and complete it (id, projection, image count, resolution).

    ``projection`` may be missing or ``auto``: in a 360 project 2:1 sources are 360 degree, all others normal cameras.
    Every JPG or MP4 of a 360 degree recording must be 2:1; other formats next to them are not used and named in ``unused``.
    Raises :class:`RecordingError` naming the recording that cannot be used.
    """
    if capture_type not in RECORDING_CAPTURE_TYPES:
        raise RecordingError("drone", "Drone projects use one image directory or one video")
    if not interval_seconds > 0:
        raise RecordingError("interval", "Video frame interval must be greater than zero")
    if not recordings:
        raise RecordingError("empty", "Add at least one video or photo folder")
    checked: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in recordings:
        path = str(item.get("path") or "").strip()
        if item.get("type") not in (VIDEO, PHOTOS):
            raise RecordingError("type", f"Unsupported recording type: {item.get('type')}")
        if not path:
            raise RecordingError("path_missing", "A recording has no path")
        location = Path(path)
        key = str(location.absolute()).casefold()
        if key in seen:
            raise RecordingError("duplicate", f"Recording was added twice: {path}", path=path)
        seen.add(key)
        if not (location.is_dir() if item["type"] == PHOTOS else location.exists()):
            raise RecordingError("not_found", f"Recording was not found: {path}", path=path)
        projection = item.get("projection")
        entry = {"type": item["type"], "path": path,
                 "projection": projection if projection in (PERSPECTIVE, EQUIRECTANGULAR) else PERSPECTIVE}
        files = recording_files({**entry, "projection": PERSPECTIVE})
        if not files:
            raise RecordingError("no_files", f"No usable files in: {path}", path=path)
        if capture_type == "panorama_360" and projection != PERSPECTIVE:
            usable = recording_files({**entry, "projection": EQUIRECTANGULAR})  # all that the 360 preparation reads
            sizes = {file: _pixel_size(entry, file) for file in usable or files}
            normal = [file for file, size in sizes.items() if not is_equirectangular(*size)]
            width, height = max(sizes.values())
            if normal and len(normal) < len(sizes):
                raise RecordingError(
                    "mixed", f"{len(sizes) - len(normal)} files are 360 degree (2:1), {len(normal)} are not, for example "
                    f"{normal[0].name}: {path}", path=path, panoramas=len(sizes) - len(normal), others=len(normal),
                    example=normal[0].name)
            if normal and projection == EQUIRECTANGULAR:
                raise RecordingError("not_2to1", f"360 degree recording is not 2:1 ({width}x{height}): {path}",
                                     path=path, width=width, height=height)
            if not normal:
                if not usable:
                    raise RecordingError("panorama_format", f"360 degree recordings must be MP4 or JPG: {files[0]}",
                                         path=str(files[0]))
                entry["projection"] = EQUIRECTANGULAR
                unused = sorted(set(files) - set(usable))
                if unused:
                    entry["unused"] = {"count": len(unused), "example": unused[0].name}
                files = usable
        if entry["projection"] == PERSPECTIVE or capture_type == "camera":
            entry["projection"] = PERSPECTIVE
            width, height = _pixel_size(entry, files[0])
        count = len(files) if entry["type"] == PHOTOS else expected_frame_count(files, interval_seconds)
        checked.append({**entry, "count": count, "width": width, "height": height})
    if capture_type == "panorama_360" and all(item["projection"] == PERSPECTIVE for item in checked):
        raise RecordingError("no_panorama", "A 360 degree project needs at least one 2:1 video or panorama photo folder")
    return with_ids(checked)


# ---------------------------------------------------------------------------------- command line / plan


def recording_argument(recording: Mapping[str, Any]) -> str:
    """``type:projection:path`` for the pipeline's repeatable ``--recording`` option."""
    return f"{recording['type']}:{recording['projection']}:{recording['path']}"


def parse_recording_argument(value: str) -> dict[str, Any]:
    kind, _, rest = value.partition(":")
    projection, _, path = rest.partition(":")
    if kind not in (VIDEO, PHOTOS) or projection not in (PERSPECTIVE, EQUIRECTANGULAR) or not path:
        raise ValueError(f"Expected type:projection:path, got {value!r}")
    return {"type": kind, "projection": projection, "path": path}


# ------------------------------------------------------------------------------------------ preparation


def _unique_photo_names(recording_id: str, folder: Path, files: Sequence[Path]) -> list[str]:
    """Flat names with the recording id; same names in sub-folders or with another suffix stay distinct by stem."""
    names: list[str] = []
    stems: set[str] = set()
    for file in files:
        relative = file.relative_to(folder)
        base = stem = f"{recording_id}_" + "__".join(relative.with_suffix("").parts)
        number = 2
        while stem.casefold() in stems:
            stem, number = f"{base}__{number}", number + 1
        stems.add(stem.casefold())
        names.append(stem + file.suffix)
    return names


def _copy_photos(recording: Mapping[str, Any], files: Sequence[Path], target: Path, progress) -> list[dict[str, Any]]:
    target.mkdir(parents=True, exist_ok=True)
    images = []
    for file, name in zip(files, _unique_photo_names(str(recording["id"]), Path(str(recording["path"])), files)):
        width, height = _pixel_size(recording, file)
        copy = target / name
        status = file.stat()
        if not (copy.is_file() and copy.stat().st_size == status.st_size and copy.stat().st_mtime_ns == status.st_mtime_ns):
            shutil.copy2(file, copy)  # a copy, never a link: nothing in the project may change the originals
        images.append({"name": f"{target.name}/{name}", "source_path": str(file), "width": width, "height": height})
        progress(name)
    return images


def _extract_video(recording: Mapping[str, Any], files: Sequence[Path], target: Path, interval: float, progress) -> list[dict[str, Any]]:
    frames = extract_frames(files, target, interval, name_prefix=f"{recording['id']}_frame_",
                            progress_callback=lambda _done, _total, detail: progress(detail))
    sizes = {file: _pixel_size({"type": PHOTOS}, next(f.path for f in frames if f.source == file))
             for file in {frame.source for frame in frames}}
    return [{"name": f"{target.name}/{frame.path.name}", "source_path": str(frame.source),
             "time_seconds": round(frame.time_seconds, 6), "width": sizes[frame.source][0],
             "height": sizes[frame.source][1]} for frame in frames]


def prepare_recordings(
    recordings: Sequence[Mapping[str, Any]], capture_type: str, inputs_directory: Path, manifest_path: Path,
    interval_seconds: float, face_size: int = 0, progress_callback: ProgressCallback | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Create the common image root of a combined project at full resolution and write the image -> recording manifest."""
    checked = check_recordings(capture_type, recordings, interval_seconds)
    root = Path(inputs_directory) / PurePosixPath(combined_directory(capture_type)).name
    total = sum(int(item["count"] or 0) * (1 if item["projection"] != EQUIRECTANGULAR else 5 if item["type"] == VIDEO else 2)
                for item in checked)  # see prepare_panorama_inputs
    done = 0.0

    def progress(detail: str, work: float = 1) -> None:
        nonlocal done
        done += work
        notify_progress(progress_callback, min(done, total), total, detail)

    sources: list[dict[str, Any]] = []
    for item in checked:
        if item["projection"] == PERSPECTIVE:
            files = recording_files(item)
            target = root / item["id"]
            images = (_copy_photos(item, files, target, progress) if item["type"] == PHOTOS
                      else _extract_video(item, files, target, interval_seconds, progress))
            sources.append({**item, "count": len(images), "images": images})
        else:
            sources.append(dict(item))
    size = None
    if capture_type == "panorama_360":
        from samcloud.acquisition.panorama import prepare_combined_panoramas

        size = prepare_combined_panoramas(sources, Path(inputs_directory), interval_seconds, face_size, progress)
    manifest = {"version": 1, "capture_type": capture_type, "face_size": size, "sources": sources}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return root, manifest


def load_manifest(products_directory: Path) -> dict[str, Any] | None:
    """``products/capture_sources.json`` of a combined project, None for every other project."""
    try:
        value = json.loads((Path(products_directory) / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) and value.get("sources") else None


def image_units(source: Mapping[str, Any]) -> list[list[str]]:
    """Images of a recording taken at the same moment: the six cube faces of a panorama, otherwise one image each."""
    units: dict[Any, list[str]] = {}
    for image in source["images"]:
        units.setdefault(image.get("panorama", image["name"]), []).append(image["name"])
    return list(units.values())
