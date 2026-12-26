# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Prepare equirectangular 360 degree media for the COLMAP workflow."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from samcloud.acquisition.video import (
    PANORAMA_VIDEO_EXTENSIONS,
    CaptureValidationError,
    ProgressCallback,
    expected_frame_count,
    drone_video_records,
    extract_frames,
    find_videos,
    notify_progress as _notify,
    video_extensions,
)

CAPTURE_TYPES = ("drone_gps", "camera", "panorama_360")
PANORAMA_IMAGE_EXTENSIONS = (".jpg", ".jpeg")
CUBEMAP_FACE_NAMES = ("front", "right", "back", "left", "up", "down")
CUBEMAP_LAYOUT_VERSION = 2


def expected_video_frame_count(video_path: Path, interval_seconds: float) -> int | None:
    """Frames at the fixed interval, or None when the video does not tell. A lower bound: ``extract_video_frames`` adds
    frames while the camera moves fast, up to :func:`max_panorama_frames` (the exact count is known after its first pass)."""
    return expected_frame_count([Path(video_path)], interval_seconds)


def panorama_prepare_seconds(width: int | None, video_frames: int, panoramas: int) -> float:
    """Expected time to read ``video_frames`` and to render the cube faces of ``panoramas``, all ``width`` pixels wide.
    Measured at 7680 px on 32 threads next to a running project: 0.096 s per video frame, 1.66 s per panorama."""
    size = ((width or 5760) / 7680) ** 2
    return size * (0.096 * video_frames + 1.66 * panoramas)


def max_panorama_frames() -> int:
    """Panoramas whose cube faces still get exhaustive matching, the safest way to recognise places."""
    from samcloud.colmap.alignment import PANORAMA_EXHAUSTIVE_MAX_IMAGES

    return PANORAMA_EXHAUSTIVE_MAX_IMAGES // len(CUBEMAP_FACE_NAMES)


@dataclass(frozen=True)
class PreparedPanoramaInputs:
    """Project-owned paths and source counts created for a 360 degree job."""

    cubemap_directory: Path
    manifest_path: Path
    panorama_count: int
    video_frame_count: int
    cubemap_image_count: int
    face_size: int


def validate_capture_configuration(
    capture_type: str,
    image_directory: str = "",
    panorama_image_directory: str = "",
    panorama_video_path: str = "",
    frame_interval_seconds: float = 1.0,
    *,
    check_paths: bool = False,
    video_path: str = "",
) -> None:
    """Validate the selected acquisition mode without changing project data.

    A camera or drone project uses either an image directory or a video source.
    """
    if capture_type not in CAPTURE_TYPES:
        raise CaptureValidationError("Select a supported capture type")
    if not math.isfinite(frame_interval_seconds) or frame_interval_seconds <= 0:
        raise CaptureValidationError("Video frame interval must be greater than zero")

    if capture_type == "panorama_360":
        if not panorama_image_directory and not panorama_video_path:
            raise CaptureValidationError(
                "Select a 360 degree video, a folder of 360 degree videos, a panorama image directory, or a combination"
            )
        if panorama_video_path:
            video_location = Path(panorama_video_path)
            is_directory = video_location.is_dir()
            if not is_directory and video_location.suffix and (
                video_location.suffix.lower() not in PANORAMA_VIDEO_EXTENSIONS
            ):
                raise CaptureValidationError("360 degree video must be an exported MP4 file")
            if check_paths:
                if is_directory:
                    if not find_videos(video_location, PANORAMA_VIDEO_EXTENSIONS):
                        raise CaptureValidationError("Selected 360 degree video folder contains no MP4 videos")
                elif not video_location.is_file():
                    raise CaptureValidationError("Selected 360 degree video file was not found")
        if check_paths and panorama_image_directory and not Path(panorama_image_directory).is_dir():
            raise CaptureValidationError("Selected panorama image directory was not found")
        return

    if image_directory and video_path:
        raise CaptureValidationError("Select either an image directory or a video, not both")
    if not image_directory and not video_path:
        raise CaptureValidationError("Select an image directory or a video before creating the project")
    if video_path:
        video_location = Path(video_path)
        extensions = video_extensions(capture_type)
        if video_location.suffix and not video_location.is_dir() and (
            video_location.suffix.lower() not in extensions
        ):
            raise CaptureValidationError(
                "Video must be one of: " + ", ".join(extensions)
            )
        if check_paths:
            videos = find_videos(video_location, extensions)
            if not videos:
                raise CaptureValidationError("Selected video was not found or the folder contains no videos")
            if capture_type == "drone_gps":
                for video in videos:
                    drone_video_records(video)
        return
    if check_paths and not Path(image_directory).is_dir():
        raise CaptureValidationError("Selected image directory was not found")


def find_panorama_images(directory: Path) -> list[Path]:
    """Return supported panorama photos in a stable order."""
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in PANORAMA_IMAGE_EXTENSIONS
    )


def validate_panorama_images(image_paths: Iterable[Path]) -> list[Path]:
    """Ensure that every selected panorama is a readable 2:1 image."""
    valid_paths: list[Path] = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise CaptureValidationError(f"Panorama image cannot be read: {image_path.name}")
        height, width = image.shape[:2]
        if height == 0 or abs((width / height) - 2.0) > 0.03:
            raise CaptureValidationError(
                f"Panorama image must use a 2:1 equirectangular format: {image_path.name}"
            )
        valid_paths.append(image_path)
    if not valid_paths:
        raise CaptureValidationError("No JPG panorama images were found in the selected directory")
    return valid_paths


def _require_2to1(frame: np.ndarray) -> None:
    height, width = frame.shape[:2]
    if height == 0 or abs((width / height) - 2.0) > 0.03:
        raise CaptureValidationError("360 degree video frames must use a 2:1 equirectangular format")


def extract_video_frames(
    video_path: Path, output_directory: Path, interval_seconds: float,
    progress_callback: ProgressCallback | None = None,
    *,
    max_frames: int | None = None,
    analysis_callback: ProgressCallback | None = None,
) -> list[Path]:
    """Extract equirectangular frames: one per interval plus extra ones while the camera moves or turns fast,
    each the sharpest near its target time (``pick="motion"`` of :func:`extract_frames`; a fixed 1 s spacing left too little overlap on stairs), at most
    ``max_frames`` (default :func:`max_panorama_frames`) unless the interval frames alone are more.

    ``progress_callback(kept, expected, detail)`` reports every kept frame; ``expected`` is the selected count.
    """
    frames = extract_frames(
        [Path(video_path)], output_directory, interval_seconds,
        pick="motion", frame_check=_require_2to1, progress_callback=progress_callback,
        label="360 degree video", max_frames=max_panorama_frames() if max_frames is None else max_frames,
        analysis_callback=analysis_callback,
    )
    return [frame.path for frame in frames]


def cubemap_face_directions(
    horizontal: np.ndarray, vertical: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return unnormalised equirectangular directions for cubemap pixels."""
    return {
        "front": (horizontal, -vertical, np.ones_like(horizontal)),
        "right": (np.ones_like(horizontal), -vertical, -horizontal),
        "back": (-horizontal, -vertical, -np.ones_like(horizontal)),
        "left": (-np.ones_like(horizontal), -vertical, horizontal),
        "up": (horizontal, np.ones_like(horizontal), vertical),
        "down": (horizontal, -np.ones_like(horizontal), -vertical),
    }


def equirectangular_to_cubemap(image: np.ndarray, face_size: int) -> dict[str, np.ndarray]:
    """Render six 90 degree perspective views from a 2:1 panorama."""
    if face_size <= 0:
        raise ValueError("Cubemap face size must be greater than zero")
    height, width = image.shape[:2]
    if height == 0 or abs((width / height) - 2.0) > 0.03:
        raise CaptureValidationError("Cubemap input must be a readable 2:1 equirectangular image")

    coordinates = np.linspace(-1.0, 1.0, face_size, dtype=np.float32)
    horizontal, vertical = np.meshgrid(coordinates, coordinates)
    directions = cubemap_face_directions(horizontal, vertical)
    faces: dict[str, np.ndarray] = {}
    for face_name, (x_axis, y_axis, z_axis) in directions.items():
        norm = np.sqrt(x_axis**2 + y_axis**2 + z_axis**2)
        x_axis, y_axis, z_axis = x_axis / norm, y_axis / norm, z_axis / norm
        longitude = np.arctan2(x_axis, z_axis)
        latitude = np.arcsin(y_axis)
        map_x = ((longitude / (2 * np.pi)) + 0.5) * (width - 1)
        map_y = (0.5 - (latitude / np.pi)) * (height - 1)
        faces[face_name] = cv2.remap(
            image,
            map_x.astype(np.float32),
            map_y.astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
    return faces


def native_face_size(panorama_width: int) -> int:
    """Cubemap face side matching the equirectangular resolution (width / 4, multiple of 8)."""
    return max(8, int(round(panorama_width / 4 / 8)) * 8)


def _write_cubemap(
    image_paths: list[Path], source_kind: dict[Path, str], cubemap_directory: Path, face_size: int,
    progress_callback: ProgressCallback | None, *, cap_at_native: bool = True,
) -> tuple[int, list[dict[str, object]]]:
    """Render the six faces of every panorama; returns the face size used and the manifest entries."""
    cubemap_directory.mkdir(parents=True, exist_ok=True)
    # COLMAP groups matching image suffixes after an image prefix into one
    # frame. The per-face folders provide those prefixes without touching a
    # legacy flat cubemap that may still be present in an existing project.
    for face_name in CUBEMAP_FACE_NAMES:
        (cubemap_directory / face_name).mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, object]] = []
    source_total = len(image_paths)
    for source_index, image_path in enumerate(image_paths):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise CaptureValidationError(f"Panorama image cannot be read: {image_path.name}")
        if source_index == 0 and cap_at_native:
            # 0 = native; larger requests are capped at native (upscaling adds no detail)
            native = native_face_size(image.shape[1])
            face_size = native if face_size <= 0 else min(face_size, native)
        source_id = f"panorama_{source_index:06d}"
        face_records = []
        for face_name, face_image in equirectangular_to_cubemap(image, face_size).items():
            face_path = cubemap_directory / face_name / f"{source_id}.jpg"
            if not cv2.imwrite(str(face_path), face_image):
                raise CaptureValidationError(f"Cubemap face could not be written: {face_path.name}")
            face_records.append({
                "name": face_name,
                "path": face_path.relative_to(cubemap_directory).as_posix(),
            })
        manifest_entries.append(
            {
                "source_id": source_id,
                "source_path": str(image_path),
                "source_kind": source_kind[image_path],
                "faces": face_records,
            }
        )
        _notify(progress_callback, source_total + source_index + 1, 2 * source_total,
                f"Würfelflächen {source_index + 1}/{source_total}")
    return face_size, manifest_entries


def _write_panorama_manifest(
    manifest_path: Path, frame_interval_seconds: float, face_size: int, entries: list[dict[str, object]],
) -> None:
    manifest_path.write_text(
        json.dumps(
            {
                "cubemap_layout_version": CUBEMAP_LAYOUT_VERSION,
                "cubemap_layout": "face_subdirectories",
                "frame_interval_seconds": frame_interval_seconds,
                "face_size": face_size,
                "panoramas": entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _analysis_progress(progress: Callable[..., None], frames: int) -> ProgressCallback:
    """Turns "frames read of all" into the added work: 2 per expected panorama over the whole analysis."""
    reported = 0.0

    def analysed(read: int, total: int, detail: str) -> None:
        nonlocal reported
        work = 2 * frames * read / total
        progress(detail, work - reported)
        reported = work

    return analysed


def prepare_combined_panoramas(
    sources: list[dict[str, object]], project_inputs_directory: Path, frame_interval_seconds: float,
    face_size: int, progress: Callable[..., None],
) -> int:
    """Cube faces of all 360 degree recordings of a combined project (``samcloud.acquisition.recordings``).

    Fills ``images`` of every equirectangular entry of ``sources`` (the normal recordings are already prepared) and
    returns the face size: native for the widest recording, because all faces share one calibrated rig.
    ``progress(detail, work)`` counts 5 per video frame (see :func:`prepare_panorama_inputs`) and 2 per photo.
    """
    from samcloud.acquisition.recordings import EQUIRECTANGULAR, VIDEO, recording_files

    panoramas = [source for source in sources if source["projection"] == EQUIRECTANGULAR]
    budget = max_panorama_frames() - sum(len(source.get("images") or []) for source in sources) // len(CUBEMAP_FACE_NAMES)
    files_of = {id(source): recording_files(source) for source in panoramas}
    budget -= sum(len(files_of[id(source)]) for source in panoramas if source["type"] != VIDEO)
    videos_left = sum(source["type"] == VIDEO for source in panoramas)
    image_paths: list[Path] = []
    source_kind: dict[Path, str] = {}
    owner: list[dict[str, object]] = []
    videos: dict[str, str] = {}
    for source in panoramas:
        files = files_of[id(source)]
        if source["type"] == VIDEO:
            frames = extract_frames(
                files, project_inputs_directory / "panorama_frames" / str(source["id"]), frame_interval_seconds,
                pick="motion", frame_check=_require_2to1, label="360 degree video",
                max_frames=max(0, budget // videos_left), name_prefix=f"{source['id']}_frame_",
                progress_callback=lambda _done, _total, detail: progress(detail),
                analysis_callback=_analysis_progress(progress, int(source["count"] or 0)),
            )
            files = [frame.path for frame in frames]
            videos.update({str(frame.path): str(frame.source) for frame in frames})
            budget, videos_left = budget - len(files), videos_left - 1
        else:
            validate_panorama_images(files)
        source["count"] = len(files)
        image_paths.extend(files)
        source_kind.update({path: "video_frame" if source["type"] == VIDEO else "photo" for path in files})
        owner.extend([source] * len(files))
    native = native_face_size(max(int(source["width"]) for source in panoramas))
    size, entries = _write_cubemap(
        image_paths, source_kind, project_inputs_directory / "cubemap", native if face_size <= 0 else min(face_size, native),
        lambda _done, _total, detail: progress(detail, 2), cap_at_native=False,
    )
    for source in panoramas:
        source["images"] = []
    for source, entry in zip(owner, entries):
        entry["recording"] = source["id"]
        if entry["source_path"] in videos:
            entry["video"] = videos[entry["source_path"]]
        source["images"].extend(  # type: ignore[attr-defined]
            {"name": face["path"], "panorama": entry["source_id"], "source_path": entry["source_path"],
             "width": size, "height": size}
            for face in entry["faces"]  # type: ignore[attr-defined]
        )
    _write_panorama_manifest(project_inputs_directory / "panorama_manifest.json", frame_interval_seconds, size, entries)
    return size


def prepare_panorama_inputs(
    panorama_image_directory: str,
    panorama_video_path: str,
    project_inputs_directory: Path,
    frame_interval_seconds: float = 1.0,
    face_size: int = 0,
    progress_callback: ProgressCallback | None = None,
) -> PreparedPanoramaInputs:
    """Create video frames, cubemap images, and an origin manifest for COLMAP.

    ``face_size`` 0 means native: a quarter of the first panorama's width
    (5760 px -> 1440 px), the resolution a 90 degree face really contains.
    Larger values are capped at native. The default is native, so every
    camera keeps its full resolution (e.g. 7680 px -> 1920 px).

    ``progress_callback(done, total, detail)`` reports one combined stage:
    a video frame counts 5 (analysis of the video 2, extraction 1, cubemap faces 2,
    about their share of the time at 7680 px), a photo 2. Callback errors are ignored.
    """
    validate_capture_configuration(
        "panorama_360",
        panorama_image_directory=panorama_image_directory,
        panorama_video_path=panorama_video_path,
        frame_interval_seconds=frame_interval_seconds,
        check_paths=True,
    )
    project_inputs_directory.mkdir(parents=True, exist_ok=True)
    frame_directory = project_inputs_directory / "panorama_frames"
    cubemap_directory = project_inputs_directory / "cubemap"
    manifest_path = project_inputs_directory / "panorama_manifest.json"

    image_paths: list[Path] = []
    source_kind: dict[Path, str] = {}
    if panorama_image_directory:
        photo_paths = validate_panorama_images(find_panorama_images(Path(panorama_image_directory)))
        image_paths.extend(photo_paths)
        source_kind.update({path: "photo" for path in photo_paths})
    photo_count = len(image_paths)
    extracted_frames: list[Path] = []
    video_of: dict[str, str] = {}
    if panorama_video_path:
        video_folder = Path(panorama_video_path).is_dir()
        video_cap = max(0, max_panorama_frames() - photo_count)  # photos and video frames share the matching budget
        expected = 0  # interval frames; the analysis may select more

        def analysis_progress(read: int, total: int, detail: str) -> None:
            nonlocal expected
            expected = expected or expected_frame_count(videos, frame_interval_seconds) or 1
            _notify(progress_callback, 2 * expected * read / total, 2 * photo_count + 5 * expected, detail)

        def video_progress(kept: int, selected: int, detail: str) -> None:
            _notify(progress_callback, 2 * selected + kept, 2 * photo_count + 5 * selected, detail)

        videos = find_videos(panorama_video_path, PANORAMA_VIDEO_EXTENSIONS) if video_folder else [Path(panorama_video_path)]
        if video_folder:
            frames = extract_frames(
                videos, frame_directory, frame_interval_seconds, pick="motion", frame_check=_require_2to1,
                progress_callback=video_progress, analysis_callback=analysis_progress, label="360 degree video", max_frames=video_cap,
            )
            extracted_frames = [frame.path for frame in frames]
            video_of = {str(frame.path): str(frame.source) for frame in frames}
        else:
            extracted_frames = extract_video_frames(
                videos[0], frame_directory, frame_interval_seconds, progress_callback=video_progress,
                max_frames=video_cap, analysis_callback=analysis_progress,
            )
            video_of = {str(path): str(videos[0]) for path in extracted_frames}
        image_paths.extend(extracted_frames)
        source_kind.update({path: "video_frame" for path in extracted_frames})

    def cubemap_progress(done: int, total: int, detail: str) -> None:
        _notify(progress_callback, 3 * len(extracted_frames) + 2 * done - total, 2 * photo_count + 5 * len(extracted_frames), detail)

    face_size, manifest_entries = _write_cubemap(image_paths, source_kind, cubemap_directory, face_size, cubemap_progress)
    for entry in manifest_entries:
        if entry["source_path"] in video_of:
            entry["video"] = video_of[entry["source_path"]]
    _write_panorama_manifest(manifest_path, frame_interval_seconds, face_size, manifest_entries)
    return PreparedPanoramaInputs(
        cubemap_directory=cubemap_directory,
        manifest_path=manifest_path,
        panorama_count=len(image_paths),
        video_frame_count=len(extracted_frames),
        cubemap_image_count=len(manifest_entries) * len(CUBEMAP_FACE_NAMES),
        face_size=face_size,
    )
