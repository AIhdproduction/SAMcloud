# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Video discovery, frame extraction and DJI telemetry.

One generic extraction routine serves two consumers: camera or drone videos (one target time per interval) and
360 degree videos (the same plus extra targets while the view moves fast, 2:1 check). Both keep the sharpest
frame within +/-PICK_TOLERANCE_SECONDS of every target. Frames of several videos are numbered continuously as
``frame_000000.jpg``, ``frame_000001.jpg`` ...
"""

from __future__ import annotations

import functools
import json
import math
import re
import threading
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime as DateTime
from io import BytesIO
from itertools import count
from operator import attrgetter
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

import cv2
import numpy as np
from PIL import ExifTags, Image
from PIL.TiffImagePlugin import IFDRational

CAMERA_VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".avi", ".mkv")
PANORAMA_VIDEO_EXTENSIONS = (".mp4",)
VIDEO_FRAMES_RELATIVE_DIRECTORY = "inputs/video_frames"
VIDEO_FRAMES_MANIFEST_NAME = "video_frames_manifest.json"
SHARPNESS_LONG_SIDE = 640
# The sharpest frame this close to a target time is kept (less when the neighbouring targets are nearer than twice this).
PICK_TOLERANCE_SECONDS = 0.5
# pick="motion": an extra frame once the image content moved this share of the frame width since the last kept frame
# (2 % = 13 px at 640 px; on a 360 capture in a stairwell that is ~0.3 m of walking, where COLMAP still finds 2-3x the
# matches of the 1 s spacing), but at most every interval / MOTION_MIN_GAP_DIVISOR.
MOTION_MAX_SHIFT = 0.02
MOTION_MIN_GAP_DIVISOR = 4
MOTION_THUMB_WIDTH = 640
# A long video is analysed in up to this many parts at the same time, as far as the free memory allows. shortcut: every part
# has 16 decoder threads and more parts were slower on 32 threads. Raise it with the number of cores.
SCAN_PARTS = 3
SCAN_PART_BYTES_PER_PIXEL = 78  # 2.3 GB at 7680 x 3840, measured
MIN_SCAN_PART_FRAMES = 300
_STALE_FRAME_PATTERN = re.compile(r"^frame_\d{6}\.jpg$")


class CaptureValidationError(ValueError):
    """Raised when a capture source cannot be processed safely."""


ProgressCallback = Callable[[int, int, str], None]


def notify_progress(callback: ProgressCallback | None, done: int, total: int, detail: str) -> None:
    """Call a progress callback; a failing callback must never break the preparation."""
    if callback is None:
        return
    try:
        callback(int(done), int(total), detail)
    except Exception:
        pass


@dataclass(frozen=True)
class ExtractedFrame:
    """One frame written to disk and where it came from."""

    path: Path
    source: Path
    time_seconds: float


@dataclass(frozen=True)
class PreparedVideoFrames:
    """Result of extracting the frames of a camera video source."""

    frames_directory: Path
    frame_count: int
    video_count: int
    manifest_path: Path


@dataclass(frozen=True)
class DjiSrtRecord:
    start_seconds: float
    end_seconds: float
    frame_count: int | None
    lat: float
    lon: float
    abs_alt: float | None
    rel_alt: float | None
    datetime: DateTime | None
    focal_len: float | None


_TIME = r"\d+:\d{2}:\d{2}[,.]\d{1,3}"
_CUE = re.compile(rf"^\s*({_TIME})\s*-->\s*({_TIME})", re.MULTILINE)
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_FIELDS = re.compile(rf"\b(latitude|longitude|abs_alt|altitude|rel_alt|focal_len)\s*:\s*({_NUMBER})(?=\s|\]|$)", re.I)
_GPS = re.compile(rf"\bGPS\s*\(\s*({_NUMBER})\s*,\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)", re.I)
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?")


def _cue_seconds(stamp: str) -> float:
    hours, minutes, seconds = stamp.replace(",", ".").split(":")
    whole, fraction = seconds.split(".")
    total = int(hours) * 3600 + int(minutes) * 60 + int(whole)
    return (total * 1000 + int(fraction.ljust(3, "0"))) / 1000


def parse_dji_srt(path: str | Path) -> list[DjiSrtRecord]:
    """Read timestamped GPS fixes. Cue boundaries preserve gaps in telemetry."""
    path = Path(path)
    try:
        data = path.read_bytes()
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        content = data.decode(encoding).replace("\r\n", "\n")
    except (OSError, UnicodeError) as error:
        raise CaptureValidationError(f"SRT-Datei konnte nicht gelesen werden: {path.name}") from error
    records = []
    for block in re.split(r"\n[ \t]*\n", content):
        cue = _CUE.search(block)
        if not cue:
            continue
        start, end = map(_cue_seconds, cue.groups())
        fields = {key.lower(): float(value) for key, value in _FIELDS.findall(block)}
        lat, lon = fields.get("latitude"), fields.get("longitude")
        alt = fields.get("abs_alt", fields.get("altitude"))
        if (lat is None or lon is None) and (gps := _GPS.search(block)):
            lon, lat, alt = map(float, gps.groups())
        if not lat or not lon or abs(lat) > 90 or abs(lon) > 180 or end <= start:
            continue
        count = re.search(r"\bFrameCnt\s*:\s*(\d+)", block, re.I) or re.match(r"\s*(\d+)\s*\n", block)
        date = _DATE.search(block)
        try:
            recorded = DateTime.fromisoformat(date[0]) if date else None
        except ValueError:
            recorded = None
        records.append(DjiSrtRecord(
            start_seconds=start, end_seconds=end, frame_count=int(count[1]) if count else None,
            lat=lat, lon=lon, abs_alt=alt if alt is not None and math.isfinite(alt) else None,
            rel_alt=fields.get("rel_alt"), datetime=recorded, focal_len=fields.get("focal_len"),
        ))
    return sorted(records, key=attrgetter("start_seconds"))


def srt_record_for_time(records: list[DjiSrtRecord], time_seconds: float) -> DjiSrtRecord | None:
    """Find the nearest cue start in covered footage, without crossing a gap in GPS fixes."""
    index = bisect_right(records, time_seconds, key=attrgetter("start_seconds"))
    if not index or time_seconds >= records[index - 1].end_seconds:
        return None
    previous = records[index - 1]
    if index < len(records):
        following = records[index]
        if (following.start_seconds <= previous.end_seconds
                and following.start_seconds - time_seconds < time_seconds - previous.start_seconds):
            return following
    return previous


def _gps_exif(
    lat: float, lon: float, alt: float, recorded: DateTime | None, focal_len: float | None, exif: Image.Exif,
) -> Image.Exif:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180 and math.isfinite(alt)):
        raise CaptureValidationError("GPS coordinates or altitude are out of range")

    def dms(value: float) -> tuple[IFDRational, IFDRational, IFDRational]:
        degrees, remainder = divmod(round(abs(value) * 3_600_000_000), 3_600_000_000)
        minutes, seconds = divmod(remainder, 60_000_000)
        return IFDRational(degrees), IFDRational(minutes), IFDRational(seconds, 1_000_000)

    gps = ExifTags.GPS
    exif[ExifTags.IFD.GPSInfo] = {
        gps.GPSLatitudeRef: "S" if lat < 0 else "N",
        gps.GPSLatitude: dms(lat),
        gps.GPSLongitudeRef: "W" if lon < 0 else "E",
        gps.GPSLongitude: dms(lon),
        gps.GPSAltitudeRef: bytes([int(alt < 0)]),
        gps.GPSAltitude: IFDRational(round(abs(alt) * 1000), 1000),
    }
    exif[ExifTags.Base.Make] = "DJI"
    details = exif.get_ifd(ExifTags.IFD.Exif)
    if recorded:
        details[ExifTags.Base.DateTimeOriginal] = recorded.strftime("%Y:%m:%d %H:%M:%S")
    if focal_len is not None and math.isfinite(focal_len) and focal_len > 0:
        details[ExifTags.Base.FocalLength] = IFDRational(focal_len)
    if details:
        exif[ExifTags.IFD.Exif] = details
    return exif


def write_gps_exif(
    jpg_path: Path, lat: float, lon: float, alt: float, datetime: DateTime | None = None, focal_len: float | None = None,
) -> None:
    """Write DJI GPS metadata to an existing JPEG."""
    with Image.open(jpg_path) as photo, BytesIO() as output:
        exif = _gps_exif(lat, lon, alt, datetime, focal_len, photo.getexif())
        photo.save(output, format="JPEG", quality="keep", exif=exif)
        data = output.getvalue()
    Path(jpg_path).write_bytes(data)


def video_extensions(capture_type: str) -> tuple[str, ...]:
    return (".mp4",) if capture_type == "drone_gps" else CAMERA_VIDEO_EXTENSIONS


def drone_video_records(video: Path) -> list[DjiSrtRecord]:
    """Read the matching sidecar and verify it contains an absolute GPS position."""
    try:
        candidates = [
            path for path in video.parent.iterdir()
            if path.suffix.lower() == ".srt" and path.stem.casefold() == video.stem.casefold() and path.is_file()
        ]
    except OSError as error:
        raise CaptureValidationError(f"SRT-Datei für {video.name} konnte nicht gesucht werden") from error
    if not candidates:
        raise CaptureValidationError(f"Passende SRT-Datei fehlt für {video.name}")
    if len(candidates) > 1:
        raise CaptureValidationError(f"Mehrere passende SRT-Dateien für {video.name}")
    records = parse_dji_srt(candidates[0])
    if not any(r.abs_alt is not None for r in records):
        raise CaptureValidationError(f"Keine gültigen GPS-Daten mit absoluter Höhe in {candidates[0].name}")
    return records


# ------------------------------------------------------------------------------------------ discovery


def find_videos(source: str | Path, extensions: Iterable[str]) -> list[Path]:
    """Videos of ``source``: the file itself, or every matching file below a folder (sorted)."""
    allowed = {extension.lower() for extension in extensions}
    try:
        path = Path(source)
        if path.is_file():
            return [path] if path.suffix.lower() in allowed else []
        if path.is_dir():
            found = [
                item for item in path.rglob("*")
                if item.is_file() and item.suffix.lower() in allowed
            ]
            return sorted(found, key=lambda item: item.relative_to(path).as_posix().lower())
    except (OSError, ValueError):
        pass
    return []


def _video_header(video: Path) -> tuple[float, float] | None:
    """(frame count, frames per second) of a video header, None when unusable."""
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            return None
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        frames_per_second = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    try:
        frame_count = float(frame_count)
        frames_per_second = float(frames_per_second)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(frame_count) or not math.isfinite(frames_per_second):
        return None
    if frame_count <= 0 or frames_per_second <= 0:
        return None
    return frame_count, frames_per_second


def window_frame_count(frame_count: float, frames_per_second: float, interval_seconds: float) -> int:
    """Number of interval points (= kept frames) of one video."""
    interval_frames = max(1, round(frames_per_second * interval_seconds))
    return int((int(frame_count) - 1) // interval_frames) + 1


def expected_frame_count(videos: Iterable[Path], interval_seconds: float) -> int | None:
    """Frames ``extract_frames`` keeps over all videos, None when no video reports a frame count."""
    total = 0
    known = False
    for video in videos:
        header = _video_header(Path(video))
        if header is None:
            continue
        known = True
        total += window_frame_count(header[0], header[1], interval_seconds)
    return total if known else None


def video_frame_total(videos: Iterable[Path]) -> int:
    """All frames of the videos as their headers report them (0 for a video without a frame count)."""
    return sum(int((_video_header(Path(video)) or (0, 0))[0]) for video in videos)


# ---------------------------------------------------------------------------------------- extraction

# Upper bound of the "discarded" entries kept in the manifest (long videos would otherwise bloat it).
MAX_DISCARDED_IN_MANIFEST = 20000


def frame_sharpness(frame: Any) -> float:
    """Variance of the Laplacian of the grayscale frame, downscaled to a long side of at most 640 px."""
    gray = frame if getattr(frame, "ndim", 3) == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    longest = max(height, width)
    if longest > SHARPNESS_LONG_SIDE:
        scale = SHARPNESS_LONG_SIDE / longest
        gray = cv2.resize(
            gray, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA
        )
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def motion_reference(frame: Any) -> tuple[Any, Any] | None:
    """Grey thumbnail (MOTION_THUMB_WIDTH wide) and its corners for :func:`motion_shift`; None without trackable texture.
    Corners come from the middle 60 % of the rows (equirectangular poles are stretched)."""
    gray = frame if getattr(frame, "ndim", 3) == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    scale = MOTION_THUMB_WIDTH / max(width, 1)
    gray = cv2.resize(gray, (MOTION_THUMB_WIDTH, max(8, round(height * scale))), interpolation=cv2.INTER_AREA)
    band = np.zeros_like(gray)
    band[gray.shape[0] // 5: gray.shape[0] * 4 // 5] = 255
    corners = cv2.goodFeaturesToTrack(gray, 300, 0.01, 8, mask=band)
    if corners is None or len(corners) < 20:
        return None
    return gray, corners


def motion_shift(reference: tuple[Any, Any], frame: Any) -> float:
    """Median corner displacement from ``reference`` to ``frame`` as a share of the frame width (inf when most corners
    are lost: the view changed too much)."""
    gray, corners = reference
    current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if getattr(frame, "ndim", 3) == 3 else frame
    current = cv2.resize(current, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(gray, current, corners, None, winSize=(21, 21), maxLevel=4)
    tracked = status.ravel() == 1
    if tracked.sum() < max(10, len(corners) // 2):
        return math.inf
    delta = (moved[tracked] - corners[tracked]).reshape(-1, 2)
    return float(np.median(np.hypot(delta[:, 0], delta[:, 1]))) / gray.shape[1]


def _open_video(video: Path, label: str) -> tuple[Any, float]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise CaptureValidationError(f"{label} cannot be opened: {video.name}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise CaptureValidationError(f"{label} does not provide a valid frame rate: {video.name}")
    return capture, fps


def _scan_part(
    video: Path, label: str, first: int, last: int | None, window: int, min_gap: int, seen: Callable[[], None],
) -> tuple[list[tuple[int, float]], list[float]]:
    """Motion steps of the candidates and sharpness of all frames from ``first`` to before ``last`` (None: to the end)."""
    capture, _ = _open_video(video, label)
    steps: list[tuple[int, float]] = []
    scores: list[float] = []
    reference: tuple[Any, Any] | None = None
    frame: Any = None
    try:
        if first and not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            return steps, scores
        for index in count(first) if last is None else range(first, last):
            success, frame = capture.read(frame)  # the same memory again: a new 8K image costs more than its decoding
            if not success:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scores.append(frame_sharpness(gray))
            if index % min_gap == 0 or index % window == 0:
                steps.append((index, 0.0 if reference is None else min(motion_shift(reference, gray), 1.0)))
                reference = motion_reference(gray)
            seen()
    finally:
        capture.release()
    return steps, scores


def scan_parts(pixels: float, frames: int, available_bytes: int) -> int:
    """Parts of a video read at the same time: a fifth of the free memory stays free."""
    fitting = int(0.8 * available_bytes / (SCAN_PART_BYTES_PER_PIXEL * max(pixels, 1)))
    return max(1, min(SCAN_PARTS, fitting)) if frames >= SCAN_PARTS * MIN_SCAN_PART_FRAMES else 1


def scan_video(
    video: Path, interval_seconds: float, label: str = "Video", on_frame: Callable[[int], None] | None = None,
) -> tuple[int, int, list[tuple[int, float]], list[float]]:
    """First pass of ``pick="motion"``: (window, min_gap, [(frame index, motion since the previous candidate)], sharpness
    of every frame). Candidates are every min_gap-th and every window-th frame. Motion is :func:`motion_shift` as a share of
    the width, capped at 1.0 (lost tracking); 0 after a frame without texture. ``on_frame(count)`` is called for every frame.

    A long video is read in :func:`scan_parts` parts at the same time. Every part also reads the first two frames of the next one: if
    their sharpness differs (or is the same twice, which proves nothing), the video is read again in one go.
    """
    capture, fps = _open_video(video, label)
    pixels = capture.get(cv2.CAP_PROP_FRAME_WIDTH) * capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    capture.release()
    window = max(1, round(fps * interval_seconds))
    min_gap = max(1, window // MOTION_MIN_GAP_DIVISOR)
    frames = int((_video_header(video) or (0, 0))[0])
    lock = threading.Lock()
    done = 0

    def seen() -> None:
        nonlocal done
        with lock:
            done += 1
            if on_frame is not None:
                on_frame(done)

    import psutil  # here, so that the app opens without it

    count_parts = scan_parts(pixels, frames, psutil.virtual_memory().available)
    if count_parts > 1:
        starts = [round(frames * part / count_parts / window) * window for part in range(count_parts)]
        ends = [start + 2 for start in starts[1:]] + [None]
        with ThreadPoolExecutor(count_parts) as pool:
            parts = list(pool.map(lambda limits: _scan_part(video, label, *limits, window, min_gap, seen), zip(starts, ends)))
        steps, scores = parts[0]
        for start, (more_steps, more_scores) in zip(starts[1:], parts[1:]):
            if len(scores) != start + 2 or scores[-2:] != more_scores[:2] or scores[-2] == scores[-1]:
                break
            steps = [step for step in steps if step[0] <= start] + [step for step in more_steps if step[0] > start]
            scores = scores[:-2] + more_scores
        else:
            return window, min_gap, steps, scores
        print(f"{video.name}: reading in parts was not exact, reading it again in one go.", flush=True)
        done = 0
    return window, min_gap, *_scan_part(video, label, 0, None, window, min_gap, seen)


def motion_selection(steps: list[tuple[int, float]], window: int, min_gap: int, threshold: float) -> list[int]:
    """Frame indices kept from :func:`scan_video` candidates: the first frame, then a frame once ``window`` frames
    passed or, at least ``min_gap`` frames after the last kept one, the motion summed since then reaches ``threshold``."""
    kept: list[int] = []
    moved = 0.0
    for index, step in steps:
        moved += step
        if not kept or index - kept[-1] >= window or (index - kept[-1] >= min_gap and moved >= threshold):
            kept.append(index)
            moved = 0.0
    return kept


def capped_motion_selection(
    runs: list[tuple[int, int, list[tuple[int, float]]]], max_frames: int | None,
) -> list[list[int]]:
    """Kept frame indices per video with MOTION_MAX_SHIFT, raised (bisection) until all videos together keep at most
    ``max_frames``: the extra frames then stay where the camera moves fastest. When even the interval frames alone
    exceed the cap, only those are kept (old fixed-interval behaviour)."""
    def select(threshold: float) -> list[list[int]]:
        return [motion_selection(steps, window, gap, threshold) for window, gap, steps in runs]

    def total(selection: list[list[int]]) -> int:
        return sum(len(kept) for kept in selection)

    chosen = select(MOTION_MAX_SHIFT)
    if max_frames is None or total(chosen) <= max_frames:
        return chosen
    if total(select(math.inf)) > max_frames:
        return select(math.inf)
    low, high = MOTION_MAX_SHIFT, 1000.0  # the steps are capped at 1.0 each, so `high` keeps interval frames only
    for _ in range(40):
        middle = (low + high) / 2.0
        if total(select(middle)) <= max_frames:
            high = middle
        else:
            low = middle
    return select(high)


def pick_ranges(targets: Iterable[int], tolerance: int) -> Iterator[tuple[int, int, int]]:
    """(target, first, last) frame index range searched for the sharpest frame of each ascending target: +/-``tolerance``
    frames, clamped halfway to the neighbours. The ranges are disjoint; a frame exactly halfway belongs to the earlier
    target."""
    remaining = iter(targets)
    target = next(remaining, None)
    start = 0
    while target is not None:
        following = next(remaining, None)
        last = target + tolerance
        if following is not None:
            last = min(last, (target + following) // 2)
        yield target, max(start, target - tolerance), last
        start = last + 1
        target = following


def extract_frames(
    videos: Iterable[Path],
    output_directory: Path,
    interval_seconds: float,
    *,
    pick: str = "sharpest",
    frame_check: Callable[[Any], None] | None = None,
    progress_callback: ProgressCallback | None = None,
    label: str = "Video",
    discarded: list[dict[str, Any]] | None = None,
    frame_exif: Callable[[Path, float], Image.Exif | None] | None = None,
    max_frames: int | None = None,
    name_prefix: str = "frame_",
    analysis_callback: ProgressCallback | None = None,
) -> list[ExtractedFrame]:
    """Write the sharpest frame near every target time of every video, numbered continuously.

    Every target keeps the sharpest frame (ties: earliest) of its :func:`pick_ranges` range, whatever the mode. A target
    past the end of the video keeps nothing. ``pick="sharpest"`` has one target per interval (0, interval, ...).
    ``pick="motion"`` has a target every interval and in between whenever the view moved MOTION_MAX_SHIFT of
    the width since the last target (fast walking / turning gives more frames, at most one per interval /
    MOTION_MIN_GAP_DIVISOR). It reads every video twice (motion and sharpness first, then only the kept frames) and keeps at most
    ``max_frames`` over all videos, the extras where the motion is largest (:func:`capped_motion_selection`). ``frame_check(frame)`` may raise ``CaptureValidationError`` for an unsuitable frame.
    ``progress_callback(kept, expected, detail)`` counts over all videos; ``expected`` is 0 when no video
    reports its frame count (with ``pick="motion"`` it is the exact number selected in the first pass). Callback errors are ignored. With a ``discarded`` list,
    every frame that lost against a sharper one of its range is appended as
    ``{kept_frame, source_path, time_seconds, sharpness, kept_sharpness}``.
    A ``frame_exif`` callback supplies metadata before JPEG encoding. Returning None skips the frame.
    ``name_prefix`` replaces ``frame_`` in the file names.
    ``analysis_callback(read, total, detail)`` counts the frames of the first pass of ``pick="motion"``. A video without a frame count in its header is not reported.
    """
    if pick not in ("sharpest", "motion"):
        raise ValueError("pick must be 'sharpest' or 'motion'")
    video_list = [Path(video) for video in videos]
    if not video_list:
        raise CaptureValidationError(f"No {label.lower()} was found")
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise CaptureValidationError("Video frame interval must be greater than zero")
    output_directory.mkdir(parents=True, exist_ok=True)
    expected_frames = 0
    selected: list[list[int]] = []
    if pick == "motion":
        lengths = [int((_video_header(video) or (0, 0))[0]) for video in video_list] if analysis_callback else []

        def analysed(position: int, seen: int) -> None:
            if lengths[position] and seen % 10 == 1:
                read, total = sum(lengths[:position]) + min(seen, lengths[position]), sum(lengths)
                notify_progress(analysis_callback, read, total, f"Video analysis {read}/{total}")

        scans = [scan_video(video, interval_seconds, label, functools.partial(analysed, position) if analysis_callback else None)
                for position, video in enumerate(video_list)]
        if sum(lengths):  # the end, whatever the header says
            notify_progress(analysis_callback, sum(lengths), sum(lengths), f"Video analysis {sum(lengths)}/{sum(lengths)}")
        selected = capped_motion_selection([scan[:3] for scan in scans], max_frames)
        expected_frames = sum(len(kept) for kept in selected)
    elif progress_callback is not None:
        expected_frames = expected_frame_count(video_list, interval_seconds) or 0

    extracted: list[ExtractedFrame] = []

    def write(frame: Any, source: Path, frame_index: int, fps: float) -> None:
        if frame_check is not None:
            frame_check(frame)
        frame_path = output_directory / f"{name_prefix}{len(extracted):06d}.jpg"
        if frame_exif is not None:
            metadata = frame_exif(source, frame_index / fps)
            if metadata is None:
                return
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            try:
                image.save(frame_path, quality=95, exif=metadata)
            except OSError as error:
                raise CaptureValidationError(f"Video frame could not be written: {frame_path.name}") from error
        elif not cv2.imwrite(str(frame_path), frame):
            raise CaptureValidationError(f"Video frame could not be written: {frame_path.name}")
        extracted.append(ExtractedFrame(frame_path, source, frame_index / fps))
        if expected_frames:
            shown = min(len(extracted), expected_frames)
            notify_progress(progress_callback, shown, expected_frames, f"Frames extrahieren {shown}/{expected_frames}")
        else:
            notify_progress(progress_callback, len(extracted), 0, f"Frames extrahieren {len(extracted)}")

    for position, video in enumerate(video_list):
        capture, fps = _open_video(video, label)
        try:
            window = max(1, round(fps * interval_seconds))
            targets = selected[position] if pick == "motion" else count(0, window)
            scores = scans[position][3] if pick == "motion" else None
            ranges = pick_ranges(targets, int(fps * PICK_TOLERANCE_SECONDS))
            current = next(ranges, None)
            frame_index = 0
            best: Any = None
            best_score = -1.0
            best_index = 0
            range_scores: list[tuple[int, float]] = []

            def note_discarded() -> None:
                if discarded is None:
                    return
                kept_name = f"{name_prefix}{len(extracted):06d}.jpg"
                for other_index, other_score in range_scores:
                    if other_index != best_index:
                        discarded.append({
                            "kept_frame": kept_name, "source_path": str(video),
                            "time_seconds": round(other_index / fps, 6), "sharpness": round(other_score, 3),
                            "kept_sharpness": round(best_score, 3),
                        })
                range_scores.clear()

            while current is not None:
                if not capture.grab():
                    break
                target, first, last = current
                if frame_index >= first:
                    frame = None
                    if scores is None:
                        frame = capture.retrieve()[1]
                        score = frame_sharpness(frame)
                    elif frame_index < len(scores):
                        score = scores[frame_index]
                        if best is None and score == max(scores[first:last + 1]):  # only the kept frame is needed as an image
                            frame = capture.retrieve()[1]
                    else:
                        break
                    if discarded is not None:
                        range_scores.append((frame_index, score))
                    if frame is not None and (best is None or score > best_score):
                        best, best_score, best_index = frame, score, frame_index
                    if frame_index == last:
                        note_discarded()
                        write(best, video, best_index, fps)
                        best = None
                        current = next(ranges, None)
                frame_index += 1
            if best is not None and frame_index > target:  # the video ended inside the range, but after its target
                note_discarded()
                write(best, video, best_index, fps)
        finally:
            capture.release()
    if not extracted and frame_exif is None:
        raise CaptureValidationError(f"No frames could be extracted from the {label.lower()}")
    return extracted


# ------------------------------------------------------------------------------- camera preparation


def prepare_camera_video_frames(
    video_source: str,
    frames_directory: Path,
    interval_seconds: float,
    progress_callback: ProgressCallback | None = None,
    *,
    capture_type: str = "camera",
) -> PreparedVideoFrames:
    """Extract the sharpest frame near each interval point, embedding SRT telemetry for drone videos.

    Stale ``frame_NNNNNN.jpg`` files directly in the folder are removed first, because COLMAP reads the
    whole folder and a re-run with another interval must not leave old frames behind. A manifest
    ``video_frames_manifest.json`` is written next to the folder.
    """
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise CaptureValidationError("Video frame interval must be greater than zero")
    extensions = video_extensions(capture_type)
    videos = find_videos(video_source, extensions) if video_source else []
    if not videos:
        raise CaptureValidationError(
            "No video was found: select a video file (" + ", ".join(extensions)
            + ") or a folder that contains videos"
        )
    telemetry = {}
    altitude_ranges = []
    dropped_no_gps = 0
    if capture_type == "drone_gps":
        for video in videos:
            records = drone_video_records(video)
            telemetry[video] = records
            heights = [r.abs_alt for r in records if r.abs_alt is not None]
            low, high = min(heights), max(heights)
            warning = "SRT-Höhe konstant, Höhe nur grob" if round(high - low, 9) < 0.01 else ""
            altitude_ranges.append({
                "source_path": str(video), "min_altitude_m": low, "max_altitude_m": high, "warning": warning,
            })
            print(f"{video.name}: SRT altitude {low:.3f} to {high:.3f} m" + (f" — {warning}" if warning else ""))

    def frame_exif(source: Path, seconds: float) -> Image.Exif | None:
        nonlocal dropped_no_gps
        record = srt_record_for_time(telemetry[source], seconds)
        if record is None or record.abs_alt is None:
            dropped_no_gps += 1
            return None
        return _gps_exif(record.lat, record.lon, record.abs_alt, record.datetime, record.focal_len, Image.Exif())

    frames_directory = Path(frames_directory)
    frames_directory.mkdir(parents=True, exist_ok=True)
    for stale in frames_directory.iterdir():
        if stale.is_file() and _STALE_FRAME_PATTERN.match(stale.name):
            stale.unlink()
    discarded: list[dict[str, Any]] = []
    frames = extract_frames(
        videos, frames_directory, interval_seconds, pick="sharpest", progress_callback=progress_callback,
        discarded=None if telemetry else discarded, frame_exif=frame_exif if telemetry else None,
    )
    manifest_path = frames_directory.parent / VIDEO_FRAMES_MANIFEST_NAME
    manifest = {
        "frame_interval_seconds": interval_seconds,
        "pick": "sharpest",
        "frames": [
            {"frame": frame.path.name, "source_path": str(frame.source), "time_seconds": round(frame.time_seconds, 6)}
            for frame in frames
        ],
    }
    if telemetry:
        manifest.update(dropped_no_gps_count=dropped_no_gps, altitude_ranges=altitude_ranges)
    else:
        manifest.update(discarded=discarded[:MAX_DISCARDED_IN_MANIFEST], discarded_count=len(discarded))
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not frames:
        raise CaptureValidationError("Keine Videobilder mit gültigen SRT-GPS-Daten gefunden")
    return PreparedVideoFrames(frames_directory, len(frames), len(videos), manifest_path)


# --------------------------------------------------------------------------------- project helpers


def effective_image_directory(project_directory: Path, project: Mapping[str, Any]) -> Path | None:
    """Return the project-owned video frames or the configured photo directory."""
    acquisition = project.get("acquisition") or {}
    sources = acquisition.get("sources") or {}
    capture_type = acquisition.get("capture_type") or acquisition.get("type")
    from samcloud.acquisition.recordings import combined_directory, is_combined

    if is_combined(project):
        return Path(project_directory) / combined_directory(str(capture_type))
    if capture_type in {"camera", "drone_gps"} and sources.get("video_path"):
        return Path(project_directory) / VIDEO_FRAMES_RELATIVE_DIRECTORY
    configured = sources.get("image_directory") or (project.get("paths") or {}).get("image_directory")
    return Path(configured) if configured else None
