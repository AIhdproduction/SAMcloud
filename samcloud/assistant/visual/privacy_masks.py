# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Privacy masks and pixelation for every image that is sent to an AI model or stored in an AI dossier.

Owner decision (binding): persons, faces, screens and licence plates must be pixelated in *every* image that goes to any
AI provider (local Ollama, Claude, OpenAI, OpenRouter) and in every image saved into AI dossiers / reports.  Local
measurement code (openings3d, lines3d, class_audit, image_edges) keeps using the original images untouched.

The masks are produced in a separate pre-step (:func:`build_privacy_masks` / :func:`ensure_privacy_masks`): SAM3 is run
once per needed image with the prompts in :data:`DEFAULT_PROMPTS` and the resulting per-pixel classes are cached as a
small uint8 raster (``0`` none, ``1`` person/face, ``2`` screen, ``3`` licence plate) next to the project, in the frame
of the *stored* pixels: every consumer has to read photos with :mod:`samcloud.core.images`, never with ``cv2.imread``,
which turns them by their EXIF orientation.  Screen outlines that an earlier SAM pass already recorded
(``products/classified/screen_masks.json.gz``) are reused, so only the person and plate prompts have to run for those
views.

Safety rules:

* **Fail-closed** - :func:`privacy_image` returns ``None`` when there is no valid mask for an image.  Callers must not
  send or save such an image; they show ``"photo withheld: privacy mask missing"`` instead.
* **Never compete with Ollama for the GPU** - if less than ``privacy_min_gpu_gb`` (default 6 GB) is free, SAM is not
  loaded at all and the missing masks are reported as ``"masks missing"``.
* The raster is tied to the image mtime / size and to :data:`PRIVACY_VERSION`; a changed image or prompt set invalidates
  the cache and the mask is rebuilt.

Nothing in this module imports torch; the SAM labeler is imported lazily only when masks actually have to be built.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from samcloud.core.gpu_memory import gpu_free_gb, release_cuda_memory
from samcloud.core.images import decode_stored, exif_orientation, turn_back, turn_upright

LOGGER = logging.getLogger(__name__)

# Bump when the prompt set or the mask semantics change: cached masks are then stale and get rebuilt.
# 2: screen masks are now precision-filtered (confidence / area / rectangle shape / window overlap); old masks had the
#    broad reused "television" polygons over a wardrobe and a window.
# 3: masks are computed on the stored pixels (no EXIF orientation) of exactly the hashed file; licence plates added.
# 4: SAM sees the photo upright (the mask is turned back to the stored pixels); large plate hits need a normal score.
# 5: size limit of plate hits per connected area; what touches a sure plate stays.
PRIVACY_VERSION = "5"
INDEX_SCHEMA = 1

MASK_NONE = 0
MASK_PERSON = 1
MASK_SCREEN = 2
MASK_PLATE = 3

PERSON_PROMPTS: tuple[str, ...] = ("person", "face")
SCREEN_PROMPTS: tuple[str, ...] = (
    "computer monitor",
    "television",
    "laptop screen",
    "phone screen",
)
PLATE_PROMPTS: tuple[str, ...] = ("number plate", "license plate")  # the first scores 0.7-0.9 where the second gets 0.2
# below the 0.4 of the other passes: readable but turned plates only reach 0.2, a needless small block costs little
PLATE_MIN_CONFIDENCE = 0.15
# ... but not a big one: a plate covers more than 2 % of the picture only within about 1.5 m (0.52 x 0.11 m, 70 degrees
# field of view), large and sharp enough to reach the 0.4 of the other passes. Below that a big hit is a wall or a door.
PLATE_LARGE_SHARE = 0.02
PLATE_LARGE_MIN_CONFIDENCE = 0.4
WINDOW_PROMPTS: tuple[str, ...] = ("window",)
DEFAULT_PROMPTS: tuple[str, ...] = (*PERSON_PROMPTS, *SCREEN_PROMPTS)

CACHE_DIRECTORY = ("processing_cache", "privacy_masks")
INDEX_NAME = "index.json"
MASK_SUFFIX = ".png"

DEFAULT_MIN_GPU_GB = 6.0
PERSON_DILATION_PX = 8
PLATE_DILATION_PX = 4
SCREEN_EROSION_PX = 4
MIN_BLOCK_PX = 12
BLOCK_DIVISOR = 30.0

# Screen precision: SAM screen instances / reused product polygons must be confident, small enough, rectangular and
# must not cover a window.  ``screen_max_share`` is deliberately 12 % (not 15 %): a flat wardrobe/wall front in the
# 13-15 % range must not become a "screen".  A genuine close-up TV is still allowed up to ``close_max_share`` when the
# SAM detection touches the image border, is a near-perfect rectangle and is very confident.
DEFAULT_SCREEN_MIN_CONF = 0.5
DEFAULT_SCREEN_MAX_SHARE = 0.12
DEFAULT_SCREEN_CLOSE_MAX_SHARE = 0.45
DEFAULT_SCREEN_MIN_FILL = 0.8
DEFAULT_SCREEN_SAM_MIN_FILL = (
    0.55  # angled monitors have a lower min-area-rectangle fill than product polygons
)
DEFAULT_WINDOW_IOU_MAX = 0.3

WITHHELD_NOTE = "photo withheld: privacy mask missing"
STATUS_OK = "ok"
STATUS_MISSING = "masks missing"

# The index is written every INDEX_SAVE_EVERY masks / INDEX_SAVE_S seconds while building, so an interrupted or
# abandoned build never loses the masks it already made (they are reused by the next run).
INDEX_SAVE_EVERY = 25
INDEX_SAVE_S = 20.0

# Labels that the existing screen-mask product may carry for a screen; only those outlines are reused.
_SCREEN_WORDS = ("screen", "monitor", "television", "tv", "laptop", "display")


# ----------------------------------------------------------------------------------------------------------- cache paths
def cache_dir(project: Path | str) -> Path:
    """Folder of the cached privacy masks of a project (``<project>/processing_cache/privacy_masks``)."""
    from samcloud.tools.class_audit.common import photo_project

    return photo_project(project).joinpath(*CACHE_DIRECTORY)


def _index_path(project: Path | str) -> Path:
    return cache_dir(project) / INDEX_NAME


def _view_key(name: str) -> str:
    """Stable, filesystem-safe key of a view name (e.g. ``right/panorama_000001.jpg``)."""
    text = str(name)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._-")[:80] or "view"
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{safe}_{digest}"


def _load_index(project: Path | str) -> dict[str, Any]:
    try:
        data = json.loads(_index_path(project).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"schema_version": INDEX_SCHEMA, "masks": {}}
    if not isinstance(data, dict) or data.get("schema_version") != INDEX_SCHEMA:
        return {"schema_version": INDEX_SCHEMA, "masks": {}}
    masks = data.get("masks")
    if not isinstance(masks, dict):
        data["masks"] = {}
    return data


def _save_index(project: Path | str, index: dict[str, Any]) -> None:
    path = _index_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(index, indent=1, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


# --------------------------------------------------------------------------------------------------------- prompt helpers
def prompt_groups(prompts: Iterable[str] | None = None) -> tuple[list[str], list[str]]:
    """Split a flat prompt list into (person prompts, screen prompts).

    ``person`` / ``face`` always stay in the person group and every other prompt is a screen prompt; an empty group
    falls back to the built-in defaults so persons / screens can never silently drop out of the mask.
    """
    values = [
        str(item).strip() for item in (prompts or DEFAULT_PROMPTS) if str(item).strip()
    ]
    person = [item for item in values if item.lower() in {"person", "face"}]
    screen = [item for item in values if item not in person]
    return (person or list(PERSON_PROMPTS), screen or list(SCREEN_PROMPTS))


def _is_screen_label(label: Any) -> bool:
    text = str(label or "").lower()
    return any(word in text for word in _SCREEN_WORDS)


# --------------------------------------------------------------------------------------------------------- view helpers
def _view_name(view: Any) -> str:
    if isinstance(view, (str, os.PathLike)):
        return Path(view).as_posix()
    name = getattr(view, "name", None)
    return str(name) if name else str(view)


def _layout(project: Path | str):
    from samcloud.tools.class_audit.common import project_layout

    return project_layout(Path(project))


def _all_image_names(project: Path | str) -> list[str]:
    from samcloud.viewer.cameras import _source_roots

    layout = _layout(project)
    roots = dict.fromkeys([*layout.image_roots, *_source_roots(layout.root)])
    suffixes = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    names: dict[Path, str] = {}
    # Prefer the view name relative to the most specific root, e.g. front/a.jpg under inputs/cubemap.
    for root in sorted(roots, key=lambda path: len(path.parts), reverse=True):
        try:
            for path in sorted(root.rglob("*")):
                if path.suffix.lower() in suffixes and path.is_file():
                    names.setdefault(path, path.relative_to(root).as_posix())
        except OSError:
            continue
    return list(dict.fromkeys(names.values()))


def image_path(project: Path | str, name: str) -> Path | None:
    """Existing source image of a view name (``None`` when it is not in the project's image roots)."""
    layout = _layout(project)
    found = layout.image_path(str(name))
    if found is not None:
        return found
    candidate = Path(name)
    return candidate if candidate.is_file() else None


# --------------------------------------------------------------------------------------------------------- screen reuse
def _read_screen_views(project: Path | str) -> dict[str, dict[str, Any]]:
    """Per view name the recorded screen masks of an earlier SAM pass (empty when the product is absent)."""
    path = Path(project) / "products" / "classified" / "screen_masks.json.gz"
    if not path.is_file():
        return {}
    try:
        from samcloud.engine.screen_masks import read_screen_masks

        data = read_screen_masks(path)
    except Exception as error:  # noqa: BLE001 - an unreadable optional product just means "run SAM for screens too"
        LOGGER.info("privacy masks: screen_masks.json.gz unusable (%s)", error)
        return {}
    if not isinstance(data, dict):
        return {}
    views: dict[str, dict[str, Any]] = {}
    for view in data.get("views") or []:
        if isinstance(view, dict) and view.get("name"):
            views[str(view["name"])] = view
    return views


def _min_area_rect_fill(component: np.ndarray) -> float:
    """Component pixels / area of its minimum-area rectangle (a clean quadrilateral scores ~1.0)."""
    import cv2

    count = int(cv2.countNonZero(component))
    if not count:
        return 0.0
    points = cv2.findNonZero(component)
    if points is None:
        return 0.0
    (_cx, _cy), (width, height), _angle = cv2.minAreaRect(points)
    return count / max(float(width) * float(height), 1.0)


def _touches_border(
    component: np.ndarray, width: int, height: int, margin: int = 2
) -> bool:
    ys, xs = np.nonzero(component)
    if not len(xs):
        return False
    return bool(
        xs.min() <= margin
        or ys.min() <= margin
        or xs.max() >= width - 1 - margin
        or ys.max() >= height - 1 - margin
    )


def _reused_screen_polygons(
    view: dict[str, Any], width: int, height: int
) -> list[dict[str, Any]]:
    """Unique screen outlines of a recorded view, scaled to the image: outline pixels, labels and stored confidence.

    The product stores the same outline once per winning prompt (5-9 duplicates with different labels/confidences), so
    identical outlines are de-duplicated here; the highest stored confidence represents the outline.
    """
    size = view.get("size") or [width, height]
    try:
        size_w, size_h = float(size[0]), float(size[1])
    except (TypeError, ValueError, IndexError):
        size_w, size_h = float(width), float(height)
    sx = float(width) / size_w if size_w else 1.0
    sy = float(height) / size_h if size_h else 1.0
    unique: dict[tuple[int, ...], dict[str, Any]] = {}
    for item in view.get("masks") or []:
        if not isinstance(item, dict) or not _is_screen_label(item.get("label")):
            continue
        outline = item.get("outline")
        if not outline:
            continue
        points = np.asarray(outline, dtype=float).reshape(-1, 2)
        if len(points) < 3:
            continue
        points = np.round(points * np.asarray([sx, sy], dtype=float)).astype(np.int32)
        key = tuple(np.round(points / 3.0).astype(int).reshape(-1).tolist())
        confidence = float(item.get("conf") or 0.0)
        if key not in unique:
            unique[key] = {
                "outline": points,
                "labels": [str(item.get("label"))],
                "conf": confidence,
            }
        else:
            unique[key]["labels"].append(str(item.get("label")))
            unique[key]["conf"] = max(float(unique[key]["conf"]), confidence)
    return list(unique.values())


def _filter_sam_screens(
    labels: np.ndarray,
    confidence: np.ndarray | None,
    screen_index: int,
    image_shape: tuple[int, int],
    *,
    min_conf: float,
    max_share: float,
    close_max_share: float,
    sam_min_fill: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Keep only confident, small-enough, roughly rectangular SAM screen instances."""
    import cv2

    height, width = image_shape
    screen = (np.asarray(labels) == int(screen_index)).astype(np.uint8)
    kept = np.zeros((height, width), dtype=np.uint8)
    details: list[dict[str, Any]] = []
    if not screen.any():
        return kept, details
    count, components = cv2.connectedComponents(screen)
    values = None if confidence is None else np.asarray(confidence)
    for index in range(1, count):
        component = (components == index).astype(np.uint8)
        area = int(cv2.countNonZero(component))
        if not area:
            continue
        share = area / float(width * height)
        comp_conf = (
            float(values[components == index].max()) if values is not None else 1.0
        )
        fill = _min_area_rect_fill(component)
        reason = ""
        if comp_conf < float(min_conf):
            reason = "confidence"
        elif fill < float(sam_min_fill):
            reason = "shape"
        elif share > float(max_share):
            close_up = (
                share <= float(close_max_share)
                and fill >= 0.90
                and comp_conf >= 0.70
                and _touches_border(component, width, height)
            )
            if (
                not close_up
            ):  # a genuine TV close-up is allowed; a flat wardrobe/wall front is not
                reason = "area"
        detail = {
            "source": "sam",
            "area": area,
            "share": round(share, 4),
            "conf": round(comp_conf, 3),
            "fill": round(fill, 3),
            "dropped": reason,
        }
        details.append(detail)
        if reason:
            continue
        kept[component.astype(bool)] = MASK_SCREEN
    return kept, details


def _filter_reused_screens(
    polygons: list[dict[str, Any]],
    image_shape: tuple[int, int],
    sam_screen: np.ndarray,
    window_mask: np.ndarray | None,
    person_mask: np.ndarray,
    *,
    min_conf: float,
    max_share: float,
    min_fill: float,
    window_iou_max: float,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Keep a reused product polygon only when it is confirmed by SAM or passes the strict screen filters."""
    import cv2

    height, width = image_shape
    kept = np.zeros((height, width), dtype=np.uint8)
    details: list[dict[str, Any]] = []
    for item in polygons:
        layer = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(layer, [item["outline"].reshape(-1, 1, 2)], 1)
        area = int(cv2.countNonZero(layer))
        if not area:
            continue
        share = area / float(width * height)
        fill = _min_area_rect_fill(layer)
        confidence = float(item.get("conf") or 0.0)
        window_share = (
            int(cv2.countNonZero(layer & window_mask)) / area
            if window_mask is not None and window_mask.any()
            else 0.0
        )
        sam_share = (
            int(cv2.countNonZero(layer & sam_screen)) / area
            if sam_screen is not None and sam_screen.any()
            else 0.0
        )
        reason = ""
        if window_share > float(window_iou_max):
            reason = "window"
        elif share > float(max_share):
            reason = "area"
        elif fill < float(min_fill):
            reason = "shape"
        elif sam_share < 0.30 and confidence < float(min_conf):
            # SAM did not confirm this outline (or confirmed only a small part): require the stored confidence
            reason = "confidence"
        detail = {
            "source": "reused",
            "labels": list(item.get("labels") or []),
            "area": area,
            "share": round(share, 4),
            "conf": round(confidence, 3),
            "fill": round(fill, 3),
            "sam_share": round(sam_share, 3),
            "window_share": round(window_share, 3),
            "dropped": reason,
        }
        details.append(detail)
        if reason:
            continue
        selected = layer.astype(bool) & (person_mask == 0)
        kept[selected] = MASK_SCREEN
    return kept, details


# ----------------------------------------------------------------------------------------------------------- GPU gate
def gpu_ready(min_gpu_gb: float | None = None) -> tuple[bool, float | None]:
    """``(ready, free_gb)``: free GPU memory as nvidia-smi reports it; unknown memory counts as not ready (fail-closed)."""
    needed = DEFAULT_MIN_GPU_GB if min_gpu_gb is None else float(min_gpu_gb)
    free = gpu_free_gb()
    return (free is not None and float(free) >= needed), free


def can_build_masks(min_gpu_gb: float | None = None) -> bool:
    """True when missing privacy masks can be built now (GPU ready or SAM already loaded within the session budget)."""
    session = _SESSION
    if (
        session is not None
        and session.deadline is not None
        and time.monotonic() >= session.deadline
    ):
        return False
    if session is not None and bool(session.labelers):
        return True
    ready, _free = gpu_ready(min_gpu_gb)
    return ready


# ------------------------------------------------------------------------------------------------------------ identity
_HASHES: dict[tuple[str, int, int], str] = {}


def _relative(project: Path | str, path: Path) -> str | None:
    """The image path relative to the project folder (POSIX), None outside it."""
    from samcloud.tools.class_audit.common import photo_project

    try:
        return path.resolve().relative_to(photo_project(project).resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _content_hash(path: Path, stat: os.stat_result) -> str:
    """SHA-1 of the image file (cached per path / mtime / size in this process)."""
    key = (str(path), int(stat.st_mtime_ns), int(stat.st_size))
    if key not in _HASHES:
        digest = hashlib.sha1()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        _HASHES[key] = digest.hexdigest()
    return _HASHES[key]


def _same_content(entry: dict[str, Any], path: Path, stat: os.stat_result) -> bool:
    """The mask belongs to exactly this image: same size and either the same mtime or (a copy with a new mtime) the same
    content hash (``sha1``; entries without it stay fail-closed on a new mtime)."""
    if entry.get("size_bytes") != stat.st_size:
        return False
    if entry.get("mtime_ns") == stat.st_mtime_ns:
        return True
    try:
        return bool(entry.get("sha1")) and entry.get("sha1") == _content_hash(path, stat)
    except OSError:
        return False


# ------------------------------------------------------------------------------------------------------------ building
def _entry_valid(
    directory: Path,
    entry: dict[str, Any],
    path: Path,
    stat: os.stat_result,
    person_prompts: list[str],
    screen_prompts: list[str],
) -> bool:
    if not isinstance(entry, dict):
        return False
    if entry.get("prompt_version") != PRIVACY_VERSION:
        return False
    if not _same_content(entry, path, stat):  # Same mtime, or same content hash
        return False
    if list(entry.get("person_prompts") or []) != list(person_prompts):
        return False
    if list(entry.get("screen_prompts") or []) != list(screen_prompts):
        return False
    mask_name = entry.get("mask")
    return bool(mask_name) and (directory / str(mask_name)).is_file()


def _photo_sources(project: Path, layout: Any, views: Iterable[Any] | None) -> Iterator[tuple[str, Path | None]]:
    """Prepare originals for the full run. Explicit views still prefer the current layout."""
    from samcloud.viewer.cameras import _source_roots

    sources = list(dict.fromkeys(_source_roots(layout.root)))
    if views is None:
        cubemap = layout.root / "inputs" / "cubemap"
        if cubemap.is_dir():
            sources.insert(0, cubemap)
        listing = project / "products" / "image_list.txt"
        if listing.is_file():
            lines = listing.read_text(encoding="utf-8").splitlines()
            names = [line.strip() for line in lines if line.strip()]
        else:
            names = _all_image_names(project)
    else:
        names = [_view_name(view) for view in views]
    for name in dict.fromkeys(names):
        if Path(name).is_absolute():
            path = Path(name)
            yield name, path if path.is_file() else None
            continue
        found = layout.image_path(name) if views is not None else None
        if found is None:
            found = next((root / name for root in sources if (root / name).is_file()), None)
        if found is None and views is None:
            found = layout.image_path(name)
        if found is None and views is not None and Path(name).is_file():
            found = Path(name)
        yield name, found


def _select_masks(project, views, index, person_prompts, screen_prompts, force=False):
    """Resolve each source once, including entries saved under another name or before a project move."""
    layout = _layout(project)
    directory = cache_dir(project)
    masks = index["masks"]

    by_place: dict[Path, list[str]] = {}
    for key, entry in masks.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("path"):
            by_place.setdefault(Path(entry["path"]), []).append(key)
        if entry.get("rel_path"):
            relative = layout.root / entry["rel_path"]
            if relative != Path(entry.get("path") or ""):
                by_place.setdefault(relative, []).append(key)

    seen = set()
    pending, missing, records = [], [], {}
    upgraded = False
    for name, found in _photo_sources(Path(project), layout, views):
        if found is None:
            missing.append(name)
            continue
        try:
            found = found.resolve()
            if found in seen:
                continue
            stat = found.stat()
        except OSError:
            missing.append(name)
            continue
        seen.add(found)
        keys = by_place.get(found, [])
        for key in keys:
            entry = masks[key]
            if force or not _entry_valid(directory, entry, found, stat, person_prompts, screen_prompts):
                continue
            records[name] = entry
            if entry.get("mtime_ns") != stat.st_mtime_ns:  # The content hash matched.
                entry["mtime_ns"] = stat.st_mtime_ns
                upgraded = True
            if not entry.get("rel_path") and (relative := _relative(project, found)):
                entry["rel_path"] = relative
                upgraded = True
            if not entry.get("sha1"):
                try:
                    entry["sha1"] = _content_hash(found, stat)
                    upgraded = True
                except OSError:
                    pass
            break
        else:
            key = keys[0] if keys else _view_key(name)
            if not keys and key in masks:
                key = _view_key(found.as_posix())
            pending.append((name, found, stat, key))
    if upgraded:
        try:
            _save_index(project, index)
        except OSError as exc:
            LOGGER.info("privacy masks: index not upgraded (%s)", exc)
    return pending, missing, records


def pending_masks(project: Path | str, names: Iterable[Any] | None = None) -> int:
    """Count available photos that need a mask, checking changed timestamps by hash without loading SAM."""
    pending, _, _ = _select_masks(project, names, _load_index(project), *prompt_groups())
    return len(pending)


def _make_labeler(class_names: list[str], prompts: list[list[str]]) -> Any:
    from samcloud.engine.sam_labeler import SemanticLabeler

    return SemanticLabeler(class_names, prompts=prompts)


def _label_classes(labeler: Any) -> tuple[int | None, int | None]:
    """(person class id, screen class id) of a labeler; defaults to the two-class layout used here."""
    names = [
        str(name).lower() for name in (getattr(labeler, "class_names", None) or [])
    ]
    person = (
        names.index("person") + 1 if "person" in names else (1 if not names else None)
    )
    screen = (
        names.index("screen") + 1 if "screen" in names else (2 if not names else None)
    )
    return person, screen


def _plausible_plates(found: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """``found`` without large uncertain hits (see :data:`PLATE_LARGE_SHARE`).

    A hit is a connected area of one confidence, so a small plate inside a rejected large hit stays.  A large plate can
    be split over SAM tiles with different scores: an area connected to a sure plate always stays.
    """
    import cv2

    sure = found & (confidence >= PLATE_LARGE_MIN_CONFIDENCE)
    _count, areas = cv2.connectedComponents(found.astype(np.uint8))
    unsure = found & ~np.isin(areas, np.unique(areas[sure]))
    limit = PLATE_LARGE_SHARE * found.size
    keep = found.copy()
    for value in np.unique(confidence[unsure]):
        hit = unsure & (confidence == value)
        if hit.sum() <= limit:
            continue
        _count, parts, stats, _centres = cv2.connectedComponentsWithStats(hit.astype(np.uint8))
        large = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] > limit) + 1
        keep &= ~np.isin(parts, large)
    return keep


@contextlib.contextmanager
def _min_confidence(labeler: Any, value: float) -> Iterator[None]:
    """Detection threshold for one pass (the SAM model is shared by all passes)."""
    args = getattr(getattr(labeler, "predictor", None), "args", None)
    before = getattr(args, "conf", None)
    if before is None:  # a labeler without a threshold (tests)
        yield
        return
    args.conf = value
    try:
        yield
    finally:
        args.conf = before


def _labeler_for(
    cache: dict[str, Any],
    key: str,
    class_names: list[str],
    prompts: list[list[str]],
    injected: Any,
) -> Any:
    """One labeler per prompt set; tests inject their fakes so SAM is never loaded."""
    if injected is not None:
        return injected
    if key not in cache:
        labeler = _make_labeler(class_names, prompts)
        # the prompts are passed with every call: all passes share one SAM model instead of loading it once each
        shared = next((other.predictor for other in cache.values() if hasattr(other, "predictor")), None)
        if shared is not None:
            labeler.predictor = shared
        cache[key] = labeler
    return cache[key]


@contextlib.contextmanager
def _cached_pass(worker: Any, tiles: dict, prompts: dict) -> Iterator[None]:
    """Share the backbone output across passes over the same upright image."""
    predictor = getattr(worker, "predictor", None)
    encode = getattr(predictor, "get_im_features", None)
    if encode is None:
        yield
        return

    # SemanticLabeler visits the same grid in deterministic order, one encoder call per tile.
    grid = (worker.tile_size, worker.min_overlap_frac) if hasattr(worker, "min_overlap_frac") else None
    position = 0

    def features(im):
        nonlocal position
        key = (grid, position)
        position += 1
        if key not in tiles:
            tiles[key] = encode(im)
        value = tiles[key]
        # Grounding adds language features to this dictionary for single-prompt passes.
        return value.copy() if isinstance(value, dict) else value

    text = tuple(getattr(worker, "_flat_prompts", ()))
    model = getattr(predictor, "model", None)
    if text in prompts and prompts[text][0] is model:
        model.names, model.text_embeddings = list(text), prompts[text][1]
    original = vars(predictor).get("get_im_features")
    predictor.get_im_features = features
    try:
        yield
        # SAM3 creates the model lazily. set_classes only assigns these two fields.
        model = getattr(predictor, "model", None)
        if text and getattr(model, "names", None) == list(text) and getattr(model, "text_embeddings", None):
            prompts[text] = (model, model.text_embeddings)
    finally:
        if original is None:
            del predictor.get_im_features
        else:
            predictor.get_im_features = original


# ------------------------------------------------------------------------------------------------------------ session
class PrivacySession:
    """Shared state of several mask builds of one review: the SAM labelers stay loaded between the calls (one model
    load per review instead of one per photo request) and every build inside is bounded by ``deadline``
    (``time.monotonic()``; ``None`` = no bound).  The caller may move ``deadline`` between phases."""

    def __init__(self, deadline: float | None = None) -> None:
        self.deadline = deadline
        self.labelers: dict[str, Any] = {}
        self.lock = threading.RLock()
        self.builds = 0
        self.built = 0
        self.skipped = 0  # masks not built because the time budget was used up (their photos are withheld)


_SESSION: PrivacySession | None = None
_SESSION_LOCK = threading.Lock()


def active_session() -> PrivacySession | None:
    """The open :func:`privacy_session` (``None`` outside one)."""
    return _SESSION


@contextlib.contextmanager
def privacy_session(deadline: float | None = None):
    """Keep the SAM labelers loaded across the mask builds inside the block and bound them by ``deadline``; the GPU
    memory is released when the block ends.  A nested call reuses the open session (its deadline is left alone)."""
    global _SESSION
    with _SESSION_LOCK:
        outer = _SESSION
        if outer is None:
            session = PrivacySession(deadline)
            _SESSION = session
    if outer is not None:
        yield outer
        return
    try:
        yield session
    finally:
        with _SESSION_LOCK:
            _SESSION = None
        try:
            session.labelers.clear()
            release_cuda_memory()
        except Exception:  # noqa: BLE001 - never let freeing the GPU break the caller
            pass


def _effective_deadline(
    deadline: float | None, session: PrivacySession | None
) -> float | None:
    values = [
        value
        for value in (deadline, None if session is None else session.deadline)
        if value is not None
    ]
    return min(values) if values else None


def build_privacy_masks(
    project: Path | str,
    views: Iterable[Any] | None = None,
    *,
    prompts: Iterable[str] | None = DEFAULT_PROMPTS,
    progress: Callable[[float], None] | None = None,
    labeler: Any = None,
    window_labeler: Any = None,
    min_gpu_gb: float | None = None,
    force: bool = False,
    gpu_free_gb_value: float | None = None,
    screen_min_conf: float = DEFAULT_SCREEN_MIN_CONF,
    screen_max_share: float = DEFAULT_SCREEN_MAX_SHARE,
    screen_close_max_share: float = DEFAULT_SCREEN_CLOSE_MAX_SHARE,
    screen_min_fill: float = DEFAULT_SCREEN_MIN_FILL,
    screen_sam_min_fill: float = DEFAULT_SCREEN_SAM_MIN_FILL,
    window_iou_max: float = DEFAULT_WINDOW_IOU_MAX,
    deadline: float | None = None,
    heartbeat: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Build / refresh the privacy masks of ``views`` (alignment photos when ``None`` -- only for offline tools; the
    AI review always passes the views it needs).

    Returns a status dict: ``{"status": "ok" | "masks missing", "built", "reused", "missing", "views", "reason",
    "seconds", "gpu_free_gb", "requested", "pending", "skipped"}``.  ``views`` are view names (as used by
    :mod:`samcloud.assistant.photos`), paths or objects with a ``name`` attribute; duplicates are built once.
    ``labeler`` / ``window_labeler`` are injected by tests; production leaves them ``None`` so SAM3 is only loaded
    when there is enough free GPU memory.

    Bounded: no mask is started after ``deadline`` (``time.monotonic()``, also the deadline of an open
    :func:`privacy_session`); the views left over are reported in ``skipped`` / ``missing`` and their photos are withheld
    (fail-closed).  ``heartbeat(done, total, built)`` is called before loading SAM and after every image (a liveness signal for watchdogs; an
    exception raised by it stops the build, the masks made so far are kept).  The index is saved every
    :data:`INDEX_SAVE_EVERY` masks / :data:`INDEX_SAVE_S` seconds and at the end.

    Screens are precision-filtered: a SAM instance or a reused product polygon is kept only when it is confident
    (``screen_min_conf``), small enough (``screen_max_share``; a close-up TV may reach ``screen_close_max_share``), and
    roughly rectangular (``screen_min_fill`` / ``screen_sam_min_fill``).  A reused polygon that covers a window
    (``window_iou_max``) is dropped.  Persons / faces are never filtered.

    ``gpu_free_gb_value`` overrides the measurement (tests only); otherwise :func:`samcloud.core.gpu_memory.gpu_free_gb`
    is used.  Nothing is loaded and no cache is written when the GPU is too busy.
    """
    project = Path(project)
    started = time.monotonic()
    person_prompts, screen_prompts = prompt_groups(prompts)
    session = _SESSION
    limit = _effective_deadline(deadline, session)
    index = _load_index(project)
    masks = index["masks"]
    pending, missing, records = _select_masks(project, views, index, person_prompts, screen_prompts, force)
    reused = len(records)
    if heartbeat is not None:
        heartbeat(0, len(pending), 0)

    source_reason = f"Source photos not found: {len(missing)}" if missing and views is None else ""
    counts = {"requested": reused + len(pending) + len(missing), "pending": len(pending)}
    if not pending:
        return {
            "status": STATUS_MISSING if source_reason else STATUS_OK,
            "built": 0,
            "reused": reused,
            "missing": missing,
            "views": records,
            "reason": source_reason,
            "seconds": round(time.monotonic() - started, 2),
            "gpu_free_gb": None,
            "skipped": [],
            **counts,
        }
    if limit is not None and time.monotonic() >= limit:
        # the time budget is already used up: do not even load SAM, the photos of these views are withheld
        skipped = [name for name, *_rest in pending]
        if session is not None:
            session.skipped += len(skipped)
        return {
            "status": STATUS_MISSING,
            "built": 0,
            "reused": reused,
            "missing": skipped + missing,
            "views": records,
            "reason": f"privacy mask time budget used up: {len(skipped)} photos withheld (fail-closed)"
            + (f"; {source_reason}" if source_reason else ""),
            "seconds": round(time.monotonic() - started, 2),
            "gpu_free_gb": None,
            "skipped": skipped,
            **counts,
        }

    needed = DEFAULT_MIN_GPU_GB if min_gpu_gb is None else float(min_gpu_gb)
    free = float(gpu_free_gb_value) if gpu_free_gb_value is not None else gpu_free_gb()
    loaded = session is not None and bool(session.labelers)  # SAM already sits on the GPU for this session
    if not loaded and (free is None or free < needed):
        reason = (
            "not enough free GPU memory for the privacy masks"
            f" ({'unknown' if free is None else f'{free:.1f} GB'} free, {needed:.1f} GB needed): "
            "photos are withheld (fail-closed)"
        )
        LOGGER.warning("privacy masks: %s", reason)
        return {
            "status": STATUS_MISSING,
            "built": 0,
            "reused": reused,
            "missing": [name for name, *_rest in pending] + missing,
            "views": records,
            "reason": reason + (f"; {source_reason}" if source_reason else ""),
            "seconds": round(time.monotonic() - started, 2),
            "gpu_free_gb": free,
            "skipped": [],
            **counts,
        }

    import cv2

    screen_views = _read_screen_views(project)
    # inside a privacy_session the labelers stay loaded for the next build (released when the session ends)
    labeler_cache: dict[str, Any] = session.labelers if session is not None else {}
    guard = session.lock if session is not None else contextlib.nullcontext()
    built = 0
    failures: list[str] = []
    skipped: list[str] = []
    worker = None
    screen_worker = None
    window_worker = None
    plate_worker = None
    saved = {"count": 0, "at": time.monotonic()}
    text_features = {}

    def save_index() -> None:
        index["schema_version"] = INDEX_SCHEMA
        index["masks"] = masks
        try:
            _save_index(project, index)
        except OSError as error:
            LOGGER.warning("privacy mask index not written (%s)", error)
        saved["count"], saved["at"] = built, time.monotonic()

    guard.__enter__()
    try:
        total = max(1, len(pending))
        for number, (name, path, stat, key) in enumerate(pending, start=1):
            if limit is not None and time.monotonic() >= limit:
                skipped = [item[0] for item in pending[number - 1 :]]
                break
            # cube faces can be asked for by path; the recorded screens carry the name ``<face>/<file>``
            screen_view = screen_views.get(name) or screen_views.get("/".join(path.parts[-2:]))
            tiles = {}
            try:
                # one read: hash, mask and (in :func:`masked_pixels`) the shared photo refer to the same stored pixels
                data = path.read_bytes()
                pixels = decode_stored(data)
                if pixels is None:
                    raise ValueError("image unreadable")
                orientation = exif_orientation(data)
                upright = turn_upright(pixels[..., ::-1], orientation)

                def score(labeler_: Any) -> tuple[np.ndarray, np.ndarray]:
                    """Labels and confidence in the stored frame; the labeler sees the upright picture."""
                    if labeler is None and labeler_ is not window_labeler:
                        with _cached_pass(labeler_, tiles, text_features):
                            found, sure = labeler_.label_image_scores(upright)
                    else:
                        found, sure = labeler_.label_image_scores(upright)
                    return turn_back(np.asarray(found), orientation), turn_back(np.asarray(sure), orientation)

                if labeler is not None:
                    # tests: one combined person+screen fake labeler
                    worker = labeler
                    labels, confidence = score(worker)
                    person_id, screen_id = _label_classes(worker)
                    person_mask = (
                        (labels == person_id).astype(np.uint8)
                        if person_id is not None
                        else np.zeros(labels.shape, dtype=np.uint8)
                    )
                    screen_labels = labels
                    screen_index = screen_id
                    plate_mask = np.zeros(labels.shape, dtype=bool)
                else:
                    # production: the person-only pass keeps the strict person mask exactly as before; screens and
                    # windows run separately so a screen prompt can never take a person pixel.
                    worker = _labeler_for(
                        labeler_cache,
                        "person",
                        ["person"],
                        [list(person_prompts)],
                        None,
                    )
                    person_labels, _ = score(worker)
                    person_mask = (person_labels == 1).astype(np.uint8)
                    screen_worker = _labeler_for(
                        labeler_cache,
                        "screen",
                        ["screen"],
                        [list(screen_prompts)],
                        None,
                    )
                    screen_labels, confidence = score(screen_worker)
                    screen_index = 1
                    plate_worker = _labeler_for(
                        labeler_cache,
                        "plate",
                        ["plate"],
                        [list(PLATE_PROMPTS)],
                        None,
                    )
                    with _min_confidence(plate_worker, PLATE_MIN_CONFIDENCE):
                        plate_labels, plate_confidence = score(plate_worker)
                    plate_mask = _plausible_plates(plate_labels == 1, plate_confidence)
                height, width = person_mask.shape
                if not pixels.shape[:2] == screen_labels.shape == plate_mask.shape == (height, width):
                    raise ValueError("mask and image have different sizes")

                reused_polys = (
                    _reused_screen_polygons(screen_view, width, height)
                    if screen_view is not None
                    else []
                )
                sam_screen = np.zeros((height, width), dtype=np.uint8)
                sam_details: list[dict[str, Any]] = []
                if screen_index is not None and np.any(
                    screen_labels == int(screen_index)
                ):
                    sam_screen, sam_details = _filter_sam_screens(
                        screen_labels,
                        confidence,
                        int(screen_index),
                        (height, width),
                        min_conf=float(screen_min_conf),
                        max_share=float(screen_max_share),
                        close_max_share=float(screen_close_max_share),
                        sam_min_fill=float(screen_sam_min_fill),
                    )

                window_mask = None
                window_worker = None
                if reused_polys or sam_details:
                    if window_labeler is not None:
                        window_worker = window_labeler
                    elif labeler is not None:
                        window_worker = None  # injected test path: no window filtering, never load SAM
                    else:
                        window_worker = _labeler_for(
                            labeler_cache,
                            "window",
                            ["window"],
                            [list(WINDOW_PROMPTS)],
                            None,
                        )
                    if window_worker is not None:
                        window_labels, _window_conf = score(window_worker)
                        window_mask = (window_labels == 1).astype(np.uint8)

                reused_screen, reused_details = _filter_reused_screens(
                    reused_polys,
                    (height, width),
                    sam_screen,
                    window_mask,
                    person_mask,
                    min_conf=float(screen_min_conf),
                    max_share=float(screen_max_share),
                    min_fill=float(screen_min_fill),
                    window_iou_max=float(window_iou_max),
                )

                mask = np.zeros((height, width), dtype=np.uint8)
                mask[person_mask == 1] = MASK_PERSON
                screen_pixels = (sam_screen == MASK_SCREEN) | (
                    reused_screen == MASK_SCREEN
                )
                mask[screen_pixels & (mask != MASK_PERSON)] = MASK_SCREEN
                mask[plate_mask & (mask != MASK_PERSON)] = MASK_PLATE

                mask_name = f"{key}{MASK_SUFFIX}"
                mask_path = cache_dir(project) / mask_name
                mask_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(
                    str(mask_path), np.ascontiguousarray(mask, dtype=np.uint8)
                ):
                    raise OSError(f"could not write {mask_path}")
                entry = {
                    "name": name,
                    "path": str(path.resolve()),
                    "rel_path": _relative(project, path),  # A copied / moved project keeps its masks
                    "sha1": hashlib.sha1(data).hexdigest(),
                    "width": int(width),
                    "height": int(height),
                    "mtime_ns": int(stat.st_mtime_ns),
                    "size_bytes": int(stat.st_size),
                    "prompt_version": PRIVACY_VERSION,
                    "person_prompts": list(person_prompts),
                    "screen_prompts": list(screen_prompts),
                    "window_prompts": list(WINDOW_PROMPTS),
                    "plate_prompts": list(PLATE_PROMPTS),
                    "plate_px": int(np.count_nonzero(plate_mask)),
                    "screen_reused": bool(reused_polys),
                    "screen_sam_px": int(np.count_nonzero(sam_screen == MASK_SCREEN)),
                    "screen_reused_px": int(
                        np.count_nonzero(reused_screen == MASK_SCREEN)
                    ),
                    "screen_window_px": (
                        int(np.count_nonzero(window_mask))
                        if window_mask is not None
                        else 0
                    ),
                    "screen_details": sam_details + reused_details,
                    "mask": mask_name,
                }
                masks[key] = entry
                records[name] = entry
                built += 1
            except Exception as error:  # noqa: BLE001 - one failed image must not lose the others
                LOGGER.warning(
                    "privacy mask for %s failed (%s: %s)",
                    name,
                    type(error).__name__,
                    error,
                )
                failures.append(name)
            finally:
                tiles.clear()
            if built - saved["count"] >= INDEX_SAVE_EVERY or (
                built > saved["count"]
                and time.monotonic() - saved["at"] >= INDEX_SAVE_S
            ):
                save_index()
            if progress is not None:
                try:
                    progress(number / total)
                except Exception:  # noqa: BLE001 - progress is cosmetic
                    pass
            if heartbeat is not None:
                heartbeat(number, len(pending), built)  # may raise to stop the build (abandoned review)
    finally:
        text_features.clear()
        guard.__exit__(None, None, None)
        save_index()
        if session is None:
            try:
                # drop the SAM predictors before handing the memory back, otherwise empty_cache() cannot release it
                labeler_cache.clear()
                worker = screen_worker = plate_worker = window_worker = None
                release_cuda_memory()
            except Exception:  # noqa: BLE001 - never let freeing the GPU break the pre-step
                pass
        else:
            session.builds += 1
            session.built += built

    if session is not None:
        session.skipped += len(skipped)
    missing = failures + skipped + missing
    reasons = [source_reason] if source_reason else []
    if failures:
        reasons.append(
            f"{len(failures)} of {len(pending)} privacy masks could not be built: photos are withheld for them"
        )
    if skipped:
        reasons.append(
            f"privacy mask time budget used up: {len(skipped)} of {len(pending)} masks not built, "
            "their photos are withheld (fail-closed)"
        )
    return {
        "status": STATUS_MISSING if reasons else STATUS_OK,
        "built": built,
        "reused": reused,
        "missing": missing,
        "views": records,
        "reason": "; ".join(reasons),
        "seconds": round(time.monotonic() - started, 2),
        "gpu_free_gb": free,
        "skipped": skipped,
        **counts,
    }


def _screen_options_from_settings() -> dict[str, float]:
    """The configured screen-precision thresholds (defaults when the settings cannot be read)."""
    try:
        from samcloud.assistant.settings import load_settings

        settings = load_settings()
    except Exception:  # noqa: BLE001 - the module defaults are safe
        return {}
    return {
        "screen_min_conf": float(settings.privacy_screen_min_conf),
        "screen_max_share": float(settings.privacy_screen_max_share),
        "screen_close_max_share": float(settings.privacy_screen_close_max_share),
        "screen_min_fill": float(settings.privacy_screen_min_fill),
        "screen_sam_min_fill": float(settings.privacy_screen_sam_min_fill),
        "window_iou_max": float(settings.privacy_window_iou_max),
    }


def ensure_privacy_masks(
    project: Path | str,
    views: Iterable[Any] | None = None,
    *,
    min_gpu_gb: float | None = None,
    labeler: Any = None,
    window_labeler: Any = None,
    progress: Callable[[float], None] | None = None,
    force: bool = False,
    deadline: float | None = None,
    heartbeat: Callable[[int, int, int], None] | None = None,
    **screen_options: float,
) -> dict[str, Any]:
    """Pre-step wrapper: build the masks that are missing / stale before dossiers are built (bounded by ``deadline``,
    see :func:`build_privacy_masks`).  Never raises."""
    try:
        options = screen_options or _screen_options_from_settings()
        return build_privacy_masks(
            project,
            views,
            progress=progress,
            deadline=deadline,
            heartbeat=heartbeat,
            labeler=labeler,
            window_labeler=window_labeler,
            min_gpu_gb=min_gpu_gb,
            force=force,
            screen_min_conf=float(
                options.get("screen_min_conf", DEFAULT_SCREEN_MIN_CONF)
            ),
            screen_max_share=float(
                options.get("screen_max_share", DEFAULT_SCREEN_MAX_SHARE)
            ),
            screen_close_max_share=float(
                options.get("screen_close_max_share", DEFAULT_SCREEN_CLOSE_MAX_SHARE)
            ),
            screen_min_fill=float(
                options.get("screen_min_fill", DEFAULT_SCREEN_MIN_FILL)
            ),
            screen_sam_min_fill=float(
                options.get("screen_sam_min_fill", DEFAULT_SCREEN_SAM_MIN_FILL)
            ),
            window_iou_max=float(options.get("window_iou_max", DEFAULT_WINDOW_IOU_MAX)),
        )
    except Exception as error:  # noqa: BLE001 - a broken pre-step fails closed, never blocks the review
        LOGGER.warning(
            "privacy masks unavailable (%s: %s)", type(error).__name__, error
        )
        return {
            "status": STATUS_MISSING,
            "built": 0,
            "reused": 0,
            "missing": [_view_name(view) for view in (views or [])],
            "views": {},
            "reason": f"privacy masks unavailable ({type(error).__name__})",
            "seconds": 0.0,
            "gpu_free_gb": None,
        }


# -------------------------------------------------------------------------------------------------------- application
def _pixelate(image: np.ndarray, block: int) -> np.ndarray:
    import cv2

    block = max(1, int(block))
    height, width = image.shape[:2]
    small_w = max(1, width // block)
    small_h = max(1, height // block)
    small = cv2.resize(image, (small_w, small_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_NEAREST)


def apply_privacy(image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pixelate persons / faces, licence plates and the inner screen content, leaving everything else untouched.

    The block size is ``max(12 px, 1/30 of the region's bounding box)``; a licence plate gets blocks of half its own
    height, so its characters cannot be read.  A mask of other proportions than the image belongs to another image or
    orientation and raises ``ValueError`` (fail-closed) instead of being stretched over it.
    """
    import cv2

    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image_rgb must have shape (height, width, 3)")
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D uint8 raster")
    if mask.shape[:2] != image.shape[:2]:
        if abs(mask.shape[1] * image.shape[0] - mask.shape[0] * image.shape[1]) > 0.02 * mask.shape[0] * image.shape[1]:
            raise ValueError("mask and image have different proportions")
        mask = cv2.resize(
            mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
        )
    result = image.copy()
    for value, region in privacy_regions(mask).items():
        if value == MASK_PLATE:
            count, _labels, boxes, _centres = cv2.connectedComponentsWithStats(region)
            parts = [boxes[index][:4] for index in range(1, count)]
        else:
            parts = [cv2.boundingRect(region)]
        for x, y, width, height in parts:
            if value == MASK_PLATE:
                block = max(MIN_BLOCK_PX, int(round(min(width, height) / 2)))
                window = (slice(y, y + height), slice(x, x + width))
            else:
                block = max(MIN_BLOCK_PX, int(round(max(width, height) / BLOCK_DIVISOR)))
                window = (slice(None), slice(None))
            selected = region[window].astype(bool)
            result[window][selected] = _pixelate(result[window], block)[selected]
    return result


def privacy_regions(mask: np.ndarray) -> dict[int, np.ndarray]:
    """The pixels :func:`apply_privacy` replaces, per mask value (uint8 0/1).

    Persons / faces and licence plates are dilated (:data:`PERSON_DILATION_PX`, :data:`PLATE_DILATION_PX`); screens are
    eroded by :data:`SCREEN_EROSION_PX` so the frame outline stays recognisable.
    """
    import cv2

    regions: dict[int, np.ndarray] = {}
    for value, grow, shrink in (
        (MASK_PERSON, PERSON_DILATION_PX, 0),
        (MASK_SCREEN, 0, SCREEN_EROSION_PX),
        (MASK_PLATE, PLATE_DILATION_PX, 0),
    ):
        region = (mask == value).astype(np.uint8)
        if not region.any():
            continue
        if grow:
            size = 2 * int(grow) + 1
            region = cv2.dilate(region, np.ones((size, size), np.uint8))
        if shrink:
            size = 2 * int(shrink) + 1
            eroded = cv2.erode(region, np.ones((size, size), np.uint8))
            if eroded.any():
                region = eroded
            # else: a screen thinner than 2 x shrink px -> pixelate the whole mask (fail-safe, never leave it clear)
        regions[value] = region
    return regions


def was_pixelated(clear: np.ndarray, private: np.ndarray, mask: np.ndarray) -> bool:
    """Independent check of a finished picture: every masked region lost its detail.

    Inside a masked region each pixel has either changed or lies in an area without detail (pixelating a plain surface
    changes nothing).  Up to 10 % of the detailed pixels of a connected region may keep their value by coincidence.
    """
    import cv2

    if clear.shape != private.shape or mask.shape != clear.shape[:2]:
        return False
    same = (clear == private).all(axis=2)
    kernel = np.ones((3, 3), np.uint8)
    detailed = (cv2.dilate(clear, kernel).astype(np.int16) - cv2.erode(clear, kernel)).max(axis=2) > 12
    for region in privacy_regions(mask).values():
        count, labels = cv2.connectedComponents(region)
        total = np.bincount(labels[detailed], minlength=count)[1:]
        kept = np.bincount(labels[detailed & same], minlength=count)[1:]
        if (kept > np.maximum(0.1 * total, 10)).any():
            return False
    return True


def _entries_for_image(
    project: Path | str, image_path_value: Path | str
) -> list[dict[str, Any]]:
    """Entries of an image, by absolute path first, then by the path relative to a copied / moved project.  The same file
    can have several: one per view name it was asked for."""
    index = _load_index(project)
    try:
        wanted = Path(image_path_value).resolve()
    except OSError:
        return []
    entries = [entry for entry in (index.get("masks") or {}).values() if isinstance(entry, dict) and entry.get("path")]
    found: list[dict[str, Any]] = []
    for entry in entries:
        try:
            if Path(str(entry["path"])).resolve() == wanted:
                found.append(entry)
        except OSError:
            continue
    relative = _relative(project, wanted)
    if relative:
        found += [entry for entry in entries if entry.get("rel_path") == relative and entry not in found]
    return found


def _entry_for_image(
    project: Path | str, image_path_value: Path | str
) -> dict[str, Any] | None:
    """The entry of an image; a valid one wins over a stale one of the same file."""
    entries = _entries_for_image(project, image_path_value)
    valid = (entry for entry in entries if _valid_entry_mask(project, entry, image_path_value) is not None)
    return next(valid, entries[0] if entries else None)


def _valid_entry_mask(
    project: Path | str,
    entry: dict[str, Any] | None,
    image_path_value: Path | str,
) -> Path | None:
    """Cached mask PNG path for ``entry`` when prompt version, image content, and file on disk are valid."""
    if entry is None or entry.get("prompt_version") != PRIVACY_VERSION:
        return None
    path = Path(image_path_value)
    try:
        stat = path.stat()
    except OSError:
        return None
    if not _same_content(entry, path, stat):
        return None
    mask_path = cache_dir(project) / str(entry.get("mask") or "")
    return mask_path if mask_path.is_file() else None


def has_valid_mask(project: Path | str, image_path_value: Path | str) -> bool:
    """True when ``image_path_value`` already has an up-to-date privacy mask on disk."""
    return (
        _valid_entry_mask(
            project, _entry_for_image(project, image_path_value), image_path_value
        )
        is not None
    )


def privacy_image(
    project: Path | str, image_path_value: Path | str, image_rgb: np.ndarray
) -> np.ndarray | None:
    """The privacy-blurred image, or ``None`` when there is no valid mask (fail-closed).

    The cached mask is only usable when it belongs to exactly this image (same mtime and size) and was built with the
    current :data:`PRIVACY_VERSION`.
    """
    mask = mask_for_image(project, image_path_value)
    if mask is None:
        return None
    try:
        return apply_privacy(image_rgb, mask)
    except ValueError as error:  # mask of another orientation / proportion: withhold the photo
        LOGGER.warning("privacy masks: %s", error)
        return None


def mask_for_image(
    project: Path | str, image_path_value: Path | str
) -> np.ndarray | None:
    """The cached mask (uint8) of an image at its own resolution, or ``None`` when missing / stale."""
    mask_path = _valid_entry_mask(
        project, _entry_for_image(project, image_path_value), image_path_value
    )
    if mask_path is None:
        return None
    import cv2

    return cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)


def masked_pixels(
    project: Path | str, image_path_value: Path | str
) -> tuple[np.ndarray, np.ndarray] | None:
    """(stored BGR pixels, mask) of an image from one read of the file, or ``None``.

    Stricter than :func:`mask_for_image`, for pictures that get published: the mask must have been computed from exactly
    these bytes (content hash, never the mtime) and have the size of the pixels.
    """
    import cv2

    data = Path(image_path_value).read_bytes()
    digest = hashlib.sha1(data).hexdigest()
    for entry in _entries_for_image(project, image_path_value):
        if entry.get("prompt_version") != PRIVACY_VERSION or entry.get("sha1") != digest:
            continue
        pixels = decode_stored(data)
        mask = cv2.imread(str(cache_dir(project) / str(entry.get("mask") or "")), cv2.IMREAD_UNCHANGED)
        if pixels is not None and mask is not None and mask.shape == pixels.shape[:2]:
            return pixels, mask
    return None


_DEFAULT_ENTRY_FOR_IMAGE = _entry_for_image
_DEFAULT_HAS_VALID_MASK = has_valid_mask
_DEFAULT_MASK_FOR_IMAGE = mask_for_image


def valid_mask_lookup(project: Path | str) -> Callable[[Path | str], bool]:
    """Per-request predicate ``path -> bool`` loading the index once when lookup helpers are unpatched."""
    if mask_for_image is not _DEFAULT_MASK_FOR_IMAGE:
        return lambda path: mask_for_image(project, path) is not None
    if (
        _entry_for_image is not _DEFAULT_ENTRY_FOR_IMAGE
        or has_valid_mask is not _DEFAULT_HAS_VALID_MASK
    ):
        return lambda path: bool(has_valid_mask(project, path))
    index = _load_index(project)
    by_path: dict[Path, list[dict[str, Any]]] = {}
    by_rel: dict[str, list[dict[str, Any]]] = {}
    for entry in (index.get("masks") or {}).values():
        if not isinstance(entry, dict) or not entry.get("path"):
            continue
        try:
            by_path.setdefault(Path(str(entry["path"])).resolve(), []).append(entry)
        except OSError:
            pass
        rel = entry.get("rel_path")
        if rel:
            by_rel.setdefault(str(rel), []).append(entry)

    def check(image_path_value: Path | str) -> bool:
        try:
            wanted = Path(image_path_value).resolve()
        except OSError:
            return False
        entries = by_path.get(wanted, []) + by_rel.get(_relative(project, wanted) or "", [])
        return any(_valid_entry_mask(project, entry, wanted) is not None for entry in entries)

    return check


__all__ = [
    "DEFAULT_MIN_GPU_GB",
    "DEFAULT_PROMPTS",
    "DEFAULT_SCREEN_CLOSE_MAX_SHARE",
    "DEFAULT_SCREEN_MAX_SHARE",
    "DEFAULT_SCREEN_MIN_CONF",
    "DEFAULT_SCREEN_MIN_FILL",
    "DEFAULT_SCREEN_SAM_MIN_FILL",
    "DEFAULT_WINDOW_IOU_MAX",
    "MASK_NONE",
    "MASK_PERSON",
    "MASK_PLATE",
    "MASK_SCREEN",
    "PERSON_PROMPTS",
    "PLATE_PROMPTS",
    "PrivacySession",
    "active_session",
    "privacy_session",
    "PRIVACY_VERSION",
    "SCREEN_PROMPTS",
    "STATUS_MISSING",
    "STATUS_OK",
    "WINDOW_PROMPTS",
    "WITHHELD_NOTE",
    "apply_privacy",
    "build_privacy_masks",
    "cache_dir",
    "can_build_masks",
    "ensure_privacy_masks",
    "gpu_ready",
    "has_valid_mask",
    "image_path",
    "mask_for_image",
    "masked_pixels",
    "pending_masks",
    "privacy_image",
    "privacy_regions",
    "prompt_groups",
    "valid_mask_lookup",
    "was_pixelated",
]


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Prepare privacy masks for the aligned photos.")
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args(argv)

    def heartbeat(done: int, total: int, built: int) -> None:
        print(f"[masks] {done}/{total}", flush=True)

    result = ensure_privacy_masks(args.project, heartbeat=heartbeat)
    missing = len(result["missing"])
    if result["reason"] or missing:
        print("[masks]", result["reason"] or "Some photos could not be read.", flush=True)
    print(
        f"[masks] done: built={result['built']} reused={result['reused']} missing={missing} seconds={result['seconds']}",
        flush=True,
    )
    return int(bool(missing) or result["status"] != STATUS_OK)


if __name__ == "__main__":
    raise SystemExit(main())
