# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class-aware boundary classification of 2D segments (WP2, behind ``boundaries.enabled``, default off).

The per-view SAM label raster (``dense/sam_labels/<view.name>.png``) stores the SAMcloud scalar class id in each
pixel: the value is the index into :func:`samcloud.lines3d.cloud.class_names` (0 = unknown, the other ids follow
the project class list).  A 2D segment is a boundary between the two surfaces on its two sides; both sides are
sampled along the segment and their class groups decide the kind (wall/floor, wall/ceiling, door/window jamb,
head, mullion, frame).  Nothing here changes the 3D line geometry: the kinds are carried through the
reconstruction and written next to the lines.

Kind / group ids are the contract of the ``kind`` / ``kind_share`` output arrays (see :mod:`samcloud.lines3d.io`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

KIND_UNKNOWN = -1
KIND_OTHER = 0
KIND_WALL_FLOOR = 1
KIND_WALL_CEILING = 2
KIND_JAMB = 3
KIND_HEAD = 4
KIND_MULLION = 5
KIND_FRAME = 6

KIND_IDS = {
    "other": KIND_OTHER,
    "wall_floor": KIND_WALL_FLOOR,
    "wall_ceiling": KIND_WALL_CEILING,
    "jamb": KIND_JAMB,
    "head": KIND_HEAD,
    "mullion": KIND_MULLION,
    "frame": KIND_FRAME,
}
KIND_NAMES = {
    KIND_UNKNOWN: "unknown",
    KIND_OTHER: "other",
    KIND_WALL_FLOOR: "wall_floor",
    KIND_WALL_CEILING: "wall_ceiling",
    KIND_JAMB: "jamb",
    KIND_HEAD: "head",
    KIND_MULLION: "mullion",
    KIND_FRAME: "frame",
}

GROUP_OTHER = 0
GROUP_WALL = 1
GROUP_FLOOR = 2
GROUP_CEILING = 3
GROUP_DOOR = 4
GROUP_WINDOW = 5
GROUP_COUNT = 6

CUBEMAP_FACES = ("front", "right", "back", "left", "up", "down")
_NAME_GROUPS = {
    "wall": GROUP_WALL,
    "floor": GROUP_FLOOR,
    "ceiling": GROUP_CEILING,
    "door": GROUP_DOOR,
    "window": GROUP_WINDOW,
}


def cubemap_face(name: str) -> str | None:
    """First path component lower-cased when it is one of the six cubemap faces and there is more than one
    component, else None (precedent ``samcloud.colmap.depth_fill._updown_face``)."""
    parts = str(name).replace("\\", "/").split("/")
    if len(parts) > 1 and parts[0].lower() in CUBEMAP_FACES:
        return parts[0].lower()
    return None


def class_group_lut(class_names: list[str] | None) -> np.ndarray | None:
    """Length-256 int64 LUT: SAMcloud class id -> surface group.

    Class names are matched by their short, lower-cased first comma token (the same convention as
    :func:`samcloud.lines3d.cloud.class_names`).  Id 0 and every unknown name map to ``GROUP_OTHER``.
    Returns None when ``class_names`` is empty/None.
    """
    if not class_names:
        return None
    lut = np.zeros(256, dtype=np.int64)
    for index, name in enumerate(class_names):
        if index == 0 or index >= lut.size:
            continue
        token = str(name).split(",", 1)[0].strip().lower()
        lut[index] = _NAME_GROUPS.get(token, GROUP_OTHER)
    return lut


def _pair_kinds(
    group_a: np.ndarray, group_b: np.ndarray, angle_deg: np.ndarray
) -> np.ndarray:
    """Vectorised :func:`pair_kind` over broadcast group / angle arrays."""
    group_a = np.asarray(group_a, dtype=np.int64)
    group_b = np.asarray(group_b, dtype=np.int64)
    angle = np.asarray(angle_deg, dtype=np.float64)
    group_a, group_b, angle = np.broadcast_arrays(group_a, group_b, angle)
    kinds = np.full(group_a.shape, KIND_OTHER, dtype=np.int64)
    vertical = angle >= 60.0
    horizontal = angle <= 30.0
    wall_floor = ((group_a == GROUP_WALL) & (group_b == GROUP_FLOOR)) | (
        (group_a == GROUP_FLOOR) & (group_b == GROUP_WALL)
    )
    wall_ceiling = ((group_a == GROUP_WALL) & (group_b == GROUP_CEILING)) | (
        (group_a == GROUP_CEILING) & (group_b == GROUP_WALL)
    )
    kinds[wall_floor] = KIND_WALL_FLOOR
    kinds[wall_ceiling] = KIND_WALL_CEILING
    window_window = (group_a == GROUP_WINDOW) & (group_b == GROUP_WINDOW)
    kinds[window_window & vertical] = KIND_MULLION
    opening = (
        (group_a == GROUP_WALL) & ((group_b == GROUP_DOOR) | (group_b == GROUP_WINDOW))
    ) | (
        (group_b == GROUP_WALL) & ((group_a == GROUP_DOOR) | (group_a == GROUP_WINDOW))
    )
    kinds[opening & vertical] = KIND_JAMB
    kinds[opening & horizontal] = KIND_HEAD
    kinds[opening & ~vertical & ~horizontal] = KIND_FRAME
    return kinds


def pair_kind(group_a: int, group_b: int, angle_deg: float) -> int:
    """Boundary kind of a segment between two surface groups at ``angle_deg`` (0 horizontal, 90 vertical)."""
    return int(
        _pair_kinds(
            np.asarray([group_a]),
            np.asarray([group_b]),
            np.asarray([angle_deg], dtype=np.float64),
        )[0]
    )


def _side_mode(groups: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per fraction mode of the valid side samples (ties: smallest group) and whether a side has any sample."""
    counts = np.zeros(groups.shape[:-1] + (GROUP_COUNT,), dtype=np.int64)
    for value in range(GROUP_COUNT):
        counts[..., value] = ((groups == value) & valid).sum(axis=-1)
    return np.argmax(counts, axis=-1).astype(np.int64), valid.any(axis=-1)


def segment_kinds(
    segments: np.ndarray,
    labels: np.ndarray,
    group_lut: np.ndarray,
    *,
    view_width: int,
    view_height: int,
    min_mask_share: float,
    min_length_px: float,
    border_margin_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Kind and mask share of each full-resolution segment from a class-label raster.

    ``segments`` (n, 4) are in full-resolution view pixels; ``labels`` is a 2-D class raster (possibly at a
    different resolution, mapped with ``sx = labels.width / view_width`` and similarly ``sy``).  Both sides of
    the segment are sampled at seven fractions and a few pixels along the unit normal; a fraction is usable only
    when both sides have at least one valid sample (inside the image border margin and the raster).
    ``mask_share`` is the share of usable fractions whose sides differ in group or are both window; the kind is
    the majority :func:`pair_kind` over those fractions.  Unusable segments get ``KIND_UNKNOWN``.

    Returns ``(kind int64 (n,), mask_share float64 (n,))``; no segment is filtered here.
    """
    segments = np.asarray(segments, dtype=np.float64).reshape(-1, 4)
    n = len(segments)
    kind = np.full(n, KIND_UNKNOWN, dtype=np.int64)
    share = np.zeros(n, dtype=np.float64)
    if n == 0 or view_width <= 0 or view_height <= 0:
        return kind, share
    labels = np.asarray(labels)
    if labels.ndim == 3:
        labels = labels[:, :, 0]
    if labels.ndim != 2 or labels.size == 0:
        return kind, share
    height, width = labels.shape

    p1, p2 = segments[:, 0:2], segments[:, 2:4]
    delta = p2 - p1
    length = np.hypot(delta[:, 0], delta[:, 1])
    direction = delta / np.maximum(length, 1e-9)[:, None]
    normal = np.stack([-direction[:, 1], direction[:, 0]], axis=1)
    fractions = np.linspace(0.15, 0.85, 7)
    offsets = np.array([-6.0, -5.0, -4.0, -3.0, 3.0, 4.0, 5.0, 6.0])

    points = (
        p1[:, None, None, :]
        + fractions[None, :, None, None] * delta[:, None, None, :]
        + offsets[None, None, :, None] * normal[:, None, None, :]
    )  # (n, 7, 8, 2)

    margin = float(border_margin_px)
    in_border = (
        (points[..., 0] >= margin)
        & (points[..., 0] <= (view_width - 1) - margin)
        & (points[..., 1] >= margin)
        & (points[..., 1] <= (view_height - 1) - margin)
    )

    sx = width / float(view_width)
    sy = height / float(view_height)
    px = np.round((points[..., 0] + 0.5) * sx - 0.5).astype(np.int64)
    py = np.round((points[..., 1] + 0.5) * sy - 0.5).astype(np.int64)
    in_raster = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    valid = in_border & in_raster
    # Outside the raster the clipped pixel value is unused (valid is False there).
    label_values = np.asarray(labels)[
        np.clip(py, 0, height - 1), np.clip(px, 0, width - 1)
    ].astype(np.int64)
    label_values = np.clip(label_values, 0, len(group_lut) - 1)
    groups = group_lut[label_values]

    left_mode, left_ok = _side_mode(groups[..., :4], valid[..., :4])
    right_mode, right_ok = _side_mode(groups[..., 4:], valid[..., 4:])
    fraction_valid = left_ok & right_ok
    boundary = fraction_valid & (
        (left_mode != right_mode)
        | ((left_mode == GROUP_WINDOW) & (right_mode == GROUP_WINDOW))
    )
    valid_count = fraction_valid.sum(axis=1)
    share = boundary.sum(axis=1) / np.maximum(valid_count, 1)

    angle = np.degrees(np.arctan2(np.abs(delta[:, 1]), np.abs(delta[:, 0])))
    kinds_matrix = _pair_kinds(left_mode, right_mode, angle[:, None])
    rows = np.nonzero(boundary)[0]
    columns = kinds_matrix[boundary]
    if len(rows):
        counts = np.bincount(rows * 7 + columns, minlength=n * 7).reshape(n, 7)
        has = counts.sum(axis=1) > 0
        majority = np.argmax(counts, axis=1)
        kind[has] = majority[has]
    else:
        has = np.zeros(n, dtype=bool)

    bad = (
        (~has)
        | (valid_count == 0)
        | (share < float(min_mask_share))
        | (length < float(min_length_px))
    )
    kind[bad] = KIND_UNKNOWN
    return kind, share


def load_labels(dense_dir: Path | str, view: Any) -> np.ndarray | None:
    """SAM class raster of ``view`` (``dense/sam_labels/<view.name>.png``) at the view resolution, or None."""
    path = Path(dense_dir) / "sam_labels" / f"{view.name}.png"
    if not path.is_file():
        return None
    try:
        import cv2

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except Exception:  # noqa: BLE001 - an unreadable raster means "no labels"
        return None
    if image is None:
        return None
    if image.ndim == 3:
        image = image[:, :, 0]
    if image.shape != (int(view.height), int(view.width)):
        import cv2

        image = cv2.resize(
            image, (int(view.width), int(view.height)), interpolation=cv2.INTER_NEAREST
        )
    return np.asarray(image)


def apply_boundaries(
    views: Iterable[Any],
    segments: list[np.ndarray],
    dense_dir: Path | str,
    class_names: list[str] | None,
    settings: dict,
    *,
    logger: Callable[[str], None] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray] | None, dict]:
    """Keep the boundary segments of every view and return their kinds (see the module docstring).

    Without class names the segments are returned unchanged with ``kinds=None`` and a note (no crash).  Views
    without a SAM label raster fall back to keeping all their segments with ``kind = KIND_UNKNOWN``.
    """
    views = list(views)
    settings = settings or {}
    stats: dict[str, Any] = {
        "enabled": True,
        "views": len(views),
        "views_with_labels": 0,
        "segments_in": int(sum(len(s) for s in segments)),
        "segments_out": 0,
        "kind_counts": {name: 0 for name in KIND_NAMES.values()},
        "notes": [],
    }
    if not class_names:
        stats["segments_out"] = stats["segments_in"]
        stats["notes"].append(
            "class names unavailable: boundary classification skipped"
        )
        if logger is not None:
            logger(
                "lines3d: boundaries enabled but class names are unavailable; keeping all segments"
            )
        return list(segments), None, stats

    group_lut = class_group_lut(class_names)
    enabled_kinds: set[int] = set()
    for name in settings.get("kinds") or []:
        key = str(name).strip()
        if key not in KIND_IDS:
            raise ValueError(
                f"unknown boundary kind {name!r}; expected one of {sorted(KIND_IDS)}"
            )
        enabled_kinds.add(KIND_IDS[key])
    min_mask_share = float(settings.get("min_mask_share", 0.6))
    min_length_px = float(settings.get("min_length_px", 20))
    border_margin_px = int(settings.get("border_margin_px", 0))

    filtered: list[np.ndarray] = []
    kinds_out: list[np.ndarray] = []
    missing: list[str] = []
    for index, view in enumerate(views):
        seg = np.asarray(segments[index], dtype=np.float32).reshape(-1, 4)
        labels = load_labels(dense_dir, view)
        if labels is None:
            missing.append(str(view.name))
            filtered.append(seg)
            kinds_out.append(np.full(len(seg), KIND_UNKNOWN, dtype=np.int64))
            continue
        stats["views_with_labels"] += 1
        margin = border_margin_px if cubemap_face(view.name) is not None else 0
        kind, _share = segment_kinds(
            seg,
            labels,
            group_lut,
            view_width=int(view.width),
            view_height=int(view.height),
            min_mask_share=min_mask_share,
            min_length_px=min_length_px,
            border_margin_px=margin,
        )
        keep = kind >= 0
        if enabled_kinds:
            keep &= np.isin(kind, list(enabled_kinds))
        filtered.append(seg[keep].astype(np.float32))
        kinds_out.append(kind[keep].astype(np.int64))

    if missing:
        example = ", ".join(missing[:3]) + (" ..." if len(missing) > 3 else "")
        stats["notes"].append(f"no SAM labels for {len(missing)} view(s): {example}")
    stats["segments_out"] = int(sum(len(s) for s in filtered))
    all_kinds = np.concatenate(kinds_out) if kinds_out else np.zeros(0, dtype=np.int64)
    stats["kind_counts"] = {
        name: int(np.count_nonzero(all_kinds == value))
        for value, name in KIND_NAMES.items()
    }
    if logger is not None:
        logger(
            f"lines3d: boundaries kept {stats['segments_out']}/{stats['segments_in']} 2D segments "
            f"({stats['views_with_labels']}/{len(views)} views with labels)"
        )
    return filtered, kinds_out, stats
