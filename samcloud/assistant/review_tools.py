# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read tools of the systematic AI review (indoor plan, tool tier "full"): accuracy metrics and photo evidence.

* ``element_fit(element_id)``: how well one element matches the classified point cloud -- for walls the RMS / p90
  distance of the wall points to the nearest wall face, the share of the wall length with points, the measured top
  height and the SAM3 classes in the band; for furniture / ceiling objects the share of points inside the footprint, the
  measured oriented size and height range against the element's, and the classes; for openings how empty the hole is.
  ``doubtful`` + ``reasons`` flag elements whose geometry or type looks questionable (low point support, a majority of
  furniture points in a "wall", ...): only for those photos are worth their tokens.
* ``element_photos(element_id, max_images=3)``: crops of the source photos that show the element (projected box drawn in
  magenta), see :mod:`samcloud.assistant.photos`.  Without image support of the model the tool answers with a note and the
  review continues with the points only.

Both read the turn's proposal plan (the base plus the edits of this turn) and never change anything.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

WALL_SEARCH_M = (
    0.25  # points up to this far beyond a wall face belong to the wall check
)
WALL_BIN_M = 0.20  # coverage bins along a wall
FURNITURE_MARGIN_M = 0.15
MIN_SUPPORT_POINTS = 40
LOW_COVERAGE = 0.35
FURNITURE_CLASS_NAMES = ("furniture", "appliances", "sanitary fixtures")
OPENING_CORE_M = (0.6, 1.8)
WALL_CLASS = 2  # SAM3 indoor class "wall"  # heights of the opening core that should be mostly empty

_ELEMENT = {
    "type": "string",
    "description": "Plan id of the element (e.g. W003, O002, F007, C001).",
}
FIT_SCHEMA = {
    "type": "object",
    "properties": {"element_id": _ELEMENT},
    "required": ["element_id"],
    "additionalProperties": False,
}
PHOTOS_SCHEMA = {
    "type": "object",
    "properties": {
        "element_id": _ELEMENT,
        "max_images": {
            "type": "integer",
            "minimum": 1,
            "maximum": 6,
            "description": "Number of photos from different camera positions (default 3).",
        },
    },
    "required": ["element_id"],
    "additionalProperties": False,
}
FIT_DESCRIPTION = (
    "Accuracy check of one element against the point cloud: RMS / p90 deviation (walls), point coverage, "
    "measured size / height vs the element, SAM3 classes, and 'doubtful' with reasons."
)
PHOTOS_DESCRIPTION = (
    "Crops of the source photos that show one element from several camera positions (its box drawn in "
    "magenta); for a room: overview photos of the room. Look before every type decision, every delete "
    "and for every doubtful wall, door, window or wardrobe. When no camera sees the element the answer "
    "says so and names the nearest views."
)


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def _shares(counts: dict[str, int]) -> dict[str, float]:
    total = float(sum(counts.values())) or 1.0
    return {name: _r(count / total, 2) for name, count in list(counts.items())[:4]}


def _wall_fit(cloud: Any, plan: Any, wall: Any) -> dict[str, Any]:
    from samcloud.assistant.edits import _face_a_side, _wall_axis

    upm = float(plan.units_per_metre or 1.0)
    p0, _p1, u, length = _wall_axis(wall)
    p0, length = p0 / upm, length / upm
    normal = np.asarray(
        _face_a_side(wall), dtype=float
    )  # side "a" = the wall's face_a (move_wall offset_m > 0 goes there)
    half = float(wall.thickness_m) / 2.0
    reach = half + WALL_SEARCH_M
    corners = np.asarray(
        [p0 + normal * s + u * t for s in (-reach, reach) for t in (0.0, length)]
    )
    box = {
        "x": [float(corners[:, 0].min()), float(corners[:, 0].max())],
        "y": [float(corners[:, 1].min()), float(corners[:, 1].max())],
    }
    storey = cloud.storey_height_m() or 2.5
    indices = cloud.select(box, min_height_m=0.15)
    xy = cloud.xy_m(indices)
    heights = cloud.height_m(indices)
    rel = xy - p0
    along, across = rel @ u, rel @ normal
    keep = (
        (along >= 0)
        & (along <= length)
        & (np.abs(across) <= reach)
        & (heights <= storey - 0.10)
    )
    along, across, heights, indices = (
        along[keep],
        across[keep],
        heights[keep],
        indices[keep],
    )
    result: dict[str, Any] = {
        "id": wall.id,
        "kind": "wall",
        "points": int(len(indices)),
        "length_m": _r(length),
        "thickness_m": _r(wall.thickness_m),
    }
    reasons: list[str] = []
    if len(indices) < MIN_SUPPORT_POINTS:
        result.update(
            {"doubtful": True, "reasons": ["almost no points along this wall"]}
        )
        return result
    wall_class = np.asarray(cloud.cls[indices]) == WALL_CLASS
    face = (
        across[wall_class] if int(wall_class.sum()) >= MIN_SUPPORT_POINTS else across
    )  # wall-class points if enough
    deviation = np.abs(np.abs(face) - half)  # distance to the nearer face
    result["rms_m"] = _r(math.sqrt(float(np.mean(deviation**2))))
    result["p90_m"] = _r(float(np.percentile(deviation, 90)))
    offsets = []
    for sign in (
        1.0,
        -1.0,
    ):  # where the points of each face really are (+ = further out than the plan face)
        side_points = face[face * sign > 0]
        offsets.append(
            _r(float(np.median(np.abs(side_points))) - half)
            if len(side_points) >= MIN_SUPPORT_POINTS
            else None
        )
    result["face_offset_a_b_m"] = offsets
    bins = max(1, int(math.ceil(length / WALL_BIN_M)))
    filled = np.unique(np.clip((along / length * bins).astype(int), 0, bins - 1))
    coverage = len(filled) / float(bins)
    result["coverage"] = _r(coverage, 2)
    sides = (np.mean(across > 0), np.mean(across < 0))
    result["points_side_a_b"] = [_r(sides[0], 2), _r(sides[1], 2)]
    result["top_m"] = _r(float(np.percentile(heights, 98)))
    result["wall_height_m"] = _r(float(wall.height_m) if wall.height_m else storey)
    counts = cloud.class_counts(indices)
    result["classes"] = _shares(counts)
    furniture_share = sum(
        v for k, v in result["classes"].items() if k in FURNITURE_CLASS_NAMES
    )
    if coverage < LOW_COVERAGE:
        reasons.append(f"points on only {coverage:.0%} of the wall length")
    if furniture_share >= 0.45:
        reasons.append(
            f"{furniture_share:.0%} furniture / appliance points: may be a cabinet / shelf, not a wall"
        )
    if result["p90_m"] > 0.10 or any(o is not None and abs(o) > 0.05 for o in offsets):
        reasons.append(
            f"wall points off the plan faces: p90 {result['p90_m']:.2f} m, face offsets a/b {offsets}"
        )
    if (
        result["top_m"] < result["wall_height_m"] - 0.40
        and storey - result["top_m"] > 0.4
    ):
        reasons.append(
            f"points end at {result['top_m']:.2f} m, below the ceiling: low wall or furniture?"
        )
    result["doubtful"] = bool(reasons)
    result["reasons"] = reasons
    fixes = _wall_fixes(wall, offsets, result["top_m"], result["wall_height_m"], storey)
    if fixes:
        result["suggested_fix"] = fixes
    return result


def _wall_fixes(
    wall: Any,
    offsets: list[float | None],
    top_m: float,
    wall_height_m: float,
    storey: float,
) -> list[dict[str, Any]]:
    """Edit calls that would put the wall onto the measured faces (from the face offsets: + = the points lie further
    out than the plan face) and up to the ceiling; only clear cases (3 cm to 0.5 m)."""
    fixes: list[dict[str, Any]] = []
    a, b = offsets
    thickness = float(wall.thickness_m)

    def clear(value: float | None) -> bool:
        return value is not None and 0.03 <= abs(value) <= 0.5

    if a is not None and b is not None:
        total, shift = a + b, (a - b) / 2.0
        new_thickness = thickness + total
        if (
            abs(total) >= 0.05
            and 0.05 <= new_thickness <= 0.8
            and (clear(a) or clear(b))
        ):
            anchor = (
                "face_b" if abs(b) < 0.02 else "face_a" if abs(a) < 0.02 else "centre"
            )
            fix = {
                "tool": "set_wall_thickness",
                "target": wall.id,
                "thickness_m": _r(new_thickness),
                "anchor": anchor,
            }
            if (
                total < 0
            ):  # points inside the band: furniture in front of the wall can look like a thinner wall
                fix["note"] = (
                    "thinner than the plan: confirm with fit_surface kind wall (thickness_m) or a photo first"
                )
            fixes.append(fix)
            if anchor == "centre" and abs(shift) >= 0.03:
                fixes.append(
                    {
                        "tool": "move_wall",
                        "target": wall.id,
                        "offset_m": _r(shift),
                        "chain": False,
                    }
                )
        elif abs(shift) >= 0.03 and abs(shift) <= 0.5:
            fixes.append(
                {
                    "tool": "move_wall",
                    "target": wall.id,
                    "offset_m": _r(shift),
                    "chain": False,
                }
            )
    elif clear(a):
        fixes.append(
            {
                "tool": "move_wall",
                "target": wall.id,
                "offset_m": _r(a),
                "chain": False,
                "note": "only face a is visible: the thickness is not measured",
            }
        )
    elif clear(b):
        fixes.append(
            {
                "tool": "move_wall",
                "target": wall.id,
                "offset_m": _r(-b),
                "chain": False,
                "note": "only face b is visible: the thickness is not measured",
            }
        )
    if (
        wall.height_m
        and float(wall.height_m) < storey - 0.10
        and top_m >= storey - 0.25
    ):
        fixes.append({"tool": "set_wall_height", "target": wall.id, "to_ceiling": True})
    return fixes


def _oriented_size(xy: np.ndarray) -> tuple[float, float] | None:
    if len(xy) < 10:
        return None
    centred = xy - xy.mean(axis=0)
    _values, vectors = np.linalg.eigh(centred.T @ centred / len(xy))
    a, b = centred @ vectors[:, -1], centred @ vectors[:, 0]
    width = float(np.percentile(a, 98) - np.percentile(a, 2))
    depth = float(np.percentile(b, 98) - np.percentile(b, 2))
    return max(width, depth), min(width, depth)


def _furniture_fit(
    cloud: Any, plan: Any, kind: str, element: Any, z_range: tuple[float, float] | None
) -> dict[str, Any]:
    import shapely
    from shapely.geometry import Polygon

    upm = float(plan.units_per_metre or 1.0)
    footprint = (
        element.get("footprint") if isinstance(element, dict) else element.footprint
    )
    ring = np.asarray(footprint, dtype=float).reshape(-1, 2) / upm
    polygon = Polygon(ring)
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    minx, miny, maxx, maxy = polygon.bounds
    margin = min(FURNITURE_MARGIN_M, max(0.03, 0.5 * min(maxx - minx, maxy - miny)))
    box: dict[str, Any] = {
        "x": [minx - margin, maxx + margin],
        "y": [miny - margin, maxy + margin],
    }
    low, high = z_range if z_range is not None else (0.0, 2.5)
    box["z"] = [max(0.03, low - 0.10), high + 0.15]
    indices = cloud.select(box)
    xy = cloud.xy_m(indices)
    result: dict[str, Any] = {
        "id": getattr(element, "id", None) or element.get("id"),
        "kind": kind,
        "points": int(len(indices)),
    }
    rectangle = polygon.minimum_rotated_rectangle
    edges = np.diff(np.asarray(rectangle.exterior.coords)[:3], axis=0)
    sides = sorted(
        (float(np.linalg.norm(edges[0])), float(np.linalg.norm(edges[1]))), reverse=True
    )
    result["size_m"] = [_r(sides[0]), _r(sides[1]), _r(high - low)]
    result["z_m"] = [_r(low), _r(high)]
    reasons: list[str] = []
    if len(indices) < MIN_SUPPORT_POINTS:
        result.update(
            {
                "doubtful": True,
                "reasons": [
                    "almost no points at this element: missing evidence or false element"
                ],
            }
        )
        return result
    inside = shapely.contains_xy(polygon.buffer(0.03), xy[:, 0], xy[:, 1])
    result["inside_share"] = _r(float(inside.mean()), 2)
    pts_in = xy[inside]
    heights = cloud.height_m(indices)[inside] if inside.any() else np.empty(0)
    measured = _oriented_size(pts_in) if len(pts_in) else None
    if measured is not None:
        result["measured_size_m"] = [_r(measured[0]), _r(measured[1])]
    if len(heights) >= 10:
        result["measured_z_m"] = [
            _r(float(np.percentile(heights, 2))),
            _r(float(np.percentile(heights, 98))),
        ]
    counts = cloud.class_counts(indices[inside]) if inside.any() else {}
    result["classes"] = _shares(counts)
    furniture_share = sum(
        v for k, v in result["classes"].items() if k in FURNITURE_CLASS_NAMES
    )
    wall_share = float(result["classes"].get("wall", 0.0))
    if result["inside_share"] < 0.5:
        reasons.append(
            f"only {result['inside_share']:.0%} of the nearby points lie inside the outline: shifted / too small?"
        )
    if measured is not None and (
        abs(measured[0] - sides[0]) > max(0.15, 0.25 * sides[0])
        or abs(measured[1] - sides[1]) > max(0.12, 0.30 * sides[1])
    ):
        reasons.append(
            f"measured size {measured[0]:.2f} x {measured[1]:.2f} m vs plan {sides[0]:.2f} x {sides[1]:.2f} m"
        )
    if "measured_z_m" in result and abs(result["measured_z_m"][1] - high) > max(
        0.15, 0.2 * (high - low)
    ):
        reasons.append(
            f"measured top {result['measured_z_m'][1]:.2f} m vs plan {high:.2f} m"
        )
    if kind == "furniture" and wall_share >= 0.5 and furniture_share < 0.3:
        reasons.append(
            f"{wall_share:.0%} wall points: maybe part of a wall, not furniture"
        )
    result["doubtful"] = bool(reasons)
    result["reasons"] = reasons
    return result


def _opening_fit(cloud: Any, plan: Any, opening: Any) -> dict[str, Any]:
    upm = float(plan.units_per_metre or 1.0)
    centre = np.asarray(opening.center, dtype=float) / upm
    axis = np.asarray((math.cos(opening.axis_angle), math.sin(opening.axis_angle)))
    normal = np.asarray((-axis[1], axis[0]))
    half_w = float(opening.width_m) / 2.0
    half_t = float(opening.wall_thickness_m) / 2.0 + 0.05
    corners = np.asarray(
        [
            centre + axis * a + normal * b
            for a in (-half_w, half_w)
            for b in (-half_t, half_t)
        ]
    )
    low = (
        max(float(opening.sill_m), OPENING_CORE_M[0])
        if opening.kind == "window"
        else OPENING_CORE_M[0]
    )
    high = min(float(opening.head_m), OPENING_CORE_M[1])
    box = {
        "x": [float(corners[:, 0].min()), float(corners[:, 0].max())],
        "y": [float(corners[:, 1].min()), float(corners[:, 1].max())],
        "z": [low, max(low + 0.1, high)],
    }
    indices = cloud.select(box)
    rel = cloud.xy_m(indices) - centre
    keep = (np.abs(rel @ axis) <= half_w * 0.8) & (np.abs(rel @ normal) <= half_t)
    indices = indices[keep]
    counts = cloud.class_counts(indices)
    wall_points = int(counts.get("wall", 0))
    area = max(1e-3, 2 * half_w * 0.8 * (box["z"][1] - box["z"][0]))
    result = {
        "id": opening.id,
        "kind": opening.kind,
        "width_m": _r(opening.width_m),
        "sill_m": _r(opening.sill_m),
        "head_m": _r(opening.head_m),
        "core_points": int(len(indices)),
        "wall_points_per_m2": _r(wall_points / area, 1),
        "classes": _shares(counts),
    }
    reasons = []
    if wall_points / area > 400:
        reasons.append(
            "many wall points inside the opening: maybe no opening here (or shifted)"
        )
    result["doubtful"] = bool(reasons)
    result["reasons"] = reasons
    return result


def element_fit(ctx: Any, element_id: str) -> dict[str, Any]:
    """The ``element_fit`` result of one element of the turn's proposal plan (see the module doc)."""
    from samcloud.assistant.domains.indoor import height_range
    from samcloud.assistant.edits import find_element

    plan = ctx.proposal.plan
    found = find_element(plan, str(element_id))
    if found is None:
        return {"id": element_id, "found": False}
    kind, element = found
    cloud = ctx.get_cloud()
    if kind == "wall":
        return _wall_fit(cloud, plan, element)
    if kind in ("furniture", "ceiling_object"):
        try:
            z_range = height_range(plan, kind, str(element_id))
        except Exception:  # noqa: BLE001 - default heights
            z_range = None
        return _furniture_fit(cloud, plan, kind, element, z_range)
    if kind == "opening":
        return _opening_fit(cloud, plan, element)
    if kind == "stair":
        from samcloud.assistant.edits_stairs import stair_snapshot, tread_support

        seen, treads = tread_support(cloud, element, plan.units_per_metre or 1.0, float(plan.floor_z)) if cloud is not None else (0, 0)
        return {**stair_snapshot(plan, element), "kind": "stair", "found": True, "treads": treads, "treads_seen": seen,
                "doubtful": bool(treads) and seen < 0.5 * treads,
                **({"reason": f"only {seen} of {treads} treads lie on scan points: another shape (curved, winding), position or riser count?"}
                   if treads and seen < 0.5 * treads else {})}
    if (
        kind == "room"
    ):  # completeness of the room: floor / ceiling coverage, open outline stretches, contents
        from samcloud.assistant.review_tools_rooms import room_report

        report = room_report(cloud, plan, element)
        report["kind"] = "room"
        report["doubtful"] = bool(report.get("problems"))
        return report
    return {
        "id": element_id,
        "kind": kind,
        "note": "no accuracy metric for this element type",
    }


def _fit_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    return ToolResult(to_json(element_fit(ctx, str(arguments.get("element_id") or ""))))


def _photos_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.domains.indoor import height_range, outline_ring
    from samcloud.assistant.edits import find_element
    from samcloud.assistant.tools import ToolResult, to_json

    element_id = str(arguments.get("element_id") or "")
    plan = ctx.proposal.plan
    found = find_element(plan, element_id)
    if found is None:
        return ToolResult(to_json({"id": element_id, "found": False}))
    if not ctx.images_allowed:
        return ToolResult(
            to_json(
                {
                    "id": element_id,
                    "images": 0,
                    "note": "this model cannot see images (or images are off): judge it from the points",
                }
            )
        )
    kind = found[0]
    stats = getattr(ctx, "stats", None)
    ring = outline_ring(plan, kind, element_id)
    if not ring:
        return ToolResult(
            to_json(
                {
                    "id": element_id,
                    "images": 0,
                    "note": "the element has no outline to look for",
                }
            )
        )
    try:
        z_range = height_range(plan, kind, element_id)
    except Exception:  # noqa: BLE001 - default heights
        z_range = None
    try:
        max_images = int(arguments.get("max_images") or 3)
    except (TypeError, ValueError):
        max_images = 3
    max_images = max(1, min(6, max_images))
    from samcloud.assistant.photos import area_photos, element_photos

    if kind == "room":  # overview photos: the views that show most of the room
        upm = float(plan.units_per_metre or 1.0)
        local = [[float(x) * upm, float(y) * upm] for x, y in ring]
        found_photos = area_photos(
            ctx.project, plan, local, (0.0, 2.4), max_images=max_images
        )
        default_note = "overview photos of the room (no box drawn)"
    else:
        upm = float(plan.units_per_metre or 1.0)
        local = [[float(x) * upm, float(y) * upm] for x, y in ring]
        floor = float(plan.floor_z) / upm
        relative = (
            None
            if z_range is None
            else (float(z_range[0]) - floor, float(z_range[1]) - floor)
        )
        found_photos = element_photos(
            ctx.project, plan, local, relative, max_images=max_images
        )
        default_note = "magenta = the element's box in the plan"
    images = list(found_photos.get("images") or [])
    counter = getattr(ctx, "photo_counter", None)
    if isinstance(counter, list):
        counter.append(len(images))
    if isinstance(stats, dict):
        stats["images"] = stats.get("images", 0) + len(images)
        stats["no_view"] = stats.get("no_view", 0) + (0 if images else 1)
    payload = {
        "id": element_id,
        "images": len(images),
        "views": found_photos.get("views") or [],
        "note": found_photos.get("reason") or default_note,
    }
    for key in ("fallback", "nearest_views"):
        if found_photos.get(key):
            payload[key] = found_photos[key]
    return ToolResult(json.dumps(payload, ensure_ascii=False), images)


MAX_SHAPE_PROBES = 6  # the probe is slow (views, SAM, TRELLIS, fit): a few unclean objects per turn
PROBE_SCHEMA = {
    "type": "object",
    "properties": {"element_id": _ELEMENT, "force": {"type": "boolean", "description": "Ignore the cached probe."}},
    "required": ["element_id"],
    "additionalProperties": False,
}
PROBE_DESCRIPTION = (
    "Shape probe of ONE furniture item that does not look clean (block instead of legs, wrong length, wrong part "
    "heights): object-centred photo views with SAM masks, a TRELLIS shape fitted to its scan points and the derived "
    "parameters (legs: count / positions / thickness, top thickness, seat / back heights, shelf boards, part boxes), "
    "the deviation of the current model and a suggested set_furniture_structure call. Slow (about a minute) and "
    "optional: answers 'unavailable' when WSL / TRELLIS / the GPU is not free. Use the parameters to fix the clean "
    "model (set_furniture_structure, resize_furniture, set_furniture_z); the TRELLIS mesh itself never goes into IFC/DXF."
)


def _probe_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    element_id = str(arguments.get("element_id") or "")
    if ctx.project is None or not ctx.level_id:
        return ToolResult(to_json({"id": element_id, "available": False, "reason": "no project"}))
    stats = ctx.stats if isinstance(getattr(ctx, "stats", None), dict) else {}
    if stats.get("shape_probes", 0) >= MAX_SHAPE_PROBES:
        return ToolResult(to_json({"id": element_id, "available": False,
                                   "reason": f"at most {MAX_SHAPE_PROBES} shape probes per review turn"}))
    stats["shape_probes"] = stats.get("shape_probes", 0) + 1
    try:
        from samcloud.bim.furniture_helper import probe_object

        result = probe_object(ctx.project, ctx.proposal.plan, element_id, level_id=str(ctx.level_id),
                              force=bool(arguments.get("force")))
    except Exception as error:  # noqa: BLE001 - optional helper
        result = {"id": element_id, "available": False, "reason": f"{type(error).__name__}"}
    images: list[bytes] = []
    if ctx.images_allowed:
        for path in result.get("images") or []:
            try:
                images.append(Path(path).read_bytes())
            except OSError:
                continue
    payload = {key: value for key, value in result.items() if key not in ("images", "cache_key")}
    payload["images"] = len(images)
    return ToolResult(to_json(payload), images)


def _probe_tools() -> list[Any]:
    from samcloud.assistant.domains.base import ToolDef

    return [ToolDef("furniture_shape_probe", PROBE_DESCRIPTION, json.loads(json.dumps(PROBE_SCHEMA)), _probe_handler, "read")]


def review_read_tools() -> list[Any]:
    """The review read tools as :class:`~samcloud.assistant.domains.base.ToolDef` (indoor, tier "full")."""
    from samcloud.assistant.domains.base import ToolDef

    from samcloud.assistant.review_tools_rooms import room_read_tools

    return [
        ToolDef(
            "element_fit",
            FIT_DESCRIPTION,
            json.loads(json.dumps(FIT_SCHEMA)),
            _fit_handler,
            "read",
        ),
        ToolDef(
            "element_photos",
            PHOTOS_DESCRIPTION,
            json.loads(json.dumps(PHOTOS_SCHEMA)),
            _photos_handler,
            "read",
        ),
        *room_read_tools(),
        *_photo_tools(),
        *_dossier_tools("indoor"),
        *_scene_overview_tools("indoor"),
        *_probe_tools(),
    ]


def _photo_tools() -> list[Any]:
    try:
        from samcloud.assistant.review_tools_photo import photo_read_tools

        return photo_read_tools()
    except Exception as error:  # noqa: BLE001 - the review runs without the photo evidence tools
        LOGGER.warning("assistant review: photo evidence tools unavailable (%s)", type(error).__name__)
        return []


def _dossier_tools(kind: str) -> list[Any]:
    try:
        from samcloud.assistant.review_tools_dossier import dossier_read_tools

        return dossier_read_tools(kind)
    except Exception as error:  # noqa: BLE001 - the review runs without the dossier tools
        LOGGER.warning(
            "assistant review: dossier tools unavailable (%s)", type(error).__name__
        )
        return []


def _scene_overview_tools(kind: str) -> list[Any]:
    try:
        from samcloud.assistant.review_tools_visual import (
            scene_overview_read_tools,
            visual_flow_read_tools,
        )

        return [*scene_overview_read_tools(kind), *visual_flow_read_tools(kind)]
    except Exception as error:  # noqa: BLE001 - the review runs without the overview tool
        LOGGER.warning(
            "assistant review: scene overview tool unavailable (%s)",
            type(error).__name__,
        )
        return []


__all__ = ["element_fit", "review_read_tools"]
