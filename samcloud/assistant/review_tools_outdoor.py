# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read tools of the systematic AI review for the outdoor (drone site) domain, tool tier "full".

* ``element_fit(element_id)``: how well a site element matches the classified drone cloud --
  buildings: RMS / p90 distance of the building points (building, roofs, doors, windows) to the wall and roof faces of
  the LoD2 envelope, footprint coverage, measured top height, other classes inside the footprint (vegetation over a
  roof, ...); fences / garden walls / curbs: RMS / p90 of their points across the axis, coverage along the length,
  measured top height and the classes in the band (a "fence" band full of garden-wall points may be a wall, and vice
  versa); trees / manholes: their points in the crown / cover.  ``doubtful`` + ``reasons`` flag questionable elements.
* ``element_photos(element_id, max_images=3)``: crops of the drone photos that show the element (box in magenta), from
  the project's dense COLMAP model mapped with the georeference (see :func:`samcloud.assistant.photos.site_element_photos`).
  Models without image input get a note instead.

Element ids may be the real id or the short display label (``"B4"``).  Distances are metres; positions are not repeated.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

BUILDING_CODES = (6, 103, 104, 144, 145)
VEGETATION_CODES = (3, 4, 5, 94, 95)
LINE_CODES = {"fence": 77, "site_wall": 72, "curb": 74, "marking": 82}
OTHER_LINE = {"fence": "site_wall", "site_wall": "fence"}
TREE_CODES = (5, 95)
MANHOLE_CODE = 75
MAX_SAMPLE = 4000
BUILDING_MARGIN_M = 1.5
LINE_BAND_M = 0.4  # points up to this far beyond the element's half width belong to the line check
COVER_BIN_M = 1.0
MIN_POINTS = 30
_ELEMENT = {
    "type": "string",
    "description": "Element id or short label (e.g. G3, Z2, M1, R4, B9, S3).",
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
    "Accuracy check of one site element against the drone cloud: face / axis deviations (RMS, p90), "
    "coverage, measured top height, classes, and 'doubtful' with reasons."
)
PHOTOS_DESCRIPTION = (
    "Crops of the drone photos that show one element from several camera positions (box drawn in "
    "magenta). Look before every type decision and every delete, and whenever the points are "
    "ambiguous. When no camera sees the element the answer says so and names the nearest views."
)


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def _shares(classes: np.ndarray) -> dict[str, float]:
    from samcloud.assistant.domains.outdoor_cloud import class_name

    if not len(classes):
        return {}
    codes, counts = np.unique(classes, return_counts=True)
    order = np.argsort(-counts)[:5]
    total = float(counts.sum())
    return {class_name(int(codes[i])): _r(counts[i] / total, 2) for i in order}


def _sample(
    array: np.ndarray, *others: np.ndarray, limit: int = MAX_SAMPLE
) -> tuple[np.ndarray, ...]:
    if len(array) <= limit:
        return (array, *others)
    index = np.random.default_rng(0).choice(len(array), limit, replace=False)
    return (array[index], *(other[index] for other in others))


# ------------------------------------------------------------------------------------------------- point-triangle


def point_triangle_distance(
    points: np.ndarray, triangles: np.ndarray, chunk: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """(distance, nearest triangle index) of every point to a set of triangles ``(T, 3, 3)``; exact, vectorised."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    best = np.full(len(points), np.inf)
    index = np.zeros(len(points), dtype=np.int64)
    if not len(points) or not len(triangles):
        return best, index
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk, None, :]  # (n, 1, 3)
        ap = p - a
        d1, d2 = np.sum(ab * ap, axis=-1), np.sum(ac * ap, axis=-1)
        bp = p - b
        d3, d4 = np.sum(ab * bp, axis=-1), np.sum(ac * bp, axis=-1)
        cp = p - c
        d5, d6 = np.sum(ab * cp, axis=-1), np.sum(ac * cp, axis=-1)
        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        denom = va + vb + vc
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(denom != 0, vb / denom, 0.0)
            w = np.where(denom != 0, vc / denom, 0.0)
        closest = a + ab * v[..., None] + ac * w[..., None]  # interior projection
        # vertex / edge regions (Ericson, Real-Time Collision Detection 5.1.5)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_ab = np.clip(np.where((d1 - d3) != 0, d1 / (d1 - d3), 0.0), 0, 1)
            t_ac = np.clip(np.where((d2 - d6) != 0, d2 / (d2 - d6), 0.0), 0, 1)
            t_bc = np.clip(
                np.where(
                    ((d4 - d3) + (d5 - d6)) != 0,
                    (d4 - d3) / ((d4 - d3) + (d5 - d6)),
                    0.0,
                ),
                0,
                1,
            )
        on_ab = a + ab * t_ab[..., None]
        on_ac = a + ac * t_ac[..., None]
        on_bc = b + (c - b) * t_bc[..., None]
        regions = [
            ((d1 <= 0) & (d2 <= 0), np.broadcast_to(a, closest.shape)),
            ((d3 >= 0) & (d4 <= d3), np.broadcast_to(b, closest.shape)),
            ((d6 >= 0) & (d5 <= d6), np.broadcast_to(c, closest.shape)),
            ((vc <= 0) & (d1 >= 0) & (d3 <= 0), on_ab),
            ((vb <= 0) & (d2 >= 0) & (d6 <= 0), on_ac),
            ((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), on_bc),
        ]
        result = closest.copy()
        done = np.zeros(closest.shape[:2], dtype=bool)
        for mask, value in regions:
            use = mask & ~done
            result[use] = value[use]
            done |= mask
        dist = np.linalg.norm(p - result, axis=-1)  # (n, T)
        nearest = np.argmin(dist, axis=1)
        best[start : start + chunk] = dist[np.arange(len(nearest)), nearest]
        index[start : start + chunk] = nearest
    return best, index


# ------------------------------------------------------------------------------------------------------ metrics


def _building_fit(cloud: Any, element: Any) -> dict[str, Any]:
    import shapely

    from samcloud.assistant.domains.outdoor_cloud import Region
    from samcloud.assistant.domains.outdoor_edits import mesh_footprint

    p = element.params
    vertices = np.asarray(p.vertices, dtype=np.float64)
    triangles = np.asarray(p.triangles, dtype=np.int64)
    roles = np.asarray(
        getattr(p, "face_roles", None) or [1] * len(triangles), dtype=np.int64
    )
    footprint = mesh_footprint(element)
    result: dict[str, Any] = {"id": element.id, "kind": "building"}
    if footprint is None or not len(triangles):
        result.update(
            {"doubtful": True, "reasons": ["the building has no usable envelope"]}
        )
        return result
    x0, y0, x1, y1 = footprint.bounds
    region = Region(
        box=(
            x0 - BUILDING_MARGIN_M,
            x1 + BUILDING_MARGIN_M,
            y0 - BUILDING_MARGIN_M,
            y1 + BUILDING_MARGIN_M,
        )
    )
    xyz, classes = cloud.select(region)
    inside = (
        shapely.contains_xy(footprint.buffer(0.3), xyz[:, 0], xyz[:, 1])
        if len(xyz)
        else np.zeros(0, bool)
    )
    building = np.isin(classes, BUILDING_CODES)
    near = (
        xyz[
            building
            & (
                inside
                | shapely.contains_xy(
                    footprint.buffer(BUILDING_MARGIN_M), xyz[:, 0], xyz[:, 1]
                )
            )
        ]
        if len(xyz)
        else xyz
    )
    top = float(vertices[:, 2].max())
    result.update(
        {
            "points": int(building.sum()),
            "area_m2": _r(footprint.area, 1),
            "top_m": _r(top - vertices[:, 2].min(), 2),
        }
    )
    reasons: list[str] = []
    if len(near) < MIN_POINTS:
        result.update(
            {
                "doubtful": True,
                "reasons": [
                    "almost no building points at this envelope: phantom or wrong place?"
                ],
            }
        )
        return result
    (sample,) = _sample(near)
    distance, nearest = point_triangle_distance(sample, vertices[triangles])
    face = roles[nearest]
    for role, name in ((1, "wall"), (2, "roof")):
        values = distance[face == role]
        if len(values) >= 10:
            result[f"{name}_rms_m"] = _r(math.sqrt(float(np.mean(values**2))))
            result[f"{name}_p90_m"] = _r(float(np.percentile(values, 90)))
    cells = max(1, int(footprint.area / (COVER_BIN_M**2)))
    on_roof = near[shapely.contains_xy(footprint, near[:, 0], near[:, 1])]
    covered = (
        len(np.unique(np.floor(on_roof[:, :2] / COVER_BIN_M).astype(np.int64), axis=0))
        if len(on_roof)
        else 0
    )
    result["coverage"] = _r(min(1.0, covered / cells), 2)
    measured_top = float(np.percentile(near[:, 2], 99))
    result["measured_top_m"] = _r(measured_top - vertices[:, 2].min(), 2)
    result["classes_in_footprint"] = _shares(classes[inside])
    vegetation = (
        float(np.isin(classes[inside], VEGETATION_CODES).mean())
        if inside.any()
        else 0.0
    )
    if result.get("wall_p90_m", 0) > 0.6:
        reasons.append(
            f"facade points up to {result['wall_p90_m']:.2f} m off the walls (p90)"
        )
    if (
        result.get("roof_p90_m", 0) > 1.0
    ):  # LoD2 roofs are simplified: only clear misfits
        reasons.append(
            f"roof points up to {result['roof_p90_m']:.2f} m off the roof (p90)"
        )
    if result["coverage"] < 0.5:
        reasons.append(
            f"building points on only {result['coverage']:.0%} of the footprint"
        )
    if abs(measured_top - top) > 1.0:
        reasons.append(
            f"measured top {result['measured_top_m']:.1f} m vs model {result['top_m']:.1f} m"
        )
        if 2.0 <= result["measured_top_m"] <= 120.0 and vegetation <= 0.4:
            # the 99th percentile of the building points is the ridge (or the flat roof): a ready edit call
            result["suggested_fix"] = [
                {
                    "tool": "set_building",
                    "target": element.id,
                    "ridge_height": result["measured_top_m"],
                    "note": "check with element_photos that the top is roof, not a tree / antenna",
                }
            ]
    if vegetation > 0.4:
        reasons.append(
            f"{vegetation:.0%} vegetation points inside the footprint: trees over the roof or no building?"
        )
    result["doubtful"] = bool(reasons)
    result["reasons"] = reasons
    return result


def _axis_xy(kind: str, p: Any) -> np.ndarray | None:
    if getattr(p, "axis", None):
        return np.asarray(
            [[float(q[0]), float(q[1])] for q in p.axis], dtype=np.float64
        )
    if kind == "marking" and not p.closed:
        return np.asarray(p.points, dtype=float)[:, :2]
    if kind == "site_wall" and getattr(p, "footprint", None):
        from shapely.geometry import Polygon

        rectangle = Polygon(p.footprint).minimum_rotated_rectangle
        coords = np.asarray(rectangle.exterior.coords)[:4]
        edges = [(coords[i], coords[(i + 1) % 4]) for i in range(4)]
        long_a, long_b = sorted(edges, key=lambda e: -np.linalg.norm(e[1] - e[0]))[:2]
        return np.asarray(
            [(long_a[0] + long_b[1]) / 2.0, (long_a[1] + long_b[0]) / 2.0]
        )
    return None


def _line_fit(cloud: Any, scene: Any, element: Any, kind: str) -> dict[str, Any]:
    import shapely
    from shapely.geometry import LineString

    from samcloud.assistant.domains.outdoor_cloud import Region
    from samcloud.assistant.domains.outdoor_selection import element_z_range
    from samcloud.assistant.domains.outdoor_scene import origin_offset

    p = element.params
    axis = _axis_xy(kind, p)
    result: dict[str, Any] = {"id": element.id, "kind": kind}
    if axis is None or len(axis) < 2:
        result.update({"doubtful": True, "reasons": ["no axis"]})
        return result
    line = LineString(axis)
    width = {
        "fence": float(getattr(p, "thickness", 0.04) or 0.04),
        "curb": float(getattr(p, "width", 0.12) or 0.12),
        "marking": 0.0,
    }.get(kind, float(getattr(p, "thickness", None) or 0.25))
    half = width / 2.0
    reach = half + LINE_BAND_M
    x0, y0, x1, y1 = line.bounds
    xyz, classes = cloud.select(
        Region(box=(x0 - reach, x1 + reach, y0 - reach, y1 + reach))
    )
    if len(xyz):
        across = shapely.distance(line, shapely.points(xyz[:, :2]))
        band = across <= reach
        xyz, classes, across = xyz[band], classes[band], across[band]
    else:
        across = np.zeros(0)
    own = classes == LINE_CODES[kind]
    result.update(
        {
            "length_m": _r(line.length, 2),
            "width_m": _r(width),
            "points": int(own.sum()),
            "classes_in_band": _shares(classes),
        }
    )
    reasons: list[str] = []
    other = OTHER_LINE.get(kind)
    other_share = (
        float((classes == LINE_CODES[other]).mean()) if other and len(classes) else 0.0
    )
    if own.sum() < MIN_POINTS:
        reasons.append(f"almost no {kind.replace('_', ' ')} points along the axis")
    else:
        deviation = np.maximum(0.0, across[own] - half)
        result["rms_m"] = _r(math.sqrt(float(np.mean(deviation**2))))
        result["p90_m"] = _r(float(np.percentile(deviation, 90)))
        stations = shapely.line_locate_point(line, shapely.points(xyz[own][:, :2]))
        bins = max(1, int(math.ceil(line.length / COVER_BIN_M)))
        covered = len(
            np.unique(
                np.clip(
                    (stations / max(line.length, 1e-9) * bins).astype(int), 0, bins - 1
                )
            )
        )
        result["coverage"] = _r(covered / bins, 2)
        z_range = element_z_range(scene, element)
        if z_range is not None:
            dz = float(origin_offset(scene)[2])
            measured_top = float(np.percentile(xyz[own][:, 2], 98)) + dz
            result["measured_top_ln02"] = _r(measured_top, 2)
            result["model_top_ln02"] = _r(z_range[1], 2)
            if abs(measured_top - z_range[1]) > max(
                0.25, 0.3 * (z_range[1] - z_range[0])
            ):
                reasons.append(
                    f"measured top {measured_top:.2f} vs model {z_range[1]:.2f} (LN02)"
                )
        if result["p90_m"] > 0.3:
            reasons.append(f"points up to {result['p90_m']:.2f} m off the axis (p90)")
        if result["coverage"] < 0.5:
            reasons.append(f"points on only {result['coverage']:.0%} of the length")
    if other and other_share >= 0.4:
        reasons.append(
            f"{other_share:.0%} {other.replace('_', ' ')} points in the band: maybe a {other.replace('_', ' ')}"
        )
    result["doubtful"] = bool(reasons)
    result["reasons"] = reasons
    return result


def _point_fit(cloud: Any, element: Any, kind: str) -> dict[str, Any]:
    from samcloud.assistant.domains.outdoor_cloud import Region

    p = element.params
    if kind == "tree":
        offset = p.crown_offset or (0.0, 0.0)
        cx, cy = (
            float(p.trunk_xy[0]) + float(offset[0]),
            float(p.trunk_xy[1]) + float(offset[1]),
        )
        radius, codes = max(float(p.crown_diameter) / 2.0, 0.5), TREE_CODES
    else:
        cx, cy = float(p.center[0]), float(p.center[1])
        radius, codes = max(float(p.diameter) / 2.0 + 0.2, 0.3), (MANHOLE_CODE,)
    xyz, classes = cloud.select(Region(circle=(cx, cy, radius)))
    own = int(np.isin(classes, codes).sum())
    result = {
        "id": element.id,
        "kind": kind,
        "points": own,
        "classes_in_area": _shares(classes),
    }
    reasons = (
        []
        if own >= MIN_POINTS or (kind == "manhole" and own >= 8)
        else [f"almost no {kind} points here: phantom or shifted?"]
    )
    if kind == "tree" and own >= MIN_POINTS:
        z = xyz[np.isin(classes, codes)][:, 2]
        measured = float(np.percentile(z, 99) - float(p.base_z))
        result["measured_height_m"] = _r(measured, 2)
        result["model_height_m"] = _r(float(p.height), 2)
        if (
            kind == "tree"
            and abs(measured - float(p.height)) > 0.3
            and 1.0 <= measured <= 40.0
        ):
            result["suggested_fix"] = [
                {"tool": "set_tree", "target": element.id, "height": _r(measured, 2)}
            ]
        if abs(measured - float(p.height)) > max(1.5, 0.2 * float(p.height)):
            reasons.append(
                f"measured height {measured:.1f} m vs model {float(p.height):.1f} m"
            )
    result["doubtful"] = bool(reasons)
    result["reasons"] = reasons
    return result


def element_fit_outdoor(ctx: Any, element_id: str) -> dict[str, Any]:
    """The outdoor ``element_fit`` result of one element of the turn's proposal scene (see the module doc)."""
    from samcloud.assistant.domains.outdoor_edits import find_element, kind_of

    scene = ctx.proposal.plan
    element = find_element(scene, str(element_id))
    if element is None:
        return {"id": element_id, "found": False}
    kind = kind_of(element)
    cloud = ctx.get_cloud()
    if kind == "building":
        return _building_fit(cloud, element)
    if kind in LINE_CODES:
        return _line_fit(cloud, scene, element, kind)
    if kind in ("tree", "manhole"):
        return _point_fit(cloud, element, kind)
    return {
        "id": element.id,
        "kind": kind,
        "note": "no accuracy metric for this element type",
    }


def _fit_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    return ToolResult(
        to_json(element_fit_outdoor(ctx, str(arguments.get("element_id") or "")))
    )


def _photos_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from shapely.geometry import Polygon

    from samcloud.assistant.domains.outdoor_edits import find_element
    from samcloud.assistant.domains.outdoor_scene import origin_offset
    from samcloud.assistant.domains.outdoor_selection import (
        element_rings,
        element_z_range,
    )
    from samcloud.assistant.tools import ToolResult, to_json

    element_id = str(arguments.get("element_id") or "")
    scene = ctx.proposal.plan
    element = find_element(scene, element_id)
    if element is None:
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
    rings = [ring for ring in element_rings(element) if len(ring) >= 3]
    z_range = element_z_range(scene, element)
    if not rings or z_range is None:
        return ToolResult(
            to_json(
                {
                    "id": element_id,
                    "images": 0,
                    "note": "the element has no outline to look for",
                }
            )
        )
    ring = max(rings, key=lambda r: Polygon(r).area if len(r) >= 3 else 0.0)
    offset = origin_offset(scene)
    ring_lv95 = [
        [float(x) + float(offset[0]), float(y) + float(offset[1])] for x, y in ring
    ]
    try:
        max_images = int(arguments.get("max_images") or 3)
    except (TypeError, ValueError):
        max_images = 3
    from samcloud.assistant.photos import site_element_photos

    found = site_element_photos(
        ctx.project,
        ring_lv95,
        (float(z_range[0]), float(z_range[1])),
        max_images=max(1, min(6, max_images)),
    )
    images = list(found.get("images") or [])
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict):
        stats["images"] = stats.get("images", 0) + len(images)
        stats["no_view"] = stats.get("no_view", 0) + (0 if images else 1)
    payload = {
        "id": element.id,
        "images": len(images),
        "views": found.get("views") or [],
        "note": found.get("reason") or "magenta = the element's box in the model",
    }
    for key in ("fallback", "nearest_views"):
        if found.get(key):
            payload[key] = found[key]
    return ToolResult(json.dumps(payload, ensure_ascii=False), images)


def outdoor_review_read_tools() -> list[Any]:
    """The outdoor review read tools as :class:`~samcloud.assistant.domains.base.ToolDef` (tier "full")."""
    from samcloud.assistant.domains.base import ToolDef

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
        *_dossier_tools(),
        *_scene_overview_tools(),
    ]


def _dossier_tools() -> list[Any]:
    try:
        from samcloud.assistant.review_tools_dossier import dossier_read_tools

        return dossier_read_tools("outdoor")
    except Exception as error:  # noqa: BLE001 - the review runs without the dossier tools
        LOGGER.warning(
            "assistant review: dossier tools unavailable (%s)", type(error).__name__
        )
        return []


def _scene_overview_tools() -> list[Any]:
    try:
        from samcloud.assistant.review_tools_visual import (
            scene_overview_read_tools,
            visual_flow_read_tools,
        )

        return [*scene_overview_read_tools("outdoor"), *visual_flow_read_tools("outdoor")]
    except Exception as error:  # noqa: BLE001 - the review runs without the overview tool
        LOGGER.warning(
            "assistant review: scene overview tool unavailable (%s)",
            type(error).__name__,
        )
        return []


__all__ = [
    "element_fit_outdoor",
    "outdoor_review_read_tools",
    "point_triangle_distance",
]
