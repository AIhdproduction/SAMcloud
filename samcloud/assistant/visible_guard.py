# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The automatic review never removes something the scan shows.

Every edit that makes an element disappear (delete, merge, convert, a bulk edit) is measured before it is stored: the cloud
points inside the element that no remaining or new element explains.  Enough of them, spread over the element, and the edit
is refused with the hint to change its class, name or shape instead.  Because the remaining elements are looked at first, a
proven duplicate, a merge into one wall and a conversion pass without any special case.  Two more exceptions have to be named
in ``because`` and are measured too: ``reflection`` (the points are the mirror image of points in front of a wall) and
``person_or_movable`` (the points carry such a class).

Only the review sets the check (:attr:`Proposal.visible_cloud`); an edit the user asks for in the chat stays the user's
decision, and stored edits replay as they were accepted."""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Iterable

import numpy as np

LOGGER = logging.getLogger(__name__)

KEY = "assistant.edit.visible"
EXCEPTIONS = ("reflection", "person_or_movable")
BECAUSE = {
    "type": "string", "enum": list(EXCEPTIONS),
    "description": "Only when the scan shows points here that are no real, fixed object: reflection (mirror image behind a "
                   "window / mirror / shiny surface) or person_or_movable (a person, a vehicle, a loose item). It is measured.",
}
MIN_POINTS = 40
CELL_M = 0.10
OUTDOOR_CELL_M = 0.25
MARGIN_M = 0.06  # an element explains points this close to it (noise, a slightly wrong size)
MIN_COVER = {"wall": 0.35, "opening": 0.35}  # share of the element's cells with unexplained points
DEFAULT_COVER = 0.25
MIRROR_REACH_M = 6.0
MIRROR_MATCH_M = 0.06
MIRROR_SHARE = 0.6
MOVABLE_WORDS = ("person", "people", "vehicle", "car", "bicycle", "loose item")
MOVABLE_SHARE = 0.5
GROUND_KINDS = ("curb", "pavement", "manhole", "marking")  # flush with the ground: points there prove nothing


def _inside(polygon: Any, xy: np.ndarray) -> np.ndarray:
    import shapely

    if polygon is None or polygon.is_empty or not len(xy):
        return np.zeros(len(xy), dtype=bool)
    x0, y0, x1, y1 = polygon.bounds
    mask = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    index = np.flatnonzero(mask)
    mask[index] = shapely.contains_xy(polygon, xy[index, 0], xy[index, 1])
    return mask


# --------------------------------------------------------------------------------------- volumes: (polygon in metres, z0, z1)

def _indoor_volume(plan: Any, kind: str, element: Any) -> tuple[Any, float, float] | None:
    from shapely.geometry import LineString

    from samcloud.assistant.edits import _shape_m, _storey_height_m, wall_band
    from shapely import affinity

    upm = float(plan.units_per_metre or 1.0)
    storey = float(_storey_height_m(plan))
    floor = float(plan.floor_z)
    if kind == "wall":
        band = affinity.scale(wall_band(element, upm), 1.0 / upm, 1.0 / upm, origin=(0, 0))
        base = float(getattr(element, "base_offset_m", 0.0) or 0.0)
        return band, base, base + float(getattr(element, "height_m", None) or storey)
    if kind == "opening":
        line = _shape_m(plan, element.id)
        half = max(float(getattr(element, "wall_thickness_m", 0.0) or 0.0), 0.1) / 2.0
        return LineString(line.coords).buffer(half, cap_style=2), float(element.sill_m), float(element.head_m)
    if kind in ("furniture", "ceiling_object", "stair"):
        shape = _shape_m(plan, element.get("id") if isinstance(element, dict) else element.id)
        if shape is None:
            return None
        if kind == "furniture":
            low, high = element.z_min, element.z_max
            if low is None or high is None:
                low, high = floor, floor + float(getattr(element, "default_height_m", None) or 1.0) * upm
        elif kind == "stair":
            low, high = element.get("from_z"), element.get("to_z")
        else:
            from samcloud.assistant.edits_full import _ceiling_z

            low, high = _ceiling_z(element)
        if low is None or high is None:
            return None
        return shape, (float(low) - floor) / upm, (float(high) - floor) / upm
    return None


def _indoor_elements(plan: Any, kinds: Iterable[str]) -> list[tuple[str, str, Any]]:
    from samcloud.assistant.edits import _collection, _element_id

    return [(str(_element_id(item)), kind, item) for kind in kinds for item in _collection(plan, kind)]


def _outdoor_volume(scene: Any, element: Any) -> tuple[Any, float, float] | None:
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from samcloud.assistant.domains.outdoor_selection import element_rings, element_z_range, origin_offset

    rings = [ring for ring in element_rings(element) if len(ring) >= 3]
    heights = element_z_range(scene, element)
    if not rings or heights is None:
        return None
    dz = float(origin_offset(scene)[2])
    return unary_union([Polygon(ring).buffer(0) for ring in rings]), heights[0] - dz, heights[1] - dz


# ------------------------------------------------------------------------------------------------------------- measuring

def _unexplained(xyz: np.ndarray, others: list[tuple[Any, float, float]], margin: float) -> np.ndarray:
    keep = np.ones(len(xyz), dtype=bool)
    for polygon, low, high in others:
        index = np.flatnonzero(keep & (xyz[:, 2] >= low - margin) & (xyz[:, 2] <= high + margin))
        if len(index):
            keep[index[_inside(polygon.buffer(margin, join_style=2), xyz[index, :2])]] = False
    return keep


def _cover(kind: str, volume: tuple[Any, float, float], xyz: np.ndarray, cell: float,
           along: np.ndarray | None = None) -> float:
    """Share of the element's cells with a point: upright elements over length x height, the others in plan."""
    polygon, low, high = volume
    box = polygon.minimum_rotated_rectangle
    if box.geom_type != "Polygon":
        return 0.0
    corners = np.asarray(box.exterior.coords)[:-1]
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    if along is None:
        along = sides[int(np.argmax(lengths))] / max(lengths.max(), 1e-9)
    if kind in ("wall", "opening", "fence", "site_wall"):
        u = xyz[:, :2] @ along
        start, length = float((corners @ along).min()), float(np.ptp(corners @ along))
        cells = max(1, math.ceil(length / cell)) * max(1, math.ceil((high - low) / cell))
        seen = np.unique(np.floor(np.column_stack((u - start, xyz[:, 2] - low)) / cell).astype(int), axis=0)
    else:
        cells = max(1.0, polygon.area / cell ** 2)
        seen = np.unique(np.floor(xyz[:, :2] / cell).astype(int), axis=0)
    return min(1.0, len(seen) / cells)


def _is_reflection(points: np.ndarray, surfaces: list[tuple[np.ndarray, np.ndarray]], near: Callable[[Any], np.ndarray]) -> bool:
    """The points are the mirror image of other points: mirrored at a wall face they fall on scanned surfaces in front."""
    from scipy.spatial import cKDTree

    sample = points[:: max(1, len(points) // 400)]
    centre = sample[:, :2].mean(axis=0)
    for a, b in surfaces:
        direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        normal = np.asarray((-direction[1], direction[0]))
        side = (sample[:, :2] - a) @ normal
        foot = (centre - a) @ direction
        if abs(side.mean()) > MIRROR_REACH_M or not -0.5 <= foot <= np.linalg.norm(b - a) + 0.5 or np.ptp(np.sign(side)) > 0:
            continue
        mirrored = sample.copy()
        mirrored[:, :2] -= 2.0 * side[:, None] * normal
        original = near((mirrored.min(axis=0) - 0.2, mirrored.max(axis=0) + 0.2))
        if len(original) < MIN_POINTS:
            continue
        distance, _index = cKDTree(original).query(mirrored, distance_upper_bound=MIRROR_MATCH_M)
        if float(np.isfinite(distance).mean()) >= MIRROR_SHARE:
            return True
    return False


def _refuse(kind: str, element_id: str, count: int, cover: float, because: str) -> None:
    from samcloud.assistant.edits import EditError

    tail = (f" '{because}' is not confirmed by the measurement." if because else "")
    raise EditError(
        f"{element_id} is visible in the scan: {count} points inside it cover {cover:.0%} of the {kind} and no other element "
        f"explains them.{tail} Do not remove it. Correct it instead: another class or name (set_furniture_class, "
        "rename_element, a convert_* tool), its size, height, position or shape. To replace it, add the better element "
        "first and remove this one afterwards.",
        key=KEY, params={"id": element_id, "points": count, "cover": round(100 * cover)})


def check_indoor(before: Any, after: Any, changes: list[Any], params: dict[str, Any], cloud: Any) -> None:
    """Raise :class:`EditError` when ``changes`` remove an element of the plan the cloud still shows."""
    from samcloud.assistant.edits import ELEMENT_KINDS, find_element

    gone = [change for change in changes if change.change == "removed" and change.kind != "room"]
    if not gone or cloud is None:
        return
    kinds = [kind for kind in ELEMENT_KINDS if kind not in ("room", "opening")]
    others = [volume for _id, kind, item in _indoor_elements(after, kinds) if (volume := _safe(_indoor_volume, after, kind, item))]
    storey = cloud.storey_height_m() or 2.5
    hosts = {change.element_id for change in gone if change.kind == "wall"}
    because = str(params.get("because") or (params.get("params") or {}).get("because") or "")
    for change in gone:
        found = find_element(before, change.element_id)
        if found is None:
            continue
        kind, element = found
        if kind == "opening" and element.host_wall_id in hosts:
            continue  # judged with its wall
        volume = _safe(_indoor_volume, before, kind, element)
        if volume is None:
            continue
        polygon, low, high = volume
        # without the floor and the ceiling themselves; a spot or grille hangs only centimetres below the ceiling
        gap = 0.02 if kind == "ceiling_object" else 0.05
        low, high = max(low, 0.08), min(high, storey - gap)
        if high - low < min(gap, 0.02):
            continue
        grown = polygon.buffer(0.0 if kind == "furniture" else MARGIN_M, join_style=2)
        x0, y0, x1, y1 = grown.bounds
        index = cloud.select({"x": [x0, x1], "y": [y0, y1], "z": [low, high]})
        index = index[_inside(grown, cloud.xy_m(index))]
        points = cloud.xyz_m(index)
        if kind == "opening":
            _check_opening(after, element, change.element_id, volume, points, cloud, index, because)
            continue
        free = _unexplained(points, others, MARGIN_M)
        points, index = points[free], index[free]
        cover = _cover(kind, (polygon, low, high), points, CELL_M) if len(points) else 0.0
        if len(points) < MIN_POINTS or cover < MIN_COVER.get(kind, DEFAULT_COVER):
            continue
        if because == "person_or_movable" and _movable(cloud.class_counts(index)):
            continue
        if because == "reflection":
            upm = float(before.units_per_metre or 1.0)
            faces = [(np.asarray(wall.centreline[0][:2], float) / upm, np.asarray(wall.centreline[-1][:2], float) / upm)
                     for wall in after.walls]

            def near(box: Any) -> np.ndarray:
                (ax, ay, az), (bx, by, bz) = box
                return cloud.xyz_m(cloud.select({"x": [ax, bx], "y": [ay, by], "z": [az, bz]}))

            if _is_reflection(points, faces, near):
                continue
        _refuse(kind, change.element_id, len(points), cover, because)


def _check_opening(after: Any, opening: Any, element_id: str, volume: tuple[Any, float, float], points: np.ndarray, cloud: Any,
                   index: np.ndarray, because: str) -> None:
    """A door or window is seen as a hole in a scanned wall or as door / window points; another opening there explains it."""
    for other in after.openings:
        own = _safe(_indoor_volume, after, "opening", other)
        if other.host_wall_id == opening.host_wall_id and own and own[0].intersection(volume[0]).area > 0.5 * volume[0].area:
            return
    counts = cloud.class_counts(index)
    leaf = sum(count for name, count in counts.items() if name in ("door", "window"))
    if len(points) >= MIN_POINTS and leaf >= 0.3 * len(points):
        _refuse(opening.kind, element_id, leaf, leaf / len(points), because)
    host = next((wall for wall in after.walls if wall.id == opening.host_wall_id), None)
    whole = _safe(_indoor_volume, after, "wall", host) if host is not None else None
    if whole is None:
        return
    # the ring around the opening: a hole only counts where the wall beside it is scanned
    polygon, low, high = volume
    around = polygon.buffer(0.4, cap_style=2, join_style=2).intersection(whole[0].buffer(MARGIN_M, join_style=2))
    sides = around.difference(polygon.buffer(0.1, cap_style=2, join_style=2))  # wider than the margin: only left and right
    x0, y0, x1, y1 = around.bounds
    beside = cloud.select({"x": [x0, x1], "y": [y0, y1], "z": [max(low, 0.08), high]})
    axis = np.asarray((math.cos(opening.axis_angle), math.sin(opening.axis_angle)))  # a short piece is wider than long
    along = (points[:, :2] - np.asarray(polygon.centroid.coords[0])) @ axis
    points = points[np.abs(along) < float(opening.width_m) / 2.0 - CELL_M]  # without the reveals
    inner = _cover("opening", (polygon, max(low, 0.08), high), points, CELL_M) if len(points) else 0.0
    parts = [part for part in getattr(sides, "geoms", [sides]) if part.area > 0.01]
    covers = []
    for part in parts:
        inside = beside[_inside(part, cloud.xy_m(beside))]
        covers.append(_cover("opening", (part, max(low, 0.08), high), cloud.xyz_m(inside), CELL_M, axis) if len(inside) else 0.0)
    if covers and min(covers) >= 0.5 and inner < 0.2:
        _refuse(opening.kind, element_id, len(points), 1.0 - inner, because)


def check_outdoor(before: Any, after: Any, changes: list[Any], params: dict[str, Any], cloud: Any) -> None:
    from samcloud.assistant.domains.outdoor_cloud import Region, class_name
    from samcloud.assistant.domains.outdoor_selection import kind_of

    gone = [change for change in changes if change.change == "removed" and change.element_id in before.elements]
    if not gone or cloud is None:
        return
    buildings = {change.element_id for change in gone if change.kind == "building"}
    others = [volume for item in after.elements.values()
              if kind_of(item) not in GROUND_KINDS and (volume := _safe(_outdoor_volume, after, item))]
    because = str(params.get("because") or (params.get("params") or {}).get("because") or "")
    for change in gone:
        element = before.elements[change.element_id]
        kind = kind_of(element)
        if kind in GROUND_KINDS or getattr(element, "building_id", None) in buildings - {change.element_id}:
            continue
        volume = _safe(_outdoor_volume, before, element)
        if volume is None:
            continue
        polygon, low, high = volume
        low = low + min(0.4, 0.4 * (high - low))  # above the ground and the grass
        grown = polygon.buffer(0.15 if kind in ("fence", "site_wall") else 0.0, join_style=2)
        x0, y0, x1, y1 = grown.bounds
        points, classes = cloud.select(Region(box=(x0, x1, y0, y1), z=(low, high + 0.2)))
        inside = _inside(grown, points[:, :2])
        points, classes = points[inside], classes[inside]
        free = _unexplained(points, others, MARGIN_M)
        points, classes = points[free], classes[free]
        cover = _cover(kind, (polygon, low, high), points, OUTDOOR_CELL_M) if len(points) else 0.0
        if len(points) < MIN_POINTS or cover < MIN_COVER.get(kind, DEFAULT_COVER):
            continue
        codes, numbers = np.unique(classes, return_counts=True)
        if because == "person_or_movable" and _movable({class_name(int(c)): int(n) for c, n in zip(codes, numbers)}):
            continue
        _refuse(kind.replace("_", " "), change.element_id, len(points), cover, because)


def _movable(counts: dict[str, int]) -> bool:
    total = sum(counts.values())
    movable = sum(count for name, count in counts.items() if any(word in name.lower() for word in MOVABLE_WORDS))
    return total > 0 and movable >= MOVABLE_SHARE * total


def _safe(function: Callable[..., Any], *arguments: Any) -> Any:
    try:
        return function(*arguments)
    except Exception as error:  # noqa: BLE001 - an element without a usable shape cannot be measured
        LOGGER.debug("visible guard: no volume (%s)", type(error).__name__)
        return None


__all__ = ["BECAUSE", "EXCEPTIONS", "KEY", "check_indoor", "check_outdoor"]
