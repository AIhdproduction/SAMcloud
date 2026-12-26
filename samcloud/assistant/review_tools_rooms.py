# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Read tools of the indoor AI review that look at the storey as a whole (tool tier "full").

* ``room_check(room_id?)``: completeness of one room or of every room -- floor and ceiling point coverage of the room
  outline, the measured ceiling height against the room's, walls around the room that end below the ceiling, stretches
  of the outline without a wall or opening behind them ("open edges"), the room's contents (for the name) and, for the
  whole storey, floor areas that belong to no room (no floor slab / ceiling will be built there).
* ``wall_continuation(wall_id, reach_m?)``: do the wall points go on beyond the wall's ends -- also above furniture
  (band from 1.9 m to the ceiling), i.e. behind a wardrobe, kitchen front or appliance?  Names what stands in the way
  and the next wall on the same line, so the wall can be extended or merged through the occluded span.
* ``wall_behind(element_id)``: for a furniture item: on which sides is a wall surface in the point cloud (measured above
  and beside the item) and is there a plan wall?  Finds the wall that continues behind a wardrobe and "walls" that are
  only the furniture's own front.
* ``photos_at(box)``: photos of a free box of the plan (a wall section behind furniture, a corner, a ceiling area).

All of them read the turn's proposal plan and the classified cloud and never change anything.
"""

from __future__ import annotations

import json
import logging
import math
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

CELL_M = 0.20
SLAB_BAND_M = 0.15  # points this close to the floor / ceiling height count as floor / ceiling
MIN_CELL_POINTS = 2
UNROOMED_MIN_M2 = 1.0
OPEN_EDGE_REACH_M = 0.15  # a room edge with no wall band / opening this close is "open"
OPEN_EDGE_MIN_M = 0.30
WALL_LOW_TOLERANCE_M = 0.10
CONTINUATION_REACH_M = 3.0
CONTINUATION_MAX_REACH_M = 16.0
CONTINUATION_BIN_M = 0.20
CONTINUATION_SIDE_M = 0.12
HIGH_BAND_FROM_M = 1.9
BIN_MIN_POINTS = 8
BEHIND_REACH_M = 0.30
WALL_CLASS = 2
FLOOR_CLASS = 4
CEILING_CLASS = 3
MAX_LISTED = 8

_ROOM = {"type": "string", "description": "Room id (e.g. R002). Leave out for every room and the storey summary."}
ROOM_CHECK_SCHEMA = {"type": "object", "properties": {"room_id": _ROOM}, "additionalProperties": False}
ROOM_CHECK_DESCRIPTION = (
    "Completeness of a room (or of all rooms + the storey): floor / ceiling point coverage of the outline, measured "
    "ceiling height vs the room's, walls that end below the ceiling, outline stretches without a wall or opening, the "
    "contents (to name the room) and floor areas that belong to no room.")
CONTINUATION_SCHEMA = {"type": "object", "properties": {
    "wall_id": {"type": "string", "description": "Plan id of the wall (e.g. W010)."},
    "reach_m": {"type": "number", "minimum": 0.4, "maximum": CONTINUATION_MAX_REACH_M,
                "description": "How far beyond each end to look (default 3 m)."},
}, "required": ["wall_id"], "additionalProperties": False}
CONTINUATION_DESCRIPTION = (
    "Does a wall go on beyond its ends? Wall points along the wall's line beyond the start / end, also above furniture "
    "height (behind wardrobes, kitchen fronts, appliances), what stands in the way and the next wall on the same line. "
    "Use it before extend_wall / merge_walls.")
BEHIND_SCHEMA = {"type": "object", "properties": {
    "element_id": {"type": "string", "description": "Plan id of the furniture item (e.g. F034)."},
}, "required": ["element_id"], "additionalProperties": False}
BEHIND_DESCRIPTION = (
    "For a furniture item: per side, the wall surface measured in the point cloud behind / above it and the plan wall "
    "there (or none). Shows the wall that continues behind a wardrobe and 'walls' that are only a furniture front.")
PHOTOS_AT_SCHEMA = {"type": "object", "properties": {
    "box": {"type": "object", "description": "Box in plan metres: {x: [x0, x1], y: [y0, y1], z: [z0, z1]} (z optional, "
                                             "height above the floor).",
            "properties": {"x": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                           "y": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                           "z": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}},
            "required": ["x", "y"]},
    "max_images": {"type": "integer", "minimum": 1, "maximum": 4, "description": "Number of photos (default 2)."},
}, "required": ["box"], "additionalProperties": False}
PHOTOS_AT_DESCRIPTION = ("Photos of a free box of the plan (no element needed): a wall section behind furniture, a "
                         "corner, a gap between walls, a ceiling area.")


SHARED_EDGE_M = 0.05
LARGE_ROOM_M2 = 35.0


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def _upm(plan: Any) -> float:
    return float(plan.units_per_metre or 1.0)


def _metric_polygon(polygon: Any, upm: float) -> Any:
    from shapely import affinity

    return affinity.scale(polygon, xfact=1.0 / upm, yfact=1.0 / upm, origin=(0.0, 0.0))


def _room_polygon_m(plan: Any, room: Any) -> Any:
    from samcloud.assistant.edits import _room_polygon

    polygon = _room_polygon(room)
    return None if polygon is None else _metric_polygon(polygon, _upm(plan))


def _wall_bands_m(plan: Any) -> dict[str, Any]:
    from samcloud.assistant.edits import wall_band

    upm = _upm(plan)
    bands = {}
    for wall in plan.walls:
        if len(wall.centreline) < 2:
            continue
        try:
            bands[wall.id] = _metric_polygon(wall_band(wall, upm), upm)
        except Exception:  # noqa: BLE001 - a degenerate wall has no band
            continue
    return bands


def _room_heights_m(plan: Any, room: Any) -> tuple[float, float]:
    upm = _upm(plan)
    floor = float(plan.floor_z)
    low = 0.0 if room.floor_z is None else (float(room.floor_z) - floor) / upm
    if room.ceiling_z is not None:
        high = (float(room.ceiling_z) - floor) / upm
    elif plan.ceiling_z is not None and plan.ceiling_z > plan.floor_z:
        high = (float(plan.ceiling_z) - floor) / upm
    else:
        high = low + 2.5
    return low, high


def _cells(xy: np.ndarray, origin: tuple[float, float], shape: tuple[int, int]) -> np.ndarray:
    """Point count per cell (rows = y, columns = x)."""
    grid = np.zeros(shape, dtype=np.int32)
    if not len(xy):
        return grid
    col = np.floor((xy[:, 0] - origin[0]) / CELL_M).astype(int)
    row = np.floor((xy[:, 1] - origin[1]) / CELL_M).astype(int)
    keep = (col >= 0) & (col < shape[1]) & (row >= 0) & (row < shape[0])
    np.add.at(grid, (row[keep], col[keep]), 1)
    return grid


def _mask_of(polygon: Any, origin: tuple[float, float], shape: tuple[int, int]) -> np.ndarray:
    import shapely

    xs = origin[0] + (np.arange(shape[1]) + 0.5) * CELL_M
    ys = origin[1] + (np.arange(shape[0]) + 0.5) * CELL_M
    gx, gy = np.meshgrid(xs, ys)
    return shapely.contains_xy(polygon, gx.ravel(), gy.ravel()).reshape(shape)


def _furniture_union_m(plan: Any) -> Any:
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    upm = _upm(plan)
    parts = []
    for item in plan.furniture:
        try:
            polygon = Polygon(np.asarray(item.footprint, dtype=float).reshape(-1, 2) / upm)
            if polygon.is_valid and not polygon.is_empty:
                parts.append(polygon)
        except Exception:  # noqa: BLE001 - a degenerate footprint hides nothing
            continue
    return unary_union(parts) if parts else None


def _open_edges(polygon: Any, bands: dict[str, Any], openings: list[Any], borders: list[Any] = ()) -> list[dict[str, Any]]:
    """Stretches of the room outline with no wall band (or opening) within reach: the outline is not closed there."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    solid = [band for band in bands.values()] + openings
    if not solid:
        return [{"length_m": _r(polygon.exterior.length, 2)}]
    cover = unary_union(solid).buffer(OPEN_EDGE_REACH_M)
    free = polygon.exterior.difference(unary_union([cover, *borders]))
    lines = [free] if isinstance(free, LineString) else [part for part in getattr(free, "geoms", []) if isinstance(part, LineString)]
    rows = []
    for line in sorted(lines, key=lambda item: -item.length):
        if line.length < OPEN_EDGE_MIN_M:
            continue
        a, b = line.coords[0], line.coords[-1]
        rows.append({"from": [_r(a[0], 2), _r(a[1], 2)], "to": [_r(b[0], 2), _r(b[1], 2)], "length_m": _r(line.length, 2)})
    return rows


def _opening_polygons_m(plan: Any) -> list[Any]:
    from shapely.geometry import Polygon

    from samcloud.assistant.domains.indoor import outline_ring

    polygons = []
    for opening in plan.openings:
        ring = outline_ring(plan, "opening", opening.id)
        if ring and len(ring) >= 3:
            polygons.append(Polygon(ring))
    return polygons


def room_report(cloud: Any, plan: Any, room: Any, bands: dict[str, Any] | None = None) -> dict[str, Any]:
    """The ``room_check`` row of one room (metres)."""
    import shapely
    from shapely.geometry import Point

    upm = _upm(plan)
    polygon = _room_polygon_m(plan, room)
    row: dict[str, Any] = {"id": room.id, "name": room.name}
    name_en = getattr(room, "name_en", None)
    if name_en:
        row["name_en"] = name_en
    if polygon is None:
        row["problems"] = ["the room has no usable outline"]
        return row
    bands = _wall_bands_m(plan) if bands is None else bands
    low, high = _room_heights_m(plan, room)
    row.update({"area_m2": _r(polygon.area, 2), "floor_m": _r(low), "ceiling_m": _r(high),
                "floor_source": room.floor_source, "ceiling_source": room.ceiling_source})
    minx, miny, maxx, maxy = polygon.bounds
    origin = (minx, miny)
    shape = (max(1, int(math.ceil((maxy - miny) / CELL_M))), max(1, int(math.ceil((maxx - minx) / CELL_M))))
    inside = _mask_of(polygon, origin, shape)
    cells = int(inside.sum())
    problems: list[str] = []
    box = {"x": [minx, maxx], "y": [miny, maxy]}
    if cloud is not None and cells:
        floor_idx = cloud.select({**box, "z": [low - SLAB_BAND_M, low + SLAB_BAND_M]})
        floor_grid = _cells(cloud.xy_m(floor_idx), origin, shape) >= MIN_CELL_POINTS
        top_idx = cloud.select({**box, "z": [high - 0.6, high + 0.4]})
        top_xy, top_h = cloud.xy_m(top_idx), cloud.height_m(top_idx)
        in_poly = shapely.contains_xy(polygon, top_xy[:, 0], top_xy[:, 1]) if len(top_xy) else np.zeros(0, bool)
        ceiling_class = (np.asarray(cloud.cls[top_idx]) == CEILING_CLASS) & in_poly if len(top_idx) else np.zeros(0, bool)
        measured = None
        if int(ceiling_class.sum()) >= 50:
            measured = float(np.median(top_h[ceiling_class]))
        elif int(in_poly.sum()) >= 50:
            measured = float(np.percentile(top_h[in_poly], 90))
        reference = measured if measured is not None else high
        near = np.abs(top_h - reference) <= SLAB_BAND_M if len(top_h) else np.zeros(0, bool)
        ceiling_grid = _cells(top_xy[near], origin, shape) >= MIN_CELL_POINTS
        furniture = _furniture_union_m(plan)
        free = inside & ~_mask_of(furniture, origin, shape) if furniture is not None else inside
        row["floor_coverage"] = _r(float((floor_grid & inside).sum()) / cells, 2)
        row["floor_coverage_free_area"] = _r(float((floor_grid & free).sum()) / max(1, int(free.sum())), 2)
        row["ceiling_coverage"] = _r(float((ceiling_grid & inside).sum()) / cells, 2)
        if measured is not None:
            row["measured_ceiling_m"] = _r(measured)
            if abs(measured - high) > 0.08:
                problems.append(f"ceiling measured at {measured:.2f} m, the room has {high:.2f} m: set_room_heights")
        if row["floor_coverage_free_area"] < 0.5:
            problems.append("few floor points in the free area: check the room outline / the floor height")
        if row["ceiling_coverage"] < 0.5:
            problems.append("few ceiling points: outline too large, or the ceiling is at another height / sloped")
    near_walls = [wall for wall in plan.walls if wall.id in bands and bands[wall.id].distance(polygon) <= OPEN_EDGE_REACH_M]
    row["walls"] = [wall.id for wall in near_walls][:40]
    low_walls = [{"id": wall.id, "height_m": _r(float(wall.height_m)), "height_source": wall.height_source}
                 for wall in near_walls if wall.height_m and float(wall.height_m) < (high - low) - WALL_LOW_TOLERANCE_M]
    if low_walls:
        row["walls_below_ceiling"] = low_walls[:MAX_LISTED]
        problems.append(f"{len(low_walls)} wall(s) end below the ceiling: check them (points / photos); set_wall_height "
                        "to_ceiling unless the scan shows a low wall")
    # an outline shared with the next room is a deliberate border inside one open space (split_room), not a missing wall
    neighbours = [other for item in plan.rooms if item.id != room.id and (other := _room_polygon_m(plan, item)) is not None
                  and other.distance(polygon) <= SHARED_EDGE_M]
    edges = _open_edges(polygon, bands, _opening_polygons_m(plan), [other.buffer(SHARED_EDGE_M) for other in neighbours])
    if edges:
        row["open_edges"] = edges[:MAX_LISTED]
        row["open_edge_total_m"] = _r(sum(edge["length_m"] for edge in edges), 2)
        problems.append(f"{row['open_edge_total_m']:.1f} m of the outline have no wall or opening behind them: a wall is "
                        "missing or too short there (wall_continuation, add_wall, extend_wall), or the outline is wrong")
    contents: dict[str, int] = {}
    cover = polygon.buffer(0.3)
    for item in plan.furniture:
        try:
            centre = np.asarray(item.footprint, dtype=float).reshape(-1, 2).mean(axis=0) / upm
        except Exception:  # noqa: BLE001 - no position, not counted
            continue
        if cover.covers(Point(float(centre[0]), float(centre[1]))):
            contents[str(item.label or item.id)] = contents.get(str(item.label or item.id), 0) + 1
    row["contents"] = dict(sorted(contents.items(), key=lambda entry: -entry[1])[:14])
    if polygon.area >= LARGE_ROOM_M2 and len(contents) >= 2:
        problems.append(f"large room ({polygon.area:.0f} m2): when its contents show separate uses side by side (cooking, "
                        "dining, sitting, working), split_room along the natural border and name every part in German and "
                        "English; one use stays one room")
    doors = windows = 0
    for opening in plan.openings:
        centre = np.asarray(opening.center, dtype=float) / upm
        if polygon.distance(Point(float(centre[0]), float(centre[1]))) <= 0.4:
            doors += opening.kind in ("door", "passage")
            windows += opening.kind == "window"
    row["doors"], row["windows"] = int(doors), int(windows)
    if problems:
        row["problems"] = problems
    return row


def unroomed_floor(cloud: Any, plan: Any, bands: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Floor areas with floor points that lie in no room (and in no wall): no floor slab / ceiling is built there."""
    from scipy import ndimage
    from shapely.ops import unary_union

    if cloud is None:
        return []
    bands = _wall_bands_m(plan) if bands is None else bands
    idx = cloud.select(None, classes=(FLOOR_CLASS,))
    if len(idx):
        heights = cloud.height_m(idx)
        idx = idx[np.abs(heights) <= SLAB_BAND_M]
    if len(idx) < 50:
        return []
    xy = cloud.xy_m(idx)
    minx, miny = float(xy[:, 0].min()), float(xy[:, 1].min())
    maxx, maxy = float(xy[:, 0].max()), float(xy[:, 1].max())
    shape = (max(1, int(math.ceil((maxy - miny) / CELL_M)) + 1), max(1, int(math.ceil((maxx - minx) / CELL_M)) + 1))
    if shape[0] * shape[1] > 4_000_000:
        return []
    origin = (minx, miny)
    occupied = _cells(xy, origin, shape) >= max(MIN_CELL_POINTS, 3)
    rooms = [polygon for polygon in (_room_polygon_m(plan, room) for room in plan.rooms) if polygon is not None]
    covered = unary_union([*[polygon.buffer(0.12) for polygon in rooms], *[band.buffer(0.08) for band in bands.values()]]) \
        if rooms or bands else None
    free = occupied & ~_mask_of(covered, origin, shape) if covered is not None else occupied
    free = ndimage.binary_opening(free, structure=np.ones((2, 2), dtype=bool))
    labels, count = ndimage.label(free)
    rows = []
    for index in range(1, count + 1):
        mask = labels == index
        area = float(mask.sum()) * CELL_M * CELL_M
        if area < UNROOMED_MIN_M2:
            continue
        rr, cc = np.nonzero(mask)
        rows.append({"area_m2": _r(area, 1),
                     "box": {"x": [_r(minx + cc.min() * CELL_M, 2), _r(minx + (cc.max() + 1) * CELL_M, 2)],
                             "y": [_r(miny + rr.min() * CELL_M, 2), _r(miny + (rr.max() + 1) * CELL_M, 2)]},
                     "centre": [_r(minx + (cc.mean() + 0.5) * CELL_M, 2), _r(miny + (rr.mean() + 0.5) * CELL_M, 2)]})
    rows.sort(key=lambda row: -row["area_m2"])
    return rows[:MAX_LISTED]


def room_check(ctx: Any, room_id: str | None = None) -> dict[str, Any]:
    """The ``room_check`` result: one room, or every room plus the storey summary."""
    from samcloud.assistant.edits import find_element

    plan = ctx.proposal.plan
    cloud = ctx.cloud_or_none()
    bands = _wall_bands_m(plan)
    if room_id:
        found = find_element(plan, str(room_id))
        if found is None or found[0] != "room":
            return {"id": room_id, "found": False}
        result = room_report(cloud, plan, found[1], bands)
        if cloud is None:
            result["note"] = "no point cloud: coverage not measured"
        return result
    rooms = [room_report(cloud, plan, room, bands) for room in plan.rooms]
    storey: dict[str, Any] = {"rooms": len(rooms), "room_area_m2": _r(sum(row.get("area_m2", 0.0) for row in rooms), 1)}
    try:
        missing = unroomed_floor(cloud, plan, bands)
    except Exception as error:  # noqa: BLE001 - the room rows are still useful
        LOGGER.info("assistant review: unroomed floor check failed (%s)", type(error).__name__)
        missing = []
    if missing:
        storey["floor_without_room"] = missing
        storey["problems"] = [f"{len(missing)} floor area(s) with floor points belong to no room: no floor / ceiling is "
                              "built there (add_room or set_room_polygon; outdoor areas such as balconies are named so)"]
    names: dict[str, int] = {}
    for row in rooms:
        names[str(row.get("name"))] = names.get(str(row.get("name")), 0) + 1
    duplicate = sorted(name for name, count in names.items() if count > 1)
    if duplicate:
        storey.setdefault("problems", []).append(f"several rooms share the name {', '.join(duplicate)}: number or rename them")
    if cloud is None:
        storey["note"] = "no point cloud: coverage not measured"
    return {"storey": storey, "rooms": rooms}


# ------------------------------------------------------------------------------------------------- wall continuation

def _next_wall_on_line(plan: Any, wall: Any, end: np.ndarray, direction: np.ndarray, reach: float,
                       bands: dict[str, Any]) -> dict[str, Any] | None:
    from shapely.geometry import LineString

    from samcloud.assistant.edits import _wall_axis

    ray = LineString([tuple(end + direction * 0.02), tuple(end + direction * reach)])
    best: dict[str, Any] | None = None
    _p0, _p1, u, _length = _wall_axis(wall)
    for other in plan.walls:
        if other.id == wall.id or other.id not in bands:
            continue
        hit = ray.intersection(bands[other.id])
        if hit.is_empty:
            continue
        distance = float(np.min([np.linalg.norm(np.asarray(point) - end) for point in _coords(hit)]))
        _q0, _q1, v, _l = _wall_axis(other)
        angle = math.degrees(math.acos(min(1.0, abs(float(u @ v)))))
        row = {"id": other.id, "gap_m": _r(distance, 2), "collinear": angle <= 3.0, "angle_deg": _r(angle, 1),
               "thickness_m": _r(other.thickness_m)}
        if best is None or distance < best["gap_m"]:
            best = row
    return best


def _coords(geometry: Any) -> list[tuple[float, float]]:
    if hasattr(geometry, "geoms"):
        return [point for part in geometry.geoms for point in _coords(part)]
    if hasattr(geometry, "exterior"):
        return list(geometry.exterior.coords)
    return list(geometry.coords)


def wall_continuation(ctx: Any, wall_id: str, reach_m: float = CONTINUATION_REACH_M) -> dict[str, Any]:
    """The ``wall_continuation`` result of one wall (see the module doc)."""
    from samcloud.assistant.edits import find_element

    plan = ctx.proposal.plan
    found = find_element(plan, str(wall_id))
    if found is None or found[0] != "wall":
        return {"id": wall_id, "found": False}
    return measure_continuation(plan, found[1], ctx.get_cloud(), reach_m)


def measure_continuation(plan: Any, wall: Any, cloud: Any, reach_m: float) -> dict[str, Any]:
    """Measure the same continuation for the read tool and the edit gate."""
    from shapely.geometry import Polygon

    from samcloud.assistant.edits import _wall_axis

    upm = _upm(plan)
    reach = float(min(max(float(reach_m or CONTINUATION_REACH_M), 0.4), CONTINUATION_MAX_REACH_M))
    p0, p1, u, length = _wall_axis(wall)
    p0, p1, length = p0 / upm, p1 / upm, length / upm
    normal = np.asarray((-u[1], u[0]))
    half = float(wall.thickness_m) / 2.0 + CONTINUATION_SIDE_M
    storey = cloud.storey_height_m() or 2.5
    bands = _wall_bands_m(plan)
    bins = int(math.ceil(reach / CONTINUATION_BIN_M))
    result: dict[str, Any] = {"id": wall.id, "length_m": _r(length), "thickness_m": _r(wall.thickness_m), "reach_m": _r(reach, 2)}
    for name, end, direction in (("start", p0, -u), ("end", p1, u)):
        far = end + direction * reach
        corners = np.asarray([end + normal * half, end - normal * half, far + normal * half, far - normal * half])
        box = {"x": [float(corners[:, 0].min()), float(corners[:, 0].max())],
               "y": [float(corners[:, 1].min()), float(corners[:, 1].max())], "z": [0.3, storey - 0.10]}
        idx = cloud.select(box, classes=(WALL_CLASS,))
        rel = cloud.xy_m(idx) - end
        along, across, heights = rel @ direction, rel @ normal, cloud.height_m(idx)
        keep = (along > 0) & (along <= reach) & (np.abs(across) <= half)
        along, heights = along[keep], heights[keep]
        high = heights >= min(HIGH_BAND_FROM_M, storey - 0.5)
        entry: dict[str, Any] = {"wall_points": int(len(along)), "wall_points_above_furniture": int(high.sum())}
        for label, mask in (("continues_m", np.ones(len(along), bool)), ("continues_above_furniture_m", high)):
            counts = np.bincount(np.clip((along[mask] / CONTINUATION_BIN_M).astype(int), 0, bins - 1), minlength=bins)
            filled = counts >= BIN_MIN_POINTS
            run = 0
            misses = 0
            for index in range(bins):  # continuous run from the wall end; one empty bin is tolerated
                if filled[index]:
                    run = index + 1
                    misses = 0
                else:
                    misses += 1
                    if misses > 1:
                        break
            entry[label] = _r(min(reach, run * CONTINUATION_BIN_M), 2)
        strip = Polygon([tuple(c) for c in (corners[0], corners[2], corners[3], corners[1])])
        blockers = []
        for item in plan.furniture:
            try:
                footprint = Polygon(np.asarray(item.footprint, dtype=float).reshape(-1, 2) / upm)
            except Exception:  # noqa: BLE001 - a degenerate footprint blocks nothing
                continue
            if footprint.is_valid and footprint.distance(strip) <= 0.25:
                blockers.append({"id": item.id, "label": item.label})
        if blockers:
            entry["furniture_in_front"] = blockers[:6]
        nxt = _next_wall_on_line(plan, wall, end, direction, reach, bands)
        if nxt is not None:
            entry["next_wall"] = nxt
        going = max(entry["continues_m"], entry["continues_above_furniture_m"])
        if going >= 0.3:
            if nxt is not None and nxt["gap_m"] <= going + 0.3:
                entry["hint"] = (f"wall points go on {going:.1f} m to {nxt['id']}: " +
                                 (f"merge_walls with {nxt['id']} (max_gap_m {nxt['gap_m']:.2f})" if nxt["collinear"]
                                  else f"extend_wall {name}_m {nxt['gap_m']:.2f} to meet {nxt['id']}"))
            else:
                entry["hint"] = f"wall points go on {going:.1f} m beyond the {name}: extend_wall {name}_m {going:.2f}"
        elif nxt is not None and nxt["gap_m"] <= 0.6:
            entry["hint"] = f"gap of {nxt['gap_m']:.2f} m to {nxt['id']}: extend_wall {name}_m {nxt['gap_m']:.2f} closes it"
        result[name] = entry
    return result


# ------------------------------------------------------------------------------------------------------ wall behind

def wall_behind(ctx: Any, element_id: str) -> dict[str, Any]:
    """The ``wall_behind`` result of one furniture item (see the module doc)."""
    from shapely.geometry import LineString, Polygon

    from samcloud.assistant.domains.indoor import height_range
    from samcloud.assistant.edits import find_element

    plan = ctx.proposal.plan
    found = find_element(plan, str(element_id))
    if found is None or found[0] != "furniture":
        return {"id": element_id, "found": False, "note": "wall_behind needs a furniture id"}
    item = found[1]
    cloud = ctx.get_cloud()
    upm = _upm(plan)
    footprint = Polygon(np.asarray(item.footprint, dtype=float).reshape(-1, 2) / upm)
    if not footprint.is_valid:
        footprint = footprint.buffer(0)
    rectangle = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)[:4]
    storey = cloud.storey_height_m() or 2.5
    try:
        z_range = height_range(plan, "furniture", item.id)
    except Exception:  # noqa: BLE001 - default heights
        z_range = None
    floor = float(plan.floor_z) / upm
    top = (z_range[1] - floor) if z_range is not None else 1.0
    bands = _wall_bands_m(plan)
    centre = rectangle.mean(axis=0)
    sides = []
    for index in range(4):
        a, b = rectangle[index], rectangle[(index + 1) % 4]
        edge = b - a
        length = float(np.linalg.norm(edge))
        if length < 0.05:
            continue
        direction = edge / length
        outward = np.asarray((direction[1], -direction[0]))
        if float(outward @ ((a + b) / 2.0 - centre)) < 0:
            outward = -outward
        corners = np.asarray([a - outward * 0.05, b - outward * 0.05, a + outward * BEHIND_REACH_M, b + outward * BEHIND_REACH_M])
        box = {"x": [float(corners[:, 0].min()), float(corners[:, 0].max())],
               "y": [float(corners[:, 1].min()), float(corners[:, 1].max())], "z": [0.2, storey - 0.10]}
        idx = cloud.select(box, classes=(WALL_CLASS,))
        rel = cloud.xy_m(idx) - a
        along, out, heights = rel @ direction, rel @ outward, cloud.height_m(idx)
        keep = (along >= 0) & (along <= length) & (out >= -0.05) & (out <= BEHIND_REACH_M)
        out, heights = out[keep], heights[keep]
        above = heights > min(top + 0.05, storey - 0.3)
        row: dict[str, Any] = {"side": index, "from": [_r(a[0], 2), _r(a[1], 2)], "to": [_r(b[0], 2), _r(b[1], 2)],
                               "length_m": _r(length, 2), "wall_points": int(len(out)),
                               "wall_points_above_item": int(above.sum())}
        if len(out) >= 40:
            row["wall_surface_offset_m"] = _r(float(np.median(out)), 2)
        line = LineString([tuple(a + outward * 0.02), tuple(b + outward * 0.02)])
        nearest = min(((band.distance(line), wall_id) for wall_id, band in bands.items()), default=(None, None))
        if nearest[0] is not None and nearest[0] <= BEHIND_REACH_M:
            row["plan_wall"] = {"id": nearest[1], "distance_m": _r(nearest[0], 2)}
        if len(out) >= 40 and "plan_wall" not in row:
            row["hint"] = ("wall surface in the points but no plan wall here: the wall continues behind this item "
                           "(wall_continuation on the neighbouring wall, then extend_wall / add_wall)")
        sides.append(row)
    return {"id": item.id, "label": item.label, "top_m": _r(top, 2), "sides": sides}


# --------------------------------------------------------------------------------------------------------- handlers

def _room_check_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    return ToolResult(to_json(room_check(ctx, str(arguments.get("room_id") or "").strip() or None)))


def _continuation_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    reach = arguments.get("reach_m")
    return ToolResult(to_json(wall_continuation(ctx, str(arguments.get("wall_id") or arguments.get("element_id") or ""),
                                                float(reach) if reach is not None else CONTINUATION_REACH_M)))


def _behind_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.tools import ToolResult, to_json

    return ToolResult(to_json(wall_behind(ctx, str(arguments.get("element_id") or ""))))


def _photos_at_handler(ctx: Any, call: Any, arguments: dict[str, Any]) -> Any:
    from samcloud.assistant.pointcloud import parse_box
    from samcloud.assistant.tools import ToolResult, to_json

    x0, x1, y0, y1, z0, z1 = parse_box(arguments.get("box"))
    if not ctx.images_allowed:
        return ToolResult(to_json({"images": 0, "note": "this model cannot see images (or images are off): judge it "
                                                        "from the points"}))
    plan = ctx.proposal.plan
    upm = _upm(plan)
    ring = [[x0 * upm, y0 * upm], [x1 * upm, y0 * upm], [x1 * upm, y1 * upm], [x0 * upm, y1 * upm]]
    z_range = (float(z0), float(z1)) if z0 is not None and z1 is not None else (0.0, 2.4)
    try:
        max_images = max(1, min(4, int(arguments.get("max_images") or 2)))
    except (TypeError, ValueError):
        max_images = 2
    from samcloud.assistant.photos import area_photos

    found = area_photos(ctx.project, plan, ring, z_range, max_images=max_images)
    images = list(found.get("images") or [])
    stats = getattr(ctx, "stats", None)
    if isinstance(stats, dict):
        stats["images"] = stats.get("images", 0) + len(images)
        stats["no_view"] = stats.get("no_view", 0) + (0 if images else 1)
    payload = {"images": len(images), "views": found.get("views") or [],
               "note": found.get("reason") or "views of the box (cropped to its visible part)"}
    if found.get("nearest_views"):
        payload["nearest_views"] = found["nearest_views"]
    return ToolResult(json.dumps(payload, ensure_ascii=False), images)


def room_read_tools() -> list[Any]:
    """The storey-level review read tools as :class:`~samcloud.assistant.domains.base.ToolDef` (indoor, tier "full")."""
    from samcloud.assistant.domains.base import ToolDef

    def copy(schema: dict[str, Any]) -> dict[str, Any]:
        return json.loads(json.dumps(schema))

    return [ToolDef("room_check", ROOM_CHECK_DESCRIPTION, copy(ROOM_CHECK_SCHEMA), _room_check_handler, "read"),
            ToolDef("wall_continuation", CONTINUATION_DESCRIPTION, copy(CONTINUATION_SCHEMA), _continuation_handler, "read"),
            ToolDef("wall_behind", BEHIND_DESCRIPTION, copy(BEHIND_SCHEMA), _behind_handler, "read"),
            ToolDef("photos_at", PHOTOS_AT_DESCRIPTION, copy(PHOTOS_AT_SCHEMA), _photos_at_handler, "read")]


__all__ = ["room_check", "room_read_tools", "room_report", "unroomed_floor", "wall_behind", "wall_continuation"]
