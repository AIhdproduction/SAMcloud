# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Cloud quality map of the AI review: where is the classified point cloud dense, noisy or full of gaps?

The review trusts the point cloud where it is dense and the photos where it is thin.  This module measures, per room
and per plan element (wall, opening, furniture), from the existing cloud and the plan only (read only, no GPU):

* ``density``: points per m2 (walls: per m2 of wall face; furniture / boxes: per m2 of footprint over all heights;
  rooms: floor-class points per m2 of floor),
* ``gaps``: the share of empty cells (walls: 0.25 m cells on the wall face, openings left out; boxes / rooms: 0.10 m /
  0.25 m cells in plan),
* ``noise_m``: walls only, the robust spread (1.4826 x MAD) of the wall points around the nearest wall face,
* ``thin``: True when the density is below the threshold of the element type or the gaps exceed it.  Where ``thin`` is
  True the photo evidence (:mod:`samcloud.assistant.photo_evidence`) may replace the point evidence
  (:func:`samcloud.assistant.evidence.decide_evidence`).

Coordinates are plan metres (x / y) and metres above the storey floor (z), as in
:class:`samcloud.assistant.pointcloud.ProjectCloud`.  Nothing here is project specific.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# thresholds (metres / points; generic, see the module doc)
BOX_CELL_M = 0.10
BOX_THIN_POINTS_M2 = 400.0  # all points over the footprint of a box (floor, object, ceiling)
BOX_THIN_GAPS = 0.40  # share of empty 0.10 m plan cells
WALL_CELL_M = 0.25
WALL_MARGIN_M = 0.08  # points this far beyond a wall face still belong to it
WALL_THIN_POINTS_M2 = 150.0  # points per m2 of one wall face
WALL_THIN_GAPS = 0.45
ROOM_CELL_M = 0.25
ROOM_THIN_POINTS_M2 = 50.0  # floor-class points per m2 of floor
ROOM_THIN_GAPS = 0.50
OPENING_JAMB_M = 0.40  # wall stretch measured beside an opening (each side)
FLOOR_CLASS = 4
DEFAULT_STOREY_M = 2.6
MAX_ROWS = 60


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def _storey_m(plan: Any, cloud: Any = None) -> float:
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    ceiling, floor = getattr(plan, "ceiling_z", None), float(getattr(plan, "floor_z", 0.0) or 0.0)
    if ceiling is not None and float(ceiling) > floor:
        return (float(ceiling) - floor) / upm
    if cloud is not None and callable(getattr(cloud, "storey_height_m", None)):
        measured = cloud.storey_height_m()
        if measured:
            return float(measured)
    return DEFAULT_STOREY_M


def _cell_gaps(coords: np.ndarray, lows: tuple[float, float], highs: tuple[float, float], cell: float,
               blocked: np.ndarray | None = None) -> tuple[float, int]:
    """(share of empty cells, number of counted cells) of a 2D rectangle; ``blocked`` cells are not counted."""
    nx = max(1, int(math.ceil((highs[0] - lows[0]) / cell)))
    ny = max(1, int(math.ceil((highs[1] - lows[1]) / cell)))
    occupied = np.zeros((nx, ny), dtype=bool)
    if len(coords):
        ix = np.clip(((coords[:, 0] - lows[0]) / cell).astype(np.int64), 0, nx - 1)
        iy = np.clip(((coords[:, 1] - lows[1]) / cell).astype(np.int64), 0, ny - 1)
        occupied[ix, iy] = True
    counted = np.ones_like(occupied) if blocked is None else ~blocked
    total = int(counted.sum())
    if not total:
        return 0.0, 0
    return float(np.sum(~occupied & counted)) / float(total), total


# ------------------------------------------------------------------------------------------------------------- boxes
def box_quality(cloud: Any, box: dict[str, Any]) -> dict[str, Any]:
    """Quality of the cloud in a plan box (all points over the footprint, any class): density, gaps and ``thin``."""
    from samcloud.assistant.pointcloud import parse_box

    x0, x1, y0, y1, z0, z1 = parse_box(box)
    area = max((x1 - x0) * (y1 - y0), 1e-6)
    if cloud is None:
        return {"points": 0, "density_pts_m2": 0.0, "gaps": 1.0, "thin": True, "reason": "no point cloud"}
    selection = cloud.select({"x": [x0, x1], "y": [y0, y1], **({} if z0 is None else {"z": [z0, z1]})})
    xy = cloud.xy_m(selection)
    density = float(len(selection)) / area
    gaps, _cells = _cell_gaps(xy, (x0, y0), (x1, y1), BOX_CELL_M)
    thin = density < BOX_THIN_POINTS_M2 or gaps > BOX_THIN_GAPS
    reasons = []
    if density < BOX_THIN_POINTS_M2:
        reasons.append(f"{density:.0f} points/m2 (thin below {BOX_THIN_POINTS_M2:.0f})")
    if gaps > BOX_THIN_GAPS:
        reasons.append(f"{gaps:.0%} empty cells (thin above {BOX_THIN_GAPS:.0%})")
    return {"points": int(len(selection)), "density_pts_m2": _r(density, 1), "gaps": _r(gaps, 3), "thin": bool(thin),
            "reason": "; ".join(reasons) or f"dense: {density:.0f} points/m2, {gaps:.0%} empty cells"}


# ------------------------------------------------------------------------------------------------------------- walls
def _wall_frame(plan: Any, wall: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    upm = float(plan.units_per_metre or 1.0)
    p0 = np.asarray(wall.centreline[0], dtype=float)[:2] / upm
    p1 = np.asarray(wall.centreline[-1], dtype=float)[:2] / upm
    length = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / (length or 1.0)
    return p0, u, np.asarray((-u[1], u[0])), length


def _wall_points(cloud: Any, plan: Any, wall: Any, start_m: float | None = None, end_m: float | None = None
                 ) -> tuple[np.ndarray, float, float, float]:
    """(points as [along, across, height], length, half thickness, storey height) of the band of one wall."""
    p0, u, n, length = _wall_frame(plan, wall)
    half = float(wall.thickness_m) / 2.0 + WALL_MARGIN_M
    storey = _storey_m(plan, cloud)
    height = float(wall.height_m) if getattr(wall, "height_m", None) else storey
    s0 = 0.0 if start_m is None else max(0.0, float(start_m))
    s1 = length if end_m is None else min(length, float(end_m))
    corners = np.asarray([p0 + u * s + n * t for s in (s0, s1) for t in (-half, half)])
    box = {"x": [float(corners[:, 0].min()) - 1e-6, float(corners[:, 0].max()) + 1e-6],
           "y": [float(corners[:, 1].min()) - 1e-6, float(corners[:, 1].max()) + 1e-6]}
    if box["x"][1] - box["x"][0] <= 0 or box["y"][1] - box["y"][0] <= 0:
        return np.zeros((0, 3)), length, half, height
    selection = cloud.select(box)
    xyz = cloud.xyz_m(selection)
    rel = xyz[:, :2] - p0
    along, across = rel @ u, rel @ n
    keep = (along >= s0) & (along <= s1) & (np.abs(across) <= half) & (xyz[:, 2] >= -0.05) & (xyz[:, 2] <= height + 0.05)
    return np.column_stack((along[keep], across[keep], xyz[keep, 2])), length, half, height


def wall_quality(cloud: Any, plan: Any, wall: Any, *, start_m: float | None = None, end_m: float | None = None
                 ) -> dict[str, Any]:
    """Density (points per m2 of one face), gaps on the face (openings left out), noise and ``thin`` of one wall."""
    points, length, _half, height = _wall_points(cloud, plan, wall, start_m, end_m)
    s0 = 0.0 if start_m is None else max(0.0, float(start_m))
    s1 = length if end_m is None else min(length, float(end_m))
    span = max(s1 - s0, 1e-6)
    upm = float(plan.units_per_metre or 1.0)
    # opening holes are no gaps
    nx = max(1, int(math.ceil(span / WALL_CELL_M)))
    ny = max(1, int(math.ceil(height / WALL_CELL_M)))
    blocked = np.zeros((nx, ny), dtype=bool)
    p0, u, _n, _length = _wall_frame(plan, wall)
    open_area = 0.0
    for opening in getattr(plan, "openings", []) or []:
        if getattr(opening, "host_wall_id", None) != wall.id:
            continue
        station = float((np.asarray(opening.center[:2], dtype=float) / upm - p0) @ u)
        a, b = station - float(opening.width_m) / 2.0, station + float(opening.width_m) / 2.0
        low, high = float(opening.sill_m), float(opening.head_m)
        open_area += max(0.0, min(b, s1) - max(a, s0)) * max(0.0, high - low)
        cx = (s0 + (np.arange(nx) + 0.5) * WALL_CELL_M)
        cy = (np.arange(ny) + 0.5) * WALL_CELL_M
        blocked |= ((cx >= a) & (cx <= b))[:, None] & ((cy >= low) & (cy <= high))[None, :]
    face_area = max(span * height - open_area, 1e-6)
    density = float(len(points)) / face_area / 2.0  # two faces share the band
    gaps, _cells = _cell_gaps(np.column_stack((points[:, 0], points[:, 2])) if len(points) else np.zeros((0, 2)),
                              (s0, 0.0), (s1, height), WALL_CELL_M, blocked)
    noise = None
    if len(points) >= 10:
        residual = np.abs(points[:, 1]) - float(wall.thickness_m) / 2.0
        noise = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
    thin = density < WALL_THIN_POINTS_M2 or gaps > WALL_THIN_GAPS
    return {"points": int(len(points)), "density_pts_m2": _r(density, 1), "gaps": _r(gaps, 3),
            "noise_m": None if noise is None else _r(noise, 3), "thin": bool(thin)}


# ------------------------------------------------------------------------------------------------------- the map
def _furniture_box(plan: Any, item: Any) -> dict[str, Any] | None:
    upm = float(plan.units_per_metre or 1.0)
    ring = np.asarray(item.footprint or [], dtype=float).reshape(-1, 2)
    if len(ring) < 3:
        return None
    lo, hi = ring.min(axis=0) / upm, ring.max(axis=0) / upm
    if hi[0] - lo[0] <= 0 or hi[1] - lo[1] <= 0:
        return None
    return {"x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])]}


def room_quality(cloud: Any, plan: Any, room: Any) -> dict[str, Any] | None:
    """Floor-class density and floor gaps inside a room outline; None for a room without a usable outline."""
    import shapely
    from shapely.geometry import Polygon

    upm = float(plan.units_per_metre or 1.0)
    exterior = (getattr(room, "polygon", None) or {}).get("exterior") if isinstance(getattr(room, "polygon", None), dict) else None
    if not exterior or len(exterior) < 3:
        return None
    polygon = Polygon(np.asarray(exterior, dtype=float) / upm)
    if not polygon.is_valid or polygon.area <= 0:
        polygon = polygon.buffer(0)
    if polygon.is_empty or polygon.area <= 0:
        return None
    x0, y0, x1, y1 = polygon.bounds
    selection = cloud.select({"x": [x0, x1], "y": [y0, y1]}, classes=(FLOOR_CLASS,))
    xy = cloud.xy_m(selection)
    inside = shapely.contains_xy(polygon, xy[:, 0], xy[:, 1]) if len(xy) else np.zeros(0, dtype=bool)
    xy = xy[inside]
    density = float(len(xy)) / float(polygon.area)
    nx = max(1, int(math.ceil((x1 - x0) / ROOM_CELL_M)))
    ny = max(1, int(math.ceil((y1 - y0) / ROOM_CELL_M)))
    cx = x0 + (np.arange(nx) + 0.5) * ROOM_CELL_M
    cy = y0 + (np.arange(ny) + 0.5) * ROOM_CELL_M
    gx, gy = np.meshgrid(cx, cy, indexing="ij")
    outside = ~shapely.contains_xy(polygon, gx.ravel(), gy.ravel()).reshape(nx, ny)
    gaps, _cells = _cell_gaps(xy, (x0, y0), (x1, y1), ROOM_CELL_M, outside)
    return {"id": room.id, "type": "room", "name": getattr(room, "name", ""), "floor_points": int(len(xy)),
            "density_pts_m2": _r(density, 1), "gaps": _r(gaps, 3),
            "thin": bool(density < ROOM_THIN_POINTS_M2 or gaps > ROOM_THIN_GAPS)}


def element_quality(cloud: Any, plan: Any, element_id: str) -> dict[str, Any] | None:
    """The quality row of one plan element (wall, opening, furniture, room); None for an unknown id."""
    from samcloud.assistant.edits import find_element

    found = find_element(plan, str(element_id))
    if found is None:
        return None
    kind, element = found
    if kind == "wall":
        return {"id": element.id, "type": "wall", **wall_quality(cloud, plan, element)}
    if kind == "opening":
        host = find_element(plan, element.host_wall_id) if element.host_wall_id else None
        if host is None or host[0] != "wall":
            return {"id": element.id, "type": element.kind, "thin": True, "reason": "no host wall"}
        upm = float(plan.units_per_metre or 1.0)
        p0, u, _n, _length = _wall_frame(plan, host[1])
        station = float((np.asarray(element.center[:2], dtype=float) / upm - p0) @ u)
        half = float(element.width_m) / 2.0
        row = wall_quality(cloud, plan, host[1], start_m=station - half - OPENING_JAMB_M, end_m=station + half + OPENING_JAMB_M)
        return {"id": element.id, "type": element.kind, "host_wall_id": host[1].id, **row}
    if kind == "furniture":
        box = _furniture_box(plan, element)
        if box is None:
            return None
        return {"id": element.id, "type": "furniture", "label": element.label, **box_quality(cloud, box)}
    if kind == "room":
        return room_quality(cloud, plan, element)
    return None


def quality_map(cloud: Any, plan: Any, *, element_ids: list[str] | None = None, only_thin: bool = False,
                max_rows: int = MAX_ROWS) -> dict[str, Any]:
    """The cloud quality map of a plan: rooms first, then the elements (thin ones first), with a summary.

    ``element_ids`` restricts it to these elements; ``only_thin`` keeps only the thin rows.  Bounded to ``max_rows``
    rows (the summary always counts all measured elements)."""
    if cloud is None:
        return {"error": "no project point cloud", "rooms": [], "elements": []}
    if element_ids:
        ids = [str(value) for value in element_ids]
    else:
        ids = ([w.id for w in plan.walls] + [o.id for o in plan.openings] + [f.id for f in plan.furniture]
               + [r.id for r in plan.rooms])
    rooms: list[dict[str, Any]] = []
    elements: list[dict[str, Any]] = []
    for element_id in ids:
        try:
            row = element_quality(cloud, plan, element_id)
        except Exception as error:  # noqa: BLE001 - one degenerate element never stops the map
            row = {"id": element_id, "error": type(error).__name__}
        if row is None:
            continue
        (rooms if row.get("type") == "room" else elements).append(row)
    thin_elements = [row["id"] for row in elements if row.get("thin")]
    thin_rooms = [row["id"] for row in rooms if row.get("thin")]
    thin_share = len(thin_elements) / max(1, len(elements))
    measured = len(elements) + len(rooms)
    if only_thin:
        rooms = [row for row in rooms if row.get("thin")]
        elements = [row for row in elements if row.get("thin")]
    elements.sort(key=lambda row: (not row.get("thin"), float(row.get("density_pts_m2") or 0.0)))
    budget = max(1, int(max_rows))
    result: dict[str, Any] = {
        "summary": {"measured": measured, "thin_elements": thin_elements[:40], "thin_rooms": thin_rooms,
                    "thin_share": _r(thin_share, 2)},
        "rooms": rooms[:budget],
        "elements": elements[: max(0, budget - len(rooms[:budget]))],
        "thresholds": {"wall_pts_m2": WALL_THIN_POINTS_M2, "wall_gaps": WALL_THIN_GAPS, "box_pts_m2": BOX_THIN_POINTS_M2,
                       "box_gaps": BOX_THIN_GAPS, "room_floor_pts_m2": ROOM_THIN_POINTS_M2, "room_gaps": ROOM_THIN_GAPS},
        "note": ("thin = the point cloud is weak there: trust the photos more (photo_evidence, overlays); dense = the "
                 "points decide and photos do not override them."),
    }
    if measured > budget:
        result["truncated"] = measured - budget
    return result


__all__ = ["box_quality", "element_quality", "quality_map", "room_quality", "wall_quality"]
