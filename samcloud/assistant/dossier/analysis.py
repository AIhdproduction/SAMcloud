# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Deterministic measurements of one dossier item: shape (straight / round / oblique / staircase), overlaps with its
neighbours, the DXF depiction of the item (outline match, texts) and the 3D lines near it.

All inputs and outputs are domain metres (see :mod:`samcloud.assistant.dossier.adapters`); results are small JSON-safe
dicts.  Nothing here changes a model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.dossier.adapters import Adapter, Item
from samcloud.assistant.dossier.dxfsrc import DxfLinework, point_segment_distance

ROUND_MIN_SAGITTA_M = 0.03
OBLIQUE_MIN_DEG = 2.0
STEP_EDGE_FACTOR = 3.0  # an edge shorter than this many raster cells between two ~90 deg turns is a staircase step
MAX_OVERLAPS = 5
MAX_LINES = 8
LINE_MIN_LENGTH_M = 0.25


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def dominant_angle(items: list[Item]) -> float | None:
    """Length-weighted dominant direction (degrees modulo 90) of the walls / line elements / building edges."""
    angles, weights = [], []
    for item in items:
        if item.kind in ("wall", "fence", "site_wall", "curb") and item.axis is not None and len(item.axis) >= 2:
            segments = np.diff(np.asarray(item.axis, float), axis=0)
        elif item.kind == "building":
            ring = np.asarray(item.ring, float)
            segments = np.diff(np.vstack([ring, ring[:1]]), axis=0)
        else:
            continue
        lengths = np.hypot(segments[:, 0], segments[:, 1])
        angles.extend(np.degrees(np.arctan2(segments[:, 1], segments[:, 0])) % 90.0)
        weights.extend(lengths)
    if not angles:
        return None
    hist, edges = np.histogram(np.asarray(angles), bins=180, range=(0.0, 90.0), weights=np.asarray(weights))
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)
    return float(edges[int(np.argmax(hist))] + 0.25)


def _deviation(angle_deg: float, reference: float) -> float:
    delta = (angle_deg - reference) % 90.0
    return float(min(delta, 90.0 - delta))


def axis_shape(adapter: Adapter, item: Item, reference_deg: float | None) -> dict[str, Any]:
    """Shape of a wall / line element from its own points: straight or round (sagitta of a parabola fit across the
    axis), and how far its direction is from the dominant grid (oblique)."""
    main = item.main_axis
    if main is None:
        return {}
    p0, u, length = main
    n = np.asarray((-u[1], u[0]))
    result: dict[str, Any] = {"direction_deg": _r(math.degrees(math.atan2(u[1], u[0])) % 180.0, 1)}
    if reference_deg is not None:
        dev = _deviation(math.degrees(math.atan2(u[1], u[0])), reference_deg)
        result["off_grid_deg"] = _r(dev, 1)
    half = float(item.thickness or 0.1) / 2.0
    reach = half + (0.25 if adapter.kind == "indoor" else 0.6)
    x0, y0, x1, y1 = item.bounds
    z0, z1 = item.z if item.z is not None else (None, None)
    if adapter.kind == "indoor" and item.kind == "wall":
        z0, z1 = 0.3, max(0.6, (item.z or (0.0, 2.4))[1] - 0.15)
    xyz, codes = adapter.points(x0 - reach, x1 + reach, y0 - reach, y1 + reach, z0, z1)
    wanted = adapter.object_codes(item)
    if wanted is not None and len(codes):
        own = np.isin(codes, np.asarray(wanted))
        if own.sum() >= 40:
            xyz = xyz[own]
    shape = "straight"
    if len(xyz) >= 40 and length >= 0.8:
        rel = xyz[:, :2] - p0
        along, across = rel @ u, rel @ n
        keep = (along >= 0.0) & (along <= length) & (np.abs(across) <= reach)
        along, across = along[keep], across[keep]
        if len(along) >= 40:
            # the face nearer the camera side is the dense one: fit the side with more points
            side = np.sign(np.median(across)) or 1.0
            face = across[across * side > 0] if (across * side > 0).sum() >= 30 else across
            s = along[across * side > 0] if (across * side > 0).sum() >= 30 else along
            for _round in range(2):
                line = np.polyfit(s, face, 1)
                residual = face - np.polyval(line, s)
                limit = max(0.02, 2.5 * float(np.std(residual)))
                keep2 = np.abs(residual) <= limit
                if keep2.sum() < 30:
                    break
                s, face = s[keep2], face[keep2]
            line = np.polyfit(s, face, 1)
            rms_line = float(np.sqrt(np.mean((face - np.polyval(line, s)) ** 2)))
            parabola = np.polyfit(s, face, 2)
            rms_par = float(np.sqrt(np.mean((face - np.polyval(parabola, s)) ** 2)))
            sagitta = abs(float(parabola[0])) * (length / 2.0) ** 2
            result["face_rms_m"] = _r(rms_line)
            result["points_slope_deg"] = _r(math.degrees(math.atan(float(line[0]))), 2)
            if sagitta >= max(ROUND_MIN_SAGITTA_M, 0.01 * length) and rms_par < 0.7 * rms_line:
                shape = "round"
                result["radius_m"] = _r(1.0 / (2.0 * max(abs(float(parabola[0])), 1e-9)), 2)
                result["sagitta_m"] = _r(sagitta)
            elif abs(float(line[0])) > math.tan(math.radians(1.5)):
                result["note"] = "the points run at an angle to the modelled axis"
    if shape == "straight" and adapter.kind == "indoor" and result.get("off_grid_deg", 0.0) >= OBLIQUE_MIN_DEG:
        shape = "oblique"
    result["shape"] = shape
    return result


def footprint_shape(adapter: Adapter, item: Item, reference_deg: float | None) -> dict[str, Any]:
    """Model outline against the outline of the item's own points: IoU on a raster, round point outline vs a box
    model, staircase steps of the model outline."""
    import shapely
    from shapely.geometry import MultiPoint

    polygon = item.polygon()
    if polygon.is_empty:
        return {}
    cell = adapter.cell_m
    ring = np.asarray(item.ring, float)
    result: dict[str, Any] = {"model_vertices": int(len(ring))}
    edges = np.diff(np.vstack([ring, ring[:1]]), axis=0)
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    perimeter = float(lengths.sum()) or 1.0
    if len(ring) >= 6:
        directions = np.arctan2(edges[:, 1], edges[:, 0])
        turn_prev = np.abs(((directions - np.roll(directions, 1)) + math.pi) % (2 * math.pi) - math.pi)
        turn_next = np.roll(turn_prev, -1)
        right = lambda t: np.abs(t - math.pi / 2) < math.radians(20)  # noqa: E731 - local helper
        step_len = 0.6 if adapter.kind == "outdoor" else 0.15  # quality.outdoor uses 0.6 m roof steps
        steps = (lengths < step_len) & right(turn_prev) & right(turn_next)
        result["staircase_share"] = _r(float(lengths[steps].sum()) / perimeter, 2)
    if reference_deg is not None and len(ring) >= 3:
        long_edges = lengths >= 0.25 * lengths.max()
        devs = [_deviation(math.degrees(math.atan2(e[1], e[0])), reference_deg) for e in edges[long_edges]]
        if devs:
            result["off_grid_deg"] = _r(max(devs), 1)
    x0, y0, x1, y1 = item.bounds
    margin = 0.15 if adapter.kind == "indoor" else 1.0
    z0, z1 = (None, None) if item.z is None else (item.z[0] - 0.05, item.z[1] + 0.05)
    xyz, codes = adapter.points(x0 - margin, x1 + margin, y0 - margin, y1 + margin, z0, z1)
    wanted = adapter.object_codes(item)
    if wanted is not None and len(codes):
        xyz = xyz[np.isin(codes, np.asarray(wanted))]
    result["points"] = int(len(xyz))
    if len(xyz) < 30:
        result["shape"] = "unknown (too few own points)"
        return result
    cells = np.unique(np.floor(xyz[:, :2] / cell).astype(np.int64), axis=0)
    centres = (cells + 0.5) * cell
    inside = shapely.contains_xy(polygon.buffer(cell * 0.5), centres[:, 0], centres[:, 1])
    covered = max(1.0, polygon.area / (cell * cell))
    union = covered + float((~inside).sum())
    result["iou"] = _r(float(inside.sum()) / max(union, 1.0), 2)
    result["outside_cells_m2"] = _r(float((~inside).sum()) * cell * cell, 2)
    shape = "polygon"
    if len(centres) >= 20:
        hull = MultiPoint([tuple(p) for p in centres]).convex_hull
        boundary = np.asarray(hull.exterior.coords, float)[:-1] if hull.geom_type == "Polygon" else centres
        if len(boundary) >= 8:
            A = np.column_stack([boundary[:, 0], boundary[:, 1], np.ones(len(boundary))])
            b = (boundary ** 2).sum(axis=1)
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            cx, cy = sol[0] / 2.0, sol[1] / 2.0
            radius = math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-12))
            dist = np.hypot(boundary[:, 0] - cx, boundary[:, 1] - cy)
            rel_rms = float(np.sqrt(np.mean((dist - radius) ** 2))) / max(radius, 1e-6)
            rect = hull.minimum_rotated_rectangle
            rect_fill = hull.area / max(rect.area, 1e-9)
            if rel_rms < 0.06 and rect_fill < 0.86 and radius > 2 * cell:
                shape = "round"
                result["points_radius_m"] = _r(radius, 2)
                if len(ring) <= 6:
                    result["note"] = "the points form a round outline, the model is a box: use a round / polygon footprint"
            elif rect_fill >= 0.92:
                shape = "rectangular"
    if result.get("staircase_share", 0.0) >= 0.08:
        result["note"] = (result.get("note", "") + "; " if result.get("note") else "") + \
            "staircase edges in the model outline where the points show a straight or oblique edge"
    result["shape"] = shape
    return result


def shape_of(adapter: Adapter, item: Item, reference_deg: float | None) -> dict[str, Any]:
    try:
        if item.kind in ("wall", "fence", "site_wall", "curb"):
            return axis_shape(adapter, item, reference_deg)
        if item.kind in ("furniture", "building", "cluster", "ceiling_object", "tree", "manhole"):
            return footprint_shape(adapter, item, reference_deg)
    except Exception as error:  # noqa: BLE001 - a failed measurement is reported, never raised
        return {"error": type(error).__name__}
    return {}


OVERLAP_KINDS = {
    "furniture": ("furniture", "wall"), "wall": ("wall", "furniture"), "ceiling_object": ("ceiling_object",),
    "building": ("building",), "pavement": ("pavement", "building"), "fence": ("fence", "site_wall"),
    "site_wall": ("site_wall", "fence", "building"), "curb": ("curb",), "cluster": ("furniture", "wall", "building"),
    "tree": ("building",),
}


def overlaps(item: Item, others: list[Item]) -> list[dict[str, Any]]:
    """Neighbours whose outline overlaps the item's (with a common height band): area, share of the smaller one and the
    height overlap.  Indoor a worktop on its base cabinet or a wall cabinet over a base overlaps legitimately in plan:
    the z overlap tells them apart."""
    kinds = OVERLAP_KINDS.get(item.kind)
    if not kinds:
        return []
    polygon = item.polygon()
    if polygon.is_empty:
        return []
    found = []
    x0, y0, x1, y1 = polygon.bounds
    for other in others:
        if other.id == item.id or other.kind not in kinds:
            continue
        ox0, oy0, ox1, oy1 = other.bounds
        if ox1 < x0 or ox0 > x1 or oy1 < y0 or oy0 > y1:
            continue
        try:
            area = float(polygon.intersection(other.polygon()).area)
        except Exception:  # noqa: BLE001 - invalid geometry
            continue
        if area < 0.005:
            continue
        smaller = max(min(polygon.area, other.polygon().area), 1e-9)
        z_overlap = None
        if item.z is not None and other.z is not None:
            z_overlap = max(0.0, min(item.z[1], other.z[1]) - max(item.z[0], other.z[0]))
        if z_overlap is not None and z_overlap <= 0.05 and item.kind != "pavement":
            continue  # stacked (worktop on a base, wall cabinet over a base): no clash
        found.append({"id": other.id, "type": other.type, "area_m2": _r(area, 2), "share": _r(area / smaller, 2),
                      **({"z_overlap_m": _r(z_overlap, 2)} if z_overlap is not None else {})})
    found.sort(key=lambda row: -row["share"])
    return found[:MAX_OVERLAPS]


def dxf_summary(adapter: Adapter, item: Item, linework: DxfLinework | None) -> dict[str, Any]:
    """How the item looks in the DXF: entities and layers near it, the share of its outline the DXF linework follows
    (within the domain tolerance) and the texts on / at it."""
    if linework is None:
        return {"available": False}
    polygon = item.polygon()
    x0, y0, x1, y1 = item.bounds
    pad = 0.3 if adapter.kind == "indoor" else 1.5
    segments, layers, texts = linework.crop(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    result: dict[str, Any] = {"available": True, "segments_near": int(len(segments))}
    if len(layers):
        names, counts = np.unique(layers, return_counts=True)
        order = np.argsort(-counts)[:6]
        result["layers"] = {linework.layer_names[int(names[i])]: int(counts[i]) for i in order}
    ring = np.vstack([np.asarray(item.ring, float), np.asarray(item.ring, float)[:1]])
    samples = []
    for a, b in zip(ring[:-1], ring[1:]):
        steps = max(1, int(np.linalg.norm(b - a) / max(adapter.line_tolerance_m, 0.02)))
        for t in np.linspace(0.0, 1.0, steps, endpoint=False):
            samples.append(a + (b - a) * t)
    if samples and len(segments):
        distance = point_segment_distance(np.asarray(samples), segments)
        result["outline_match"] = _r(float((distance <= adapter.line_tolerance_m).mean()), 2)
    elif samples:
        result["outline_match"] = 0.0
    if texts:
        import shapely

        reach = polygon.buffer(0.4 if adapter.kind == "indoor" else 2.0)
        near = [t for t in texts if shapely.contains_xy(reach, t[0], t[1])]
        result["texts"] = [t[2] for t in near[:4]]
    return result


def lines_near(adapter: Adapter, item: Item | None, *, box: tuple[float, float, float, float] | None = None,
               radius: float | None = None, z_band: tuple[float, float] | None = None,
               limit: int = MAX_LINES) -> dict[str, Any]:
    """The 3D lines near the item (or in a box): length, orientation (horizontal / vertical / sloped), height, the angle
    to the item's axis, for horizontal lines parallel to a wall the offset from its faces, support (views) and the
    classes beside the line."""
    lines = adapter.lines()
    if not lines:
        return {"available": False}
    ends = np.asarray(lines["endpoints"], float)
    radius = adapter.near_m if radius is None else float(radius)
    if item is not None:
        x0, y0, x1, y1 = item.bounds
        z_band = z_band or ((item.z[0] - 0.3, item.z[1] + 0.3) if item.z is not None else None)
    elif box is not None:
        x0, y0, x1, y1 = box
    else:
        return {"available": True, "count": 0, "lines": []}
    lo, hi = ends[:, :, :2].min(axis=1), ends[:, :, :2].max(axis=1)
    keep = (hi[:, 0] >= x0 - radius) & (lo[:, 0] <= x1 + radius) & (hi[:, 1] >= y0 - radius) & (lo[:, 1] <= y1 + radius)
    vectors = ends[:, 1] - ends[:, 0]
    length = np.linalg.norm(vectors, axis=1)
    keep &= length >= LINE_MIN_LENGTH_M
    if z_band is not None:
        zl, zh = ends[:, :, 2].min(axis=1), ends[:, :, 2].max(axis=1)
        keep &= (zh >= z_band[0]) & (zl <= z_band[1])
    index = np.flatnonzero(keep)
    result: dict[str, Any] = {"available": True}
    if item is not None and len(index):
        import shapely

        polygon = item.polygon()
        geoms = shapely.linestrings(ends[index][:, :, :2])
        distance = shapely.distance(polygon.boundary, geoms)
        inside = shapely.intersects(polygon, geoms)
        index = index[(distance <= radius) | inside]
    main = item.main_axis if item is not None else None
    rows = []
    names = lines.get("names") or (lambda code: f"class {code}")
    for i in index[np.argsort(-length[index])][: max(limit * 3, limit)]:
        a, b = ends[i]
        v = vectors[i] / max(length[i], 1e-9)
        horizontal_len = math.hypot(v[0], v[1])
        orientation = "vertical" if abs(v[2]) > 0.9 else "horizontal" if abs(v[2]) < 0.2 else "sloped"
        row: dict[str, Any] = {"length_m": _r(length[i], 2), "orientation": orientation,
                               "z_m": [_r(adapter.out_z(min(a[2], b[2])), 2), _r(adapter.out_z(max(a[2], b[2])), 2)],
                               "from": adapter.out_xy(a[:2]), "to": adapter.out_xy(b[:2]), "views": int(lines["n_views"][i])}
        if main is not None and orientation != "vertical" and horizontal_len > 1e-6:
            p0, u, _l = main
            d2 = v[:2] / horizontal_len
            angle = math.degrees(math.acos(min(1.0, abs(float(d2 @ u)))))
            row["angle_to_axis_deg"] = _r(angle, 1)
            if angle <= 8.0 and item is not None and item.kind in ("wall", "fence", "site_wall", "curb", "opening"):
                n = np.asarray((-u[1], u[0]))
                mid = (a[:2] + b[:2]) / 2.0
                across = float((mid - p0) @ n)
                half = float(item.thickness or 0.0) / 2.0
                row["offset_from_axis_m"] = _r(across, 3)
                if half:
                    row["offset_from_nearer_face_m"] = _r(math.copysign(abs(across) - half, 1.0), 3)
        classes = [names(int(c)) for c in (lines["class_a"][i], lines["class_b"][i]) if int(c) >= 0]
        if classes:
            row["classes"] = classes
        rows.append(row)
        if len(rows) >= limit:
            break
    result["count"] = int(len(index))
    result["lines"] = rows
    if main is not None:
        parallel = [row for row in rows if row.get("angle_to_axis_deg", 99.0) <= 8.0]
        result["parallel"] = len(parallel)
        result["vertical"] = sum(1 for row in rows if row["orientation"] == "vertical")
    return result


__all__ = ["dominant_angle", "dxf_summary", "lines_near", "overlaps", "shape_of"]
