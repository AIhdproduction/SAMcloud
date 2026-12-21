# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Outdoor geometry checks (closed roofs, consistent parapets, straight facades, sharp corners, windows in the
wall plane, terrain at buildings and under vegetation, no proxies on roofs, no duplicate faces).

All checks work on the site ``Scene`` (the elements the IFC and the DXF are written from), read-only, fast and generic
(any roof type, drone or terrestrial capture).  The classified working cloud is only used where it decides between a
modelling error and a real opening (``roof_holes``).  Registered in :mod:`samcloud.assistant.quality.outdoor` like the
other outdoor checks; the rule lines are in :mod:`samcloud.assistant.quality.specs`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import Skip, id_list, ratio_score, result
from samcloud.assistant.quality.model import Check

# roof holes: openings narrower than 2 x ROOF_HOLE_CLOSE_M in the outline (notches, slots between parts) and interior holes
ROOF_HOLE_CLOSE_M = 1.5
ROOF_HOLE_MIN_M2 = 0.5
ROOF_HOLE_ZERO_SHARE = 0.10        # a missing roof share of 10 % of the footprint scores 0
ROOF_HOLE_POINTS_PER_M2 = 4.0      # with the cloud: a hole counts when roof-high points cover it this densely
# parapets
PARAPET_MIN_EDGE_M = 2.0
PARAPET_RAISE_M = 0.15
FLAT_SLOPE_DEG = 5.0
# facades / corners (the same rules as samcloud.buildings.outline_clean)
KINK_ANGLE_DEG = 12.0              # neighbouring facade segments turning less than this ...
KINK_OFFSET_M = 0.3                # ... with their shared vertex this close to the chord are one bent facade
KINK_MIN_EDGE_M = 0.5
# windows
WINDOW_FRONT_M = 0.02              # a frame centre more than this in front of the facade surface sticks out
WINDOW_BEHIND_M = 0.15             # ... more than this behind it is hidden behind the facade (the opening misses it)
# terrain
TERRAIN_INSIDE_M2 = 0.25           # terrain area inside a footprint above this is an error
WALL_BAND_M = 0.5
SPIKE_M = 0.30                     # terrain in the wall band this far above the ground around: a spike up the wall
TERRAIN_ZERO_SHARE = 0.05
VEG_RAISE_M = 0.15                 # terrain inside a shrub / crown footprint this far above the ground around
# proxies / duplicates
PROXY_ROOF_M = 1.5
COPLANAR_Z_M = 0.05
COPLANAR_OFFSET_M = 0.03
COPLANAR_DEG = 2.0
DUPLICATE_MIN_M2 = 0.2


def _kind(element: Any) -> str:
    kind = getattr(element, "kind", "")
    return str(getattr(kind, "value", kind))


def _mesh(element: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    params = getattr(element, "params", None)
    vertices, triangles = getattr(params, "vertices", None), getattr(params, "triangles", None)
    if not vertices or not triangles:
        return None
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    t = np.asarray(triangles, dtype=int).reshape(-1, 3)
    roles = np.asarray(getattr(params, "face_roles", None) or [1] * len(t))
    if len(roles) != len(t):
        roles = np.ones(len(t), dtype=int)
    return v, t, roles


def _extra(element: Any, key: str, default: Any = None) -> Any:
    params = getattr(element, "params", None)
    value = getattr(params, key, None)
    if value is None:
        value = (getattr(params, "model_extra", None) or {}).get(key)
    return default if value is None else value


def _footprint(ctx: Any, building: Any) -> Any:
    from samcloud.assistant.quality.common import largest_polygon

    return largest_polygon(ctx.building_footprints.get(building.id))


def _ring(polygon: Any) -> np.ndarray:
    from samcloud.buildings.outline_clean import drop_collinear, ring_xy

    return drop_collinear(ring_xy(polygon), 0.5, 0.02)


def _roof_projection(vertices: np.ndarray, triangles: np.ndarray, roles: np.ndarray) -> Any:
    from samcloud.assistant.quality.outdoor import _triangles_union

    roof = triangles[roles == 2]
    if not len(roof):
        return None
    normals = np.cross(vertices[roof[:, 1]] - vertices[roof[:, 0]], vertices[roof[:, 2]] - vertices[roof[:, 0]])
    up = roof[normals[:, 2] > 1e-9]
    return _triangles_union(vertices, up if len(up) else roof)


def _ground_z(vertices: np.ndarray, triangles: np.ndarray, roles: np.ndarray) -> float:
    ground = triangles[roles == 0]
    return float(np.median(vertices[np.unique(ground)][:, 2])) if len(ground) else float(vertices[:, 2].min())


def _roof_fills(building: Any) -> list[Any]:
    from shapely.geometry import Polygon

    out = []
    for fill in _extra(building, "roof_fills", []) or []:
        ring = np.asarray(fill.get("outline") or [], dtype=float)
        if len(ring) >= 3:
            polygon = Polygon(ring[:, :2])
            if polygon.is_valid and polygon.area > 0:
                out.append(polygon)
    return out


def _custom_parts(element: Any) -> list[tuple[Any, float, float]]:
    """(plan polygon, bottom z, top z) of every part of a custom / furniture element."""
    from shapely.geometry import Polygon

    out = []
    parts = _extra(element, "parts", []) or []
    if not parts and _extra(element, "footprint") is not None:
        parts = [{"footprint": _extra(element, "footprint"), "z_bottom": _extra(element, "z_bottom", 0.0), "z_top": _extra(element, "z_top", 0.0)}]
    for part in parts:
        if not isinstance(part, dict):
            continue
        ring = np.asarray(part.get("footprint") or [], dtype=float)
        if len(ring) < 3:
            continue
        polygon = Polygon(ring[:, :2])
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty:
            continue
        out.append((polygon, float(part.get("z_bottom", 0.0)), float(part.get("z_top", 0.0))))
    return out


def _custom_category(element: Any) -> str:
    custom = _extra(element, "custom", {}) or {}
    return str(custom.get("category") or "") if isinstance(custom, dict) else ""


def _buildings(ctx: Any) -> list[tuple[Any, Any, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    out = []
    for building in ctx.of("building"):
        mesh = _mesh(building)
        footprint = _footprint(ctx, building)
        if mesh is None or footprint is None or footprint.area < 2.0:
            continue
        out.append((building, footprint, mesh))
    if not out:
        raise Skip("the scene has no buildings")
    return out


# ---------------------------------------------------------------------------------------------------------- roof holes

def roof_hole_pieces(footprint: Any, roof: Any, fills: list[Any] = ()) -> list[Any]:
    """Pieces of missing roof of one building: notches / slots / interior holes of the outline (closing with
    ``ROOF_HOLE_CLOSE_M``) and footprint parts without a roof face above them; closed by ``fills`` (close_roof)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    closed = footprint.buffer(ROOF_HOLE_CLOSE_M, join_style=2).buffer(-ROOF_HOLE_CLOSE_M, join_style=2)
    missing = [closed.difference(footprint)] + [Polygon(ring) for ring in footprint.interiors]
    if roof is not None and not roof.is_empty:
        missing.append(footprint.difference(roof.buffer(0.02, join_style=2)))
    covered = unary_union(list(fills)) if fills else None
    union = unary_union([item for item in missing if item is not None and not item.is_empty])
    if covered is not None and not union.is_empty:
        union = union.difference(covered.buffer(0.05, join_style=2))
    pieces = [part for part in getattr(union, "geoms", [union]) if isinstance(part, Polygon) and part.area >= ROOF_HOLE_MIN_M2]
    # thin slivers along the outline are no holes (width < 0.3 m)
    return [part for part in pieces if 2.0 * part.area / max(part.length, 1e-9) >= 0.15]


def _green_roof_config(ctx: Any = None) -> dict:
    """``buildings.green_roof`` (green roofs count as roof): the context's own settings, else ``drone_outdoor.yaml``."""
    from samcloud.buildings.green_roof import green_roof_settings

    own = getattr(ctx, "green_roof_settings", None)
    if own is not None:
        return green_roof_settings(own)
    try:
        from samcloud.drone.contracts import load_drone_config

        return green_roof_settings((load_drone_config().get("buildings") or {}).get("green_roof"))
    except Exception:  # noqa: BLE001 - the built-in defaults
        return green_roof_settings(None)


def _roof_high_points(cloud: Any, region: Any, ground: float, green: dict | None, margin: float = 3.0) -> np.ndarray:
    """Roof points (ROOF_CODES) inside ``region`` plus - when ``green`` (settings) is enabled - the planted green-roof points
    (low / medium vegetation, shrub on the roof, flat, at the height of the roof next to them); xyz (N, 3)."""
    import shapely

    from samcloud.assistant.quality.outdoor_fit import ROOF_CODES, _points

    x0, y0, x1, y1 = region.bounds
    if not green or not green.get("enabled"):
        xyz, _cls = _points(cloud, x0, x1, y0, y1, ROOF_CODES)
        return xyz[shapely.contains_xy(region, xyz[:, 0], xyz[:, 1])] if len(xyz) else xyz
    from samcloud.buildings.green_roof import green_roof_points

    xyz, cls = _points(cloud, x0 - margin, x1 + margin, y0 - margin, y1 + margin)
    if not len(xyz):
        return xyz
    roof = np.isin(cls, ROOF_CODES)
    keep = roof | green_roof_points(xyz, cls, region, ground, green, roof_xyz=xyz[roof])
    xyz = xyz[keep]
    return xyz[shapely.contains_xy(region, xyz[:, 0], xyz[:, 1])] if len(xyz) else xyz


def measured_roof_gaps(cloud: Any, footprint: Any, rows: list, ground: float, cell: float = 0.5, green: dict | None = None) -> list[Any]:
    """Regions next to ``footprint`` (inside its convex hull, outside every building) densely covered by roof-high roof
    points: a roof part the model left out (e.g. between two buildings of one split roof)."""
    import shapely
    from shapely.geometry import box as _box

    from samcloud.assistant.quality.outdoor_fit import ROOF_CODES, _points

    others = shapely.union_all([row[1] for row in rows])
    region = footprint.convex_hull.difference(others)
    if region.is_empty or region.area < ROOF_HOLE_MIN_M2:
        return []
    x0, y0, x1, y1 = region.bounds
    xyz = _roof_high_points(cloud, region, ground, green)
    if not len(xyz):
        return []
    xyz = xyz[xyz[:, 2] >= ground + PROXY_ROOF_M]
    if not len(xyz):
        return []
    keys, counts = np.unique(np.floor((xyz[:, :2] - (x0, y0)) / cell).astype(int), axis=0, return_counts=True)
    keys = keys[counts >= 3]
    if not len(keys):
        return []
    cells = shapely.union_all([_box(x0 + i * cell, y0 + j * cell, x0 + (i + 1) * cell, y0 + (j + 1) * cell) for i, j in keys])
    cells = cells.buffer(cell * 0.6, join_style=2).buffer(-cell * 0.6, join_style=2).intersection(region)
    parts = [part for part in getattr(cells, "geoms", [cells]) if part.geom_type == "Polygon" and part.area >= 1.0
             and part.distance(footprint) <= cell]
    return parts


def building_groups(rows: list) -> list[tuple[Any, list]]:
    """Buildings whose footprints touch (gap < 1 m) as groups: ``[(union footprint, [rows])]`` - a roof split into two
    buildings has its hole *between* them."""
    from shapely.ops import unary_union

    groups: list[tuple[Any, list]] = []
    for row in rows:
        footprint = row[1]
        merged = [g for g in groups if g[0].distance(footprint) < 1.0]
        rest = [g for g in groups if g not in merged]
        members = [row] + [m for g in merged for m in g[1]]
        groups = rest + [(unary_union([footprint] + [g[0] for g in merged]), members)]
    return groups


def check_roof_holes(ctx: Any) -> Check:
    import shapely

    cloud = getattr(ctx, "cloud", None) if getattr(ctx, "project", None) is not None else None
    findings, ids = [], []
    total = missing_total = 0.0
    stats: dict[str, Any] = {}
    rows = _buildings(ctx)
    jobs = []
    for union, members in building_groups(rows):
        fills = [fill for building, _f, _m in members for fill in _roof_fills(building)]
        if len(members) == 1:
            building, footprint, (v, t, roles) = members[0]
            jobs.append((building, footprint, roof_hole_pieces(footprint, _roof_projection(v, t, roles), fills), _ground_z(v, t, roles)))
            continue
        from samcloud.assistant.quality.common import largest_polygon

        joined = largest_polygon(union)
        roofs = [r for r in (_roof_projection(*m[2]) for m in members) if r is not None]
        roof = shapely.union_all(roofs) if roofs else None
        pieces = roof_hole_pieces(joined, roof, fills) if joined is not None else []
        for building, footprint, mesh in members:
            mine = [piece for piece in pieces if piece.distance(footprint) < 0.5]
            jobs.append((building, footprint, mine, _ground_z(*mesh)))
            pieces = [piece for piece in pieces if piece not in mine]
    if cloud is not None:  # measured roof next to an outline (wider than the closing): cells with roof-high points
        green = _green_roof_config(ctx)  # green roofs count as roof
        jobs = [(b, f, pieces + measured_roof_gaps(cloud, f, rows, ground, green=green), ground) for b, f, pieces, ground in jobs]
    for building, footprint, pieces, ground in jobs:
        counted = []
        for piece in pieces:
            if cloud is not None:
                xyz = _roof_high_points(cloud, piece, ground, green)
                if len(xyz):
                    xyz = xyz[xyz[:, 2] >= ground + PROXY_ROOF_M]
                if len(xyz) < ROOF_HOLE_POINTS_PER_M2 * piece.area * 0.25:  # a real opening (courtyard, light well)
                    continue
            counted.append(piece)
        area = float(sum(piece.area for piece in counted))
        total += float(footprint.area)
        missing_total += area
        stats[building.id] = {"holes": len(counted), "area_m2": round(area, 2), "footprint_m2": round(float(footprint.area), 1)}
        if counted:
            ids.append(building.id)
            findings.append(f"{building.id}: {len(counted)} roof hole(s) / notch(es), {area:.1f} m2 without roof inside the outline")
    share = missing_total / total if total > 0 else 0.0
    score = 1.0 if missing_total <= 0 else max(0.0, 1.0 - share / ROOF_HOLE_ZERO_SHARE)
    details = "every roof is closed inside its outline" if not findings else "; ".join(findings[:6]) + \
        " -- close the roof (close_roof: the hole joins the neighbouring roof face), never with proxies"
    return result("outdoor.roof_holes", score, not findings, details, ids,
                  metrics={"missing_m2": round(missing_total, 2), "share": round(share, 4), "buildings": stats})


# ---------------------------------------------------------------------------------------------------------- parapets

def _roof_sampler(v: np.ndarray, t: np.ndarray, roles: np.ndarray):
    """Highest upward roof surface at plan points (NaN outside)."""
    import shapely

    roof = t[roles == 2]
    normals = np.cross(v[roof[:, 1]] - v[roof[:, 0]], v[roof[:, 2]] - v[roof[:, 0]]) if len(roof) else np.zeros((0, 3))
    roof = roof[normals[:, 2] > 1e-9] if len(roof) else roof
    if not len(roof):
        return lambda xy: np.full(len(xy), np.nan)
    tri = v[roof]
    polygons = shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1))
    tree = shapely.STRtree(polygons)

    def sample(xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.full(len(xy), np.nan)
        pidx, tidx = tree.query(shapely.points(xy), predicate="intersects")
        for p, k in zip(pidx, tidx, strict=True):
            a, b, c = tri[k]
            det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(det) < 1e-12:
                continue
            w1 = ((b[1] - c[1]) * (xy[p, 0] - c[0]) + (c[0] - b[0]) * (xy[p, 1] - c[1])) / det
            w2 = ((c[1] - a[1]) * (xy[p, 0] - c[0]) + (a[0] - c[0]) * (xy[p, 1] - c[1])) / det
            z = w1 * a[2] + w2 * b[2] + (1 - w1 - w2) * c[2]
            out[p] = z if not np.isfinite(out[p]) else max(out[p], z)
        return out

    return sample


def _flat_roof(v: np.ndarray, t: np.ndarray, roles: np.ndarray) -> bool:
    roof = t[roles == 2]
    if not len(roof):
        return False
    normals = np.cross(v[roof[:, 1]] - v[roof[:, 0]], v[roof[:, 2]] - v[roof[:, 0]])
    area = np.linalg.norm(normals, axis=1)
    up = normals[:, 2] > 1e-9
    if not up.any():
        return False
    slope = np.degrees(np.arccos(np.clip(normals[up, 2] / np.maximum(area[up], 1e-12), -1.0, 1.0)))
    return float(np.sum(area[up][slope < FLAT_SLOPE_DEG])) >= 0.6 * float(np.sum(area[up]))


def _parapet_walls(ctx: Any, building_id: str) -> list[Any]:
    return [w for w in ctx.of("wall") if str(getattr(w, "building_id", "")) == str(building_id) and (w.evidence or {}).get("parapet")]


def edge_parapets(footprint: Any, mesh: tuple, walls: list[Any]) -> list[dict]:
    """One row per long flat-roof edge of a building: ``{"edge", "length", "parapet": bool, "start", "end"}``.  A parapet
    is an own parapet element along the edge or a raised roof band (the roof just inside the edge is
    ``PARAPET_RAISE_M`` higher than 1.2 m further in)."""
    v, t, roles = mesh
    ring = _ring(footprint)
    sample = _roof_sampler(v, t, roles)
    rows = []
    count = len(ring)
    for i in range(count):
        a, b = ring[i], ring[(i + 1) % count]
        length = float(np.linalg.norm(b - a))
        if length < PARAPET_MIN_EDGE_M:
            continue
        u = (b - a) / length
        inward = np.array((-u[1], u[0]))
        has = False
        for wall in walls:
            s, e = np.asarray(wall.params.start, float)[:2], np.asarray(wall.params.end, float)[:2]
            w = e - s
            wl = float(np.linalg.norm(w))
            if wl < 1e-6 or abs(float(w @ u)) / wl < math.cos(math.radians(10.0)):
                continue
            if max(abs(float((s - a) @ inward)), abs(float((e - a) @ inward))) > 0.6:
                continue
            lo, hi = sorted((float((s - a) @ u), float((e - a) @ u)))
            if min(hi, length) - max(lo, 0.0) >= 0.5 * length:
                has = True
                break
        if not has:
            ts = np.linspace(0.2, 0.8, 7) * length
            near = sample(a + np.outer(ts, u) + inward * 0.15)
            far = sample(a + np.outer(ts, u) + inward * 1.2)
            delta = near - far
            delta = delta[np.isfinite(delta)]
            has = bool(len(delta) >= 3 and float(np.median(delta)) >= PARAPET_RAISE_M)
        rows.append({"edge": i, "length": length, "parapet": has, "start": a.tolist(), "end": b.tolist()})
    return rows


def _counter_evidence(building: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    rows = (building.evidence or {}).get("parapet_counter_evidence") or []
    out = []
    for row in rows:
        try:
            out.append((np.asarray(row[0], float)[:2], np.asarray(row[1], float)[:2]))
        except (TypeError, ValueError, IndexError):
            continue
    return out


def _on_segments(a: np.ndarray, b: np.ndarray, segments: list[tuple[np.ndarray, np.ndarray]]) -> bool:
    from shapely.geometry import LineString

    edge = LineString([a, b])
    for s, e in segments:
        if LineString([s, e]).buffer(0.6).intersection(edge).length >= 0.5 * edge.length:
            return True
    return False


def check_parapet_consistent(ctx: Any) -> Check:
    findings, ids = [], []
    flat_total = bad_total = 0.0
    stats: dict[str, Any] = {}
    buildings = _buildings(ctx)
    for building, footprint, mesh in buildings:
        if not _flat_roof(*mesh):
            continue
        rows = edge_parapets(footprint, mesh, _parapet_walls(ctx, building.id))
        if not rows:
            continue
        with_parapet = [row for row in rows if row["parapet"]]
        length = sum(row["length"] for row in rows)
        flat_total += length
        counter = _counter_evidence(building)
        flush = [row for row in rows if not row["parapet"] and _on_segments(np.asarray(row["start"]), np.asarray(row["end"]), counter)]
        missing = [row for row in rows if not row["parapet"] and row not in flush]
        # the same rule as the pipeline (samcloud.buildings.eaves.harmonize_parapets): edges without evidence must follow
        # the majority of the evidenced edges; parapets only where measured are consistent when most measured edges are flush
        parapet_m = sum(row["length"] for row in with_parapet)
        flush_m = sum(row["length"] for row in flush)
        bad = sum(row["length"] for row in missing) if with_parapet and parapet_m >= flush_m else 0.0
        stats[building.id] = {"edges": len(rows), "parapet_edges": len(with_parapet), "flush_edges": len(flush),
                              "missing_edges": len(missing) if bad else 0, "missing_m": round(bad, 2)}
        if with_parapet and bad > 0:
            bad_total += bad
            ids.append(building.id)
            findings.append(f"{building.id}: parapet on {len(with_parapet)} of {len(rows)} edges, {len(missing)} edge(s) "
                            f"({bad:.1f} m) without parapet and without counter-evidence")
    if flat_total <= 0:
        raise Skip("no flat roof edges")
    details = "parapets are consistent on every flat roof" if not findings else "; ".join(findings[:6]) + \
        " -- set_parapet on the missing edges (or remove the one-sided parapet)"
    return result("outdoor.parapet_consistent", ratio_score(bad_total, flat_total), not findings, details, ids,
                  metrics={"flat_edge_m": round(flat_total, 1), "inconsistent_m": round(bad_total, 1), "buildings": stats})


# ---------------------------------------------------------------------------------------------------------- facades / corners

def facade_kinks(ring: np.ndarray, arcs: list[dict] | None = None) -> list[int]:
    from samcloud.buildings.outline_clean import find_kinks, point_on_arcs

    kinks = find_kinks(ring, angle_deg=KINK_ANGLE_DEG, offset_m=KINK_OFFSET_M, min_turn_deg=0.5, min_edge_m=KINK_MIN_EDGE_M)
    return [k for k in kinks if not point_on_arcs(ring[k], arcs or [])]


def irregular_corners(ring: np.ndarray, arcs: list[dict] | None = None) -> list[dict]:
    from samcloud.buildings.outline_clean import chain_points, find_corner_chains, point_on_arcs

    out = []
    for chain in find_corner_chains(ring):
        points = chain_points(ring, chain)
        if arcs and all(point_on_arcs(p, arcs) for p in points):
            continue  # a clean, evidenced arc
        out.append({**chain, "at": points.mean(axis=0).round(2).tolist()})
    return out


def check_facade_straight(ctx: Any) -> Check:
    findings, ids = [], []
    vertices_total = bad = 0
    stats = {}
    for building, footprint, _mesh_ in _buildings(ctx):
        ring = _ring(footprint)
        kinks = facade_kinks(ring, _extra(building, "outline_arcs", []))
        vertices_total += len(ring)
        bad += len(kinks)
        stats[building.id] = {"vertices": len(ring), "kinks": len(kinks)}
        if kinks:
            ids.append(building.id)
            where = ", ".join(f"({ring[k][0]:.1f}, {ring[k][1]:.1f})" for k in kinks[:3])
            findings.append(f"{building.id}: {len(kinks)} kink(s) in a facade (< {KINK_ANGLE_DEG:.0f} deg) at {where}")
    details = "every facade is straight" if not findings else "; ".join(findings[:6]) + " -- one straight wall per facade"
    return result("outdoor.facade_straight", ratio_score(bad, max(1, vertices_total) * 0.25), not findings, details, ids,
                  metrics={"vertices": vertices_total, "kinks": bad, "buildings": stats})


def check_corners_sharp(ctx: Any) -> Check:
    from samcloud.buildings.outline_clean import turn_angles

    findings, ids = [], []
    corners_total = bad = 0
    stats = {}
    for building, footprint, _mesh_ in _buildings(ctx):
        ring = _ring(footprint)
        chains = irregular_corners(ring, _extra(building, "outline_arcs", []))
        corners = int(np.sum(np.abs(turn_angles(ring)) >= 25.0)) if len(ring) >= 3 else 0
        corners_total += max(corners, len(chains))
        bad += len(chains)
        stats[building.id] = {"corners": corners, "irregular": len(chains)}
        if chains:
            ids.append(building.id)
            where = ", ".join(f"({c['at'][0]:.1f}, {c['at'][1]:.1f}) {c['kind']}" for c in chains[:3])
            findings.append(f"{building.id}: {len(chains)} rounded / bevelled corner(s) of short segments at {where}")
    details = "every corner is sharp or a clean arc" if not findings else "; ".join(findings[:6]) + \
        " -- sharp corner at the intersection of the facades, or set_corner arc only with photo / SAM evidence"
    return result("outdoor.corners_sharp", ratio_score(bad, max(1, corners_total)), not findings, details, ids,
                  metrics={"corners": corners_total, "irregular": bad, "buildings": stats})


# ---------------------------------------------------------------------------------------------------------- windows

def window_depths(ctx: Any) -> list[dict]:
    """Frame-centre depth behind the visible facade surface of every facade window (positive = behind)."""
    from samcloud.outdoor_model.buildings import facade_window_records

    elements = list(ctx.scene.elements.values())
    buildings = {b.id: (b, _mesh(b), _footprint(ctx, b)) for b in ctx.of("building")}
    hosts = {e.id: e for e in elements if _kind(e) == "wall"}
    rows = []
    for record in facade_window_records(elements):
        building = buildings.get(record["building_id"])
        if building is None or building[1] is None or building[2] is None:
            continue
        _b, (v, t, roles), footprint = building
        p0, p1 = np.asarray(record["p0"], float)[:2], np.asarray(record["p1"], float)[:2]
        mid = (p0 + p1) / 2.0
        zmid = (float(record["sill_z"]) + float(record["head_z"])) / 2.0
        u = p1 - p0
        if float(np.linalg.norm(u)) < 1e-6:
            host = hosts.get(record["host_id"])
            u = np.asarray(host.params.end, float)[:2] - np.asarray(host.params.start, float)[:2]
        u = u / max(float(np.linalg.norm(u)), 1e-12)
        normal = np.array((-u[1], u[0]))
        from shapely.geometry import Point

        if footprint.covers(Point(*(mid + normal * 0.5))) and not footprint.covers(Point(*(mid - normal * 0.5))):
            normal = -normal  # outward
        walls = t[roles == 1]
        tri = v[walls]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nl = np.linalg.norm(n[:, :2], axis=1)
        ok = nl > 1e-9
        tri, n, nl = tri[ok], n[ok], nl[ok]
        nxy = n[:, :2] / nl[:, None]
        parallel = np.abs(nxy @ u) < math.sin(math.radians(10.0))
        zlo, zhi = tri[:, :, 2].min(axis=1), tri[:, :, 2].max(axis=1)
        spans = (zlo <= zmid + 0.05) & (zhi >= zmid - 0.05)
        along = np.einsum("ijk,k->ij", tri[:, :, :2] - mid, u)
        covers = (along.min(axis=1) <= 0.3) & (along.max(axis=1) >= -0.3)
        chosen = parallel & spans & covers
        if not chosen.any():
            rows.append({**record, "depth_m": None})
            continue
        # the LoD2 shells are oriented outward: along each wall triangle's own normal, a positive distance means the
        # facade surface lies outside the frame (the frame is behind it); no footprint guess (step walls above a lower
        # roof have building on both sides in plan)
        signed = np.einsum("ij,ij->i", tri[chosen, 0, :2] - mid, nxy[chosen])
        best = int(np.argmin(np.abs(signed)))
        rows.append({**record, "depth_m": float(signed[best])})
    return rows


def check_windows_in_wall(ctx: Any) -> Check:
    rows = window_depths(ctx)
    measured = [row for row in rows if row["depth_m"] is not None]
    if not measured:
        raise Skip("no facade windows with a facade surface")
    behind = [row for row in measured if row["depth_m"] > WINDOW_BEHIND_M]
    front = [row for row in measured if row["depth_m"] < -WINDOW_FRONT_M]
    bad = behind + front
    ids = [row["window_id"] for row in bad]
    parts = []
    if behind:
        parts.append(f"{len(behind)} window(s) behind the facade (frame up to {max(r['depth_m'] for r in behind) * 100:.0f} cm deep: "
                     f"the opening does not cut the facade) {id_list(ids[:len(behind)], 4)}")
    if front:
        parts.append(f"{len(front)} window(s) in front of the facade (up to {-min(r['depth_m'] for r in front) * 100:.0f} cm)")
    details = (f"all {len(measured)} windows sit in the facade plane (frame 0-{WINDOW_BEHIND_M * 100:.0f} cm behind it)" if not bad
               else "; ".join(parts) + " -- the window plane is the visible facade surface (small reveal only)")
    depths = [row["depth_m"] for row in measured]
    return result("outdoor.windows_in_wall", ratio_score(len(bad), len(measured)), not bad, details, ids,
                  metrics={"windows": len(measured), "behind": len(behind), "front": len(front),
                           "median_depth_m": round(float(np.median(depths)), 3), "max_depth_m": round(float(np.max(depths)), 3)})


# ---------------------------------------------------------------------------------------------------------- terrain

def _terrain_mesh(ctx: Any) -> tuple[np.ndarray, np.ndarray] | None:
    meshes = [_mesh(t) for t in ctx.of("terrain")]
    meshes = [m for m in meshes if m is not None]
    if not meshes:
        return None
    vertices, triangles, offset = [], [], 0
    for v, t, _r in meshes:
        vertices.append(v)
        triangles.append(t + offset)
        offset += len(v)
    return np.vstack(vertices), np.vstack(triangles)


def terrain_at_buildings(ctx: Any) -> dict[str, dict]:
    """Per building: terrain area inside the wall-foot footprint and terrain spikes in the wall band."""
    import shapely

    from samcloud.outdoor_model.terrain import wall_footprints

    mesh = _terrain_mesh(ctx)
    if mesh is None:
        raise Skip("the scene has no terrain")
    v, t = mesh
    tri = v[t]
    polygons = shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1))
    tree = shapely.STRtree(polygons)
    vtree_xy = v[:, :2]
    out: dict[str, dict] = {}
    for building in ctx.of("building"):
        prints = wall_footprints([building])
        if not prints:
            continue
        footprint = prints[0]
        core = footprint.buffer(-0.05, join_style=2)
        hits = tree.query(core, predicate="intersects") if not core.is_empty else []
        inside = float(sum(polygons[i].intersection(core).area for i in hits))
        band = footprint.buffer(WALL_BAND_M, join_style=2).difference(footprint)
        ring = footprint.buffer(2.0, join_style=2).difference(footprint.buffer(WALL_BAND_M, join_style=2))
        x0, y0, x1, y1 = footprint.buffer(2.0).bounds
        box = np.flatnonzero((vtree_xy[:, 0] >= x0) & (vtree_xy[:, 0] <= x1) & (vtree_xy[:, 1] >= y0) & (vtree_xy[:, 1] <= y1))
        spikes = 0
        band_vertices = 0
        if len(box):
            in_band = box[shapely.contains_xy(band, v[box, 0], v[box, 1])]
            in_ring = box[shapely.contains_xy(ring, v[box, 0], v[box, 1])]
            band_vertices = len(in_band)
            if len(in_band) and len(in_ring) >= 3:
                # local ground next to each wall-band vertex: the ring vertices within 2.5 m (slopes and terraces allowed);
                # a spike stands SPIKE_M above even the highest of them (p90)
                from scipy.spatial import cKDTree

                tree_ring = cKDTree(v[in_ring, :2])
                for index, neighbours in zip(in_band, tree_ring.query_ball_point(v[in_band, :2], 2.5), strict=True):
                    if len(neighbours) < 3:
                        continue
                    reference = float(np.percentile(v[in_ring][neighbours, 2], 90))
                    spikes += int(v[index, 2] - reference > SPIKE_M)
        out[building.id] = {"inside_m2": round(inside, 3), "spikes": spikes, "band_vertices": band_vertices,
                            "footprint_m2": round(float(footprint.area), 2)}
    return out


def check_terrain_in_building(ctx: Any) -> Check:
    rows = terrain_at_buildings(ctx)
    if not rows:
        raise Skip("no buildings")
    bad_ids = [bid for bid, row in rows.items() if row["inside_m2"] > TERRAIN_INSIDE_M2 or row["spikes"]]
    inside = sum(row["inside_m2"] for row in rows.values())
    footprint = sum(row["footprint_m2"] for row in rows.values())
    spikes = sum(row["spikes"] for row in rows.values())
    band = sum(row["band_vertices"] for row in rows.values())
    area_score = 1.0 if inside <= TERRAIN_INSIDE_M2 * len(rows) else max(0.0, 1.0 - inside / max(footprint * TERRAIN_ZERO_SHARE, 1e-9))
    score = min(area_score, ratio_score(spikes, max(band, 1) * 0.2))
    findings = [f"{bid}: {rows[bid]['inside_m2']:.1f} m2 terrain inside, {rows[bid]['spikes']} spike(s) up the wall" for bid in bad_ids]
    details = "the terrain ends at every wall foot and stays on the ground" if not bad_ids else "; ".join(findings[:6]) + \
        " -- the terrain stops at the footprint, at the ground height of its surroundings"
    return result("outdoor.terrain_in_building", score, not bad_ids, details, bad_ids,
                  metrics={"inside_m2": round(inside, 2), "spikes": spikes, "buildings": rows})


def check_vegetation_in_tin(ctx: Any) -> Check:
    import shapely
    from shapely.geometry import Point, Polygon

    mesh = _terrain_mesh(ctx)
    if mesh is None:
        raise Skip("the scene has no terrain")
    v, _t = mesh
    footprints: list[tuple[str, Any]] = []
    for shrub in ctx.of("shrub"):
        ring = np.asarray(getattr(shrub.params, "outline", None) or [], dtype=float)
        if len(ring) >= 3:
            polygon = Polygon(ring[:, :2])
            if polygon.is_valid and polygon.area >= 0.3:
                footprints.append((shrub.id, polygon))
    for tree in ctx.of("tree"):
        p = tree.params
        xy = getattr(p, "trunk_xy", None)
        diameter = float(getattr(p, "crown_diameter", 0.0) or 0.0)
        if xy is not None and diameter > 0.6:
            footprints.append((tree.id, Point(float(xy[0]), float(xy[1])).buffer(min(diameter / 2.0, 2.0) * 0.6)))
    if not footprints:
        raise Skip("no shrubs or tree crowns")
    bad, stats = [], {}
    for element_id, polygon in footprints:
        x0, y0, x1, y1 = polygon.buffer(1.5).bounds
        box = np.flatnonzero((v[:, 0] >= x0) & (v[:, 0] <= x1) & (v[:, 1] >= y0) & (v[:, 1] <= y1))
        if not len(box):
            continue
        inside = box[shapely.contains_xy(polygon, v[box, 0], v[box, 1])]
        ring = polygon.buffer(1.5).difference(polygon.buffer(0.3))
        around = box[shapely.contains_xy(ring, v[box, 0], v[box, 1])]
        if not len(inside) or len(around) < 3:
            continue
        design = np.column_stack((v[around, 0], v[around, 1], np.ones(len(around))))
        coef, *_ = np.linalg.lstsq(design, v[around, 2], rcond=None)
        spread = float(np.percentile(np.abs(v[around, 2] - design @ coef), 90))
        raise_m = float(np.percentile(v[inside, 2] - np.column_stack((v[inside, 0], v[inside, 1], np.ones(len(inside)))) @ coef, 90))
        stats[element_id] = {"raise_m": round(raise_m, 3), "vertices": int(len(inside))}
        if raise_m > VEG_RAISE_M + spread:
            bad.append(element_id)
    if not stats:
        raise Skip("no terrain inside the vegetation footprints")
    details = "the terrain runs under every shrub and crown at ground height" if not bad else \
        f"{len(bad)} of {len(stats)} shrubs / crowns pull the terrain up: {id_list(bad, 6)} -- the ground under vegetation " \
        "is interpolated from the ground around it"
    return result("outdoor.vegetation_in_tin", ratio_score(len(bad), len(stats)), not bad, details, bad,
                  metrics={"checked": len(stats), "raised": len(bad), "items": stats})


# ---------------------------------------------------------------------------------------------------------- proxies / duplicates

def roof_proxies(ctx: Any) -> list[dict]:
    """Custom elements (proxies) of category building_part that sit on a roof or fill a roof hole of a building."""
    out = []
    buildings = []
    samplers: dict[str, Any] = {}
    for building in ctx.of("building"):
        mesh = _mesh(building)
        footprint = _footprint(ctx, building)
        if mesh is None or footprint is None:
            continue
        closed = footprint.convex_hull  # on the roof, in a notch or in a hole of the outline
        buildings.append((building, footprint, closed, _ground_z(*mesh)))
        samplers[building.id] = _roof_sampler(*mesh)
    # a proxy may fill the gap between two touching buildings (one roof split in two): closures per building group
    groups = building_groups([(b, f, None) for b, f, _c, _g in buildings])
    for union, members in groups:
        if len(members) < 2:
            continue
        closed = union.convex_hull
        lead = next(item for item in buildings if item[0] is members[0][0])
        buildings.append((lead[0], union, closed, min(item[3] for item in buildings if any(item[0] is m[0] for m in members))))
    for element in ctx.of("furniture"):
        if _custom_category(element) != "building_part":
            continue
        for polygon, bottom, top in _custom_parts(element):
            for building, footprint, closed, ground in buildings:
                overlap = float(polygon.intersection(closed.buffer(0.3)).area)
                if overlap < 0.5 * polygon.area:
                    continue
                on_roof = bottom >= ground + PROXY_ROOF_M or top >= ground + 2.0
                in_hole = float(polygon.difference(footprint).area) >= 0.5 * polygon.area
                if on_roof and not in_hole and building.id in samplers:
                    # a superstructure resting on the closed roof (bottom at the roof, a real height) is a building part,
                    # not a roof replacement; a plate on the roof or a body sunk into the building is
                    roof = samplers[building.id](np.asarray(polygon.representative_point().coords)[:, :2])
                    if len(roof) and np.isfinite(roof[0]) and bottom >= float(roof[0]) - 0.2 and top - bottom >= 0.3:
                        on_roof = False
                if on_roof:
                    out.append({"id": element.id, "building": building.id, "overlap_m2": round(overlap, 2), "in_hole": in_hole})
                    break
            else:
                continue
            break
    return out


def check_proxy_on_roof(ctx: Any) -> Check:
    if not ctx.of("building"):
        raise Skip("the scene has no buildings")
    rows = roof_proxies(ctx)
    ids = [row["id"] for row in rows]
    details = "no grey proxy body on or in a roof" if not rows else \
        f"{len(rows)} proxy building part(s) on / in roofs instead of a closed roof: {id_list(ids, 6)} -- use close_roof / " \
        "set_parapet, a roof is never a proxy"
    score = 1.0 if not rows else max(0.0, 1.0 - len(rows) / max(1, len(ctx.of("building"))))
    return result("outdoor.proxy_on_roof", score, not rows, details, ids,
                  metrics={"proxies": len(rows), "in_hole": sum(row["in_hole"] for row in rows)})


def _horizontal_faces(ctx: Any) -> list[tuple[str, Any, float]]:
    """(element id, plan polygon, z) of the horizontal faces: flat roof parts, parapet tops, roof fills, custom tops /
    bottoms."""
    import shapely

    faces: list[tuple[str, Any, float]] = []
    for building in ctx.of("building"):
        mesh = _mesh(building)
        if mesh is None:
            continue
        v, t, roles = mesh
        roof = t[roles == 2]
        if not len(roof):
            continue
        n = np.cross(v[roof[:, 1]] - v[roof[:, 0]], v[roof[:, 2]] - v[roof[:, 0]])
        length = np.linalg.norm(n, axis=1)
        flat = (n[:, 2] > 0) & (n[:, 2] >= length * math.cos(math.radians(FLAT_SLOPE_DEG)))
        if not flat.any():
            continue
        z = v[roof[flat]][:, :, 2].mean(axis=1)
        for level in np.unique(np.round(z / COPLANAR_Z_M)):
            members = roof[flat][np.round(z / COPLANAR_Z_M) == level]
            tri = v[members]
            polygon = shapely.union_all(shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1)), grid_size=1e-4)
            faces.append((building.id, polygon, float(level * COPLANAR_Z_M)))
        for fill in _extra(building, "roof_fills", []) or []:
            ring = np.asarray(fill.get("outline") or [], dtype=float)
            if len(ring) >= 3:
                from shapely.geometry import Polygon

                faces.append((str(fill.get("id") or building.id), Polygon(ring[:, :2]), float(fill.get("top_z", 0.0))))
    for element in ctx.of("furniture"):
        for polygon, bottom, top in _custom_parts(element):
            faces.append((element.id, polygon, top))
            faces.append((element.id, polygon, bottom))
    return faces


def check_coplanar_duplicates(ctx: Any) -> Check:
    faces = _horizontal_faces(ctx)
    if not faces:
        raise Skip("no horizontal faces")
    pairs: dict[tuple[str, str], float] = {}
    for i, (first_id, first, z1) in enumerate(faces):
        for second_id, second, z2 in faces[i + 1:]:
            if first_id == second_id or abs(z1 - z2) > COPLANAR_Z_M:
                continue
            if not first.intersects(second):
                continue
            area = float(first.intersection(second).area)
            if area >= DUPLICATE_MIN_M2:
                key = tuple(sorted((first_id, second_id)))
                pairs[key] = pairs.get(key, 0.0) + area
    roof_area = sum(float(p.area) for element_id, p, _z in faces if element_id.startswith("building-"))
    duplicated = float(sum(pairs.values()))
    ids = sorted({item for pair in pairs for item in pair})
    details = "no coplanar duplicate faces" if not pairs else \
        "faces on top of each other: " + "; ".join(f"{a} + {b} ({area:.1f} m2)" for (a, b), area in list(pairs.items())[:6]) + \
        " -- one face per surface (no proxy on a roof plate, no double facade)"
    score = 1.0 if not pairs else max(0.0, 1.0 - duplicated / max(1.0, 0.02 * roof_area))
    return result("outdoor.coplanar_duplicates", score, not pairs, details, ids,
                  metrics={"pairs": len(pairs), "duplicated_m2": round(duplicated, 2)})


# ---------------------------------------------------------------------------------------------------------- roofs
SLAB_OVERLAP_LIMIT = 1.05          # roof slab area / roof outline area above this: slabs overlap (2.9)
ROOF_ABOVE_LIMIT = 0.05            # more than this share of a roof > 0.3 m above its points fails ...
ROOF_ABOVE_ZERO = 0.25             # ... this share scores 0
PARAPET_EDGE_BAND_M = 0.6          # roof points this close inside a flat roof edge ...
PARAPET_INNER_BAND = (1.2, 2.5)    # ... against the roof points this far in: a raise of PARAPET_RAISE_M = measured parapet


def roof_slab_ratios(ctx: Any) -> dict[str, dict]:
    """``{building id: {"slab_m2", "outline_m2", "ratio"}}``: the summed roof-slab areas (``params.roof_slabs``, one
    IfcSlab ROOF each) against the plan area of the upward roof faces."""
    out = {}
    for building in ctx.of("building"):
        mesh = _mesh(building)
        slabs = _extra(building, "roof_slabs", []) or []
        if mesh is None or not slabs:
            continue
        outline = _roof_projection(*mesh)
        if outline is None or outline.area < 1.0:
            continue
        v, t, roles = mesh
        slab_m2 = 0.0
        for slab in slabs:  # plan area of the slab's upward faces (a pitched slab's true area is larger than its plan)
            faces = [int(i) for i in (slab.get("faces") or []) if 0 <= int(i) < len(t)] if isinstance(slab, dict) else []
            if faces:
                tri = v[t[faces]]
                cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2] / 2.0
                slab_m2 += float(cross[cross > 0].sum())
            elif isinstance(slab, dict):
                slab_m2 += float(slab.get("area_m2") or 0.0)
        out[str(building.id)] = {"slab_m2": round(slab_m2, 1), "outline_m2": round(float(outline.area), 1),
                                 "ratio": round(slab_m2 / float(outline.area), 3)}
    return out


def check_roof_slab_overlap(ctx: Any) -> Check:
    rows = roof_slab_ratios(ctx)
    if not rows:
        raise Skip("no building with roof slabs")
    bad = {key: row for key, row in rows.items() if row["ratio"] > SLAB_OVERLAP_LIMIT}
    total = sum(row["outline_m2"] for row in rows.values())
    excess = sum(row["slab_m2"] - row["outline_m2"] for row in bad.values())
    details = ("roof slabs tile every roof without overlap" if not bad else
               "; ".join(f"{key}: roof slabs {row['slab_m2']:.0f} m2 on a {row['outline_m2']:.0f} m2 roof ({row['ratio']:.2f} x)"
                         for key, row in list(bad.items())[:6]) + " -- rebuild the roof per level (rebuild_building, roof flat_multi)")
    return result("outdoor.roof_slab_overlap", ratio_score(excess, total), not bad, details, list(bad),
                  metrics={"buildings": rows})


def check_roof_above_points(ctx: Any) -> Check:
    from samcloud.assistant.quality.outdoor_fit import ROOF_CODES, _points, cloud_of
    from samcloud.assistant.quality.realism_checks import mesh_fit_metrics, parapet_zone, scene_parapets

    cloud = cloud_of(ctx)
    parapets = scene_parapets(ctx)
    findings, ids, values, weights, stats = [], [], [], [], {}
    for building in ctx.of("building"):
        mesh = _mesh(building)
        if mesh is None:
            continue
        v, t, roles = mesh
        lo, hi = v.min(axis=0) - 1.0, v.max(axis=0) + 1.0
        xyz, classes = _points(cloud, lo[0], hi[0], lo[1], hi[1], ROOF_CODES)
        fit = mesh_fit_metrics(v, t, roles, xyz, classes, exclude=parapet_zone(parapets.get(str(building.id), ())), facade=False)
        share = fit.get("roof_above_share")
        if share is None:
            continue
        area = float(getattr(_roof_projection(v, t, roles), "area", 0.0) or 0.0)
        values.append(1.0 - min(1.0, max(0.0, (share - ROOF_ABOVE_LIMIT) / (ROOF_ABOVE_ZERO - ROOF_ABOVE_LIMIT))))
        weights.append(max(area, 1.0))
        stats[str(building.id)] = {"above_share": share, "rmse_m": fit.get("roof_rmse_m"), "p90_m": fit.get("roof_p90_m")}
        if share > ROOF_ABOVE_LIMIT:
            ids.append(str(building.id))
            findings.append(f"{building.id}: {share * 100:.0f} % of the roof lies more than 0.3 m above its points")
    if not values:
        raise Skip("no roof with enough roof points")
    details = ("every roof lies on its points" if not findings else "; ".join(findings[:6]) +
               " -- lower the roof parts to their points (a lower roof level or step is missing: rebuild_building flat_multi)")
    return result("outdoor.roof_above_points", float(np.average(values, weights=weights)), not findings, details, ids,
                  metrics={"buildings": stats})


def measured_parapet_edges(cloud: Any, footprint: Any, mesh: tuple) -> list[dict]:
    """Flat-roof edges whose points show a parapet: the roof points within ``PARAPET_EDGE_BAND_M`` inside the edge stand
    ``PARAPET_RAISE_M`` above those ``PARAPET_INNER_BAND`` further in (medians of the 90th percentiles per metre)."""
    from samcloud.assistant.quality.outdoor_fit import ROOF_CODES, _points

    v, _t, _roles = mesh
    ring = _ring(footprint)
    x0, y0, x1, y1 = footprint.bounds
    xyz, _classes = _points(cloud, x0 - 1.0, x1 + 1.0, y0 - 1.0, y1 + 1.0, ROOF_CODES)
    rows = []
    if len(xyz) < 50:
        return rows
    count = len(ring)
    for i in range(count):
        a, b = ring[i], ring[(i + 1) % count]
        length = float(np.linalg.norm(b - a))
        if length < PARAPET_MIN_EDGE_M:
            continue
        u = (b - a) / length
        inward = np.array((-u[1], u[0]))
        if not footprint.contains(_point(a + u * length / 2 + inward * 0.3)):
            inward = -inward
        rel = xyz[:, :2] - a
        along, depth = rel @ u, rel @ inward
        on_edge = (along > 0.3) & (along < length - 0.3)
        near = xyz[on_edge & (depth >= -0.1) & (depth <= PARAPET_EDGE_BAND_M), 2]
        far = xyz[on_edge & (depth >= PARAPET_INNER_BAND[0]) & (depth <= PARAPET_INNER_BAND[1]), 2]
        if len(near) < 10 or len(far) < 10:
            continue
        raise_m = float(np.percentile(near, 90) - np.median(far))
        if raise_m >= PARAPET_RAISE_M and raise_m <= 1.5:
            rows.append({"edge": i, "length": length, "raise_m": round(raise_m, 2), "start": a.tolist(), "end": b.tolist()})
    return rows


def _point(xy: np.ndarray) -> Any:
    from shapely.geometry import Point

    return Point(float(xy[0]), float(xy[1]))


def check_parapet_present(ctx: Any) -> Check:
    """Parapets measured in the points (raised roof edge band) have a modelled parapet (own parapet element or a
    raised roof edge): their number and length must not drop below the measured evidence."""
    from samcloud.assistant.quality.outdoor_fit import cloud_of

    cloud = cloud_of(ctx)
    measured_total = missing_total = 0.0
    findings, ids, stats = [], [], {}
    for building, footprint, mesh in _buildings(ctx):
        if not _flat_roof(*mesh):
            continue
        measured = measured_parapet_edges(cloud, footprint, mesh)
        if not measured:
            continue
        walls = _parapet_walls(ctx, building.id)
        modelled = {row["edge"] for row in edge_parapets(footprint, mesh, walls) if row["parapet"]}
        missing = [row for row in measured if row["edge"] not in modelled]
        m_len, miss_len = sum(r["length"] for r in measured), sum(r["length"] for r in missing)
        measured_total += m_len
        missing_total += miss_len
        stats[str(building.id)] = {"measured_edges": len(measured), "measured_m": round(m_len, 1), "parapet_walls": len(walls),
                                   "parapet_wall_m": round(sum(float(np.linalg.norm(np.asarray(w.params.end, float)[:2] - np.asarray(w.params.start, float)[:2]))
                                                               for w in walls), 1),
                                   "missing_edges": len(missing), "missing_m": round(miss_len, 1)}
        if missing:
            ids.append(str(building.id))
            findings.append(f"{building.id}: parapet measured on {len(measured)} edge(s) ({m_len:.0f} m), "
                            f"{len(missing)} without a modelled parapet ({miss_len:.0f} m)")
    if measured_total <= 0:
        raise Skip("no parapet measured in the points")
    details = ("every measured parapet is modelled" if not findings else "; ".join(findings[:6]) +
               " -- set_parapet on those edges (at the measured top, on the corrected roof level)")
    return result("outdoor.parapet_present", ratio_score(missing_total, measured_total), not findings, details, ids,
                  metrics={"measured_m": round(measured_total, 1), "missing_m": round(missing_total, 1), "buildings": stats})


VEG_CODES = (3, 4, 5)        # low / medium vegetation, tree
VEG_FILL_MIN = 0.25          # a vegetation body backed by its points on less than this fails vegetation_shape_fit


def _body_fill(points: np.ndarray, area: Any, z0: float, z1: float) -> float:
    """(share of the area's 0.5 m cells with points) x (share of the 0.25 m layers from z0 to z1 with points)."""
    import shapely

    if area.is_empty or z1 - z0 < 0.1:
        return 0.0
    inside = points[np.asarray(shapely.contains_xy(area, points[:, 0], points[:, 1]), dtype=bool)] if len(points) else points
    inside = inside[(inside[:, 2] >= z0 - 0.1) & (inside[:, 2] <= z1 + 0.1)] if len(inside) else inside
    if not len(inside):
        return 0.0
    x0, y0, x1, y1 = area.bounds
    gx, gy = np.meshgrid(np.arange(x0 + 0.25, x1, 0.5), np.arange(y0 + 0.25, y1, 0.5))
    cells = max(int(np.asarray(shapely.contains_xy(area, gx.ravel(), gy.ravel())).sum()), 1)
    plan = min(1.0, len({(int(a), int(b)) for a, b in np.floor((inside[:, :2] - (x0, y0)) / 0.5)}) / cells)
    layers = max(int(np.ceil((z1 - z0) / 0.25)), 1)
    vertical = min(1.0, len(np.unique(np.floor((inside[:, 2] - z0) / 0.25).clip(0, layers - 1))) / layers)
    return float(plan * vertical)


def vegetation_bodies(ctx: Any) -> list[dict]:
    """Every tree crown and shrub body against its vegetation points (:func:`_body_fill`), plus shrubs standing under
    the crown of a tree up to its crown base (``under_crown``: the lower part of that crown modelled as an own body)."""
    from shapely.geometry import Point, Polygon

    from samcloud.assistant.quality.outdoor_fit import _points, cloud_of

    cloud = cloud_of(ctx)
    rows, crowns = [], []
    for tree in ctx.of("tree"):
        p = tree.params
        try:
            ox, oy = p.crown_offset or (0.0, 0.0)
            disc = Point(float(p.trunk_xy[0]) + ox, float(p.trunk_xy[1]) + oy).buffer(max(float(p.crown_diameter), 0.2) / 2.0)
            z0, z1 = float(p.crown_base_z if p.crown_base_z is not None else p.base_z), float(p.base_z) + float(p.height)
        except (TypeError, ValueError, AttributeError):
            continue
        crowns.append((tree, disc, z0))
        x0, y0, x1, y1 = disc.bounds
        xyz, _c = _points(cloud, x0, x1, y0, y1, VEG_CODES)
        rows.append({"id": str(tree.id), "name": tree.name, "kind": "tree", "fill": round(_body_fill(xyz, disc, z0, z1), 3)})
    for shrub in ctx.of("shrub"):
        p = shrub.params
        ring = np.asarray(p.outline or [], dtype=float)
        if len(ring) < 3:
            continue
        outline = Polygon(ring[:, :2])
        if not outline.is_valid or outline.area <= 0:
            continue
        z0, z1 = float(p.base_z), float(p.base_z) + float(p.height)
        x0, y0, x1, y1 = outline.bounds
        xyz, _c = _points(cloud, x0, x1, y0, y1, VEG_CODES)
        row = {"id": str(shrub.id), "name": shrub.name, "kind": "shrub", "fill": round(_body_fill(xyz, outline, z0, z1), 3)}
        for tree, disc, crown_base in crowns:
            share = float(outline.intersection(disc).area / outline.area)
            if share >= 0.5 and z1 >= crown_base - 0.5:
                row["under_crown"] = str(tree.name or tree.id)
                break
        rows.append(row)
    return rows


def check_vegetation_shape_fit(ctx: Any) -> Check:
    rows = vegetation_bodies(ctx)
    if not rows:
        raise Skip("no trees or shrubs")
    bad = [row for row in rows if row["fill"] < VEG_FILL_MIN or row.get("under_crown")]
    texts = [f"{row['name'] or row['id']}: " + (f"stands under the crown of {row['under_crown']} up to its crown base (part of that tree)"
                                                if row.get("under_crown") else f"body backed by its points on {row['fill']:.0%}")
             for row in bad]
    details = ("every tree crown and shrub body takes the shape of its points" if not bad else "; ".join(texts[:6]) +
               " -- fit the body to its points (crown / ellipsoid at the measured height and width) or delete it")
    score = float(np.mean([min(1.0, row["fill"] / 0.5) * (0.0 if row.get("under_crown") else 1.0) for row in rows]))
    return result("outdoor.vegetation_shape_fit", score, not bad, details, [row["id"] for row in bad],
                  metrics={"bodies": len(rows), "bad": len(bad), "rows": bad[:30]})


ROOF_FORM_P90_M = 0.2    # The BIM roof lies within this (p90) of the building mesh roof ...
ROOF_FORM_ZERO_M = 0.6   # ... this p90 scores 0


def check_roof_form_fit(ctx: Any) -> Check:
    """``roof_form_fit``: per building the vertical deviation of the BIM roof from the building mesh roof (Poisson
    mesh of its points, 0.5 m cells), measured at reconstruction (``evidence["roof_form"]["roof_form_fit"]``)."""
    # shortcut: the values come from the reconstruction; an AI rebuild of a roof keeps the old record - recompute the mesh
    # in the check when the assistant edits roofs
    rows: dict[str, dict] = {}
    for building in ctx.of("building"):
        form = (getattr(building, "evidence", None) or {}).get("roof_form") or {}
        fit = form.get("roof_form_fit") or {}
        if fit.get("p90_m") is None:
            continue
        rows[str(building.id)] = {"form": form.get("form"), "confidence": form.get("confidence"), "applied": form.get("applied"),
                                  "rmse_m": fit.get("rmse_m"), "p90_m": fit["p90_m"]}
    if not rows:
        raise Skip("no building with a roof form record (buildings.roof_form off or no mesh)")
    bad = {key: row for key, row in rows.items() if row["p90_m"] > ROOF_FORM_P90_M}
    score = float(np.mean([1.0 - min(1.0, max(0.0, (row["p90_m"] - ROOF_FORM_P90_M) / (ROOF_FORM_ZERO_M - ROOF_FORM_P90_M))) for row in rows.values()]))
    details = ("every roof lies on its building mesh" if not bad else
               "; ".join(f"{key} ({row['form']}): roof p90 {row['p90_m'] * 100:.0f} cm / RMSE {(row['rmse_m'] or 0) * 100:.0f} cm from its mesh"
                         for key, row in list(bad.items())[:6]) + " -- rebuild the roof from its form (rebuild_building) or its levels")
    return result("outdoor.roof_form_fit", score, not bad, details, list(bad), metrics={"buildings": rows})


FUNCTIONS = {
    "outdoor.roof_holes": check_roof_holes,
    "outdoor.roof_slab_overlap": check_roof_slab_overlap,
    "outdoor.roof_form_fit": check_roof_form_fit,
    "outdoor.roof_above_points": check_roof_above_points,
    "outdoor.parapet_present": check_parapet_present,
    "outdoor.vegetation_shape_fit": check_vegetation_shape_fit,
    "outdoor.parapet_consistent": check_parapet_consistent,
    "outdoor.facade_straight": check_facade_straight,
    "outdoor.corners_sharp": check_corners_sharp,
    "outdoor.windows_in_wall": check_windows_in_wall,
    "outdoor.terrain_in_building": check_terrain_in_building,
    "outdoor.vegetation_in_tin": check_vegetation_in_tin,
    "outdoor.proxy_on_roof": check_proxy_on_roof,
    "outdoor.coplanar_duplicates": check_coplanar_duplicates,
}

__all__ = ["FUNCTIONS", "edge_parapets", "facade_kinks", "irregular_corners", "roof_hole_pieces", "roof_proxies",
           "terrain_at_buildings", "window_depths"]
