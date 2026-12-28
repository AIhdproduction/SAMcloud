# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Deviation QA of an indoor level: how far the exported model is from the scan, per furniture item and per wall.

Per furniture item (scan points = the points of its instance, else the furniture-class points inside its footprint):

* ``rmse_m`` / ``p90_m`` -- distance of the scan points to the model surface (solids, mesh or footprint prism);
* ``size_model_m`` / ``size_points_m`` / ``size_delta_m`` -- oriented length, width, height of model and points;
* ``wall_penetration_m2`` / ``wall_depth_m`` -- footprint area inside wall bodies and how deep it reaches;
* ``floor_gap_m`` -- model bottom above the floor (standing items; negative = below the floor);
* ``overlaps`` -- other furniture whose body shares more than :data:`OVERLAP_MIN_M3` with this one.

Per wall: RMS / p90 of the wall points to the nearest wall face and the covered share of its length (the AI review's
``element_fit`` metric).  The result goes into ``qa.json`` (``deviation``) and is read by the AI review.  Read only;
any failure gives ``{"error": ...}`` and never fails the export.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

SAMPLE_M = 0.025
MISMATCH_RMSE_M = 0.25  # above, with another instance label: reported as a wrong link
INSTANCE_INSIDE_MIN = 0.5  # below: the linked scan instance is mostly another object
SHARED_MARGIN_M = 0.10  # points of a shared instance around one item's body
FLOAT_GAP_M = 0.05  # bottom above the floor that needs support
SUPPORT_GAP_M = 0.08  # bottom within this of another body's top = standing on it
WALL_MOUNTED = {"upper_cabinet", "wall_cabinet", "washbasin", "sink", "range_hood", "mirror", "shelf_wall", "radiator"}
OVERLAP_MIN_M3 = 0.005
FURNITURE_CLASSES = (17, 18, 19)  # furniture, appliances, sanitary fixtures (indoor class ids)
WORST_LISTED = 12


def _r(value: float | None, digits: int = 3) -> float | None:
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def _polygon(ring: Any):
    from shapely.geometry import Polygon

    try:
        polygon = Polygon([(float(p[0]), float(p[1])) for p in ring])
    except (TypeError, ValueError, IndexError):
        return None
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda g: g.area)
    return polygon if not polygon.is_empty and polygon.area > 0 else None


def _sample_prism(polygon: Any, z0: float, z1: float, spacing: float = SAMPLE_M) -> np.ndarray:
    """Surface samples (metres) of a vertical prism: top, bottom and side faces."""
    import shapely

    minx, miny, maxx, maxy = polygon.bounds
    xs, ys = np.arange(minx, maxx + spacing, spacing), np.arange(miny, maxy + spacing, spacing)
    gx, gy = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(polygon, gx.ravel(), gy.ravel())
    cap = np.column_stack((gx.ravel()[inside], gy.ravel()[inside]))
    ring = np.asarray(polygon.exterior.coords)
    perimeter = []
    for a, b in zip(ring[:-1], ring[1:]):
        steps = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        perimeter.append(a + (b - a) * np.linspace(0.0, 1.0, steps, endpoint=False)[:, None])
    edge = np.concatenate(perimeter) if perimeter else np.empty((0, 2))
    heights = np.arange(z0, z1 + spacing, spacing) if z1 > z0 else np.array([z0])
    side = np.column_stack((np.repeat(edge, len(heights), axis=0), np.tile(heights, len(edge))))
    top = np.column_stack((cap, np.full(len(cap), z1)))
    bottom = np.column_stack((cap, np.full(len(cap), z0)))
    return np.concatenate([top, bottom, side]) if len(cap) else side


def model_samples(item: Any, plan: Any) -> tuple[np.ndarray, list[tuple[Any, float, float]]]:
    """(surface samples in plan metres with floor-relative z, [(footprint polygon m, z0, z1)] body prisms)."""
    upm = float(plan.units_per_metre or 1.0)
    floor = float(plan.floor_z)
    prisms: list[tuple[Any, float, float]] = []
    samples: list[np.ndarray] = []
    for solid in item.solids or []:
        if not isinstance(solid, dict) or not solid.get("outline"):
            continue
        polygon = _polygon(np.asarray(solid["outline"], float) / upm)
        if polygon is None or solid.get("z_min") is None or solid.get("z_max") is None:
            continue
        z0, z1 = (float(solid["z_min"]) - floor) / upm, (float(solid["z_max"]) - floor) / upm
        from samcloud.bim.furniture_recon.geometry import read_solid, sample_solid, scene_solid

        part = read_solid(scene_solid(solid, upm))
        part.z0, part.z1 = z0, z1
        samples.append(sample_solid(part, SAMPLE_M))
        steps = 8 if part.kind in ("cone", "ellipsoid", "dome", "taper") else 1
        for i in range(steps):
            prisms.append((part.section((i + 0.5) / steps), z0 + part.height*i/steps, z0 + part.height*(i+1)/steps))
    mesh = item.mesh if isinstance(item.mesh, dict) else None
    if mesh and mesh.get("vertices") and mesh.get("faces"):
        vertices = np.asarray(mesh["vertices"], float)
        vertices = np.column_stack((vertices[:, :2] / upm, (vertices[:, 2] - floor) / upm))
        faces = np.asarray(mesh["faces"], int)
        tri = vertices[faces]
        weights = np.random.default_rng(0).dirichlet((1, 1, 1), size=(len(faces), 4))
        samples.append(np.einsum("fkj,fji->fki", weights, tri).reshape(-1, 3))
        samples.append(vertices)
        polygon = _polygon(np.asarray(item.footprint, float) / upm)
        if polygon is not None:
            prisms.append((polygon, float(vertices[:, 2].min()), float(vertices[:, 2].max())))
    if not samples:
        polygon = _polygon(np.asarray(item.footprint, float) / upm)
        if polygon is None:
            return np.empty((0, 3)), []
        if item.z_min is not None and item.z_max is not None:
            z0, z1 = (float(item.z_min) - floor) / upm, (float(item.z_max) - floor) / upm
        elif item.default_z_m:
            z0, z1 = float(item.default_z_m[0]), float(item.default_z_m[1])
        else:
            z0, z1 = 0.0, float(item.default_height_m or 0.8)
        prisms.append((polygon, z0, z1))
        samples.append(_sample_prism(polygon, z0, max(z1, z0 + 0.02)))
    return np.concatenate(samples), prisms


def _oriented_dims(xyz: np.ndarray) -> list[float]:
    xy = xyz[:, :2] - xyz[:, :2].mean(axis=0)
    if len(xy) < 3:
        return [0.0, 0.0, 0.0]
    _, vectors = np.linalg.eigh(np.cov(xy.T))
    local = xy @ vectors
    sides = sorted((np.percentile(local, 98, axis=0) - np.percentile(local, 2, axis=0)).tolist(), reverse=True)
    return [float(sides[0]), float(sides[1]), float(np.percentile(xyz[:, 2], 98) - np.percentile(xyz[:, 2], 2))]


_SAME_KIND = {"television": "screen", "tv": "screen", "monitor": "screen", "screen": "screen", "desk": "table"}


def _kind_word(label: Any) -> str:
    """Label reduced to its kind (synonyms such as monitor / television count as one)."""
    text = str(label or "").strip().lower()
    return next((kind for word, kind in _SAME_KIND.items() if word in text), text)


def wall_bodies(plan: Any) -> list[tuple[str, Any]]:
    """(wall ids, wall body polygon in plan metres): the plan's closed wall bodies, else the buffered centrelines."""
    from shapely.geometry import LineString

    upm = float(plan.units_per_metre or 1.0)
    rings = list(getattr(plan, "wall_bodies", None) or [])
    owners: dict[int, list[str]] = {}
    out = []
    for wall in getattr(plan, "walls", None) or []:
        if wall.body_id is not None and 0 <= int(wall.body_id) < len(rings):
            owners.setdefault(int(wall.body_id), []).append(str(wall.id))
            continue
        try:
            line = np.asarray(wall.centreline, float)[:, :2] / upm
            body = LineString([tuple(point) for point in line]).buffer(float(wall.thickness_m) / 2.0, cap_style=2)
        except Exception:  # noqa: BLE001 - a malformed wall is skipped
            continue
        if not body.is_empty:
            out.append((str(wall.id), body))
    from shapely.geometry import Polygon

    for index, ids in owners.items():
        entry = rings[index]
        exterior = entry.get("exterior") if isinstance(entry, dict) else entry
        holes = entry.get("holes") or [] if isinstance(entry, dict) else []
        try:
            body = Polygon(np.asarray(exterior, float)[:, :2] / upm, [np.asarray(h, float)[:, :2] / upm for h in holes]).buffer(0)
        except Exception:  # noqa: BLE001 - a malformed body is skipped
            continue
        if not body.is_empty:
            out.append((f"body{index}", body))
    return out


def _penetration(polygon: Any, walls: list[tuple[str, Any]]) -> tuple[float, float, list[str]]:
    area, depth, hits = 0.0, 0.0, []
    for wall_id, body in walls:
        inside = polygon.intersection(body)
        if inside.is_empty or inside.area < 1e-5:
            continue
        area += inside.area
        hits.append(wall_id)
        boundary = body.boundary
        for x, y in np.asarray(getattr(inside, "exterior", inside.envelope.exterior).coords):
            from shapely.geometry import Point

            point = Point(float(x), float(y))
            if body.contains(point):
                depth = max(depth, boundary.distance(point))
    return area, depth, hits


def furniture_deviation(cloud: Any, plan: Any, walls: list[tuple[str, Any]] | None = None) -> list[dict[str, Any]]:
    from scipy.spatial import cKDTree
    import shapely

    walls = wall_bodies(plan) if walls is None else walls
    rows: list[dict[str, Any]] = []
    bodies: list[tuple[str, list[tuple[Any, float, float]]]] = []
    shared: dict[int, int] = {}
    for item in getattr(plan, "furniture", None) or []:
        if item.instance_id:
            shared[int(item.instance_id)] = shared.get(int(item.instance_id), 0) + 1
    for item in getattr(plan, "furniture", None) or []:
        samples, prisms = model_samples(item, plan)
        if not len(samples) or not prisms:
            continue
        bodies.append((item.id, prisms))
        footprint = _polygon(np.asarray(item.footprint, float) / float(plan.units_per_metre or 1.0))
        row: dict[str, Any] = {"id": item.id, "label": item.semantic_label or item.label, "shape": item.shape_source,
                               "instance_id": item.instance_id}
        indices = np.flatnonzero(cloud.instance == int(item.instance_id)) if item.instance_id else np.empty(0, int)
        if len(indices) < 30 and footprint is not None:
            minx, miny, maxx, maxy = footprint.bounds
            low = max(0.02, min(z0 for _, z0, _ in prisms) - SHARED_MARGIN_M)  # a raised top: not the units below it
            box = {"x": [minx, maxx], "y": [miny, maxy], "z": [low, max(z1 for _, _, z1 in prisms) + 0.05]}
            candidates = cloud.select(box, classes=FURNITURE_CLASSES)
            xy = cloud.xy_m(candidates)
            indices = candidates[shapely.contains_xy(footprint, xy[:, 0], xy[:, 1])] if len(candidates) else candidates
            row["points_source"] = "footprint"
        elif shared.get(int(item.instance_id), 0) > 1 and footprint is not None:
            # several plan items share one scan instance (monitors on their desk): only the points of this item's body
            xyz = cloud.xyz_m(indices)
            near = footprint.buffer(SHARED_MARGIN_M)
            z0, z1 = min(z for _, z, _ in prisms), max(z for _, _, z in prisms)
            keep = shapely.contains_xy(near, xyz[:, 0], xyz[:, 1]) & (xyz[:, 2] >= z0 - SHARED_MARGIN_M) & (xyz[:, 2] <= z1 + SHARED_MARGIN_M)
            indices = indices[keep]
            row["points_source"] = "instance_in_body"
        else:
            row["points_source"] = "instance"
            if footprint is not None and len(indices):
                # the scan instance mostly lies outside the item (a plant linked to the sideboard under it): measure the
                # item's own body and report the wrong link
                xy = cloud.xy_m(indices)
                inside = shapely.contains_xy(footprint.buffer(SHARED_MARGIN_M), xy[:, 0], xy[:, 1])
                if inside.mean() < INSTANCE_INSIDE_MIN:
                    row["instance_mismatch"] = _r(float(inside.mean()), 2)
                    indices = indices[inside]
                    row["points_source"] = "instance_in_body"
        row["points"] = int(len(indices))
        if len(indices) >= 30:
            xyz = cloud.xyz_m(indices)
            if len(xyz) > 20000:
                xyz = xyz[np.random.default_rng(0).choice(len(xyz), 20000, replace=False)]
            distance, _ = cKDTree(samples).query(xyz)
            row["rmse_m"] = _r(float(np.sqrt(np.mean(distance ** 2))))
            row["p90_m"] = _r(float(np.percentile(distance, 90)))
            model_dims, point_dims = _oriented_dims(samples), _oriented_dims(xyz)
            row["size_model_m"] = [_r(v, 2) for v in model_dims]
            row["size_points_m"] = [_r(v, 2) for v in point_dims]
            row["size_delta_m"] = [_r(a - b, 2) for a, b in zip(model_dims, point_dims)]
            # a far-off item linked to a scan instance of another kind (a plant on the sideboard's instance): report it
            own = _kind_word(row["label"])
            linked = _kind_word(cloud.instance_label(int(item.instance_id))) if item.instance_id else ""
            if (row["points_source"] == "instance" and linked and own and linked not in own and own not in linked
                    and row["rmse_m"] > MISMATCH_RMSE_M):
                row["instance_mismatch"] = linked
        bottom = min(z0 for _, z0, _ in prisms)
        row["floor_gap_m"] = _r(bottom, 3)
        if getattr(item, "mounting", None) and str(item.mounting) not in ("standing", "floor"):
            row["mounting"] = str(item.mounting)
        elif str(row["label"] or "").lower().replace(" ", "_") in WALL_MOUNTED:
            row["mounting"] = "wall"
        if footprint is not None:
            area, depth, hits = _penetration(footprint, walls)
            row["wall_penetration_m2"] = _r(area, 4)
            row["wall_depth_m"] = _r(depth, 3)
            if hits:
                row["walls_hit"] = hits
        rows.append(row)
    # raised items standing on another body (monitor on a desk, worktop on base units) are supported, not floating
    by_id = dict(bodies)
    for row in rows:
        if (row.get("floor_gap_m") or 0) <= FLOAT_GAP_M or row["id"] not in by_id:
            continue
        own = by_id[row["id"]]
        z_bottom = min(z0 for _, z0, _ in own)
        base = shapely.union_all([pa for pa, z0, _ in own if z0 <= z_bottom + 0.02])
        for other_id, other in bodies:
            if other_id == row["id"]:
                continue
            if any(abs(z1 - z_bottom) <= SUPPORT_GAP_M and pb.intersection(base).area >= 0.2 * max(base.area, 1e-9) for pb, _, z1 in other):
                row["supported_by"] = other_id
                break
    # furniture against furniture: shared body volume
    for a_index, (a_id, a_prisms) in enumerate(bodies):
        for b_id, b_prisms in bodies[a_index + 1:]:
            volume = 0.0
            for pa, a0, a1 in a_prisms:
                for pb, b0, b1 in b_prisms:
                    dz = min(a1, b1) - max(a0, b0)
                    if dz <= 0 or not pa.intersects(pb):
                        continue
                    volume += pa.intersection(pb).area * dz
            if volume > OVERLAP_MIN_M3:
                for row in rows:
                    if row["id"] in (a_id, b_id):
                        row.setdefault("overlaps", []).append({"with": b_id if row["id"] == a_id else a_id, "m3": _r(volume, 4)})
    return rows


def wall_deviation(cloud: Any, plan: Any) -> list[dict[str, Any]]:
    from samcloud.assistant.review_tools import _wall_fit

    rows = []
    for wall in getattr(plan, "walls", None) or []:
        try:
            fit = _wall_fit(cloud, plan, wall)
        except Exception as error:  # noqa: BLE001 - one wall never stops the report
            rows.append({"id": str(wall.id), "error": type(error).__name__})
            continue
        rows.append({key: fit.get(key) for key in ("id", "rms_m", "p90_m", "coverage", "length_m", "doubtful", "reasons") if key in fit})
    return rows


def _summary(furniture: list[dict[str, Any]], walls: list[dict[str, Any]]) -> dict[str, Any]:
    def stat(values: list[float]) -> dict[str, Any]:
        values = [v for v in values if v is not None]
        return {"n": len(values), "median": _r(float(np.median(values))) if values else None,
                "max": _r(float(np.max(values))) if values else None}

    return {
        "furniture_items": len(furniture),
        "furniture_rmse_m": stat([row.get("rmse_m") for row in furniture]),
        "furniture_p90_m": stat([row.get("p90_m") for row in furniture]),
        "furniture_in_walls": sum(1 for row in furniture if (row.get("wall_penetration_m2") or 0) > 0.002),
        "furniture_wall_penetration_m2": _r(sum(row.get("wall_penetration_m2") or 0 for row in furniture), 3),
        "furniture_floating": sum(1 for row in furniture if (row.get("floor_gap_m") or 0) > FLOAT_GAP_M
                                  and not row.get("supported_by") and not row.get("mounting")),
        "furniture_instance_mismatch": sum(1 for row in furniture if row.get("instance_mismatch") is not None),
        "furniture_overlap_pairs": sum(len(row.get("overlaps", [])) for row in furniture) // 2,
        "wall_rms_m": stat([row.get("rms_m") for row in walls]),
        "wall_p90_m": stat([row.get("p90_m") for row in walls]),
        "worst_furniture": [row["id"] for row in sorted(furniture, key=lambda r: -(r.get("p90_m") or 0))[:WORST_LISTED]],
    }


def deviation_report(project_root: Path | str, level_id: str, plan: Any) -> dict[str, Any]:
    """The level's deviation QA (see module doc); never raises."""
    try:
        from samcloud.assistant.pointcloud import ProjectCloud

        cloud = ProjectCloud.load(project_root, level_id, plan)
        walls = wall_bodies(plan)
        furniture = furniture_deviation(cloud, plan, walls)
        wall_rows = wall_deviation(cloud, plan)
        return {"summary": _summary(furniture, wall_rows), "furniture": furniture, "walls": wall_rows}
    except Exception as error:  # noqa: BLE001 - the QA is optional evidence
        LOGGER.warning("deviation QA unavailable (%s: %s)", type(error).__name__, error)
        return {"error": f"{type(error).__name__}: {error}"}


def deviation_html(report: dict[str, Any]) -> str:
    """HTML section for qa.html."""
    import html

    if not report or report.get("error"):
        return f"<h2>Deviation to the point cloud</h2><p>{html.escape(str((report or {}).get('error', 'not available')))}</p>"
    summary = report["summary"]
    rows = [
        ("Furniture items", summary["furniture_items"]),
        ("Furniture RMSE median / max (m)", f"{summary['furniture_rmse_m']['median']} / {summary['furniture_rmse_m']['max']}"),
        ("Furniture P90 median / max (m)", f"{summary['furniture_p90_m']['median']} / {summary['furniture_p90_m']['max']}"),
        ("Furniture reaching into walls", summary["furniture_in_walls"]),
        ("Furniture floating above the floor (> 5 cm)", summary["furniture_floating"]),
        ("Furniture overlap pairs", summary["furniture_overlap_pairs"]),
        ("Furniture linked to another scan instance", summary.get("furniture_instance_mismatch", 0)),
        ("Wall RMS median / max (m)", f"{summary['wall_rms_m']['median']} / {summary['wall_rms_m']['max']}"),
    ]
    head = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>" for k, v in rows)
    lines = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(row.get(key, '')))}</td>" for key in
                         ("id", "label", "shape", "points", "rmse_m", "p90_m", "size_delta_m", "wall_penetration_m2", "floor_gap_m")) + "</tr>"
        for row in sorted(report["furniture"], key=lambda r: -(r.get("p90_m") or 0))
    )
    return ("<h2>Deviation to the point cloud</h2><table>" + head + "</table>"
            "<h3>Furniture (worst first)</h3><table><tr><th>id</th><th>label</th><th>shape</th><th>points</th><th>RMSE m</th>"
            "<th>P90 m</th><th>size model-points m</th><th>in wall m2</th><th>floor gap m</th></tr>" + lines + "</table>")
