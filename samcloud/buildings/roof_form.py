# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Roof forms from a building mesh.

* :func:`building_mesh` - a clean surface mesh of one building's points (CPU): Poisson reconstruction (open3d) on a voxel
  grid, normals oriented up (roof) / away from the building centre (walls), low-density Poisson vertices dropped and every
  vertex farther than ``fill_max_m`` from a measured point removed - Poisson closes holes up to about twice that width
  (missing roof cells, small occlusions) but no balloon over unmeasured space - then quadric decimation.
* :func:`mesh_segments` - planar segments by region growing on the face normals over shared edges.
* :func:`recognize_roof` - the roof form with parameters and a confidence: flat (levels, parapet height / thickness,
  attic storey / setback), barrel (cylinder segment: radius, axis), mono-pitch, gable, hip, mansard (pitch, ridge
  direction, eaves / ridge height), dormers (shed / gable: width, height).  Rules: pitches 0-60 degrees, the ridge parallel
  to a main axis of the outline, symmetric pitch only where both sides measure it.
* :func:`form_planes` - the recognised form as idealised :class:`RoofPlane` records (main planes snapped to the outline
  axes, shared pitch where symmetric, a barrel as plane facets) for the existing roof builder
  (``partition_from_raster`` + ``extrude_lod22``), so the DXF and IFC are built by the same building blocks as before.
  Measured planes that the form does not explain (dormers, annexes) stay as measured.
* :func:`roof_form_fit` - vertical deviation of the mesh roof against the BIM roof on 0.5 m cells (RMSE, p90).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from samcloud.drone.contracts import RoofPlane

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "voxel_m": 0.1,             # Poisson input spacing
    "poisson_depth": 9,
    "density_quantile": 0.02,   # Poisson vertices with the lowest density (extrapolated surface) are dropped
    "fill_max_m": 0.6,          # mesh vertices farther than this from a measured point are no surface (holes up to ~1.2 m close)
    "smooth_iterations": 10,    # Taubin smoothing of the Poisson surface
    "triangle_m2": 0.08,        # quadric decimation target: one triangle per this much surface ...
    "max_triangles": 60000,     # ... at most this many
    "segment_angle_deg": 12.0,  # region growing: face normal to segment normal
    "segment_offset_m": 0.15,   # ... face centre to segment plane
    "min_roof_height_m": 1.5,   # mesh faces lower than this above the ground are no roof
    "main_share": 0.05,         # a segment is a main roof face from this share of the roof plan area (and >= main_min_m2)
    "main_min_m2": 4.0,
    "flat_deg": 5.0,            # flatter = flat roof face
    "max_pitch_deg": 60.0,      # plausible pitches
    "axis_snap_deg": 5.0,       # roof parts this close to the building axis are snapped parallel to it
    "symmetry_deg": 5.0,        # opposite faces this close in pitch share one pitch
    "barrel_max_rmse_m": 0.1,   # circle fit of a barrel cross-section
    "barrel_min_span_deg": 30.0,
    "barrel_facets": 8,
    "min_confidence": 0.6,      # below: the existing roof route stays (fallback)
    "fit_tolerance_m": 0.02,    # the form roof may cost at most this much roof RMSE / p90 against the measured roof
}


def roof_form_settings(value: dict | None) -> dict[str, Any]:
    return {**DEFAULTS, **dict(value or {})}


# ----------------------------------------------------------------------------------------------------------- mesh

def building_mesh(xyz: np.ndarray, settings: dict | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Poisson surface of one building's points (see module doc); ``(vertices, faces)`` or None (too few points)."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    cfg = roof_form_settings(settings)
    pts = np.asarray(xyz, float).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 200:
        return None
    origin = pts.mean(axis=0)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts - origin))
    voxel = float(cfg["voxel_m"])
    cloud = cloud.voxel_down_sample(voxel)
    if len(cloud.points) < 100:
        return None
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4.0, max_nn=30))
    p, n = np.asarray(cloud.points), np.asarray(cloud.normals).copy()
    centre = p[:, :2].mean(axis=0)
    # shortcut: walls face away from the building centre - a wall of an inner courtyard faces wrongly; upgrade with
    # orient_normals_consistent_tangent_plane when courtyard buildings show inverted walls
    flip = np.where(np.abs(n[:, 2]) > 0.3, n[:, 2] < 0, ((p[:, :2] - centre) * n[:, :2]).sum(axis=1) < 0)
    n[flip] *= -1.0
    cloud.normals = o3d.utility.Vector3dVector(n)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        # One thread = the same mesh on every run (multi-threaded Poisson flipped small roofs flat <-> complex and
        # moved roof_form_fit by up to 0.5 m p90 between identical runs)
        mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=int(cfg["poisson_depth"]), scale=1.1, n_threads=1)
    density = np.asarray(density)
    if len(density) == 0:
        return None
    mesh.remove_vertices_by_mask(density < np.quantile(density, float(cfg["density_quantile"])))
    distance, _ = cKDTree(p).query(np.asarray(mesh.vertices))
    mesh.remove_vertices_by_mask((distance > float(cfg["fill_max_m"])) | (np.asarray(mesh.vertices)[:, 2] < p[:, 2].min() - voxel))
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) < 10:
        return None
    mesh = mesh.filter_smooth_taubin(number_of_iterations=int(cfg["smooth_iterations"]))  # point noise off, volume kept
    # quadric decimation keeps flat parts as few large triangles: clean normals for the segmentation
    target = int(np.clip(mesh.get_surface_area() / float(cfg["triangle_m2"]), 500, int(cfg["max_triangles"])))
    if len(mesh.triangles) > target:
        mesh = mesh.simplify_quadric_decimation(target)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    if len(faces) < 10:
        return None
    return np.asarray(mesh.vertices, float) + origin, faces


def _face_geometry(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    normals = cross / np.maximum(length, 1e-12)[:, None]
    return normals, length / 2.0, tri.mean(axis=1)


def _face_neighbours(faces: np.ndarray):
    from scipy.sparse import coo_matrix

    edges = np.sort(np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = np.all(edges[1:] == edges[:-1], axis=1)
    a, b = owner[:-1][same], owner[1:][same]
    graph = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(faces), len(faces))).tocsr()
    return graph.indptr, graph.indices


def mesh_segments(vertices: np.ndarray, faces: np.ndarray, settings: dict | None = None) -> list[dict]:
    """Planar segments of a mesh: region growing over shared edges while a face normal stays within
    ``segment_angle_deg`` of the segment normal and its centre within ``segment_offset_m`` of the segment plane.
    Each segment: ``faces`` (indices), ``normal`` (up), ``d`` (plane n.x + d = 0), ``area_m2``, ``plan_m2``."""
    cfg = roof_form_settings(settings)
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, np.int64)
    if not len(faces):
        return []
    normals, areas, centres = _face_geometry(vertices, faces)
    indptr, indices = _face_neighbours(faces)
    cos_limit, offset = math.cos(math.radians(float(cfg["segment_angle_deg"]))), float(cfg["segment_offset_m"])
    label = np.full(len(faces), -1, dtype=np.int64)
    segments: list[dict] = []
    for seed in np.argsort(-areas):
        if label[seed] >= 0:
            continue
        normal, d = normals[seed].copy(), -float(normals[seed] @ centres[seed])
        sum_n, sum_c, sum_a = normals[seed] * areas[seed], centres[seed] * areas[seed], areas[seed]
        members, queue = [seed], [seed]
        label[seed] = len(segments)
        while queue:
            face = queue.pop()
            for other in indices[indptr[face]:indptr[face + 1]]:
                if label[other] >= 0 or normals[other] @ normal < cos_limit or abs(normal @ centres[other] + d) > offset:
                    continue
                label[other] = len(segments)
                members.append(other)
                queue.append(other)
                sum_n, sum_c, sum_a = sum_n + normals[other] * areas[other], sum_c + centres[other] * areas[other], sum_a + areas[other]
                if len(members) % 32 == 0:
                    normal = sum_n / max(np.linalg.norm(sum_n), 1e-12)
                    d = -float(normal @ (sum_c / sum_a))
        normal = sum_n / max(np.linalg.norm(sum_n), 1e-12)
        if normal[2] < 0:
            normal = -normal
        members_arr = np.asarray(members, dtype=np.int64)
        segments.append({"faces": members_arr, "normal": normal, "d": -float(normal @ (sum_c / sum_a)), "area_m2": float(sum_a),
                         "plan_m2": float((areas[members_arr] * np.abs(normals[members_arr, 2])).sum())})
    return segments


# ---------------------------------------------------------------------------------------------------- recognition

def _axes(footprint: Polygon) -> float:
    """Direction (radians) of the long side of the outline's minimum rotated rectangle."""
    ring = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)[:4, :2]
    sides = [ring[1] - ring[0], ring[2] - ring[1]]
    long = max(sides, key=lambda v: float(np.hypot(*v)))
    return math.atan2(float(long[1]), float(long[0]))


def _roof_axis(sloped: list[dict], outline_axis: float) -> float:
    """Main axis of the roof: the area-weighted mean downhill direction of the sloped faces modulo 90 degrees (the outline
    axis when no face slopes; it is the outline's own axis when within 5 degrees, a skewed outline does not turn the roof)."""
    if not sloped:
        return outline_axis
    weights = np.array([s["plan_m2"] for s in sloped])
    angles = np.array([s["azimuth"] for s in sloped]) * 4.0
    axis = math.atan2(float(weights @ np.sin(angles)), float(weights @ np.cos(angles))) / 4.0
    return outline_axis if _angle_diff(axis, outline_axis, math.pi / 2) <= math.radians(5) else axis


def _angle_diff(a: float, b: float, period: float = 2 * math.pi) -> float:
    return abs((a - b + period / 2) % period - period / 2)


def _snap_azimuth(azimuth: float, axis: float, tolerance_deg: float) -> float:
    """``azimuth`` (downhill direction, radians) snapped to the nearest of the four outline axis directions."""
    best = min((axis + k * math.pi / 2 for k in range(4)), key=lambda a: _angle_diff(azimuth, a))
    return best if _angle_diff(azimuth, best) <= math.radians(tolerance_deg) else azimuth


def _segment_info(segment: dict, vertices: np.ndarray, faces: np.ndarray, centres: np.ndarray, areas: np.ndarray) -> dict:
    normal = np.asarray(segment["normal"], float)
    slope = math.degrees(math.acos(float(np.clip(normal[2], -1, 1))))
    members = segment["faces"]
    tris = [Polygon(vertices[t][:, :2]) for t in faces[members]]
    outline = unary_union([t.buffer(0.02) for t in tris if t.is_valid and t.area > 1e-6]).buffer(-0.02)
    weights = areas[members]
    z = vertices[faces[members]][:, :, 2]
    return {**segment, "slope_deg": slope, "z_range": (float(np.percentile(z, 2)), float(np.percentile(z, 98))), "azimuth": math.atan2(float(normal[1]), float(normal[0])),
            "z": float(np.average(centres[members, 2], weights=weights)), "centre": np.average(centres[members], axis=0, weights=weights),
            "outline": outline}


def _plane_z(normal: np.ndarray, d: float, xy: np.ndarray) -> np.ndarray:
    return -(np.asarray(xy)[..., 0] * normal[0] + np.asarray(xy)[..., 1] * normal[1] + d) / normal[2]


def _barrel(normals: np.ndarray, centres: np.ndarray, weights: np.ndarray, cfg: dict) -> dict | None:
    """Cylinder with a horizontal axis: the horizontal normal components share one direction (perpendicular to the axis),
    the cross-section (offset across the axis, z) is a circle arc; None when no arc fits."""
    h = normals[:, :2]
    cov = (h * weights[:, None]).T @ h
    values, vectors = np.linalg.eigh(cov)
    axis = vectors[:, 0]                      # smallest spread of the horizontal normals = cylinder axis
    across = np.array([-axis[1], axis[0]])
    tilt = np.degrees(np.arctan2(normals[:, :2] @ across, normals[:, 2]))
    lo, hi = np.percentile(tilt, [5, 95])
    if hi - lo < float(cfg["barrel_min_span_deg"]):
        return None
    u, z = centres[:, :2] @ across, centres[:, 2]
    # algebraic circle fit u^2 + z^2 + a u + b z + c = 0 (weighted)
    w = np.sqrt(weights)
    A = np.column_stack([u, z, np.ones_like(u)]) * w[:, None]
    rhs = -(u ** 2 + z ** 2) * w
    (a, b, c), *_ = np.linalg.lstsq(A, rhs, rcond=None)
    uc, zc = -a / 2, -b / 2
    r2 = uc ** 2 + zc ** 2 - c
    if r2 <= 0:
        return None
    radius = math.sqrt(r2)
    residual = np.hypot(u - uc, z - zc) - radius
    rmse = float(np.sqrt(np.average(residual ** 2, weights=weights)))
    if rmse > float(cfg["barrel_max_rmse_m"]) or zc > float(np.percentile(z, 50)):
        return None
    # the facet profile follows the measured arc: the angles of the outer faces
    angles = np.degrees(np.arctan2(u - uc, z - zc))
    a0, a1 = np.percentile(angles, [1, 99])
    return {"axis_deg": round(math.degrees(math.atan2(axis[1], axis[0])) % 180.0, 2), "radius_m": round(radius, 3), "rmse_m": round(rmse, 3),
            "span_deg": round(float(a1 - a0), 1), "centre_across_m": float(uc), "centre_z": float(zc), "angles_deg": [float(a0), float(a1)],
            "axis": axis.tolist(), "across": across.tolist(),
            "along_range": [float(np.min(centres[:, :2] @ axis)), float(np.max(centres[:, :2] @ axis))]}


def _parapet(vertices: np.ndarray, roof_faces: np.ndarray, footprint: Polygon) -> dict:
    """Raised rim of a flat roof: along the outline, the highest mesh roof 0.1-0.6 m inside against the median 1.2-2.5 m
    inside (the rules of ``outdoor.parapet_present``); thickness = how far in the rim stays above half its height."""
    from samcloud.assistant.quality.outdoor_fit import _raster_roof

    cell = 0.1
    x0, y0, x1, y1 = footprint.bounds
    origin = np.array([x0 - 0.5, y0 - 0.5])
    shape = (int(math.ceil((x1 - x0 + 1) / cell)), int(math.ceil((y1 - y0 + 1) / cell)))
    if shape[0] * shape[1] > 4_000_000 or not len(roof_faces):
        return {"present": False, "reason": "not measured"}
    grid = _raster_roof(vertices, roof_faces, origin, cell, shape)

    def z_at(xy: np.ndarray) -> np.ndarray:
        ij = np.floor((xy - origin) / cell).astype(int)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[1])
        out = np.full(len(xy), np.nan)
        out[ok] = grid[ij[ok, 0], ij[ok, 1]]
        return out

    ring = footprint.exterior
    if not ring.is_ccw:
        ring = Polygon(list(ring.coords)[::-1]).exterior
    raises, widths = [], []
    for s in np.arange(0.25, ring.length, 0.5):
        p, q = np.asarray(ring.interpolate(s).coords[0]), np.asarray(ring.interpolate(min(s + 0.05, ring.length)).coords[0])
        t = (q - p) / max(np.linalg.norm(q - p), 1e-9)
        inward = np.array([-t[1], t[0]])              # ccw ring: the interior lies to the left
        offsets = np.arange(0.05, 2.55, 0.05)
        z = z_at(p + offsets[:, None] * inward)
        rim, ref = z[(offsets >= 0.1) & (offsets <= 0.6)], z[(offsets >= 1.2) & (offsets <= 2.5)]
        if np.isfinite(rim).sum() < 3 or np.isfinite(ref).sum() < 5:
            continue
        top, base = float(np.nanmax(rim)), float(np.nanmedian(ref))
        raises.append(top - base)
        above = np.isfinite(z) & (z > base + (top - base) / 2.0)
        first_low = np.flatnonzero(~above & (offsets > 0.1))
        widths.append(float(offsets[first_low[0]]) if len(first_low) else np.nan)
    if len(raises) < 4:
        return {"present": False, "reason": "not measured"}
    raises = np.asarray(raises)
    raised = (raises >= 0.15) & (raises <= 1.5)
    share = float(raised.mean())
    out = {"present": share >= 0.3, "edge_share": round(share, 3)}
    if raised.any():
        width = np.asarray(widths)[raised]
        out.update(height_m=round(float(np.median(raises[raised])), 3),
                   thickness_m=round(float(np.clip(np.nanmedian(width), 0.1, 0.6)), 2) if np.isfinite(width).any() else None)
    return out


def recognize_roof(vertices: np.ndarray, faces: np.ndarray, footprint: Polygon, ground_z: float, settings: dict | None = None) -> dict:
    """Roof form of a building mesh inside ``footprint`` (see module doc).  Returns ``form`` (flat / barrel / mono_pitch /
    gable / hip / mansard / complex / none), ``confidence`` (0-1), ``params`` and ``dormers`` / ``setbacks`` / ``parapet``."""
    import shapely

    cfg = roof_form_settings(settings)
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, np.int64)
    normals, areas, centres = _face_geometry(vertices, faces)
    max_pitch = float(cfg["max_pitch_deg"])
    inside = shapely.contains_xy(footprint.buffer(0.3), centres[:, 0], centres[:, 1])
    roof = inside & (normals[:, 2] >= math.cos(math.radians(max_pitch + 5.0))) & (centres[:, 2] >= ground_z + float(cfg["min_roof_height_m"]))
    if roof.sum() < 10:
        return {"form": "none", "confidence": 0.0, "reason": "no roof faces in the mesh"}
    roof_faces = faces[roof]
    plan_total = float((areas[roof] * normals[roof, 2]).sum())
    segments = [_segment_info(s, vertices, roof_faces, centres[roof], areas[roof]) for s in mesh_segments(vertices, roof_faces, cfg)]
    minimum = max(float(cfg["main_min_m2"]), float(cfg["main_share"]) * plan_total)
    main = sorted([s for s in segments if s["plan_m2"] >= minimum], key=lambda s: -s["plan_m2"])
    flat_deg = float(cfg["flat_deg"])
    outline_axis = _axes(footprint)
    axis = _roof_axis([s for s in main if flat_deg <= s["slope_deg"] <= max_pitch], outline_axis)
    # dormers first: a small face standing out of a larger sloped face is no main roof face (no mansard, no second pitch)
    dormers, dormer_ids = _dormers(segments, [s for s in main if flat_deg <= s["slope_deg"] <= max_pitch], vertices, roof_faces, cfg)
    main = [s for s in main if id(s) not in dormer_ids]
    sloped = [s for s in main if flat_deg <= s["slope_deg"] <= max_pitch]
    flat = [s for s in main if s["slope_deg"] < flat_deg]
    result: dict[str, Any] = {"roof_plan_m2": round(plan_total, 1), "segments": len(segments), "main_segments": len(main),
                              "axis_deg": round(math.degrees(axis) % 180.0, 1), "outline_axis_deg": round(math.degrees(outline_axis) % 180.0, 1)}
    explained: list[dict] = []
    params: dict[str, Any] = {}
    form = "complex"
    barrel = _barrel(normals[roof], centres[roof], areas[roof] * normals[roof, 2], cfg)
    largest_share = (main[0]["plan_m2"] / plan_total) if main else 0.0
    sloped_m2 = sum(s["plan_m2"] for s in sloped)
    if barrel is not None and largest_share < 0.35 and sloped_m2 > 0.5 * sum(s["plan_m2"] for s in main):
        form, params = "barrel", {k: barrel[k] for k in ("axis_deg", "radius_m", "rmse_m", "span_deg")}
        params["rise_m"] = round(barrel["radius_m"] * (1 - math.cos(math.radians(barrel["span_deg"] / 2))), 2)
        explained = segments
        result["barrel"] = barrel
    elif not sloped and flat:
        form = "flat"
        explained = flat
        levels = _levels(flat)
        params = {"levels": [{"z": round(level["z"], 2), "plan_m2": round(level["plan_m2"], 1)} for level in levels]}
        setbacks = _setbacks(levels, footprint)
        if setbacks:
            result["setbacks"] = setbacks
    elif sloped:
        form, params, explained = _pitched(sloped, flat, axis, cfg)
    if form in ("flat", "complex") and flat:
        result["parapet"] = _parapet(vertices, roof_faces, footprint)
    if dormers:
        result["dormers"] = dormers
    explained_m2 = sum(s["plan_m2"] for s in explained) + sum(d.get("plan_m2", 0.0) for d in result.get("dormers") or [])
    coherent = sum(seg["plan_m2"] for seg in segments if seg["plan_m2"] >= 2.0)  # rough clutter (plants, antennas) is no roof face
    share = min(1.0, explained_m2 / coherent) if coherent > 0 else 0.0
    residual = _form_residual(form, explained, barrel)
    confidence = 0.0 if form == "complex" else share * math.exp(-residual / 0.15)
    result.update(form=form, params=params, confidence=round(float(confidence), 3), explained_share=round(share, 3),
                  residual_m=round(residual, 3), explained=explained)
    return result


def _form_residual(form: str, explained: list[dict], barrel: dict | None) -> float:
    if form == "barrel" and barrel is not None:
        return float(barrel["rmse_m"])
    return 0.0 if not explained else float(np.mean([s.get("snap_residual_m", 0.0) for s in explained]))


def _levels(flat: list[dict], step_m: float = 0.5) -> list[dict]:
    """Flat faces grouped into height levels (steps larger than ``step_m`` separate)."""
    levels: list[dict] = []
    for seg in sorted(flat, key=lambda s: s["z"]):
        if levels and abs(seg["z"] - levels[-1]["z"]) <= step_m:
            level = levels[-1]
            level["z"] = (level["z"] * level["plan_m2"] + seg["z"] * seg["plan_m2"]) / (level["plan_m2"] + seg["plan_m2"])
            level["plan_m2"] += seg["plan_m2"]
            level["outline"] = unary_union([level["outline"], seg["outline"]])
        else:
            levels.append({"z": seg["z"], "plan_m2": seg["plan_m2"], "outline": seg["outline"]})
    return levels


def _setbacks(levels: list[dict], footprint: Polygon) -> list[dict]:
    """Upper flat levels set back from the facade (edge on median >= 1 m inside the outline): attic storey (step >= 2 m and
    at least a quarter of the main level) or a roof superstructure (stair / lift housing, plant room)."""
    out = []
    if len(levels) < 2:
        return out
    base = max(levels, key=lambda level: level["plan_m2"])
    for level in levels:
        if level["z"] <= base["z"] + 0.5 or level["outline"].is_empty:
            continue
        ring = max(getattr(level["outline"], "geoms", [level["outline"]]), key=lambda g: g.area).exterior
        samples = [ring.interpolate(s) for s in np.arange(0.0, ring.length, 0.5)]
        distance = float(np.median([footprint.exterior.distance(p) for p in samples])) if samples else 0.0
        step = level["z"] - base["z"]
        if distance >= 1.0:
            attic = step >= 2.0 and level["plan_m2"] >= 0.25 * base["plan_m2"]  # a storey, not a stair / lift housing
            out.append({"type": "attic_storey" if attic else "superstructure", "step_m": round(step, 2),
                        "setback_m": round(distance, 2), "plan_m2": round(level["plan_m2"], 1)})
    return out


def _pitched(sloped: list[dict], flat: list[dict], axis: float, cfg: dict) -> tuple[str, dict, list[dict]]:
    """Roof parts from the sloped main faces (largest first): a face and the touching face that falls the opposite way are
    a gable; touching faces across both are hip ends (hip); a touching face falling the same way 15 degrees steeper or
    flatter makes a mansard; a face alone is a mono-pitch.  The form is the type of the largest part; ``params["parts"]``
    lists all parts.  Downhill directions are snapped to the outline axes; a part shares one pitch where both sides
    measure it (``symmetry_deg``).  Each face gets ``part`` and ``shared_slope`` for :func:`form_planes`."""
    snap = float(cfg["axis_snap_deg"])
    for seg in sloped:
        seg["snapped_azimuth"] = seg["azimuth"]  # grouping on the measured directions; the part snaps them below
    order = sorted(sloped, key=lambda s: -s["plan_m2"])
    near = {(id(a), id(b)): a["outline"].distance(b["outline"]) <= 0.75 for a in order for b in order if a is not b}
    free = {id(s) for s in order}
    tol = math.radians(20)

    def facing(a: dict, b: dict, offset: float) -> bool:
        return abs(_angle_diff(a["snapped_azimuth"], b["snapped_azimuth"]) - offset) <= tol

    def steeper_twin(seg: dict) -> list[dict]:
        return [o for o in order if id(o) in free and near[(id(seg), id(o))] and facing(seg, o, 0.0) and abs(o["slope_deg"] - seg["slope_deg"]) >= 15.0]

    parts: list[dict] = []
    for seg in order:
        if id(seg) not in free:
            continue
        free.discard(id(seg))
        members, kind = [seg], "mono_pitch"
        opposite = [o for o in order if id(o) in free and near[(id(seg), id(o))] and facing(seg, o, math.pi)]
        if opposite:
            other = opposite[0]
            free.discard(id(other))
            members.append(other)
            kind = "gable"
            ends = [o for o in order if id(o) in free and near[(id(seg), id(o))] and near[(id(other), id(o))] and facing(seg, o, math.pi / 2)]
            for end in ends[:2]:
                free.discard(id(end))
                members.append(end)
                kind = "hip"
        for member in list(members):
            twins = steeper_twin(member)
            for twin in twins[:1]:
                free.discard(id(twin))
                members.append(twin)
                kind = "mansard"
        pitches = [m["slope_deg"] for m in members]
        main_pitches = pitches[:2] if kind == "gable" else pitches[:4] if kind == "hip" else pitches[:1]
        symmetric = kind in ("gable", "hip") and max(main_pitches) - min(main_pitches) <= float(cfg["symmetry_deg"])
        part = {"type": kind, "segments": members, "plan_m2": sum(m["plan_m2"] for m in members), "symmetric": bool(symmetric),
                "pitch_deg": [round(p, 1) for p in pitches], "ridge_deg": round(math.degrees(seg["snapped_azimuth"] + math.pi / 2) % 180.0, 1),
                "eave_z": round(min(m["z_range"][0] for m in members), 2), "ridge_z": round(max(m["z_range"][1] for m in members), 2)}
        # one axis per part (gable faces exactly opposite, hip ends square to them: horizontal ridges), the building
        # axis when the part lies within axis_snap_deg of it
        weights = np.array([m["plan_m2"] for m in members])
        angles = np.array([m["azimuth"] for m in members]) * 4.0
        part_axis = math.atan2(float(weights @ np.sin(angles)), float(weights @ np.cos(angles))) / 4.0
        if _angle_diff(part_axis, axis, math.pi / 2) <= math.radians(snap):
            part_axis = axis
        for member in members:
            member["part"], member["shared_slope"] = len(parts), bool(symmetric)
            member["snapped_azimuth"] = _snap_azimuth(member["azimuth"], part_axis, 45.0)
            member["snap_residual_m"] = _snap_residual(member, member["snapped_azimuth"])
        parts.append(part)
    parts.sort(key=lambda p: -p["plan_m2"])
    first = parts[0]
    snapped = all(_angle_diff(s["snapped_azimuth"], axis, math.pi / 2) < 1e-6 for s in first["segments"])
    params: dict[str, Any] = {"ridge_parallel_to_axis": bool(snapped),
                              **{k: first[k] for k in ("pitch_deg", "symmetric", "ridge_deg", "eave_z", "ridge_z")}}
    if len(parts) > 1:
        params["parts"] = [{k: p[k] for k in ("type", "pitch_deg", "ridge_deg", "symmetric")} | {"plan_m2": round(p["plan_m2"], 1)} for p in parts]
    explained = [s for p in parts for s in p["segments"]] + [s for s in flat if first["type"] == "mansard"]
    return first["type"], params, explained


def _snap_residual(seg: dict, azimuth: float) -> float:
    """How far (m) the segment's own faces move when its downhill direction is snapped (lever = segment radius)."""
    radius = math.sqrt(max(seg["plan_m2"], 0.0) / math.pi)
    return abs(math.tan(math.radians(seg["slope_deg"]))) * radius * math.sin(_angle_diff(seg["azimuth"], azimuth))


def _dormers(segments: list[dict], hosts: list[dict], vertices: np.ndarray, roof_faces: np.ndarray, cfg: dict) -> tuple[list[dict], set[int]]:
    """Small roof faces (1-40 m2, at most a third of the host) standing at least 0.3 m out of a larger sloped face:
    shed dormer (same downhill direction, flatter) or gable dormer (downhill across the host); width along the host's
    eave, height above the host plane.  A mansard's flatter upper face lies below the extension of the steep face, so it
    is no dormer.  Returns the dormers and the ``id`` of their segments."""
    used: set[int] = set()
    out: list[dict] = []
    for seg in segments:
        if not (1.0 <= seg["plan_m2"] <= 40.0) or seg["outline"].is_empty:
            continue
        pts = vertices[np.unique(roof_faces[seg["faces"]])]
        for host in hosts:
            if host is seg or seg["plan_m2"] > host["plan_m2"] / 3.0 or not host["outline"].buffer(1.0).intersects(seg["outline"]):
                continue
            rise = pts[:, 2] - _plane_z(host["normal"], host["d"], pts[:, :2])
            if float(np.percentile(rise, 90)) < 0.3:
                continue
            same = _angle_diff(seg["azimuth"], host["azimuth"]) <= math.radians(25)
            eave_dir = np.array([-math.sin(host["azimuth"]), math.cos(host["azimuth"])])
            along = pts[:, :2] @ eave_dir
            if same and seg["slope_deg"] < host["slope_deg"] - 5.0:
                kind = "shed"
            elif abs(_angle_diff(seg["azimuth"], host["azimuth"]) - math.pi / 2) <= math.radians(25):
                kind = "gable"
            else:
                continue
            out.append({"type": kind, "width_m": round(float(along.max() - along.min()), 2), "height_m": round(float(np.percentile(rise, 95)), 2),
                        "pitch_deg": round(seg["slope_deg"], 1), "plan_m2": round(seg["plan_m2"], 1),
                        "outline": np.asarray(seg["outline"].convex_hull.simplify(0.05).exterior.coords)[:-1, :2].round(3).tolist()})
            used.add(id(seg))
            break
    merged: list[dict] = []
    for dormer in out:  # a gable dormer = two faces side by side
        poly = Polygon(dormer["outline"])
        twin = next((m for m in merged if m["type"] == "gable" == dormer["type"] and Polygon(m["outline"]).distance(poly) < 0.5), None)
        if twin is None:
            merged.append(dormer)
            continue
        hull = unary_union([Polygon(twin["outline"]), poly]).convex_hull
        twin.update(outline=np.asarray(hull.exterior.coords)[:-1, :2].round(3).tolist(), plan_m2=round(twin["plan_m2"] + dormer["plan_m2"], 1),
                    width_m=round(max(twin["width_m"], 0.0) + dormer["width_m"], 2), height_m=max(twin["height_m"], dormer["height_m"]))
    return merged, used


# --------------------------------------------------------------------------------------------------- BIM planes

def _fit_constrained(xyz: np.ndarray, groups: list[tuple[np.ndarray, np.ndarray]], slope_keys: list) -> list[tuple[float, float]]:
    """Least squares of z = c_i - t_k * (h_i . xy) for each (points, downhill unit vector h_i); groups with the same
    ``slope_keys`` entry share one slope t_k.  Returns (c_i, t_i)."""
    keys = list(dict.fromkeys(slope_keys))
    k, m = len(groups), len(keys)
    rows, rhs = [], []
    for i, (index, h) in enumerate(groups):
        pts = xyz[index]
        block = np.zeros((len(pts), k + m))
        block[:, i] = 1.0
        block[:, k + keys.index(slope_keys[i])] = -(pts[:, :2] @ h)
        rows.append(block)
        rhs.append(pts[:, 2])
    solution, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    return [(float(solution[i]), float(solution[k + keys.index(slope_keys[i])])) for i in range(k)]


def _fit_rmse(xyz: np.ndarray, groups: list[tuple[np.ndarray, np.ndarray]], fitted: list[tuple[float, float]]) -> float:
    residual = np.concatenate([xyz[index, 2] - (c - t * (xyz[index, :2] @ h)) for (index, h), (c, t) in zip(groups, fitted)])
    return float(np.sqrt(np.mean(residual ** 2)))


def _plane_from(c: float, t: float, h: np.ndarray, inliers: np.ndarray) -> RoofPlane:
    # z = c - t (h.xy)  <=>  t h_x x + t h_y y + z - c = 0
    normal = np.array([t * h[0], t * h[1], 1.0])
    scale = float(np.linalg.norm(normal))
    slope = math.degrees(math.atan(abs(t)))
    return RoofPlane(normal=normal / scale, d=-c / scale, inliers=np.asarray(inliers, dtype=int), rmse=0.0, slope_deg=slope)


def _assign(xyz: np.ndarray, planes: list[RoofPlane]) -> list[np.ndarray]:
    """Raster points to the measured plane they lie closest to (within 0.3 m)."""
    distance = np.column_stack([np.abs(xyz @ np.asarray(p.normal) + p.d) for p in planes])
    best = np.argmin(distance, axis=1)
    near = distance[np.arange(len(xyz)), best] <= 0.3
    return [np.flatnonzero(near & (best == i)) for i in range(len(planes))]


def form_planes(recognized: dict, xyz: np.ndarray, measured: list[RoofPlane], settings: dict | None = None) -> tuple[list[RoofPlane], dict] | None:
    """Idealised roof planes of a recognised pitched / barrel roof, fitted on the measured roof points ``xyz`` (the same
    points the measured planes index).  Measured planes that match a main face (normal within 12 degrees) are replaced by
    the idealised face; all other measured planes (dormers, annexes) stay.  None when the form gives no planes."""
    import shapely

    cfg = roof_form_settings(settings)
    form = recognized.get("form")
    xyz = np.asarray(xyz, float)
    if form not in ("mono_pitch", "gable", "hip", "mansard", "barrel") or not measured or len(xyz) < 12:
        return None
    if form == "barrel":
        return _barrel_planes(recognized["barrel"], xyz, measured, cfg)
    members = _assign(xyz, measured)
    main = recognized.get("explained") or []
    replaced: set[int] = set()
    groups: list[tuple[np.ndarray, float, float]] = []
    keys: list = []
    for seg in main:
        if seg["slope_deg"] < float(cfg["flat_deg"]):
            continue
        area = seg["outline"].buffer(1.0)
        matches = [i for i, plane in enumerate(measured)
                   if i not in replaced and len(members[i]) and float(np.asarray(plane.normal) @ seg["normal"]) >= math.cos(math.radians(12))
                   and abs(float(np.median(xyz[members[i]] @ seg["normal"])) + seg["d"]) <= 0.5
                   and area.contains(Point(*np.median(xyz[members[i]][:, :2], axis=0)))]
        if not matches:
            continue
        replaced.update(matches)
        # the face's own points: inside the mesh segment and near its plane (a skewed measured plane drops far points)
        inside = shapely.contains_xy(seg["outline"].buffer(0.3), xyz[:, 0], xyz[:, 1]) & (np.abs(xyz @ seg["normal"] + seg["d"]) <= 0.5)
        index = np.flatnonzero(inside) if inside.sum() >= 12 else np.concatenate([members[i] for i in matches])
        groups.append((index, seg.get("snapped_azimuth", seg["azimuth"]), seg["azimuth"]))
        keys.append(("part", seg.get("part")) if seg.get("shared_slope") else ("face", len(keys)))
    if not groups:
        return None
    # rules only where the evidence supports them: each step (snapped directions, then one pitch per symmetric part)
    # may cost at most 1 cm RMSE against the measured roof; otherwise the less constrained variant is used
    free_keys = [("face", i) for i in range(len(groups))]
    variants = []
    for snapped in (True, False):
        oriented = [(index, np.array([math.cos(a if snapped else raw), math.sin(a if snapped else raw)])) for index, a, raw in groups]
        for slope_keys in ((keys, free_keys) if snapped and len(set(keys)) < len(keys) else (free_keys,)):
            fitted = _fit_constrained(xyz, oriented, slope_keys)
            variants.append((_fit_rmse(xyz, oriented, fitted), snapped, slope_keys is keys, oriented, fitted))
    best_rmse = min(v[0] for v in variants)
    rmse, snapped, shared, oriented, fitted = next(v for v in variants if v[0] <= best_rmse + 0.01)
    groups = oriented
    planes = [_plane_from(c, t, h, index) for (c, t), (index, h) in zip(fitted, groups)]
    if any(not (0.0 <= p.slope_deg <= float(cfg["max_pitch_deg"])) for p in planes):
        return None
    kept = [plane for i, plane in enumerate(measured) if i not in replaced]
    return planes + kept, {"replaced_planes": len(replaced), "form_planes": len(planes), "snapped": snapped, "shared_pitch": shared,
                           "fit_rmse_m": round(rmse, 3), "pitch_deg": [round(p.slope_deg, 1) for p in planes]}


def _barrel_planes(barrel: dict, xyz: np.ndarray, measured: list[RoofPlane], cfg: dict) -> tuple[list[RoofPlane], dict] | None:
    """A barrel as ``barrel_facets`` plane facets between the measured arc ends (chords of the fitted circle)."""
    axis, across = np.asarray(barrel["axis"]), np.asarray(barrel["across"])
    uc, zc, radius = barrel["centre_across_m"], barrel["centre_z"], barrel["radius_m"]
    a0, a1 = barrel["angles_deg"]
    edges = np.radians(np.linspace(a0, a1, int(cfg["barrel_facets"]) + 1))
    u = xyz[:, :2] @ across
    angle = np.arctan2(u - uc, xyz[:, 2] - zc)
    on_arc = np.abs(np.hypot(u - uc, xyz[:, 2] - zc) - radius) <= max(0.3, 3 * barrel["rmse_m"])
    planes = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        p0 = np.array([uc + radius * math.sin(lo), zc + radius * math.cos(lo)])
        p1 = np.array([uc + radius * math.sin(hi), zc + radius * math.cos(hi)])
        du, dz = p1 - p0
        t = -dz / du if abs(du) > 1e-9 else 0.0       # z = p0z + (dz/du)(u - p0u) = c - t' (h.xy), h = across
        c = p0[1] - (dz / du) * p0[0] if abs(du) > 1e-9 else p0[1]
        index = np.flatnonzero(on_arc & (angle >= lo) & (angle <= hi))
        planes.append(_plane_from(c, t, across, index))
    if sum(len(p.inliers) for p in planes) < 12:
        return None
    members = _assign(xyz, measured)
    covered = np.zeros(len(xyz), bool)
    covered[np.concatenate([p.inliers for p in planes])] = True
    kept = [plane for i, plane in enumerate(measured) if len(members[i]) and covered[members[i]].mean() < 0.5]
    return planes + kept, {"replaced_planes": len(measured) - len(kept), "form_planes": len(planes), "facets": len(planes)}


# ------------------------------------------------------------------------------------------------------ the check

def roof_form_fit(mesh: tuple[np.ndarray, np.ndarray], vertices: np.ndarray, faces: np.ndarray, roles: np.ndarray,
                  ground_z: float, min_roof_height_m: float = 1.5, cell: float = 0.5, exclude=None) -> dict:
    """``roof_form_fit``: vertical deviation of the mesh roof (upward mesh faces above the ground) against the BIM roof
    (role-2 faces) on ``cell`` cells where both exist: ``rmse_m``, ``p90_m``, ``cells``.  Cells inside ``exclude`` (the
    parapets, own elements: their tops are no roof) do not count, as in roof_fit_strict."""
    from samcloud.assistant.quality.outdoor_fit import _raster_roof

    mv, mf = np.asarray(mesh[0], float), np.asarray(mesh[1], np.int64)
    normals, _areas, centres = _face_geometry(mv, mf)
    up = mf[(normals[:, 2] >= 0.45) & (centres[:, 2] >= ground_z + min_roof_height_m)]
    roof = np.asarray(faces, np.int64)[np.asarray(roles) == 2]
    if not len(up) or not len(roof):
        return {"rmse_m": None, "p90_m": None, "cells": 0}
    v = np.asarray(vertices, float)
    lo = np.minimum(v[roof].reshape(-1, 3).min(axis=0), mv[up].reshape(-1, 3).min(axis=0))[:2]
    hi = np.maximum(v[roof].reshape(-1, 3).max(axis=0), mv[up].reshape(-1, 3).max(axis=0))[:2]
    shape = (max(1, int(math.ceil((hi[0] - lo[0]) / cell))), max(1, int(math.ceil((hi[1] - lo[1]) / cell))))
    model, measured = _raster_roof(v, roof, lo, cell, shape), _raster_roof(mv, up, lo, cell, shape)
    both = np.isfinite(model) & np.isfinite(measured)
    if exclude is not None and not exclude.is_empty:
        import shapely

        ii, jj = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        both &= ~shapely.contains_xy(exclude, lo[0] + (ii + 0.5) * cell, lo[1] + (jj + 0.5) * cell)
    if both.sum() < 8:
        return {"rmse_m": None, "p90_m": None, "cells": int(both.sum())}
    dz = np.clip(measured[both] - model[both], -3.0, 3.0)
    return {"rmse_m": round(float(np.sqrt(np.mean(dz ** 2))), 3), "p90_m": round(float(np.percentile(np.abs(dz), 90)), 3), "cells": int(both.sum())}


def summary(recognized: dict) -> dict:
    """JSON-safe record of a recognition (no segment arrays)."""
    keep = ("form", "confidence", "params", "explained_share", "residual_m", "roof_plan_m2", "axis_deg", "parapet", "setbacks", "dormers")
    out = {key: recognized[key] for key in keep if key in recognized}
    if "barrel" in recognized:
        out["params"] = {**out.get("params", {}), "axis_deg": recognized["barrel"]["axis_deg"]}
    return out
