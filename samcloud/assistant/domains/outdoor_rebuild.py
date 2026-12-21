# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""``rebuild_building``: the AI rebuilds a grossly wrong building in steps (owner's request).

When the pipeline built a building "strangely apart" (cut in two, wrong outline, wrong roof type), many small patches do not
help.  ``rebuild_building`` replaces it (or joins several instances into one) with a model the AI specifies, built with
the same building blocks as the pipeline (``extrude_lod1`` / ``extrude_lod22`` on a roof-plane partition, parapets as
``parapet_elements``, facade host walls and windows as ``facade_window_elements``), so IFC and DXF stay consistent.

Steps (one op each, or all of them in ONE op with ``steps: [{"step": ...}, ...]``; the draft lives in
``params.rebuild_draft`` of the target building, is never exported and is also kept in
``products/assistant/site/rebuild_drafts.json``, so it survives a turn the QA rejected and the next batch):

* ``start`` -- begins a draft; ``merge`` lists further buildings that become part of this one; the draft outline starts as
  the closed union of their footprints;
* ``footprint`` -- the outline (LV95 ring; optional ``arcs`` as in ``outline_arcs``);
* ``roof`` -- ``type`` flat | gable | hip | shed, ``eave_z`` (LN02, wall top) or ``eave_height_m`` above the ground,
  ``slope_deg`` (default 30) or ``ridge_z``, ``ridge_direction_deg`` (default: the outline's main direction);
* ``parapet`` -- ``height_m`` / ``width_m`` / ``edges`` (``all`` | list of edge indices) on a flat roof; 0 = none;
* ``openings`` -- ``keep`` (windows and doors move onto the nearest new facade) or ``none``;
* ``status`` -- the draft and its measurement against the existing building (nothing changes);
* ``undo`` -- drops the last step; ``cancel`` -- drops the draft;
* ``commit`` -- builds the model, measures old and new on the SAME roof points (the union of both outlines, the cloud of
  the project when the caller passed none) and the geometry checks, and replaces the old building(s) only when it does
  not measure worse (else refused with the concrete reasons; the old building and the draft stay).  The commit is staged in
  the turn's proposal; the turn's CAD QA decides at the end.

Every step reports its measurement (roof RMSE against the roof points when the cloud is there, roof holes, sharp corners,
straight facades), so the review's score guard sees the effect of each step.  Coordinates in the parameters are LV95,
heights LN02; the scene is local.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from samcloud.assistant.edits import Change, EditError, EditOp

DRAFT_KEY = "rebuild_draft"
REBUILD_WORSE_KEY = "assistant.outdoor.rebuild_worse"
NO_DRAFT_KEY = "assistant.outdoor.rebuild_no_draft"
ROOF_TYPES = ("flat", "gable", "hip", "shed", "flat_multi")  # flat_multi = several flat levels / steps
WORSE_RMSE_M = 0.05      # a rebuild may not fit the roof points worse than this
WINDOW_REHOST_M = 1.5    # a window joins the nearest new facade within this distance (parallel within 15 degrees)
WINDOW_REHOST_FAR_M = 3.0  # ... or up to this far when its span overlaps that facade edge by at least half its width
EDGE_CLEAR_M = 0.1       # A carried opening keeps this clearance to the wall ends and the roof
MIN_OPENING_M = 0.3      # A carried opening clipped narrower / lower than this is dropped (reported)


def _oe():
    from samcloud.assistant.domains import outdoor_edits as oe

    return oe


def _draft(building: Any) -> dict | None:
    value = getattr(building.params, DRAFT_KEY, None)
    if value is None:
        value = (getattr(building.params, "model_extra", None) or {}).get(DRAFT_KEY)
    return copy.deepcopy(value) if isinstance(value, dict) else None


def _with_draft(building: Any, draft: dict | None) -> Any:
    params = building.params.model_copy(update={DRAFT_KEY: draft})
    return building.model_copy(update={"params": params})


def _footprint_of(building: Any) -> Polygon | None:
    from samcloud.assistant.domains.outdoor_edits_roof import _footprint

    return _footprint(building)


# ---------------------------------------------------------------------------------------------------------- geometry

def _planes(footprint: Polygon, roof: dict, eave: float) -> list:
    """Roof planes (``RoofPlane``) of a pitched roof type over ``footprint`` (local metres)."""
    from samcloud.drone.contracts import RoofPlane
    from samcloud.ortho.vector.regularize import dominant_direction

    kind = roof.get("type", "flat")
    angle = math.radians(float(roof["ridge_direction_deg"])) if roof.get("ridge_direction_deg") is not None else None
    if angle is None:
        ring = np.asarray(footprint.minimum_rotated_rectangle.exterior.coords)[:4]
        edges = np.diff(np.vstack([ring, ring[:1]]), axis=0)
        longest = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
        angle = math.atan2(longest[1], longest[0]) if np.linalg.norm(longest) > 0 else dominant_direction([footprint])
    u = np.array((math.cos(angle), math.sin(angle)))   # along the ridge
    v = np.array((-u[1], u[0]))                         # across
    xy = np.asarray(footprint.exterior.coords)[:-1, :2]
    along, across = xy @ u, xy @ v
    a0, a1, c0, c1 = float(along.min()), float(along.max()), float(across.min()), float(across.max())
    half = (c1 - c0) / 2.0
    if roof.get("ridge_z") is not None:
        rise = float(roof["ridge_z"]) - eave
        slope = rise / max(half if kind != "shed" else (c1 - c0), 1e-6)
    else:
        slope = math.tan(math.radians(float(roof.get("slope_deg", 30.0))))
    # z = eave + slope * (signed distance from an eave line), as a*x + b*y + c
    specs = []
    if kind in ("gable", "hip"):
        specs += [(v, -c0), (-v, c1)]
    if kind == "hip":
        specs += [(u, -a0), (-u, a1)]
    if kind == "shed":
        specs += [(v, -c0)]
    planes = []
    for direction, offset in specs:
        a, b = slope * direction[0], slope * direction[1]
        c = eave + slope * offset
        normal = np.array((-a, -b, 1.0))
        length = float(np.linalg.norm(normal))
        planes.append(RoofPlane(normal / length, -c / length, np.arange(0), 0.0, slope_deg=math.degrees(math.atan(slope))))
    return planes


def _lowest_plane_partition(footprint: Polygon, planes: list):
    """Cells where each plane is the lowest (gable / hip / shed roofs are the minimum of their planes): half-plane
    clipping of the footprint, shared edges noded so the extrusion is watertight."""
    from shapely.geometry import box as _box
    from shapely.ops import polygonize

    from samcloud.buildings.partition import Partition, _adjacency

    x0, y0, x1, y1 = footprint.bounds
    big = _box(x0 - 10, y0 - 10, x1 + 10, y1 + 10)
    coefficients = [(-p.normal[0] / p.normal[2], -p.normal[1] / p.normal[2], -p.d / p.normal[2]) for p in planes]
    regions = []
    for i, (ai, bi, ci) in enumerate(coefficients):
        region = big
        for j, (aj, bj, cj) in enumerate(coefficients):
            if i == j:
                continue
            # z_i <= z_j  <=>  (ai - aj) x + (bi - bj) y + (ci - cj) <= 0: clip by that half plane
            a, b, c = ai - aj, bi - bj, ci - cj
            corners = np.asarray(big.exterior.coords)[:-1]
            values = corners @ np.array((a, b)) + c
            if np.all(values <= 0):
                continue
            if np.all(values > 0):
                region = Polygon()
                break
            pts = []
            for k in range(len(corners)):
                p, q = corners[k], corners[(k + 1) % len(corners)]
                vp, vq = values[k], values[(k + 1) % len(corners)]
                if vp <= 0:
                    pts.append(p)
                if (vp <= 0) != (vq <= 0):
                    pts.append(p + (q - p) * (vp / (vp - vq)))
            region = region.intersection(Polygon(pts)) if len(pts) >= 3 else Polygon()
            if region.is_empty:
                break
        regions.append(region.intersection(footprint) if not region.is_empty else region)
    lines = unary_union([footprint.boundary] + [r.boundary for r in regions if not r.is_empty])
    cells, labels = [], []
    for piece in polygonize(lines):
        if piece.area < 1e-6 or not footprint.buffer(1e-6).contains(piece):
            continue
        point = piece.representative_point()
        heights = [a * point.x + b * point.y + c for a, b, c in coefficients]
        cells.append(piece)
        labels.append(int(np.argmin(heights)) + 1)
    return Partition(cells, _adjacency(cells), footprint), np.asarray(labels, dtype=int)


LEVEL_STEP_M = 0.2        # Roof levels further apart than this are separate levels (never merged across a step)
LEVEL_CELL_M = 0.5        # roof points are binned into cells of this size to find the levels
LEVEL_MIN_M2 = 4.0        # a level smaller than this joins its neighbour
LEVEL_MIN_WIDTH_M = 1.5   # a narrow band along the outline is a parapet top (set it with step 'parapet'), not a level


def roof_levels_from_points(footprint: Polygon, points: np.ndarray) -> list[dict]:
    """Flat roof levels ``[{"polygon": local xy ring, "z": local z}]`` of ``footprint`` from its roof points: the
    0.5 m cells' median heights clustered at gaps of more than ``LEVEL_STEP_M`` (a step is never merged), every cell to
    its nearest level, each level's cells joined, cleaned (0.5 m open / close) and simplified.  Lowest level first;
    narrow outline bands (parapet tops) and tiny levels are left out (they take the surrounding level)."""
    from shapely.geometry import box as _box

    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) < 20:
        return []
    ij = np.floor(points[:, :2] / LEVEL_CELL_M).astype(np.int64)
    keys, inverse = np.unique(ij, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(inverse, kind="stable")
    splits = np.flatnonzero(np.diff(inverse[order])) + 1
    cell_z = np.array([float(np.median(points[order[group], 2])) for group in np.split(np.arange(len(order)), splits)])
    # the levels are the densest LEVEL_STEP_M height windows of the cell heights, found one after the other (edges, walls
    # and parapets give intermediate heights, so gaps between the levels need not exist)
    min_cells = LEVEL_MIN_M2 / LEVEL_CELL_M ** 2
    remaining = np.sort(cell_z)
    levels: list[float] = []
    while len(remaining) >= min_cells:
        upper = np.searchsorted(remaining, remaining + LEVEL_STEP_M, side="right")
        start = int(np.argmax(upper - np.arange(len(remaining))))
        window = remaining[start:upper[start]]
        if len(window) < min_cells:
            break
        level = float(np.median(window))
        levels.append(level)
        remaining = remaining[np.abs(remaining - level) > LEVEL_STEP_M + 0.05]
    if not levels:
        return []
    levels.sort()
    nearest = np.argmin(np.abs(cell_z[:, None] - np.asarray(levels)[None, :]), axis=1)
    nearest[np.min(np.abs(cell_z[:, None] - np.asarray(levels)[None, :]), axis=1) > LEVEL_STEP_M + 0.05] = -1  # edges / walls: no level
    out = []
    for index, z in enumerate(levels):
        cells = [_box(i * LEVEL_CELL_M, j * LEVEL_CELL_M, (i + 1) * LEVEL_CELL_M, (j + 1) * LEVEL_CELL_M) for (i, j) in keys[nearest == index]]
        area = unary_union(cells).buffer(-LEVEL_CELL_M, join_style=2).buffer(2 * LEVEL_CELL_M, join_style=2).buffer(-LEVEL_CELL_M, join_style=2)
        area = area.intersection(footprint).simplify(0.25)
        for part in getattr(area, "geoms", [area]):
            if not isinstance(part, Polygon) or part.area < LEVEL_MIN_M2:
                continue
            width = part.area / max(part.length / 2.0, 1e-6)
            if width < LEVEL_MIN_WIDTH_M and part.boundary.intersection(footprint.boundary.buffer(0.3)).length > 0.4 * part.length:
                continue  # a parapet top along the outline
            out.append({"polygon": np.asarray(part.exterior.coords)[:-1, :2].round(3).tolist(), "z": round(z, 3)})
    out.sort(key=lambda item: item["z"])
    return out


def _level_partition(footprint: Polygon, levels: list[dict]):
    """Partition of ``footprint`` by flat ``levels`` (noded like :func:`_lowest_plane_partition`): every piece takes the
    level whose polygon contains it (the later / higher level wins an overlap), uncovered pieces the level of the
    neighbour with the longest shared edge, else the lowest level.  Returns (partition, labels, horizontal planes)."""
    from shapely.ops import polygonize

    from samcloud.buildings.partition import Partition, _adjacency
    from samcloud.drone.contracts import RoofPlane

    shapes = []
    for level in levels:
        polygon = Polygon(level["polygon"])
        polygon = polygon if polygon.is_valid else polygon.buffer(0)
        shapes.append(polygon.intersection(footprint))
    planes = [RoofPlane(np.array((0.0, 0.0, 1.0)), -float(level["z"]), np.arange(0), 0.0, slope_deg=0.0) for level in levels]
    lines = unary_union([footprint.boundary] + [shape.boundary for shape in shapes if not shape.is_empty])
    cells, labels = [], []
    for piece in polygonize(lines):
        if piece.area < 1e-6 or not footprint.buffer(1e-6).contains(piece):
            continue
        point = piece.representative_point()
        inside = [index for index, shape in enumerate(shapes) if not shape.is_empty and shape.buffer(1e-6).contains(point)]
        cells.append(piece)
        labels.append(inside[-1] + 1 if inside else 0)
    for index, label in enumerate(labels):
        if label:
            continue
        shared = [(cells[index].boundary.intersection(other.boundary).length, labels[j]) for j, other in enumerate(cells) if labels[j]]
        labels[index] = max(shared)[1] if shared and max(shared)[0] > 0 else 1
    return Partition(cells, _adjacency(cells), footprint), np.asarray(labels, dtype=int), planes


def _roof_partition(footprint: Polygon, roof: dict):
    """(partition, labels, planes) of the draft roof: one horizontal cell (flat), the levels (flat_multi) or the
    lowest-plane cells (pitched)."""
    from samcloud.buildings.partition import Partition, _adjacency
    from samcloud.drone.contracts import RoofPlane

    eave = float(roof["eave"])
    kind = roof.get("type", "flat")
    if kind == "flat" or (kind == "flat_multi" and len(roof.get("levels") or []) < 2):
        plane = RoofPlane(np.array((0.0, 0.0, 1.0)), -eave, np.arange(0), 0.0, slope_deg=0.0)
        return Partition([footprint], _adjacency([footprint]), footprint), np.array([1]), [plane]
    if kind == "flat_multi":
        return _level_partition(footprint, list(roof["levels"]))
    planes = _planes(footprint, roof, eave)
    partition, labels = _lowest_plane_partition(footprint, planes)
    return partition, labels, planes


def _inset_settings() -> dict:
    from samcloud.buildings.overhang import facade_inset_settings
    from samcloud.drone.contracts import load_drone_config

    return facade_inset_settings((load_drone_config().get("buildings") or {}).get("facade_inset"))


def measure_facade(cloud: Any, footprint: Polygon, ground: float, roof: dict) -> dict | None:
    """The facade offsets behind every edge of the draft outline, measured like the pipeline's facade inset
    (``buildings.facade_inset``: the dominant vertical layer of building / window / door points below the eaves).

    The outline the AI draws is the roof outline from the DSM, so walls standing on it lie in front of the real facade
    (roof overhang) and ``outdoor.facade_fit`` drops -- every rebuild of a building of a drone test project was taken back for it.
    Returns ``{"ring", "offsets", "priority"}`` (JSON, stored in the op so a replay rebuilds the same walls without the
    cloud) or None without facade points / with the inset switched off.  The review cloud has no normals: local PCA
    normals of the band points (16 neighbours, as the footprint module does)."""
    import shapely

    from samcloud.assistant.quality.outdoor_fit import _points
    from samcloud.buildings.footprint import _normals
    from samcloud.buildings.overhang import BUILDING_FACADE_CODES, ccw_ring, measure_facade_offsets, plane_roof_function

    cfg = _inset_settings()
    if not cfg["enabled"] or cloud is None:
        return None
    reach = float(cfg["max_inset_m"]) + float(cfg["max_outset_m"]) + 0.1
    x0, y0, x1, y1 = footprint.bounds
    xyz, classes = _points(cloud, x0 - reach, x1 + reach, y0 - reach, y1 + reach, BUILDING_FACADE_CODES)
    if len(xyz) < 30:
        return None
    band = footprint.buffer(float(cfg["max_outset_m"]) + 0.05, join_style=2).difference(footprint.buffer(-reach, join_style=2))
    inside = shapely.contains_xy(band, xyz[:, 0], xyz[:, 1])
    xyz, classes = xyz[inside], np.asarray(classes)[inside]
    if len(xyz) < 30:
        return None
    partition, labels, planes = _roof_partition(footprint, roof)
    labels = np.asarray(labels, dtype=int)

    def heights(cell: int, xy: np.ndarray) -> np.ndarray:
        plane = planes[int(labels[cell]) - 1]
        return -(xy @ np.asarray(plane.normal[:2], dtype=float) + float(plane.d)) / float(plane.normal[2])

    ring = ccw_ring(footprint)
    offsets, reports = measure_facade_offsets(ring, xyz, _normals(xyz, None), classes,
                                              ground_fn=lambda xy: np.full(len(xy), float(ground)),
                                              roof_fn=plane_roof_function(list(partition.cells), heights), settings=cfg)
    if not np.any(np.abs(offsets) > 0):
        return None
    return {"ring": ring.round(4).tolist(), "offsets": np.asarray(offsets, float).round(4).tolist(),
            "priority": [float(report.get("points", 0)) for report in reports]}


def _inset_mesh(footprint: Polygon, ground: float, roof: dict, facade: dict) -> tuple | None:
    """Walls on the measured facade, roof overhang as a slab (the pipeline's ``facade_polygon`` +
    ``extrude_overhang``) from ``facade`` (:func:`measure_facade`); None when it does not apply to this outline or the
    shell is invalid (the walls then stay on the outline)."""
    from samcloud.buildings.extrude import roof_top_function
    from samcloud.buildings.overhang import ccw_ring, extrude_overhang, facade_polygon
    from samcloud.buildings.validate import validate_model

    ring = ccw_ring(footprint)
    stored = np.asarray(facade.get("ring") or [], float)
    if stored.shape != ring.shape or float(np.abs(stored - ring).max()) > 1e-3:
        return None  # measured on another outline
    cfg = _inset_settings()
    outline, strips, _reason, _used = facade_polygon(footprint, np.asarray(facade["offsets"], float), cfg,
                                                     np.asarray(facade.get("priority") or [0.0] * len(ring), float))
    if outline is None:
        return None
    partition, labels, planes = _roof_partition(footprint, roof)
    top = roof_top_function(partition, labels, planes, ground)
    vertices, faces, roles = extrude_overhang(list(partition.cells), top, outline, strips, ground,
                                              thickness=float(cfg["soffit_thickness_m"]), max_edge_m=None)
    if validate_model(vertices, faces, np.zeros((0, 3)), footprint, vertical=True)["status"] != "ok":
        return None
    return vertices, faces, roles, outline


def build_model(building_id: int, footprint: Polygon, ground: float, roof: dict, facade: dict | None = None):
    """``BuildingModel`` of the draft (pipeline building blocks); with ``facade`` (:func:`measure_facade`) the
    walls stand on the measured facade and the roof overhang is a slab, like the pipeline's facade inset."""
    from samcloud.buildings.extrude import extrude_lod1, extrude_lod22
    from samcloud.drone.contracts import BuildingModel

    eave = float(roof["eave"])
    kind = roof.get("type", "flat")
    if kind == "flat" or (kind == "flat_multi" and len(roof.get("levels") or []) < 2):
        vertices, faces, roles = extrude_lod1(footprint, eave, ground)
    else:
        partition, labels, planes = _roof_partition(footprint, roof)
        vertices, faces, roles = extrude_lod22(partition, labels, planes, footprint, ground)
    heights = {"ground": ground, "eave": eave, "ridge": float(np.max(vertices[:, 2])), "rebuilt": True}
    inset = _inset_mesh(footprint, ground, roof, facade) if facade else None
    if inset is not None:
        vertices, faces, roles, outline = inset
        heights["facade_inset"] = {"applied": True, "facade_area_m2": round(float(outline.area), 2),
                                   "outline_area_m2": round(float(footprint.area), 2),
                                   "facade_ring": np.asarray(outline.exterior.coords)[:-1, :2].round(4).tolist()}
    return BuildingModel(int(building_id), "2.2", vertices, faces, roles, "ok", "rebuilt by the AI review", heights=heights)


def _merged_footprint(ctx: Any, ids: list[str]) -> Polygon | None:
    parts = [p for p in (_footprint_of(ctx.scene.elements[i]) for i in ids if i in ctx.scene.elements) if p is not None]
    if not parts:
        return None
    union = unary_union(parts).buffer(0.6, join_style=2).buffer(-0.6, join_style=2)
    pieces = [p for p in getattr(union, "geoms", [union]) if isinstance(p, Polygon)]
    return Polygon(max(pieces, key=lambda p: p.area).exterior) if pieces else None


def _cloud(ctx: Any) -> Any:
    """The point cloud of the edit: the one the caller passed, else the project's working cloud (cached per file
    version; the review never passed it to ``rebuild_building``, so no rebuild was ever measured against its
    roof points).  None without a project / cloud."""
    cloud = getattr(ctx, "cloud", None)
    if cloud is not None:
        return cloud
    project = getattr(ctx, "project", None)
    if project is None or getattr(ctx, "replay", False):  # a replay (history, scene step) never loads the cloud
        return None
    try:
        from samcloud.assistant.domains.outdoor_cloud import OutdoorCloud

        ctx.cloud = OutdoorCloud.load(project)
        return ctx.cloud
    except Exception:  # noqa: BLE001 - no cloud: the geometry checks decide alone
        return None


def _geometry_scores(building_id: str, scene: Any) -> dict:
    """The geometry checks (roof holes, sharp corners, straight facades) of one building in ``scene``."""
    from samcloud.assistant.quality import outdoor_geometry as G
    from samcloud.assistant.quality.outdoor import OutdoorContext

    keep = {building_id} | {e.id for e in scene.elements.values() if getattr(e, "building_id", None) == building_id}
    sub = scene.model_copy(update={"elements": {k: v for k, v in scene.elements.items() if k in keep or _oe().kind_of(v) in ("terrain",)}})
    qctx = OutdoorContext(scene=sub)
    out: dict = {}
    for name, fn in (("roof_holes", G.check_roof_holes), ("corners_sharp", G.check_corners_sharp),
                     ("facade_straight", G.check_facade_straight)):
        try:
            out[name] = round(float(fn(qctx).score), 3)
        except Exception:  # noqa: BLE001 - skipped / no data
            out[name] = None
    return out


def _roof_points(cloud: Any, area: Polygon) -> np.ndarray:
    """Roof-class points (local xyz) of the cloud inside ``area``."""
    import shapely

    from samcloud.assistant.quality.outdoor_fit import ROOF_CODES, _points

    x0, y0, x1, y1 = area.bounds
    xyz, _cls = _points(cloud, x0, x1, y0, y1, ROOF_CODES)
    return xyz[shapely.contains_xy(area, xyz[:, 0], xyz[:, 1])] if len(xyz) else np.zeros((0, 3))


def _roof_fit(building: Any, points: np.ndarray) -> dict:
    """Roof RMSE of ``building`` against ``points`` where it has a roof, and the share of the points it covers."""
    from samcloud.assistant.quality.outdoor_geometry import _mesh as mesh_of, _roof_sampler

    if not len(points):
        return {"roof_rmse_m": None, "roof_cover": None}
    z = np.asarray(_roof_sampler(*mesh_of(building))(points[:, :2]), dtype=float)
    ok = np.isfinite(z)
    if not ok.any():
        return {"roof_rmse_m": None, "roof_cover": 0.0}
    return {"roof_rmse_m": round(float(np.sqrt(np.mean((points[ok, 2] - z[ok]) ** 2))), 3), "roof_cover": round(float(ok.mean()), 3)}


def _measure(ctx: Any, building_id: str, scene: Any, reference: Polygon | None = None) -> dict:
    """Roof fit against the roof points (cloud) plus the geometry checks of one building in ``scene``.

    ``reference`` is the plan area whose roof points are compared (the old and the new model are measured on the
    SAME points, the union of both footprints, so a smaller outline cannot hide bad points); default its own footprint."""
    building = scene.elements[building_id]
    out = _geometry_scores(building_id, scene)
    cloud = _cloud(ctx)
    if cloud is not None:
        try:
            area = reference if reference is not None else _footprint_of(building)
            points = _roof_points(cloud, area)
            if len(points) >= 20:
                out.update(_roof_fit(building, points))
                out["roof_points"] = int(len(points))
                out["point_spacing_m"] = round(float(math.sqrt(max(area.area, 1e-6) / len(points))), 3)
        except Exception:  # noqa: BLE001
            out["roof_rmse_m"] = None
    return out


GEOMETRY_KEYS = ("roof_holes", "corners_sharp", "facade_straight")
COVER_DROP = 0.15        # the new roof may cover this share less of the measured roof points
GEOMETRY_DROP = 0.05     # a geometry check may lose this much


def worse_tolerance(measure: dict) -> float:
    """Allowed roof RMSE increase: ``WORSE_RMSE_M`` or 1.5 point spacings (sparse clouds measure coarser), at most 0.25 m."""
    spacing = float(measure.get("point_spacing_m") or 0.0)
    return float(min(max(WORSE_RMSE_M, 1.5 * spacing), 0.25))


def worse_reasons(new: dict, old: dict) -> list[str]:
    """What got worse from ``old`` to ``new`` (same measurements, same reference points; empty = not worse)."""
    reasons: list[str] = []
    if new.get("roof_rmse_m") is not None and old.get("roof_rmse_m") is not None:
        tolerance = worse_tolerance(new)
        if new["roof_rmse_m"] > old["roof_rmse_m"] + tolerance:
            reasons.append(f"roof RMSE {new['roof_rmse_m']:.2f} m vs {old['roof_rmse_m']:.2f} m now (tolerance {tolerance:.2f} m, "
                           f"{new.get('roof_points', 0)} roof points)")
    if new.get("roof_cover") is not None and old.get("roof_cover") is not None and new["roof_cover"] < old["roof_cover"] - COVER_DROP:
        reasons.append(f"the roof covers {100 * new['roof_cover']:.0f} % of the measured roof points vs {100 * old['roof_cover']:.0f} % now")
    have_fit = new.get("roof_rmse_m") is not None and old.get("roof_rmse_m") is not None
    for key in GEOMETRY_KEYS:
        a, b = new.get(key), old.get(key)
        if a is None or b is None:
            continue
        if a < b - (GEOMETRY_DROP if have_fit else 1e-6):
            reasons.append(f"{key} {a:.2f} vs {b:.2f} now")
    if have_fit and reasons and all(not r.startswith(("roof RMSE", "the roof covers")) for r in reasons):
        improved = new["roof_rmse_m"] < old["roof_rmse_m"] - worse_tolerance(new)
        if improved:  # a clearly better roof fit outweighs a small geometry check loss
            return []
    return reasons


def _worse(new: dict, old: dict) -> str | None:
    reasons = worse_reasons(new, old)
    return "; ".join(reasons) if reasons else None


def _rehost_windows(scene: Any, old_ids: set[str], building_id: str, footprint: Polygon, top_z: float | None = None,
                    roof_fn: Any = None) -> tuple[list, int]:
    """Windows AND doors of the old building(s) projected onto the nearest parallel new facade plane (same sill /
    head); returns (elements, dropped).  Doors used to be dropped by every rebuild.

    A facade the rebuild moves (outline from the photos, the facade inset onto the wall points) may lie further
    than ``WINDOW_REHOST_M`` from the old wall: an opening whose span overlaps a parallel new edge by at least half its
    width joins it up to ``WINDOW_REHOST_FAR_M`` away; the span is clipped to the edge and the head to ``top_z`` (the new
    roof), so no opening sticks out of its wall."""
    from samcloud.bim.core.model import DoorElement, DoorParams, OpeningElement, WallElement, WindowElement
    from samcloud.outdoor_model.buildings import facade_window_elements

    items = list(scene.elements.values())
    by_id = {getattr(item, "id", None): item for item in items}
    records = []
    for filling in items:
        if not isinstance(filling, (WindowElement, DoorElement)):
            continue
        opening = by_id.get(filling.params.opening_id)
        host = by_id.get(opening.params.host_wall_id) if isinstance(opening, OpeningElement) else None
        if not isinstance(host, WallElement) or host.building_id not in old_ids:
            continue
        a, b = np.asarray(host.params.start, float), np.asarray(host.params.end, float)
        direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        centre, width = float(opening.params.position_along_axis), float(opening.params.width)
        sill = float(host.params.base_offset) + float(opening.params.sill_height)
        records.append({"door": isinstance(filling, DoorElement), "p0": a + direction * (centre - width / 2.0),
                        "p1": a + direction * (centre + width / 2.0), "sill_z": sill, "head_z": sill + float(opening.params.height)})
    ring = np.asarray(footprint.exterior.coords)[:-1, :2]
    if not Polygon(ring).exterior.is_ccw:
        ring = ring[::-1]
    out, dropped = [], 0
    for number, record in enumerate(records):
        p0, p1 = np.asarray(record["p0"], float)[:2], np.asarray(record["p1"], float)[:2]
        mid = (p0 + p1) / 2.0
        width = max(float(np.linalg.norm(p1 - p0)), 1e-9)
        direction = (p1 - p0) / width
        best = None
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            edge = b - a
            length = float(np.linalg.norm(edge))
            if length < 0.5 or abs(float(edge @ direction)) / length < math.cos(math.radians(15.0)):
                continue
            unit = edge / length
            t = float(np.clip((mid - a) @ unit, 0.0, length))
            distance = float(np.linalg.norm(mid - (a + unit * t)))
            t0, t1 = sorted((float((p0 - a) @ unit), float((p1 - a) @ unit)))
            overlap = (min(t1, length) - max(t0, 0.0)) / width
            if (distance <= WINDOW_REHOST_M or (distance <= WINDOW_REHOST_FAR_M and overlap >= 0.5)) and (best is None or distance < best[0]):
                best = (distance, a, b, unit, length)
        if best is None:
            dropped += 1
            continue
        _d, a, b, unit, length = best
        t0, t1 = sorted((float((p0 - a) @ unit), float((p1 - a) @ unit)))
        t0, t1 = max(t0, min(EDGE_CLEAR_M, length / 2.0)), min(t1, max(length - EDGE_CLEAR_M, length / 2.0))
        sill, head = float(record["sill_z"]), float(record["head_z"])
        roof_here = None
        if roof_fn is not None:  # the roof just inside the wall above the opening (a gable house: eave wall lower than the ridge)
            probe = a + unit * (t0 + t1) / 2.0 - np.array((unit[1], -unit[0])) * 0.3
            value = float(np.asarray(roof_fn(probe.reshape(1, 2)), float).reshape(-1)[0])
            roof_here = value if np.isfinite(value) else None
        limit = roof_here if roof_here is not None else top_z
        if limit is not None:
            head = min(head, float(limit) - EDGE_CLEAR_M)
        if t1 - t0 < MIN_OPENING_M or head - sill < MIN_OPENING_M:
            dropped += 1
            continue
        q0, q1 = a + unit * t0, a + unit * t1
        outward = np.array((unit[1], -unit[0]))
        made = facade_window_elements(building_id, f"r{number}", a, b, q0, q1, sill, head,
                                      base_z=sill - (0.0 if record["door"] else 1.0), source="rebuild", outward=outward)
        if record["door"]:
            host, opening, window = made
            opening = opening.model_copy(update={"name": "door opening"})
            door = DoorElement(id=window.id.replace("-window", "-door"), name="Door", building_id=building_id,
                               params=DoorParams(opening_id=opening.id), param_origin=dict(window.param_origin),
                               evidence=dict(window.evidence), status=window.status)
            made = [host, opening, door]
        out.extend(made)
    return out, dropped


# ---------------------------------------------------------------------------------------------------------- the op

STEPS = ("start", "status", "footprint", "roof", "parapet", "openings", "undo", "cancel", "commit")
STEP_KEYS = {"merge", "polygon", "arcs", "type", "levels", "eave_z", "eave_height_m", "slope_deg", "ridge_z", "ridge_direction_deg",
             "height_m", "width_m", "edges", "mode"}
EXAMPLE_CALL = ('{"target": "building-1", "steps": [{"step": "start"}, {"step": "footprint", "polygon": [[e, n], ...]}, '
                '{"step": "roof", "type": "flat", "eave_z": 451.2}, {"step": "commit"}], "reason": "..."}')
STAGED_NOTE = ("rebuild of {id} is in this turn's proposal (not final yet): the turn's CAD QA decides at the end of the turn; "
               "the draft stays stored, so after a QA veto the same draft can be committed again (step 'commit' or 'status').")


def _draft_store(ctx: Any):
    project = getattr(ctx, "project", None)
    if project is None:
        return None
    from samcloud.assistant.paths import assistant_dir

    return assistant_dir(project, "site") / "rebuild_drafts.json"


def _stored_draft(ctx: Any, building_id: str) -> dict | None:
    path = _draft_store(ctx)
    if path is None or not path.is_file():
        return None
    try:
        import json

        value = json.loads(path.read_text(encoding="utf-8")).get(str(building_id))
    except Exception:  # noqa: BLE001 - an unreadable store is empty
        return None
    return copy.deepcopy(value) if isinstance(value, dict) else None


def _store_draft(ctx: Any, building_id: str, draft: dict | None) -> None:
    """Keep the draft between turns and batches (a turn the QA rejected lost every draft); never in a replay."""
    if getattr(ctx, "replay", False):
        return
    path = _draft_store(ctx)
    if path is None:
        return
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if draft is None:
            data.pop(str(building_id), None)
        else:
            data[str(building_id)] = draft
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False, default=float), encoding="utf-8")
        temporary.replace(path)
    except Exception:  # noqa: BLE001 - the draft still lives in the proposal
        pass


def _bad(message: str, param: str) -> EditError:
    oe = _oe()
    return EditError(f"{message} Example call: {EXAMPLE_CALL}", key=oe.BAD_PARAMS_KEY, params={"param": param})


def _apply_step(ctx: Any, building: Any, draft: dict | None, step: str, params: dict) -> tuple[dict | None, str]:
    """One draft step on ``draft`` (a copy); returns (new draft, note).  ``commit`` / ``status`` / ``cancel`` are handled
    by the caller."""
    oe = _oe()
    if step == "start":
        merge = [str(i) for i in params.get("merge") or []]
        for other in merge:
            ctx.get(other, "building")
        footprint = _merged_footprint(ctx, [building.id, *merge])
        if footprint is None:
            raise EditError(f"{building.id} has no footprint to start a rebuild from.", key=oe.GEOMETRY_KEY, params={"id": building.id})
        heights = oe.building_heights(building)
        return ({"merge": merge, "history": [], "footprint": np.asarray(footprint.exterior.coords)[:-1, :2].round(4).tolist(),
                 "roof": {"type": "flat", "eave": heights["eave"]}, "parapet": None, "openings": "keep", "ground": heights["ground"]},
                "draft started from the current outline")
    if draft is None:
        raise EditError(f"{building.id} has no rebuild draft: begin with step 'start' (or send all steps at once). Example call: "
                        f"{EXAMPLE_CALL}", key=NO_DRAFT_KEY, params={"id": building.id})
    draft = copy.deepcopy(draft)
    if step == "undo":
        if not draft["history"]:
            raise EditError("Nothing to undo in the rebuild draft.", key=NO_DRAFT_KEY, params={"id": building.id})
        return draft["history"].pop() | {"history": draft["history"]}, "last step undone"
    history = draft.pop("history")
    saved = copy.deepcopy(draft)
    if step == "footprint":
        if params.get("polygon") is None:
            raise _bad("Step 'footprint' needs 'polygon' (LV95 [[e, n], ...], at least 3 points).", "polygon")
        polygon = oe._polygon_arg(ctx, params.get("polygon"))
        draft["footprint"] = np.asarray(polygon.exterior.coords)[:-1, :2].round(4).tolist()
        if params.get("arcs"):
            draft["arcs"] = params["arcs"]
        note = f"outline with {len(draft['footprint'])} corners, {polygon.area:.1f} m2"
    elif step == "roof":
        kind = str(params.get("type") or draft["roof"].get("type", "flat"))
        if kind not in ROOF_TYPES:
            raise _bad(f"Roof 'type' must be one of {', '.join(ROOF_TYPES)}.", "type")
        roof = {"type": kind, "eave": draft["roof"]["eave"]}
        if oe._number(params, "eave_z") is not None:
            roof["eave"] = float(oe._number(params, "eave_z")) - float(ctx.offset[2])
        elif oe._number(params, "eave_height_m") is not None:
            roof["eave"] = float(draft["ground"]) + float(oe._number(params, "eave_height_m"))
        if kind != "flat_multi" and roof["eave"] < float(draft["ground"]) + 2.0:
            raise EditError(f"The eave must lie at least 2 m above the ground ({float(draft['ground']) + float(ctx.offset[2]):.2f} LN02).",
                            key=oe.INVALID_KEY, params={"name": "eave_z", "value": round(roof["eave"] + float(ctx.offset[2]), 2), "min": None, "max": None})
        for key in ("slope_deg", "ridge_direction_deg"):
            if oe._number(params, key) is not None:
                roof[key] = float(oe._number(params, key))
        if oe._number(params, "ridge_z") is not None:
            roof["ridge_z"] = float(oe._number(params, "ridge_z")) - float(ctx.offset[2])
        if kind == "flat_multi":
            roof["levels"] = _levels_arg(ctx, draft, params.get("levels"))
            roof["eave"] = min(level["z"] for level in roof["levels"])
        draft["roof"] = roof
        note = f"{kind} roof, eave {roof['eave'] + float(ctx.offset[2]):.2f} LN02"
        if kind == "flat_multi":
            note += ", levels " + ", ".join(f"{level['z'] + float(ctx.offset[2]):.2f}" for level in roof["levels"])
    elif step == "parapet":
        height = float(oe._number(params, "height_m") or 0.0)
        draft["parapet"] = None if height <= 0 else {"height_m": height, "width_m": float(oe._number(params, "width_m") or 0.25),
                                                    "edges": params.get("edges", "all")}
        note = "no parapet" if height <= 0 else f"parapet {height:.2f} m"
    elif step == "openings":
        draft["openings"] = "none" if str(params.get("mode") or "keep") == "none" else "keep"
        note = f"openings {draft['openings']}"
    else:
        raise _bad(f"Unknown step {step!r}: use one of {', '.join(STEPS)}.", "step")
    history.append(saved)
    draft["history"] = history
    return draft, note


def _levels_arg(ctx: Any, draft: dict, value: Any) -> list[dict]:
    """The levels of a ``flat_multi`` roof: given ``[{"polygon": [[e, n], ...], "z": LN02}, ...]`` or, without
    ``levels``, measured from the roof points of the draft outline (:func:`roof_levels_from_points`)."""
    oe = _oe()
    footprint = Polygon(draft["footprint"])
    if value:
        levels = []
        for item in value if isinstance(value, list) else []:
            if not isinstance(item, dict) or item.get("z") is None:
                raise _bad("Each level of a 'flat_multi' roof needs 'polygon' (LV95 [[e, n], ...]) and 'z' (LN02).", "levels")
            polygon = oe._polygon_arg(ctx, item.get("polygon")) if item.get("polygon") is not None else footprint
            levels.append({"polygon": np.asarray(polygon.exterior.coords)[:-1, :2].round(4).tolist(),
                           "z": oe._number(item, "z") - float(ctx.offset[2])})
        if not levels:
            raise _bad("'levels' must be a list of {polygon, z}.", "levels")
    else:
        cloud = _cloud(ctx)
        if cloud is None:
            raise _bad("A 'flat_multi' roof without 'levels' needs the point cloud; give the levels ([{polygon, z}, ...]).", "levels")
        levels = roof_levels_from_points(footprint, _roof_points(cloud, footprint))
        if not levels:
            raise _bad("No roof levels found in the roof points of this outline; give the levels explicitly.", "levels")
    for level in levels:
        if level["z"] < float(draft["ground"]) + 2.0:
            raise EditError(f"Every roof level must lie at least 2 m above the ground ({float(draft['ground']) + float(ctx.offset[2]):.2f} LN02).",
                            key=oe.INVALID_KEY, params={"name": "z", "value": round(level["z"] + float(ctx.offset[2]), 2), "min": None, "max": None})
    return sorted(levels, key=lambda level: level["z"])


def _op_rebuild_building(ctx: Any, op: EditOp) -> list[Change]:
    oe = _oe()
    building = ctx.get(op.target, "building")
    before = oe.snapshot(ctx.scene, building)
    ctx.rebuild_facade = op.params.get("_facade") if isinstance(op.params.get("_facade"), dict) else None  # Replay
    ctx.rebuild_roof_form = op.params.get("_roof_form") if isinstance(op.params.get("_roof_form"), dict) else None
    steps = op.params.get("steps")
    if steps is not None:
        if op.params.get("step") is not None:
            raise _bad("Give either 'step' or 'steps', not both.", "steps")
        if not isinstance(steps, list) or not steps or not all(isinstance(item, dict) for item in steps):
            raise _bad("'steps' must be a non-empty list of step objects.", "steps")
        sequence = []
        for index, item in enumerate(steps):
            name = str(item.get("step") or "")
            unknown = sorted(k for k in item if k not in STEP_KEYS | {"step", "reason", "evidence"})
            if unknown:
                raise _bad(f"Unknown parameter(s) {', '.join(unknown)} in steps[{index}].", "steps")
            if name not in STEPS:
                raise _bad(f"steps[{index}]: unknown step {name!r}; use one of {', '.join(STEPS)}.", "steps")
            if name in ("commit", "cancel", "status") and index != len(steps) - 1:
                raise _bad(f"steps[{index}]: '{name}' must be the last step.", "steps")
            sequence.append((name, {k: v for k, v in item.items() if k in STEP_KEYS}))
    else:
        name = str(op.params.get("step") or "")
        if not name:
            raise _bad("Give 'step' (one step) or 'steps' (all steps in one call).", "step")
        if name not in STEPS:
            raise _bad(f"Unknown step {name!r}: use one of {', '.join(STEPS)}.", "step")
        sequence = [(name, {k: v for k, v in op.params.items() if k in STEP_KEYS})]
    draft = _draft(building)
    restored = False
    if draft is None and sequence[0][0] != "start":
        draft = _stored_draft(ctx, building.id)  # The draft of an earlier turn / batch
        restored = draft is not None
    notes: list[str] = ["draft restored from an earlier turn"] if restored else []
    for name, params in sequence:
        if name == "commit":
            ctx.put(_with_draft(building, draft))
            changes = _commit(ctx, ctx.scene.elements[building.id], draft, before)
            if notes:
                changes[0] = Change(changes[0].element_id, changes[0].kind, changes[0].change, changes[0].before, changes[0].after,
                                    f"{'; '.join(notes)}; {changes[0].note}")
            return changes
        if name == "cancel":
            changed = _with_draft(building, None)
            ctx.put(changed)
            _store_draft(ctx, building.id, None)
            return [Change(building.id, "building", "modified", before, oe.snapshot(ctx.scene, changed), "rebuild draft cancelled")]
        if name == "status":
            if draft is None:
                raise EditError(f"{building.id} has no rebuild draft. Example call: {EXAMPLE_CALL}", key=NO_DRAFT_KEY, params={"id": building.id})
            ctx.put(_with_draft(building, draft))
            ctx.notes.append(f"rebuild draft of {building.id}: {_draft_summary(ctx, draft)}; measured: {_compare_draft(ctx, building, draft)}")
            ctx.resolved["_measure"] = _compare_draft(ctx, building, draft)
            return [Change(building.id, "building", "modified", before, oe.snapshot(ctx.scene, ctx.scene.elements[building.id]),
                           f"rebuild draft status: {_draft_summary(ctx, draft)}")]
        draft, note = _apply_step(ctx, building, draft, name, params)
        notes.append(f"{name}: {note}")
    changed = _with_draft(building, draft)
    ctx.put(changed)
    _store_draft(ctx, building.id, draft)
    measure = {} if getattr(ctx, "replay", False) else _measure_draft(ctx, building, draft)
    ctx.resolved["_measure"] = measure
    return [Change(building.id, "building", "modified", before, oe.snapshot(ctx.scene, changed),
                   f"rebuild draft {'; '.join(notes)} -> {measure} (not built yet: finish with step 'commit')")]


def _draft_summary(ctx: Any, draft: dict) -> str:
    roof = draft.get("roof") or {}
    footprint = Polygon(draft["footprint"]) if len(draft.get("footprint") or []) >= 3 else None
    area = f"{footprint.area:.1f} m2" if footprint is not None and footprint.is_valid else "invalid outline"
    return (f"outline {len(draft.get('footprint') or [])} corners {area}, {roof.get('type', 'flat')} roof eave "
            f"{float(roof.get('eave', 0.0)) + float(ctx.offset[2]):.2f} LN02, parapet {'yes' if draft.get('parapet') else 'no'}, "
            f"openings {draft.get('openings', 'keep')}, merge {draft.get('merge') or []}")


def _compare_draft(ctx: Any, building: Any, draft: dict) -> dict:
    """The draft and the existing building measured the same way: ``{"new", "old", "worse"}``."""
    try:
        scene, _elements, info = _draft_scene(ctx, building, draft)
        reference = _reference_area(ctx, building, draft)
        new = _measure(ctx, building.id, scene, reference)
        old = _measure(ctx, building.id, ctx.scene, reference)
        return {"new": new, "old": old, "worse": worse_reasons(new, old), "openings_carried": info["carried"],
                "openings_dropped": info["dropped"], "facade_inset": info["facade"] is not None}
    except Exception as exc:  # noqa: BLE001 - an unbuildable draft is reported
        return {"error": f"{type(exc).__name__}: {exc}"}


def _reference_area(ctx: Any, building: Any, draft: dict) -> Polygon | None:
    """The union of the old footprint(s) and the draft outline: the plan area both models are measured on."""
    parts = [p for p in (_footprint_of(ctx.scene.elements[i]) for i in [building.id, *draft.get("merge", [])]
                         if i in ctx.scene.elements) if p is not None]
    outline = Polygon(draft["footprint"])
    if outline.is_valid and not outline.is_empty:
        parts.append(outline)
    union = unary_union(parts) if parts else None
    return None if union is None or union.is_empty else union


def _facade_of(ctx: Any, footprint: Polygon, draft: dict) -> dict | None:
    """The measured facade of the draft outline: the one stored in the op (a replay never loads the cloud and
    must rebuild the committed walls), else measured from the cloud and remembered for the op's history."""
    from samcloud.buildings.overhang import ccw_ring

    stored = getattr(ctx, "rebuild_facade", None)
    ring = ccw_ring(footprint)
    if isinstance(stored, dict):
        known = np.asarray(stored.get("ring") or [], float)
        if known.shape == ring.shape and float(np.abs(known - ring).max()) <= 1e-3:
            return stored
    if getattr(ctx, "replay", False):
        return None
    try:
        facade = measure_facade(_cloud(ctx), footprint, float(draft["ground"]), draft["roof"])
    except Exception:  # noqa: BLE001 - no measurable facade: walls on the outline as before
        facade = None
    if facade is not None:
        ctx.rebuild_facade = facade  # status + commit of one call measure once
    return facade


def _draft_scene(ctx: Any, building: Any, draft: dict) -> tuple[Any, list, dict]:
    """A scene copy with the draft built in place of the old building(s); returns (scene, new elements, info) with
    info ``{"facade", "carried", "dropped"}`` (the measured facade and the openings carried over / dropped)."""
    from samcloud.drone.contracts import load_drone_config
    from samcloud.outdoor_model.buildings import build_building_elements, parapet_elements

    footprint = Polygon(draft["footprint"])
    if not footprint.exterior.is_ccw:
        footprint = Polygon(list(footprint.exterior.coords)[::-1])
    number = int(str(building.id).rsplit("-", 1)[-1]) if str(building.id).rsplit("-", 1)[-1].isdigit() else 0
    facade = _facade_of(ctx, footprint, draft)
    model = build_model(number, footprint, float(draft["ground"]), draft["roof"], facade=facade)
    inset = (model.heights or {}).get("facade_inset") or {}
    wall_outline = Polygon(inset["facade_ring"]) if inset.get("facade_ring") else footprint
    info = {"facade": facade if inset.get("applied") else None, "carried": 0, "dropped": 0}
    elements, _qa = build_building_elements([model], {}, {}, config=load_drone_config())
    elements = [e.model_copy(update={"id": building.id if e.id == f"building-{number}" else e.id.replace(f"building-{number}", building.id),
                                     "building_id": None if e.id == f"building-{number}" else building.id}) for e in elements]
    new_building = next(e for e in elements if e.id == building.id)
    new_building = new_building.model_copy(update={"name": building.name, "tag": building.tag,
                                                   "evidence": {**(new_building.evidence or {}), "rebuilt": True, "source": "assistant"}})
    if draft.get("arcs"):
        new_building = new_building.model_copy(update={"params": new_building.params.model_copy(update={"outline_arcs": draft["arcs"]})})
    elements = [new_building if e.id == building.id else e for e in elements]
    parapet = draft.get("parapet")
    if parapet and draft["roof"].get("type", "flat") in ("flat", "flat_multi"):
        ring = np.asarray(footprint.exterior.coords)[:-1, :2]
        edges = range(len(ring)) if parapet.get("edges", "all") == "all" else [int(i) % len(ring) for i in parapet["edges"]]
        def edge_roof_z(i: int) -> float:  # On a flat_multi roof the parapet stands on the level at its edge
            levels = draft["roof"].get("levels") or []
            middle = (ring[i] + ring[(i + 1) % len(ring)]) / 2.0
            on = [float(level["z"]) for level in levels if Polygon(level["polygon"]).buffer(0.5).contains(Point(*middle))]
            return max(on) if on else float(draft["roof"]["eave"])

        items = [{"edge": i, "start": ring[i].tolist(), "end": ring[(i + 1) % len(ring)].tolist(), "roof_z": edge_roof_z(i),
                  "top_z": edge_roof_z(i) + float(parapet["height_m"]), "width": float(parapet["width_m"]), "evidence": "assumed"}
                 for i in edges]
        elements += parapet_elements(items, building.id)
    old_ids = {building.id, *draft.get("merge", [])}
    if draft.get("openings", "keep") == "keep":
        from samcloud.assistant.quality.outdoor_geometry import _roof_sampler

        windows, dropped = _rehost_windows(ctx.scene, old_ids, building.id, wall_outline, top_z=float(np.max(model.vertices[:, 2])),
                                           roof_fn=_roof_sampler(np.asarray(model.vertices, float), np.asarray(model.faces, int),
                                                                 np.asarray(model.face_roles)))
        elements += windows
        info["carried"] = sum(1 for e in windows if _oe().kind_of(e) in ("window", "door"))
        info["dropped"] = dropped
    scene = ctx.scene.model_copy(deep=False)
    kept = {k: v for k, v in scene.elements.items() if k not in old_ids and getattr(v, "building_id", None) not in old_ids}
    kept.update({e.id: e for e in elements})
    return scene.model_copy(update={"elements": kept}), elements, info


def _fill_old_cutout(vertices: np.ndarray, triangles: np.ndarray, old_prints: list, new_prints: list) -> tuple[np.ndarray, np.ndarray, int]:
    """Close the terrain where the old building stood and the new outline does not: every terrain hole loop
    (boundary edges used once) that lies on an old wall-foot footprint is re-triangulated (constrained Delaunay) minus
    the new footprint.  The loop's own vertices are reused (exact, watertight with the terrain around); vertices the
    new outline adds take the inverse-distance height of the loop.  Returns (vertices, triangles, triangles added).
    Replay of a drone test project: a building drawn 0.5 m smaller on one side opened ``outdoor.surface_no_holes`` (1.00 -> 0.99)."""
    import shapely
    from shapely.geometry import Polygon as _Polygon

    old = shapely.union_all([p for p in old_prints if p is not None and not p.is_empty]) if old_prints else None
    new = shapely.union_all([p for p in new_prints if p is not None and not p.is_empty]) if new_prints else None
    if old is None or old.is_empty or (new is not None and not old.difference(new).area > 0.05):
        return vertices, triangles, 0
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    if not len(boundary):
        return vertices, triangles, 0
    from collections import defaultdict

    neighbours: dict[int, list[int]] = defaultdict(list)
    for a, b in boundary:
        neighbours[int(a)].append(int(b))
        neighbours[int(b)].append(int(a))
    seen: set[int] = set()
    added_v: list[tuple[float, float, float]] = []
    added_t: list[tuple[int, int, int]] = []
    key = {(round(float(x), 6), round(float(y), 6)): i for i, (x, y, _z) in enumerate(vertices)}
    for start in list(neighbours):
        if start in seen or len(neighbours[start]) != 2:
            continue
        loop, previous, current = [start], None, start
        while True:  # walk the loop (vertices of degree 2 only; a pinched loop is left alone)
            seen.add(current)
            following = [n for n in neighbours[current] if n != previous]
            if not following or len(neighbours[current]) != 2:
                loop = []
                break
            previous, current = current, following[0]
            if current == start:
                break
            loop.append(current)
        if len(loop) < 3:
            continue
        hole = _Polygon(vertices[loop, :2])
        if not hole.is_valid or hole.area < 0.05 or hole.area > 1.5 * old.area + 1.0 or hole.intersection(old).area < 0.8 * hole.area:
            continue  # the outer terrain boundary or a hole of something else
        region = hole.difference(new) if new is not None else hole
        if region.is_empty or region.area < 0.05:
            continue
        ring_xy, ring_z = vertices[loop, :2], vertices[loop, 2]
        for triangle in shapely.constrained_delaunay_triangles(region).geoms:
            corners = np.asarray(triangle.exterior.coords, dtype=float)[:3]
            if abs(_cross(corners)) < 1e-9:
                continue
            ids = []
            for x, y in corners:
                k = (round(float(x), 6), round(float(y), 6))
                if k not in key:
                    d = np.hypot(ring_xy[:, 0] - x, ring_xy[:, 1] - y)
                    w = 1.0 / np.maximum(d, 1e-3) ** 2
                    key[k] = len(vertices) + len(added_v)
                    added_v.append((float(x), float(y), float(np.sum(w * ring_z) / np.sum(w))))
                ids.append(key[k])
            added_t.append(tuple(ids) if _cross(corners) > 0 else (ids[0], ids[2], ids[1]))
    if not added_t:
        return vertices, triangles, 0
    out_v = np.vstack([vertices, np.asarray(added_v, float).reshape(-1, 3)])
    return out_v, np.vstack([triangles, np.asarray(added_t, np.int64)]), len(added_t)


def _cross(corners: np.ndarray) -> float:
    (a, b, c) = corners[:, :2]
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _cut_terrain(ctx: Any, building: Any, old_prints: list | None = None) -> list[Change]:
    """The terrain ends at the wall foot of the rebuilt building, as the scene step cuts it at every building
    (``build_terrain_elements`` ``footprints``).  A rebuild with a larger outline left 172 m2 terrain inside
    a building of a drone test project and ``outdoor.terrain_in_building`` fell from 0.90 to 0.00, so the score guard took it back.
    Lawn triangle indices follow the cut; degenerate cut triangles are dropped like in the scene step.  Where the new
    outline no longer covers the old cut-out (:func:`_fill_old_cutout`), the terrain closes over it first."""
    from samcloud.outdoor_model.terrain import (LAWN_TRIANGLE_KEY, MIN_TRIANGLE_ANGLE_DEG, MIN_TRIANGLE_AREA_M2, _orient_ccw,
                                                settle_wall_band, triangle_quality, wall_footprints)
    from samcloud.terrain.footprints import cut_footprints

    oe = _oe()
    prints = wall_footprints([building])
    changes: list[Change] = []
    for terrain in oe.elements_of(ctx.scene, "terrain") if prints else []:
        vertices = np.asarray(terrain.params.vertices, dtype=float)
        triangles = np.asarray(terrain.params.triangles, dtype=np.int64).reshape(-1, 3)
        if not len(triangles):
            continue
        evidence = dict(terrain.evidence or {})
        lawn = np.zeros(len(triangles), dtype=np.int64)
        lawn[[int(i) for i in evidence.get(LAWN_TRIANGLE_KEY) or [] if 0 <= int(i) < len(triangles)]] = 1
        vertices, triangles, filled = _fill_old_cutout(vertices, triangles, old_prints, prints)
        lawn = np.concatenate((lawn, np.zeros(len(triangles) - len(lawn), dtype=np.int64)))
        cut_v, cut_t, cut_l, report = cut_footprints(vertices, triangles, prints, labels=lawn)
        report = {**report, "filled": filled}
        if report["removed"] or report["clipped"] or filled:
            # the fill and the cut can make a second vertex at the same plan position: weld them (watertight terrain)
            keys = np.rint(np.asarray(cut_v)[:, :2] / 1e-5).astype(np.int64)
            _unique, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            cut_v, cut_t = np.asarray(cut_v)[first], inverse.reshape(-1)[np.asarray(cut_t)]
            keep = (cut_t[:, 0] != cut_t[:, 1]) & (cut_t[:, 1] != cut_t[:, 2]) & (cut_t[:, 0] != cut_t[:, 2])
            cut_t, cut_l = cut_t[keep], np.asarray(cut_l)[keep]
            area, angle = triangle_quality(cut_v, cut_t)
            good = (area >= MIN_TRIANGLE_AREA_M2) & (angle >= MIN_TRIANGLE_ANGLE_DEG)
            cut_t, cut_l = _orient_ccw(cut_v, cut_t[good]), np.asarray(cut_l)[good]
            used, inverse = np.unique(cut_t.ravel(), return_inverse=True)
            cut_v, cut_t = cut_v[used], inverse.reshape(cut_t.shape)
        # the new wall foot runs over terrain that stood under / beside the old walls: lower the raised strip along it like
        # the buildings step does (wall-foot settle; vertices shared with pavement stay, the pavement stays flush)
        paved = {(int(round(float(x) * 1000.0)), int(round(float(y) * 1000.0)))
                 for pavement in oe.elements_of(ctx.scene, "pavement") for x, y, _z in pavement.params.vertices}
        cut_v, settled = settle_wall_band(cut_v, cut_t, np.zeros(len(cut_t), dtype=np.int64), prints, keep_xy=paved,
                                          settings=_settle_settings())
        if not (report["removed"] or report["clipped"] or settled["lowered"] or filled):
            continue
        evidence[LAWN_TRIANGLE_KEY] = [int(i) for i in np.flatnonzero(np.asarray(cut_l) == 1)]
        evidence["rebuild_cut"] = {**report, "settled": int(settled["lowered"]), "building": building.id}
        changed = terrain.model_copy(update={"params": terrain.params.model_copy(update={
            "vertices": [tuple(map(float, v)) for v in cut_v], "triangles": [tuple(map(int, t)) for t in cut_t]}), "evidence": evidence})
        ctx.put(changed)
        changes.append(Change(terrain.id, "terrain", "modified", oe.snapshot(ctx.scene, terrain), oe.snapshot(ctx.scene, changed),
                              f"terrain cut at the wall foot of the rebuilt {building.id} ({report['removed']} triangles removed, "
                              f"{report['clipped']} clipped, {settled['lowered']} wall-foot vertices settled)"))
    return changes


def _roof_form_record(ctx: Any, building: Any, draft: dict) -> dict | None:
    """The ``roof_form_fit`` record of the rebuilt roof (Poisson building mesh of its points against the new
    BIM roof, :func:`samcloud.buildings.roof_form.roof_form_fit`).  The rebuilt model carried no record, so the building
    left ``outdoor.roof_form_fit`` and the mean jumped (replay: 0.66 -> 0.60, a guard regression).  None without
    cloud / points or with ``buildings.roof_form`` off."""
    import shapely

    from samcloud.assistant.quality.outdoor_fit import ROOF_CODES, _points
    from samcloud.buildings.overhang import BUILDING_FACADE_CODES
    from samcloud.buildings.roof_form import building_mesh, roof_form_fit, roof_form_settings
    from samcloud.drone.contracts import load_drone_config

    cfg = roof_form_settings((load_drone_config().get("buildings") or {}).get("roof_form"))
    cloud = _cloud(ctx)
    if not cfg.get("enabled") or cloud is None:
        return None
    try:
        area = Polygon(draft["footprint"]).buffer(0.5, join_style=2)
        x0, y0, x1, y1 = area.bounds
        xyz, _classes = _points(cloud, x0, x1, y0, y1, tuple(ROOF_CODES) + tuple(BUILDING_FACADE_CODES))
        xyz = xyz[shapely.contains_xy(area, xyz[:, 0], xyz[:, 1])] if len(xyz) else xyz
        mesh = building_mesh(xyz, cfg) if len(xyz) >= 200 else None
        if mesh is None:
            return None
        p = building.params
        fit = roof_form_fit(mesh, np.asarray(p.vertices, float), np.asarray(p.triangles, np.int64),
                            np.asarray(p.face_roles or [1] * len(p.triangles)), float(draft["ground"]))
    except Exception:  # noqa: BLE001 - no record: the check leaves the building out as before
        return None
    return {"form": draft["roof"].get("type", "flat"), "applied": True, "source": "rebuild", "roof_form_fit": fit}


def _settle_settings() -> dict:
    """``terrain.wall_foot_settle`` of the config (the buildings step's settings; outside the footprint only)."""
    from samcloud.drone.contracts import load_drone_config

    return {**((load_drone_config().get("terrain") or {}).get("wall_foot_settle") or {}), "inside": False}


def _measure_draft(ctx: Any, building: Any, draft: dict) -> dict:
    """The draft measured against the existing building on the same reference points (``{"new", "old", "worse"}``)."""
    return _compare_draft(ctx, building, draft)


def _commit(ctx: Any, building: Any, draft: dict | None, before: dict) -> list[Change]:
    oe = _oe()
    if draft is None:
        raise EditError(f"{building.id} has no rebuild draft. Example call: {EXAMPLE_CALL}", key=NO_DRAFT_KEY, params={"id": building.id})
    try:
        scene, elements, info = _draft_scene(ctx, building, draft)
    except Exception as exc:  # noqa: BLE001
        raise EditError(f"The rebuild draft cannot be built ({type(exc).__name__}: {exc}); fix the outline (step 'footprint': "
                        "a simple polygon without self-crossing) and commit again.", key=oe.GEOMETRY_KEY, params={"id": building.id}) from None
    if getattr(ctx, "replay", False):  # an accepted rebuild is rebuilt as it was (history replay): no new decision
        new, old, reasons = {}, {}, []
    else:
        reference = _reference_area(ctx, building, draft)
        new = _measure(ctx, building.id, scene, reference)
        old = _measure(ctx, building.id, ctx.scene, reference)
        reasons = worse_reasons(new, old)
    if reasons:
        _store_draft(ctx, building.id, draft)  # kept: the model can change it and commit again
        raise EditError(f"The rebuilt {building.id} measures worse than the existing one: {'; '.join(reasons)}. It was not applied; "
                        "the draft stays stored: change the step that caused it (e.g. 'roof' eave_z / type, 'footprint') and commit "
                        "again, or 'cancel'.", key=REBUILD_WORSE_KEY, params={"id": building.id})
    changes: list[Change] = []
    old_ids = {building.id, *draft.get("merge", [])}
    from samcloud.outdoor_model.terrain import wall_footprints

    old_prints = wall_footprints([ctx.scene.elements[i] for i in old_ids if i in ctx.scene.elements])
    for element in list(ctx.scene.elements.values()):
        if element.id in old_ids or getattr(element, "building_id", None) in old_ids:
            if element.id != building.id:
                changes.append(Change(element.id, oe.kind_of(element), "removed", oe.snapshot(ctx.scene, element), None))
            ctx.drop(element.id)
    for other in draft.get("merge", []):
        ctx.scene.buildings.pop(other, None)
    removed = {change.element_id for change in changes}
    for element in elements:
        if element.id in ctx.scene.elements:
            ctx.put(element)
        else:
            ctx.add(element)
        if element.id != building.id:  # The carried openings are reported too (the review read only the removals
            # and concluded "openings keep drops all openings")
            if element.id in removed:
                changes = [c for c in changes if c.element_id != element.id]
            changes.append(Change(element.id, oe.kind_of(element), "modified" if element.id in removed else "added",
                                  None, oe.snapshot(ctx.scene, element)))
    changes += _cut_terrain(ctx, ctx.scene.elements[building.id], old_prints)
    had_record = bool((building.evidence or {}).get("roof_form"))  # a building the check did not measure stays out of its mean
    record = getattr(ctx, "rebuild_roof_form", None) if getattr(ctx, "replay", False) else (
        _roof_form_record(ctx, ctx.scene.elements[building.id], draft) if had_record else None)
    if isinstance(record, dict):
        rebuilt = ctx.scene.elements[building.id]
        ctx.put(rebuilt.model_copy(update={"evidence": {**(rebuilt.evidence or {}), "roof_form": record}}))
        ctx.resolved["_roof_form"] = record  # a replay sets the same record without the cloud
    _store_draft(ctx, building.id, draft)  # until the turn is accepted the draft can be committed again
    ctx.notes.append(STAGED_NOTE.format(id=building.id))
    openings = (f"{info['carried']} windows/doors carried onto the new facades, {info['dropped']} dropped"
                if draft.get("openings", "keep") == "keep" else "openings removed (mode none)")
    walls = "walls on the measured facade (roof overhang as slab)" if info["facade"] is not None else "walls on the outline"
    changes.insert(0, Change(building.id, "building", "modified", before, oe.snapshot(ctx.scene, ctx.scene.elements[building.id]),
                             f"rebuilt ({draft['roof'].get('type')} roof, {len(draft.get('merge', []))} merged; {openings}; {walls}): "
                             f"new {new} vs old {old}"))
    ctx.resolved["_measure"] = {"new": new, "old": old}
    if info["facade"] is not None:
        ctx.resolved["_facade"] = info["facade"]  # a replay rebuilds the same walls without the cloud
    return changes


def rebuild_candidates(scene: Any, cloud: Any = None) -> list[dict]:
    """Buildings the review should consider rebuilding: poor roof closure / corners / facades, or touching buildings (a
    split roof).  ``[{"building", "reasons", "measure"}]``."""
    from samcloud.assistant.quality import outdoor_geometry as G
    from samcloud.assistant.quality.outdoor import OutdoorContext

    oe = _oe()
    out = []
    buildings = oe.elements_of(scene, "building")
    prints = {b.id: _footprint_of(b) for b in buildings}
    for building in buildings:
        reasons = []
        sub = scene.model_copy(update={"elements": {k: v for k, v in scene.elements.items()
                                                    if k == building.id or getattr(v, "building_id", None) == building.id}})
        qctx = OutdoorContext(scene=sub)
        measure = {}
        for name, fn, limit in (("roof_holes", G.check_roof_holes, 0.9), ("corners_sharp", G.check_corners_sharp, 0.8),
                                ("facade_straight", G.check_facade_straight, 0.8)):
            try:
                measure[name] = round(float(fn(qctx).score), 3)
                if measure[name] < limit:
                    reasons.append(name)
            except Exception:  # noqa: BLE001
                continue
        own = prints.get(building.id)
        touching = [b for b, p in prints.items() if b != building.id and own is not None and p is not None and own.distance(p) < 0.5]
        if touching:
            reasons.append("touches " + ", ".join(touching) + " (split roof?)")
        if reasons:
            out.append({"building": building.id, "reasons": reasons, "measure": measure})
    return out


def _step_properties(oe: Any) -> dict:
    return {
        "merge": {"type": "array", "items": {"type": "string"}, "description": "start: further building ids that become part of this one."},
        "polygon": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "minItems": 3,
                    "description": "footprint: the outline, LV95 [[e, n], ...]."},
        "arcs": {"type": "array", "items": {"type": "object"}},
        "type": {"type": "string", "enum": list(ROOF_TYPES)},
        "levels": {"type": "array", "items": {"type": "object", "properties": {
            "polygon": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "minItems": 3},
            "z": {"type": "number"}}, "required": ["z"]},
            "description": "roof flat_multi: flat roof levels [{polygon LV95, z LN02}]; omitted = measured from the roof points."},
        "eave_z": oe._n("roof: wall top / eave LN02 in metres."), "eave_height_m": oe._n("roof: eave height above the ground in metres."),
        "slope_deg": oe._n("roof: slope in degrees."), "ridge_z": oe._n("roof: ridge height LN02 in metres."),
        "ridge_direction_deg": oe._n("roof: ridge direction in degrees (east = 0, counter-clockwise)."),
        "height_m": oe._n("parapet: height in metres (0 = none)."), "width_m": oe._n("parapet: thickness in metres."),
        "edges": {"anyOf": [{"type": "string", "enum": ["all"]}, {"type": "array", "items": {"type": "integer"}}]},
        "mode": {"type": "string", "enum": ["keep", "none"], "description": "openings: keep (windows and doors move onto the new facades) or none."},
    }


def rebuild_spec() -> Any:
    oe = _oe()
    steps_item = {"type": "object", "properties": {"step": {"type": "string", "enum": list(STEPS)}, **_step_properties(oe)},
                  "required": ["step"]}
    return oe._spec(
        "rebuild_building", "building", oe.TIER_FULL, _op_rebuild_building,
        "Rebuild a grossly wrong building (cut in two, wrong outline, wrong roof type) instead of many patches. Best in ONE call "
        "with 'steps' (start, footprint, roof, parapet, openings, commit). status, cancel or commit must be last. "
        "Use absolute heights at least 2 m above ground_ln02 or eave_height_m >= 2. "
        "Or work step by step with 'step': 'start' (merge = further "
        "building ids to join), 'footprint' (polygon LV95), 'roof' (type flat|gable|hip|shed, eave_z LN02 or eave_height_m, "
        "slope_deg or ridge_z, ridge_direction_deg), 'parapet' (height_m, width_m, edges), 'openings' (mode keep|none), 'status' "
        "(the draft and its measurement against the existing building), 'undo', 'cancel', 'commit'. A roof of several flat levels / "
        "steps: 'roof' type flat_multi with 'levels' [{polygon, z}] or without levels (measured from the roof points per level, "
        "steps > 0.2 m never merged); parapets on it with step 'parapet'. Old and new are measured on "
        "the same roof points; commit replaces the old building only when it does not measure worse (else the reasons are "
        "returned and the draft stays). The draft survives between turns. A commit is final only when the turn's CAD QA "
        f"passes. Example: {EXAMPLE_CALL}",
        {"step": {"type": "string", "enum": list(STEPS)}, "steps": {"type": "array", "items": steps_item, "minItems": 1},
         **_step_properties(oe)},
        ())


__all__ = ["DRAFT_KEY", "REBUILD_WORSE_KEY", "build_model", "rebuild_candidates", "rebuild_spec", "review_building_candidates"]


IMPLAUSIBLE_RMSE_M = 1.0   # a building whose roof misses its points by more than this (RMSE) is built wrongly


def review_building_candidates(scene: Any, cloud: Any = None, limit: int = 12, project: Any = None) -> list[dict]:
    """The buildings the automatic review should repair, with the tool to use (provider-independent context rows):
    ``[{"id", "finding", "op"}]`` - roof holes / measured roof without model (close_roof), irregular corners (set_corner),
    kinked facades, implausible roofs or touching buildings of one split roof (rebuild_building), terrain spikes at the
    wall (adjust_terrain).  At most ``limit`` rows (the context budget), the worst first."""
    from samcloud.assistant.quality import outdoor_geometry as G
    from samcloud.assistant.quality.outdoor import OutdoorContext

    rows: list[tuple[float, dict]] = []
    ctx = OutdoorContext(scene=scene, project=project, photos=False)
    if cloud is not None:
        ctx.__dict__["cloud"] = cloud  # the review's cloud (no reload)

    def metrics_of(fn) -> dict:
        try:
            return dict(fn(ctx).metrics or {})
        except Exception:  # noqa: BLE001 - a skipped / failed check adds nothing
            return {}

    for bid, stat in (metrics_of(G.check_roof_holes).get("buildings") or {}).items():
        area = float(stat.get("area_m2") or 0.0)
        if area >= 1.0:
            op = "rebuild_building" if area >= 0.15 * float(stat.get("footprint_m2") or 1e9) else "close_roof"
            rows.append((area, {"id": bid, "finding": f"{area:.1f} m2 measured roof / roof hole without model", "op": op}))
    for bid, stat in (metrics_of(G.check_corners_sharp).get("buildings") or {}).items():
        if stat.get("irregular"):
            rows.append((5.0 * stat["irregular"], {"id": bid, "finding": f"{stat['irregular']} bevelled / rounded corner(s)", "op": "set_corner"}))
    for bid, stat in (metrics_of(G.check_facade_straight).get("buildings") or {}).items():
        if stat.get("kinks"):
            rows.append((5.0 * stat["kinks"], {"id": bid, "finding": f"{stat['kinks']} kinked facade(s)", "op": "rebuild_building"}))
    for bid, stat in (metrics_of(G.check_terrain_in_building).get("buildings") or {}).items():
        if stat.get("spikes") or float(stat.get("inside_m2") or 0) > 0.25:
            rows.append((float(stat.get("spikes") or 0), {"id": bid, "finding": f"terrain: {stat.get('spikes', 0)} spike(s) up the wall, "
                                                          f"{float(stat.get('inside_m2') or 0):.1f} m2 inside", "op": "adjust_terrain"}))
    for building in _oe().elements_of(scene, "building"):
        rmse = getattr(getattr(building, "metrics", None), "deviation_rms", None)
        if rmse is None:
            rmse = (building.evidence or {}).get("rmse")
        if rmse is not None and float(rmse) > IMPLAUSIBLE_RMSE_M:
            rows.append((100.0 * float(rmse), {"id": building.id, "finding": f"roof RMSE {float(rmse):.1f} m: the building does not fit "
                                               "its points", "op": "rebuild_building"}))
    for item in rebuild_candidates(scene):
        touching = [reason for reason in item["reasons"] if reason.startswith("touches")]
        if touching:
            rows.append((50.0, {"id": item["building"], "finding": touching[0], "op": "rebuild_building"}))
    rows.sort(key=lambda row: -row[0])
    seen: set[tuple[str, str]] = set()
    out = []
    for _score, row in rows:
        key = (row["id"], row["op"])
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
        if len(out) >= max(1, int(limit)):
            break
    return out
