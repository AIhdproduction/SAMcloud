# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Civil-engineering objects of the outdoor model: curbs, road markings and manholes.

* ``CurbElement`` per ``CurbAxis`` (the IFC writer chooses extrusion vs. sweep from ``ifc.curb_sweep``);
  DXF ``S-CURB`` polyline3d of the thinned axis.
* ``MarkingElement`` (IfcAnnotation "Markierung") per marking feature (class 82); DXF ``S-MARK`` polylines.
* ``ManholeElement`` (IfcDistributionChamberElement MANHOLE) per class-75 cluster; DXF ``S-MANH`` INSERT
  ``MANHOLE`` with ``Z_DECKEL`` (2 decimals) and ``TYP``.

:func:`marking_features` and :func:`manhole_detections` derive the instances from the classified
point set (local metric frame). Coordinates stay local; :func:`to_dxf_entities` applies ``frame.to_lv95``.
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import shapely
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon, shape
from shapely.validation import make_valid

from samcloud.bim.core.model import CurbElement, CurbParams, FenceElement, ManholeElement, SiteWallElement, ManholeParams, MarkingElement, MarkingParams
from samcloud.outdoor_model.element_ids import tag, tag_element
from samcloud.bim.core.model.enums import ParamOrigin, Status
from samcloud.drone import contracts as c
from samcloud.dxf.writer import outdoor_symbol_insert
from samcloud.environment.curbs import douglas_peucker_3d, split_straight_and_arcs

LOGGER = logging.getLogger(__name__)

CURB_LAYER = "S-CURB"
GUTTER_LAYER = "S-GUTR"
MARK_LAYER = "S-MARK"
MANHOLE_TYPE = "Schacht"
MANHOLE_BLOCK_RADIUS_M = 0.3
_STATUS_MAP = {"ok": Status.OK, "warning": Status.WARNING, "failed": Status.FAIL, "rejected": Status.FAIL}


# ---------------------------------------------------------------------------------- detections


@dataclass
class MarkingFeature:
    """One road marking: a centre line (``kind="line"``) or an outline polygon (``kind="polygon"``)."""

    marking_id: int
    kind: Literal["line", "polygon"]
    points: np.ndarray                # (M,3) local, open polyline or closed ring without repeated end point
    closed: bool
    width: float | None = None        # line width (m), None for polygons
    evidence: c.Evidence = field(default_factory=c.Evidence)
    status: c.Status = "ok"
    reason: str = ""
    footprint: Polygon | None = None  # measured paint, including any holes


@dataclass
class ManholeDetection:
    """One manhole cover: centre (x, y, Z of the cover), diameter, evidence."""

    manhole_id: int
    center: np.ndarray                # (3,) local; z = median Z of the cluster (Z_DECKEL)
    diameter: float                   # snapped to the nearest standard size when ``snapped``, else the measured value
    evidence: c.Evidence = field(default_factory=c.Evidence)
    status: c.Status = "ok"
    reason: str = ""
    diameter_measured: float | None = None   # raw measured diameter
    standard: str = ""                       # label of the standard size ("" when not snapped)
    snapped: bool = False


def _components(points: np.ndarray, eps: float) -> list[np.ndarray]:
    n = len(points)
    if n == 0:
        return []
    pairs = cKDTree(points).query_pairs(eps, output_type="ndarray")
    graph = sparse.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    count, labels = csgraph.connected_components(graph, directed=False)
    order = np.argsort(labels, kind="stable")
    bounds = np.searchsorted(labels[order], np.arange(count + 1))
    return [order[bounds[i]: bounds[i + 1]] for i in range(count)]


def _pca_axes(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit axes (major, minor) of the XY scatter."""
    centred = xy - xy.mean(axis=0)
    vals, vecs = np.linalg.eigh(centred.T @ centred)
    major = vecs[:, int(np.argmax(vals))]
    return major, np.array([-major[1], major[0]])


def snap_manhole_diameter(diameter: float, config: dict | None = None) -> tuple[float, str, bool]:
    """Snap a measured manhole diameter to the nearest Swiss standard size; returns ``(diameter, label, snapped)``.

    ``manhole.standard_diameters_m`` / ``standard_labels``: the nearest size is taken only if it lies within
    ``snap_tol_m`` (``snap_tol_small_m`` below 0.5 m) AND is closer than half the distance to the second-nearest size;
    otherwise the measured value stays (``snapped=False``).
    """
    cfg = (config if config is not None else c.load_drone_config()).get("manhole", {})
    sizes = np.asarray(cfg.get("standard_diameters_m", ()), dtype=np.float64)
    labels = list(cfg.get("standard_labels", ()))
    if len(sizes) == 0:
        return float(diameter), "", False
    dist = np.abs(sizes - diameter)
    order = np.argsort(dist)
    tol = float(cfg.get("snap_tol_m", 0.08)) if diameter >= 0.5 else float(cfg.get("snap_tol_small_m", 0.04))
    nearest = int(order[0])
    second = float(dist[order[1]]) if len(sizes) > 1 else np.inf
    if dist[nearest] <= tol and dist[nearest] < 0.5 * second:
        return float(sizes[nearest]), str(labels[nearest]) if nearest < len(labels) else "", True
    return float(diameter), "", False


def manhole_detections(
    ps: c.PointSet,
    *,
    eps: float = 0.15,
    min_points: int = 30,
    diameter_range: tuple[float, float] = (0.25, 1.2),
    min_roundness: float = 0.7,
    config: dict | None = None,
) -> list[ManholeDetection]:
    """Manhole covers from MANHOLE (75) points.

    Points are clustered (eps-neighbour components). A cluster is a manhole when its PCA extents
    give a diameter ``(major + minor) / 2`` inside ``diameter_range`` (0.25-1.2 m: valve caps to concrete bases) and a roundness
    ``minor / major`` >= ``min_roundness``. The centre is the middle of the extents, ``Z_DECKEL`` is the
    median Z of the cluster. The diameter is snapped to the nearest standard size (:func:`snap_manhole_diameter`), the
    measured one stays in ``diameter_measured``. Other clusters are returned with ``status="rejected"`` and a reason.
    """
    xyz = np.asarray(ps.xyz, dtype=np.float64)[ps.classes == c.MANHOLE]
    out: list[ManholeDetection] = []
    for idx in _components(xyz, eps):
        if len(idx) < min_points:
            continue
        pts = xyz[idx]
        xy = pts[:, :2]
        major, minor = _pca_axes(xy)
        u, v = xy @ major, xy @ minor
        ext_major, ext_minor = float(np.ptp(u)), float(np.ptp(v))
        centre_xy = major * (u.min() + u.max()) / 2.0 + minor * (v.min() + v.max()) / 2.0
        diameter = (ext_major + ext_minor) / 2.0
        roundness = ext_minor / ext_major if ext_major > 0 else 0.0
        status, reason = "ok", ""
        if not diameter_range[0] <= diameter <= diameter_range[1]:
            status, reason = "rejected", f"diameter {diameter:.2f} m outside {diameter_range[0]}-{diameter_range[1]} m"
        elif roundness < min_roundness:
            status, reason = "rejected", f"not round (minor/major {roundness:.2f} < {min_roundness})"
        snapped_d, standard, snapped = (snap_manhole_diameter(float(diameter), config) if status == "ok" else (float(diameter), "", False))
        out.append(ManholeDetection(
            manhole_id=len(out), center=np.array([centre_xy[0], centre_xy[1], float(np.median(pts[:, 2]))]),
            diameter=snapped_d, diameter_measured=float(diameter), standard=standard, snapped=snapped,
            evidence=c.Evidence(points=int(len(idx)), notes={"roundness": round(roundness, 3)}),
            status=status, reason=reason,
        ))
    return out


#: Road paint has fixed shapes (stripes / blocks, give-way triangles, dots): a measured paint area whose IoU with the
#: best rectangle, circle or triangle reaches this becomes that shape (a worn or raster-stepped edge must not survive as
#: an edge-following polygon); below it the measured outline is only simplified (arrows, letters, L-corners).
PAINT_SHAPE_IOU = {"rectangle": 0.80, "circle": 0.85, "triangle": 0.80}
PAINT_TRIANGLE_MAX_M2 = 6.0     # larger paint areas are no give-way triangles
PAINT_LINE_TOL_M = 0.03         # centre line of a painted stroke: Douglas-Peucker tolerance (a straight stroke = 2 points)


def _paint_shape(poly: Polygon) -> tuple[Polygon, str]:
    """``(outline, shape)``: the best fixed shape of a paint area (``rectangle`` / ``circle`` / ``triangle``) when its IoU
    reaches :data:`PAINT_SHAPE_IOU`, else :func:`_fit_paint` (``polygon``)."""
    from samcloud.environment.ortho_markings import _iou, _triangle

    if poly.interiors or poly.area <= 0:
        return _fit_paint(poly), "polygon"
    candidates = [("rectangle", _paint_rectangle(poly))]
    centre = poly.centroid
    candidates.append(("circle", centre.buffer(math.sqrt(poly.area / math.pi), quad_segs=8)))
    if poly.area <= PAINT_TRIANGLE_MAX_M2:
        tri, _ = _triangle(np.asarray(poly.exterior.coords)[:-1], poly)
        if tri is not None and Polygon(tri).is_valid and Polygon(tri).area > 0:
            candidates.append(("triangle", Polygon(tri)))
    scored = [(_iou(shape_, poly) - PAINT_SHAPE_IOU[name], name, shape_) for name, shape_ in candidates if shape_.area > 0]
    best = max(scored, key=lambda item: item[0], default=None)
    if best is not None and best[0] >= 0.0:
        return best[2], best[1]
    return _fit_paint(poly), "polygon"


def _paint_rectangle(poly: Polygon) -> Polygon:
    """Rectangle of the paint: orientation of the minimum rotated rectangle, the size of the paint area (the enclosing
    rectangle is too big by every outward bump of a worn or raster-stepped edge). A stroke (length >= 3 x width) keeps its
    length and gets the mean width; a block shrinks evenly."""
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    a, b = rect[1] - rect[0], rect[3] - rect[0]
    la, lb = float(np.hypot(*a)), float(np.hypot(*b))
    if la <= 0 or lb <= 0:
        return poly.minimum_rotated_rectangle
    if max(la, lb) >= 3.0 * min(la, lb):
        fa, fb = (1.0, poly.area / (la * lb)) if la >= lb else (poly.area / (la * lb), 1.0)
    else:
        fa = fb = math.sqrt(poly.area / (la * lb))
    centre = rect.mean(axis=0)
    ha, hb = 0.5 * fa * a, 0.5 * fb * b
    return Polygon([centre - ha - hb, centre + ha - hb, centre + ha + hb, centre - ha + hb])


def _stroke(axis: np.ndarray, width: float) -> Polygon | None:
    """Clean band of a painted line: its straightened centre line buffered by half the width (flat ends)."""
    pts = douglas_peucker_3d(np.asarray(axis, float), PAINT_LINE_TOL_M)
    band = LineString(pts[:, :2]).buffer(width / 2.0, cap_style="flat", join_style="mitre", mitre_limit=2.0)
    return band if band.geom_type == "Polygon" and band.is_valid and not band.is_empty else None


def _fit_paint(poly: Polygon) -> Polygon:
    """Prefer a simple outline only if it preserves both coverage and the measured edges."""
    from samcloud.environment.ortho_markings import _clean_ring, _triangle

    def fits(candidate):
        if not candidate.is_valid or candidate.area <= 0 or len(candidate.interiors) != len(poly.interiors):
            return False
        overlap = candidate.intersection(poly).area
        return (overlap >= 0.95 * max(candidate.area, poly.area)
                and shapely.hausdorff_distance(candidate.boundary, poly.boundary, densify=0.25) <= 0.030001)

    if not poly.interiors:
        rect = poly.minimum_rotated_rectangle
        widths = np.linalg.norm(np.diff(np.asarray(rect.exterior.coords), axis=0), axis=1)
        if widths.min() <= 0.60 and widths.max() >= 1.5 * widths.min() and fits(rect):
            return rect
        if poly.area <= 3.0 and poly.area < 0.7 * rect.area:
            tri, _ = _triangle(np.asarray(poly.exterior.coords)[:-1], poly)
            if tri is not None and fits(Polygon(tri)):
                return Polygon(tri)
    simple = poly.simplify(0.03, preserve_topology=True)
    ring = _clean_ring(np.asarray(simple.exterior.coords)[:-1], 0.10, 15)
    if len(ring) >= 3:
        cleaned = Polygon(ring, simple.interiors)
        if fits(cleaned):
            return cleaned
    return simple if fits(simple) else poly


def _line_centerline(pts: np.ndarray, major: np.ndarray, minor: np.ndarray, step: float, dp_tol: float) -> np.ndarray | None:
    u = pts[:, :2] @ major
    bins = np.floor((u - u.min()) / step).astype(np.int64)
    rows = []
    for b in np.unique(bins):
        sel = bins == b
        if sel.sum() < 3:
            continue
        cell = pts[sel]
        rows.append([cell[:, 0].mean(), cell[:, 1].mean(), float(np.median(cell[:, 2]))])
    if len(rows) < 2:
        return None
    return douglas_peucker_3d(np.asarray(rows), dp_tol)


def marking_features(
    ps: c.PointSet,
    *,
    resolution: float = 0.04,
    close_radius: float = 0.03,
    min_points: int = 20,
    min_area: float = 0.05,
    line_max_width: float = 0.30,
    step: float = 0.10,
    dp_tolerance: float = 0.01,
) -> list[MarkingFeature]:
    """Vectorise class 82 in local rasters. A strip keeps its axis for typing and its footprint for CAD."""
    import cv2
    from samcloud.environment.ortho_markings import _fill_small_holes

    xyz = np.asarray(ps.xyz[ps.classes == c.ROAD_MARKING], dtype=float)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if not len(xyz):
        return []
    if resolution <= 0 or close_radius < 0 or min_area <= 0 or min_points < 1:
        raise ValueError("Invalid road marking raster settings")
    # Group occupied half-metre cells first, so a distant outlier cannot inflate the raster.
    cells, inverse = np.unique(np.floor(xyz[:, :2] / 0.5), axis=0, return_inverse=True)
    groups = _components(cells, 1.5)
    group_id = np.empty(len(cells), int)
    for i, group in enumerate(groups):
        group_id[group] = i
    ids = group_id[inverse.ravel()]
    order = np.argsort(ids)
    out = []
    for chunk in np.split(order, np.cumsum(np.bincount(ids))[:-1]):
        if len(chunk) < 3:
            continue
        pts = xyz[chunk]
        grid = np.floor(pts[:, :2] / resolution).astype(int)
        radius = max(1, round(close_radius / resolution))
        origin = grid.min(axis=0) - radius - 1
        col, row = (grid - origin).T
        mask = np.zeros((row.max() + radius + 2, col.max() + radius + 2), np.uint8)
        mask[row, col] = 1
        kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        # Bridge short longitudinal breaks without fusing adjacent parallel stripes.
        gap = int(0.25 / resolution) | 1
        if gap > 1:
            for kernel in (np.ones((1, gap), np.uint8), np.ones((gap, 1), np.uint8)):
                bridge = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, borderValue=0)
                labels, count = ndimage.label(mask)
                if count > 1:
                    for sl in ndimage.find_objects(ndimage.label(bridge & ~mask)[0]):
                        if sl is None:
                            continue
                        y, x = sl
                        box = np.s_[max(0, y.start-1):y.stop+1, max(0, x.start-1):x.stop+1]
                        if len(np.unique(labels[box])) >= 3 and max(y.stop-y.start, x.stop-x.start) <= gap:
                            mask[sl] |= bridge[sl]
        mask = _fill_small_holes(mask.astype(bool), int(0.15 / resolution**2))
        transform = Affine(resolution, 0, origin[0] * resolution, 0, resolution, origin[1] * resolution)
        labels, _ = ndimage.label(mask)
        point_labels = labels[row, col]
        for geometry, label in features.shapes(labels.astype(np.int32), mask=mask, transform=transform):
            part = pts[point_labels == int(label)]
            if len(part) < 3:
                continue
            evidence = c.Evidence(points=len(part))
            poly = shape(geometry).buffer(0)
            if len(part) < min_points or poly.area < min_area or poly.geom_type != "Polygon":
                out.append(MarkingFeature(len(out), "polygon", np.empty((0, 3)), True, evidence=evidence,
                                          status="rejected", reason="Insufficient paint area or point support"))
                continue
            major, minor = _pca_axes(part[:, :2])
            width = float(np.ptp(part[:, :2] @ minor))
            if width <= line_max_width and np.ptp(part[:, :2] @ major) >= 3 * width and not poly.interiors:
                axis = _line_centerline(part, major, minor, step, dp_tolerance)
                if axis is not None:
                    out.append(MarkingFeature(len(out), "line", axis, False, width, evidence, footprint=poly))
                    continue
            ring = np.asarray(poly.exterior.coords)[:-1]
            nearest = cKDTree(part[:, :2]).query(ring)[1]
            out.append(MarkingFeature(len(out), "polygon", np.column_stack([ring, part[nearest, 2]]), True,
                                      evidence=evidence, footprint=poly))
    return out


# ---------------------------------------------------------------------------------- builder


def _status(raw: str) -> Status:
    return _STATUS_MAP.get(raw, Status.UNSURE)


def _curb_cfg(cfg: dict) -> dict:
    return cfg.get("curb", {})


MARKING_LIFT_M = 0.007          # A road marking lies this far ABOVE the road surface (never hidden in it)
MARKING_RECT_IOU = 0.85         # a marking area this close to its rectangle is that rectangle (no raster stairs)
MARKING_SIMPLIFY_M = 0.04       # outline / centre line simplification (the marking raster cell)


def clean_marking_points(points: np.ndarray, closed: bool, surface: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """Clean marking geometry -- an area outline that is nearly a rectangle becomes that rectangle, other outlines
    and centre lines are simplified (``MARKING_SIMPLIFY_M``, no raster stairs) -- and every vertex lies
    ``MARKING_LIFT_M`` above the road surface (``surface``, the final TIN; without it above the measured points)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if closed and len(pts) >= 3:
        poly = Polygon(pts[:, :2]).buffer(0)
        if poly.geom_type == "Polygon" and poly.area > 0:
            rect = poly.minimum_rotated_rectangle
            if rect.area > 0 and poly.intersection(rect).area / poly.union(rect).area >= MARKING_RECT_IOU:
                poly = rect
            else:
                poly = poly.simplify(MARKING_SIMPLIFY_M, preserve_topology=True)
            xy = np.asarray(poly.exterior.coords, dtype=float)[:-1, :2]
            z = cKDTree(pts[:, :2]).query(xy)[1]
            pts = np.column_stack([xy, pts[z, 2]])
    elif len(pts) >= 3:
        pts = douglas_peucker_3d(pts, MARKING_SIMPLIFY_M / 2.0)
    return _lift_marking(pts, surface)


def _lift_marking(pts, surface):
    base = pts[:, 2].copy()
    if surface is not None and len(pts):
        try:
            ground = np.asarray(surface(pts[:, :2]), dtype=float).reshape(-1)
            base = np.where(np.isfinite(ground), ground, base)
        except Exception:  # noqa: BLE001 - the measured heights stay the base
            pass
    return np.column_stack([pts[:, :2], base + MARKING_LIFT_M])


def build_civil_elements(
    curbs: Sequence[c.CurbAxis],
    markings: Sequence[MarkingFeature] = (),
    manholes: Sequence[ManholeDetection] = (),
    *,
    config: dict | None = None,
    surface: Callable[[np.ndarray], np.ndarray] | None = None,
    pavement: object | None = None,
    outline: object | None = None,
) -> tuple[list, list[c.QAEntry]]:
    """Curb, marking and manhole elements; below-threshold / rejected instances become ``QAEntry``.

    Curbs use ``curb.section_width_m`` / ``section_height_m`` (origin ASSUMED) and ``ifc.curb_sweep``
    (passed to the element; the IFC writer decides extrusion vs. sweep). The axis is split with
    ``split_straight_and_arcs`` for the evidence (``straight_parts``, ``arc_parts``, ``parts``). Axes
    shorter than the optional ``curb.min_length_m`` (default 0.3 m) are not emitted. Manholes get the type
    "Schacht" (ASSUMED, the cover type is not observable).

    With ``surface`` (the final TIN height sampler) every curb is snapped to it (:func:`snap_curb_to_surface`): top =
    upper-side surface, foot / gutter top = road-side surface; ``pavement`` (shapely geometry of the road and sidewalk
    polygons) decides where a gutter stone exists at all.
    """
    cfg = config if config is not None else c.load_drone_config()
    cc = _curb_cfg(cfg)
    width, height = float(cc.get("section_width_m", 0.12)), float(cc.get("section_height_m", 0.25))
    sweep = str(cfg.get("ifc", {}).get("curb_sweep", "auto"))
    sweep = sweep if sweep in ("auto", "extrude_only") else "auto"
    min_len = float(cc.get("curb_min_length_m", cc.get("min_length_m", 0.3)))
    elements: list = []
    qa: list[c.QAEntry] = []

    for axis in curbs:
        eid = f"curb-{axis.curb_id}"
        pts = np.asarray(axis.points, dtype=np.float64)
        if axis.status == "rejected":
            qa.append(c.QAEntry("curb", eid, f"rejected by detection: {axis.reason}"))
            continue
        if len(pts) < 2:
            qa.append(c.QAEntry("curb", eid, "axis has fewer than two points"))
            continue
        length = float(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum())
        if length < min_len:
            qa.append(c.QAEntry("curb", eid, f"axis length {length:.2f} m below {min_len} m", {"length_m": length}))
            continue
        # the element carries the thinned axis (qa_cad rule 5), so IFC body and DXF line use identical vertices
        keep = thin_collinear_indices(pts, float(cc.get("dp_tolerance_m", 0.015)))
        pts = pts[keep]
        if surface is not None and outline is not None:  # curb axis within terrain.step.curb_snap_m of a pavement outline lies ON it (TIN step line)
            snap_m = float(cfg.get("terrain", {}).get("step", {}).get("curb_snap_m", 0.15))
            on_line = np.asarray(shapely.distance(shapely.points(pts[:, :2]), outline), dtype=float) <= snap_m
            if on_line.any():
                pts = pts.copy()
                pts[on_line, :2] = shapely.get_coordinates(shapely.shortest_line(shapely.points(pts[on_line, :2]), outline))[1::2]
        axis_foot = None if axis.foot_z is None or len(axis.foot_z) != len(axis.points) else np.asarray(axis.foot_z, dtype=np.float64)[keep]
        parts = split_straight_and_arcs(
            pts, arc_max_residual=float(cc.get("arc_fit_max_residual_m", 0.01)),
            arc_max_radius=float(cc.get("arc_max_radius_m", 50.0)), arc_min_points=int(cc.get("arc_min_points", 4)))
        kinds = [k for k, _ in parts]
        foot = None
        if axis_foot is not None:
            foot = [float(v) for v in np.minimum(axis_foot, pts[:, 2])]
        notes_in = axis.evidence.notes
        measured_foot = foot is not None and notes_in.get("foot") != "assumed"
        gutter_w = float(axis.gutter_width) if foot is not None and axis.road_side else 0.0
        road_side = int(axis.road_side) if foot is not None else 0
        snapped = snap_curb_to_surface(pts, road_side, gutter_w, cc, surface, pavement, outline, cfg.get("terrain", {}).get("step", {})) if surface is not None else None
        if snapped is not None:
            pts = snapped["axis"]  # vertices also where the step height changes along a straight curb (the DXF line is thinned in plan)
            foot, measured_foot, road_side = [float(v) for v in snapped["axis_foot"]], True, int(snapped["side"])
            gutter_w = (gutter_w if gutter_w > 0 else float(cc.get("gutter_width_m", 0.30))) if snapped["gutter"] else 0.0
            notes_in = {**notes_in, "reveal_m": round(snapped["reveal"], 3), "foot": "measured",
                        "gutter": ("measured" if axis.gutter_measured else "assumed") if gutter_w > 0 else
                                  ("flush" if snapped["flush"] else ("no pavement" if not snapped["on_pavement"] else ("no step" if not snapped["step_built"] else "no calm surface")))}
        section = {}
        if foot is not None:
            section = {"road_side": road_side, "flush": bool(axis.flush) if snapped is None else bool(snapped["flush"]),
                       "flush_stations": int(axis.flush_stations), "surface": "tin" if snapped is not None else "points",
                       "reveal_m": notes_in.get("reveal_m"), "gutter_width_m": round(gutter_w, 3),
                       "gutter": notes_in.get("gutter", "none")}
        el = CurbElement(
            id=eid, tag=str(axis.curb_id),
            params=CurbParams(axis=[tuple(map(float, p)) for p in pts], width=width, height=height, curb_sweep=sweep,
                              foot_z=foot, road_side=road_side, gutter_width=gutter_w,
                              gutter_thickness=float(cc.get("gutter_thickness_m", 0.12)), embed=float(cc.get("embed_m", 0.15)),
                              gutter_axis=[tuple(map(float, q)) for q in snapped["gutter_axis"]] if snapped is not None and gutter_w > 0 else None,
                              gutter_z_outer=[float(v) for v in snapped["gutter_z_outer"]] if snapped is not None and gutter_w > 0 else None),
            param_origin={"axis": ParamOrigin.MEASURED, "width": ParamOrigin.ASSUMED, "height": ParamOrigin.ASSUMED,
                          "curb_sweep": ParamOrigin.ASSUMED,
                          **({"foot_z": ParamOrigin.MEASURED if measured_foot else ParamOrigin.ASSUMED} if foot is not None else {}),
                          **({"gutter_width": ParamOrigin.MEASURED if axis.gutter_measured else ParamOrigin.ASSUMED} if gutter_w > 0 else {})},
            source_instance_ids=[str(axis.curb_id)],
            evidence={"length_m": round(length, 3), "vertices": int(len(pts)), "straight_parts": kinds.count("straight"),
                      "arc_parts": kinds.count("arc"),
                      "parts": ",".join(f"{k}[{s.start}:{s.stop}]" for k, s in parts), **section},
            status=_status(axis.status), notes=[axis.reason] if axis.reason else [],
        )
        el.metrics.point_count = int(axis.evidence.points) or None
        elements.append(el)

    for mk in markings:
        eid = f"marking-{mk.marking_id}"
        if mk.status == "rejected" or len(mk.points) < (3 if mk.closed else 2):
            qa.append(c.QAEntry("marking", eid, f"rejected: {mk.reason or 'too few points'}", {"points": mk.evidence.points}))
            continue
        footprint = mk.footprint
        if footprint is None and mk.closed:
            footprint = Polygon(mk.points[:, :2]).buffer(0)
        elif footprint is None and mk.width and mk.width > 0:
            footprint = LineString(mk.points[:, :2]).buffer(mk.width / 2, cap_style="flat", join_style="mitre")
        if footprint is None or footprint.geom_type != "Polygon" or footprint.is_empty or not footprint.is_valid:
            qa.append(c.QAEntry("marking", eid, "No valid paint footprint"))
            continue
        stroke = _stroke(mk.points, float(mk.width)) if mk.kind == "line" and not mk.closed and mk.width and len(mk.points) >= 2 else None
        if stroke is not None and stroke.intersection(footprint).area >= 0.6 * footprint.area:
            footprint, shape_kind = stroke, "line"   # a painted stroke: straight / smoothly bent band of constant width
        else:
            footprint, shape_kind = _paint_shape(footprint)
        tree = cKDTree(mk.points[:, :2])

        def drape(ring):
            xy = np.asarray(ring.coords, float)[:-1, :2]
            z = mk.points[tree.query(xy)[1], 2]
            return _lift_marking(np.column_stack((xy, z)), surface).tolist()

        points = drape(footprint.exterior)
        holes = [drape(ring) for ring in footprint.interiors]
        el = MarkingElement(
            id=eid, tag=str(mk.marking_id),
            params=MarkingParams(points=points, holes=holes, closed=True),
            param_origin={"points": ParamOrigin.FITTED, "closed": ParamOrigin.MEASURED},
            source_instance_ids=[str(mk.marking_id)],
            evidence={"kind": "polygon", "shape": shape_kind, **({"width_m": round(mk.width, 3)} if mk.width is not None else {}),
                      **({"marking_type": str(mk.evidence.notes["type"])} if (mk.evidence.notes or {}).get("type") else {})},  # TerraMark type
            status=_status(mk.status), notes=[mk.reason] if mk.reason else [],
        )
        el.metrics.point_count = int(mk.evidence.points) or None
        elements.append(el)

    for mh in manholes:
        eid = f"manhole-{mh.manhole_id}"
        if mh.status == "rejected":
            qa.append(c.QAEntry("manhole", eid, f"rejected: {mh.reason}", {"points": mh.evidence.points, "diameter_m": mh.diameter}))
            continue
        el = ManholeElement(
            id=eid, tag=str(mh.manhole_id),
            params=ManholeParams(center=tuple(map(float, mh.center)), diameter=float(mh.diameter), type=MANHOLE_TYPE),
            param_origin={"center": ParamOrigin.MEASURED, "diameter": ParamOrigin.SNAPPED if mh.snapped else ParamOrigin.FITTED,
                          "type": ParamOrigin.ASSUMED},
            source_instance_ids=[str(mh.manhole_id)],
            evidence={"z_deckel_local": round(float(mh.center[2]), 3), **mh.evidence.notes,
                      "diameter_measured_m": round(float(mh.diameter_measured if mh.diameter_measured is not None else mh.diameter), 3),
                      "snapped": bool(mh.snapped), "standard": mh.standard},
            status=_status(mh.status), notes=[mh.reason] if mh.reason else [],
        )
        el.metrics.point_count = int(mh.evidence.points) or None
        elements.append(el)
    return elements, qa


def category_counts(elements: Iterable) -> dict[str, int]:
    """Counts ``curb`` / ``gutter`` / ``marking`` / ``manhole`` / ``fence`` / ``site_wall`` for ``qa_cad.count_consistency``.

    ``gutter`` counts the curbs that carry a gutter stone (written as its own IFC product and ``S-GUTR`` line).
    """
    counts = {"curb": 0, "gutter": 0, "marking": 0, "manhole": 0, "fence": 0, "site_wall": 0}
    for e in elements:
        if isinstance(e, CurbElement):
            counts["curb"] += 1
            counts["gutter"] += int(gutter_outer_edge(e) is not None)
        elif isinstance(e, MarkingElement):
            counts["marking"] += 1
        elif isinstance(e, ManholeElement):
            counts["manhole"] += 1
        elif isinstance(e, FenceElement):
            counts["fence"] += 1
        elif isinstance(e, SiteWallElement):
            counts["site_wall"] += 1
    return counts


# ---------------------------------------------------------------------------------- DXF


def thin_collinear_indices(points: np.ndarray, tolerance: float, z_tolerance: float | None = None) -> np.ndarray:
    """Indices of the vertices kept by :func:`thin_collinear_xy` (ascending, end points always kept).

    With ``z_tolerance`` the columns from the third on are heights (top, foot): a vertex further than that off the chord
    height of its neighbours stays although it is collinear in plan (lowered curb, end of a step).
    """
    pts = np.asarray(points, dtype=np.float64)
    idx = np.arange(len(pts))
    limit = tolerance * 1.001 + 1e-9
    while len(pts) > 2:
        a, b, cc = pts[:-2, :2], pts[1:-1, :2], pts[2:, :2]
        chord = cc - a
        norm = np.hypot(chord[:, 0], chord[:, 1])
        rel = b - a
        cross = np.abs(chord[:, 0] * rel[:, 1] - chord[:, 1] * rel[:, 0])
        dist = np.where(norm < 1e-12, np.hypot(rel[:, 0], rel[:, 1]), cross / np.maximum(norm, 1e-12))
        if z_tolerance is not None:
            t = np.clip(np.einsum("ij,ij->i", rel, chord) / np.maximum(norm ** 2, 1e-24), 0.0, 1.0)[:, None]
            rise = np.abs(pts[1:-1, 2:] - pts[:-2, 2:] - t * (pts[2:, 2:] - pts[:-2, 2:])).max(axis=1)
            dist = np.maximum(dist, rise * tolerance / z_tolerance)
        k = int(np.argmin(dist))
        if dist[k] > limit:
            break
        pts = np.delete(pts, k + 1, axis=0)
        idx = np.delete(idx, k + 1)
    return idx


def thin_collinear_xy(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Drop interior vertices within ``tolerance`` (XY) of the chord of their neighbours.

    Smallest deviation first, repeated until every remaining interior vertex deviates by more than
    ``tolerance`` (the criterion of qa_cad rule 5). End points are kept; Z of dropped vertices is
    implicitly interpolated along the remaining chord.
    """
    pts = np.asarray(points, dtype=np.float64)
    return pts[thin_collinear_indices(pts, tolerance)]


DXF_HEIGHT_KNEE_M = 0.004  # a curb line bends in height where the axis is further than this off the straight line (IFC body: 5 mm, qa_cad rule 17)
DXF_KNEE_SPACING_M = 0.05  # and never closer than this to another vertex (qa_cad rule 5)


def with_height_knees(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """``line`` (vertices of ``points`` kept by a thinning in plan) with extra vertices where the height of ``points`` bends.

    The extra vertices lie exactly on the segments of ``line``: the plan course stays the same, only the height follows
    the axis (lowered crossing, end of a step), as the IFC body does. Each is more than ``DXF_HEIGHT_KNEE_M`` off the
    height between its neighbours and at least ``DXF_KNEE_SPACING_M`` away from them.
    """
    pts, line = np.asarray(points, dtype=np.float64), np.asarray(line, dtype=np.float64)
    out, start = [line[:1]], 0
    for a, b in zip(line[:-1], line[1:]):
        same = np.flatnonzero((pts[start + 1:, :2] == b[:2]).all(axis=1))
        if not len(same):  # not a vertex of ``points``: nothing known about the heights in between
            out.append(b[None])
            continue
        end = start + 1 + int(same[0])
        chord = b[:2] - a[:2]
        length = float(np.hypot(*chord))
        if length > 2 * DXF_KNEE_SPACING_M:
            s = (pts[start + 1:end, :2] - a[:2]) @ chord / length
            z = pts[start + 1:end, 2]
            ok = (s >= DXF_KNEE_SPACING_M) & (s <= length - DXF_KNEE_SPACING_M)
            ok &= s > np.r_[-np.inf, np.maximum.accumulate(s)[:-1]]  # only forward along the segment
            s, z = np.r_[0.0, s[ok], length], np.r_[a[2], z[ok], b[2]]
            while len(s) > 2:
                off = np.abs(z[1:-1] - z[:-2] - (z[2:] - z[:-2]) * (s[1:-1] - s[:-2]) / (s[2:] - s[:-2]))
                gap = np.minimum(np.diff(s)[:-1], np.diff(s)[1:])
                weak = (off <= DXF_HEIGHT_KNEE_M * 1.001 + 1e-9) | (gap < DXF_KNEE_SPACING_M)
                if not weak.any():
                    break
                k = int(np.argmin(np.where(weak, off, np.inf))) + 1
                s, z = np.delete(s, k), np.delete(z, k)
            out.append(np.column_stack([a[:2] + (s[1:-1] / length)[:, None] * chord, z[1:-1]]))
        out.append(b[None])
        start = end
    return np.vstack(out)


def curbs_off_the_fit(elements: Iterable, fitted: Iterable, config: dict | None = None) -> tuple[set[int], list[CurbElement]]:
    """Curb elements the fitted-line DXF export (``pavement.curb_dxf_entities``) does not describe one to one.

    A fitted curb is described exactly when exactly one curb element carries its id and that element's axis is the
    thinned fitted axis. Curbs split or shortened by the boundary clip (ids ``curb-N-pK``), and elements without a
    fitted curb, are not: returns ``(fitted ids to leave out of the fitted export, elements to export from their axis)``,
    so every curb element gets exactly one ``S-CURB`` entity.
    """
    tol = float(_curb_cfg(config if config is not None else c.load_drone_config()).get("dp_tolerance_m", 0.015))
    by_id: dict[int, list[CurbElement]] = {}
    for e in elements:
        match = re.match(r"curb-(\d+)(?:-p\d+)?$", getattr(e, "id", "")) if isinstance(e, CurbElement) else None
        if match:
            by_id.setdefault(int(match.group(1)), []).append(e)
    fitted_ids = {int(f.curb_id) for f in fitted}
    exclude: set[int] = set()
    extra: list[CurbElement] = []
    for f in fitted:
        els = by_id.get(int(f.curb_id), [])
        if len(els) == 1:
            ref = thin_collinear_xy(np.asarray(f.dense_xyz, dtype=np.float64), tol)
            axis = np.asarray(els[0].params.axis, dtype=np.float64)
            if len(ref) == len(axis) and np.allclose(ref[:, :2], axis[:, :2], atol=1e-6):
                continue
        if els:
            exclude.add(int(f.curb_id))
            extra += els
    for cid, els in by_id.items():
        if cid not in fitted_ids:
            extra += els
    return exclude, extra


def tin_surface_sampler(tin) -> Callable[[np.ndarray], np.ndarray]:
    """Height sampler ``xy (N,2) -> z (N,)`` of a labelled TIN by its own triangles (NaN outside).

    Unlike a Delaunay re-triangulation of the vertices this keeps the steps at curbs: a point lies on the triangle
    that really covers it (the first one when several overlap on an edge).
    """
    v = np.asarray(tin.vertices, dtype=np.float64)
    t = np.asarray(tin.triangles, dtype=np.int64)
    tri = v[t]
    tree = shapely.STRtree(shapely.polygons(np.concatenate([tri[:, :, :2], tri[:, :1, :2]], axis=1)))

    def sample(xy) -> np.ndarray:
        q = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        out = np.full(len(q), np.nan)
        qi, ti = tree.query(shapely.points(q), predicate="intersects")
        if len(qi) == 0:
            return out
        a, b, d = tri[ti, 0], tri[ti, 1], tri[ti, 2]
        d1, d2 = b[:, :2] - a[:, :2], d[:, :2] - a[:, :2]
        den = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        rel = q[qi] - a[:, :2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (rel[:, 0] * d2[:, 1] - d2[:, 0] * rel[:, 1]) / den
            w = (d1[:, 0] * rel[:, 1] - rel[:, 0] * d1[:, 1]) / den
        z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (d[:, 2] - a[:, 2])
        ok = np.isfinite(z)
        out[qi[ok][::-1]] = z[ok][::-1]  # first hit wins
        return out

    return sample


def _station_normals(xy: np.ndarray) -> np.ndarray:
    """Left unit normals per vertex of a plan polyline."""
    seg = np.diff(xy, axis=0)
    seg = seg / np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-12)[:, None]
    tang = np.vstack([seg[:1], (seg[:-1] + seg[1:]), seg[-1:]])
    tang = tang / np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-12)[:, None]
    return np.column_stack([-tang[:, 1], tang[:, 0]])


def _too_high_for_a_curb(reveal: np.ndarray, cc: dict, max_jump: float) -> np.ndarray:
    """Stations where the ground drops by more than a curb can have.

    A drop above ``max_jump`` (the TIN builds no curb step there) always is. Near ``max_reveal_m`` neighbouring stations
    are decided together by their median, so that noise around the limit makes no sawtooth; ``flush_max_m`` is the
    height difference that counts as nothing.
    """
    limit, tol = float(cc.get("max_reveal_m", 0.35)), float(cc.get("flush_max_m", 0.03))
    out = reveal > max(max_jump, limit + tol)
    near = np.flatnonzero((reveal > limit - tol) & ~out)
    for section in np.split(near, np.flatnonzero(np.diff(near) > 1) + 1):
        if len(section):
            out[section] = np.median(reveal[section]) > limit + tol
    return out


def snap_curb_to_surface(
    pts: np.ndarray, road_side: int, gutter_w: float, cc: dict, surface: Callable[[np.ndarray], np.ndarray],
    pavement: object | None = None, outline: object | None = None, steps: dict | None = None,
) -> dict | None:
    """Curb top, foot and a gutter draped on the final terrain surface (TIN).

    The TIN has its step top edge on the pavement outline near the curb (``terrain.step``: curb axis within
    ``curb_snap_m`` of an outline, reveal between ``min_jump_m`` and ``curb_max_jump_m``). The curb top is the surface
    (upper side at a step) exactly on that step line (the outline point nearest to the axis, else the axis); the road
    side is the lower side. The gutter strip is sampled per station at its curb-side edge (just beyond the step) and at
    its outer edge, so its top coincides with the TIN everywhere. A gutter exists only where W1's step exists, the road
    side really is pavement (road/sidewalk polygon on the strip) and the curb is not flush. Where the surface drops by more
    than ``max_reveal_m`` (a wall or a bank beside the curb) the curb gets no step, see :func:`_too_high_for_a_curb`.
    ``reveal`` and ``flush`` describe the resulting curb.
    Returns ``None`` when the surface does not cover the curb.
    """
    steps = steps or {}
    snap = float(steps.get("curb_snap_m", 0.15))
    min_jump, max_jump = float(steps.get("min_jump_m", 0.04)), float(steps.get("curb_max_jump_m", 0.5))
    xy = pts[:, :2]
    hw = float(cc.get("section_width_m", 0.12)) / 2.0
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    stations = np.unique(np.round(np.r_[cum, np.arange(0.0, cum[-1], float(cc.get("gutter_station_m", 0.5)))], 6))
    base = LineString(xy)
    sxy = shapely.get_coordinates(shapely.line_interpolate_point(base, stations))
    snrm = _station_normals(sxy)
    near = np.zeros(len(sxy), dtype=bool)
    line_xy = sxy.copy()
    if outline is not None:
        near = np.asarray(shapely.distance(shapely.points(sxy), outline), dtype=float) <= snap
        if near.any():
            seg = shapely.get_coordinates(shapely.shortest_line(shapely.points(sxy[near]), outline))
            line_xy[near] = seg[1::2]  # the step line: the outline point nearest to the curb axis
    # curb, foot and gutter follow the step line itself: every vertex added for a height lies on the TIN step
    at = stations
    keep = np.r_[True, np.hypot(*np.diff(line_xy, axis=0).T) > 0.02]
    if keep.sum() >= 2:
        sxy = line_xy = line_xy[keep]
        at, near = stations[keep], near[keep]
        stations = np.r_[0.0, np.cumsum(np.hypot(*np.diff(sxy, axis=0).T))]
        base = LineString(sxy)
        snrm = _station_normals(sxy)
    probe = float(cc.get("surface_probe_m", 0.06))
    zl, zr = surface(sxy + snrm * (hw + probe)), surface(sxy - snrm * (hw + probe))
    if not (np.isfinite(zl).any() or np.isfinite(zr).any()):
        return None
    ml = float(np.nanmedian(zl)) if np.isfinite(zl).any() else np.nan
    mr = float(np.nanmedian(zr)) if np.isfinite(zr).any() else np.nan
    if np.isfinite(ml) and np.isfinite(mr) and abs(ml - mr) > 0.005:
        side = 1 if ml < mr else -1
    elif road_side:
        side = int(road_side)
    else:
        side = 1
    z_axis = surface(line_xy)  # on a step line the sampler returns the upper side; elsewhere the plain surface under the curb line
    top_d = np.where(np.isfinite(z_axis), z_axis, np.interp(at, cum, pts[:, 2]))
    gw = gutter_w if gutter_w > 0 else float(cc.get("gutter_width_m", 0.30))
    # curb-side edge of the gutter: beyond the curb face AND beyond the step line (which may lie up to snap off the axis)
    shift = np.einsum("ij,ij->i", line_xy - sxy, side * snrm)
    inner_off = np.maximum(hw, shift + 0.03)
    raw_in = surface(sxy + side * snrm * inner_off[:, None])
    raw_out = surface(sxy + side * snrm * (hw + gw))
    z_in, z_out = raw_in, raw_out
    fill = lambda z, alt: np.where(np.isfinite(z), z, alt)  # noqa: E731
    z_low = surface(sxy + side * snrm * (hw + probe))
    base_low = np.where(np.isfinite(z_low), z_low, top_d - float(cc.get("default_reveal_m", 0.12)))
    z_in, z_out = fill(z_in, base_low), fill(z_out, fill(z_in, base_low))
    z_in, z_out = np.minimum(z_in, top_d), np.minimum(z_out, top_d)
    too_high = _too_high_for_a_curb(top_d - z_in, cc, max_jump)  # a wall or a bank there: no curb face, no gutter
    raw_in = np.where(too_high, np.nan, raw_in)
    foot_d = np.where(too_high, top_d, z_in)
    # a wall beside the curb says nothing about the curb itself: only the stations that keep their step count
    reveal_d = (top_d - foot_d)[~too_high] if not too_high.all() else top_d - foot_d
    flush = float(np.median(reveal_d)) < float(cc.get("flush_max_m", 0.03))
    step_built = bool(near.any() and float(np.mean(near)) >= 0.5 and float(np.mean((reveal_d >= min_jump) & (reveal_d <= max_jump))) >= 0.5) if outline is not None else True
    on_pavement = True
    if pavement is not None:
        reach = float(cc.get("gutter_pavement_reach_m", 0.3))
        hit = np.zeros(len(sxy), dtype=bool)
        for offset in (0.05, reach / 2.0, reach):
            hit |= shapely.distance(shapely.points(sxy + side * snrm * (hw + offset)), pavement) <= 0.02
        on_pavement = float(np.mean(hit)) >= 0.5
    at_vertices = lambda z: np.interp(cum, at, z)  # noqa: E731
    # a gutter stone is only built on a calm road surface: where the TIN across / along the strip is not (nearly) planar
    # (ramps, stair-like steps, manhole rings) no flat-topped draped slab can lie on it, so those stretches get none
    run = None
    if on_pavement and not flush and step_built:
        run = _calm_gutter_run(surface, sxy, snrm, stations, line_xy, top_d, raw_in, raw_out, inner_off, side, hw, gw, base, cc)
    gutter_axis = None if run is None else np.column_stack([sxy[run[0]:run[1] + 1], z_in[run[0]:run[1] + 1]])
    table = np.column_stack([sxy, top_d, foot_d])
    table = table[thin_collinear_indices(table, float(cc.get("dp_tolerance_m", 0.015)), z_tolerance=0.01)]
    # top / foot per input vertex (callers that keep the vertex count); axis / axis_foot also where the heights bend
    return {"top": at_vertices(top_d), "foot": at_vertices(foot_d), "axis": table[:, :3], "axis_foot": table[:, 3], "side": side, "flush": flush,
            "gutter": run is not None, "on_pavement": bool(on_pavement), "step_built": step_built,
            "calm": run is not None, "reveal": float(np.median(reveal_d)),
            "gutter_axis": gutter_axis, "gutter_z_outer": None if run is None else z_out[run[0]:run[1] + 1]}


def _calm_gutter_run(surface, sxy, snrm, stations, line_xy, top_d, raw_in, raw_out, inner_off, side, hw, gw, base, cc):
    """Station index range ``(first, last)`` of the longest stretch where a draped gutter lies flush on the TIN, else ``None``.

    A station is calm when the surface exists at the curb-side edge, the middle and the outer edge of the strip, is
    planar across it (middle within ``gutter_flat_tol_m`` of the edge mean), falls by at most ``gutter_max_cross_m``
    across it and does not rise above the curb top. A segment is calm when both its stations are and the surface at
    its midpoint agrees with the linear interpolation at both edges. The stretch must be ``gutter_min_run_m`` long.
    """
    tol = float(cc.get("gutter_flat_tol_m", 0.01))
    max_cross = float(cc.get("gutter_max_cross_m", 0.05))
    mid_z = surface(sxy + side * snrm * (hw + gw / 2.0))
    with np.errstate(invalid="ignore"):
        st_ok = (np.isfinite(raw_in) & np.isfinite(raw_out) & np.isfinite(mid_z) & (np.abs(mid_z - (raw_in + raw_out) / 2.0) <= tol)
                 & (np.abs(raw_in - raw_out) <= max_cross) & (raw_in <= top_d + 0.005) & (raw_out <= top_d + 0.005))
    if len(stations) < 2 or not st_ok.any():
        return None
    mids = (stations[:-1] + stations[1:]) / 2.0
    mxy = shapely.get_coordinates(shapely.line_interpolate_point(base, mids))
    mnrm = _station_normals(mxy)
    m_inner = (inner_off[:-1] + inner_off[1:]) / 2.0
    mi = surface(mxy + side * mnrm * m_inner[:, None])
    mo = surface(mxy + side * mnrm * (hw + gw))
    with np.errstate(invalid="ignore"):
        seg_ok = (st_ok[:-1] & st_ok[1:] & np.isfinite(mi) & np.isfinite(mo)
                  & (np.abs(mi - (raw_in[:-1] + raw_in[1:]) / 2.0) <= tol) & (np.abs(mo - (raw_out[:-1] + raw_out[1:]) / 2.0) <= tol))
    best, best_len, i = None, 0.0, 0
    while i < len(seg_ok):
        if not seg_ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(seg_ok) and seg_ok[j + 1]:
            j += 1
        length = float(stations[j + 1] - stations[i])
        if length > best_len:
            best, best_len = (i, j + 1), length
        i = j + 1
    return best if best is not None and best_len >= float(cc.get("gutter_min_run_m", 0.5)) else None


def apply_curb_heights(fitted: Iterable, elements: Iterable) -> list:
    """Fitted curbs with their heights replaced by those of the matching curb element (one element per fitted curb).

    The fitted export keeps the line/arc geometry; its z follows the element axis (surface-snapped curb top) so that
    DXF ``S-CURB`` and the IFC body agree. Curbs without a matching single element stay unchanged.
    """
    from dataclasses import replace
    by_id: dict[int, list[CurbElement]] = {}
    for e in elements:
        match = re.match(r"curb-(\d+)$", getattr(e, "id", "")) if isinstance(e, CurbElement) else None
        if match:
            by_id.setdefault(int(match.group(1)), []).append(e)
    out = []
    for f in fitted:
        els = by_id.get(int(f.curb_id), [])
        if len(els) != 1:
            out.append(f)
            continue
        axis = np.asarray(els[0].params.axis, dtype=np.float64)
        line = LineString(axis[:, :2])
        cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(axis[:, :2], axis=0).T))]

        def height(p: np.ndarray, _line=line, _cum=cum, _axis=axis) -> np.ndarray:
            return np.interp(shapely.line_locate_point(_line, shapely.points(np.asarray(p, dtype=np.float64)[:, :2])), _cum, _axis[:, 2])

        dense = np.asarray(f.dense_xyz, dtype=np.float64).copy()
        dense[:, 2] = height(dense)
        out.append(replace(f, dense_xyz=dense, z=height(np.asarray(f.line.pts, dtype=np.float64))))
    return out


def gutter_outer_edge(curb: CurbElement, tolerance: float = 0.015) -> np.ndarray | None:
    """Outer edge of the gutter stone (Wasserstein) as (M,3) polyline at foot height; None without gutter.

    The edge is the axis offset to the road side by half the curb width plus the gutter width (mitre joins).
    """
    p = curb.params
    if not p.gutter_width or not p.road_side:
        return None
    if p.gutter_axis is not None and len(p.gutter_axis) >= 2:
        axis = np.asarray(p.gutter_axis, dtype=np.float64)
        foot = np.asarray(p.gutter_z_outer, dtype=np.float64) if p.gutter_z_outer is not None and len(p.gutter_z_outer) == len(axis) else axis[:, 2]
    elif p.foot_z is not None and len(p.foot_z) == len(p.axis):
        axis = np.asarray(p.axis, dtype=np.float64)
        foot = np.asarray(p.foot_z, dtype=np.float64)
    else:
        return None
    base = LineString(axis[:, :2])
    off = base.offset_curve(float(p.road_side) * (p.width / 2.0 + p.gutter_width), join_style="mitre")
    if off.is_empty:
        return None
    if off.geom_type != "LineString":
        off = max(off.geoms, key=lambda g: g.length)
    xy = np.asarray(off.coords, dtype=np.float64)
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(axis[:, :2], axis=0).T))]
    z = np.interp(shapely.line_locate_point(base, shapely.points(xy)), cum, foot)
    return thin_collinear_xy(np.column_stack([xy, z]), tolerance)


def to_dxf_entities(elements: Iterable, frame: c.LocalFrame, *, config: dict | None = None) -> dict[str, list[dict]]:
    """DXF entities per layer in LV95: ``S-CURB`` / ``S-MARK`` polyline3d and ``S-MANH`` MANHOLE inserts.

    The curb polyline is the axis re-thinned in plan with ``curb.dp_tolerance_m`` (qa_cad rule 5: no
    collinear vertices) plus vertices where the curb height bends (:func:`with_height_knees`). Manhole inserts carry ``Z_DECKEL`` (absolute LN02 height, 2 decimals) and ``TYP``
    and are scaled to the measured diameter.
    """
    cfg = config if config is not None else c.load_drone_config()
    tol = float(_curb_cfg(cfg).get("dp_tolerance_m", 0.015))
    out: dict[str, list[dict]] = {}
    for e in elements:
        if isinstance(e, CurbElement):
            pts = with_height_knees(e.params.axis, thin_collinear_xy(np.asarray(e.params.axis, dtype=np.float64), tol))
            out.setdefault(CURB_LAYER, []).append(tag_element({"type": "polyline3d", "points": frame.to_lv95(pts).tolist(), "closed": False}, e))
            edge = gutter_outer_edge(e, tol)
            if edge is not None:  # the Wasserstein is its own IFC product (id <curb id>-gutter)
                out.setdefault(GUTTER_LAYER, []).append(tag({"type": "polyline3d", "points": frame.to_lv95(edge).tolist(), "closed": False},
                                                            f"{e.id}-gutter", "IfcCivilElement"))
        elif isinstance(e, MarkingElement):
            for ring in [e.params.points, *getattr(e.params, "holes", ())]:
                pts = np.asarray([p if len(p) == 3 else (*p, 0.0) for p in ring], dtype=float)
                out.setdefault(MARK_LAYER, []).append(tag_element(
                    {"type": "polyline3d", "points": frame.to_lv95(pts).tolist(), "closed": bool(e.params.closed)}, e))
        elif isinstance(e, ManholeElement):
            xyz = frame.to_lv95(np.asarray(e.params.center, dtype=np.float64))
            ins = outdoor_symbol_insert("manhole", xyz.tolist(), {"Z_DECKEL": float(xyz[2]), "TYP": e.params.type or MANHOLE_TYPE},
                                        crown_radius=float(e.params.diameter) / 2.0)  # the writer scales the symbol to the measured radius
            out.setdefault(ins["layer"], []).append(tag_element(ins, e))
    return out
