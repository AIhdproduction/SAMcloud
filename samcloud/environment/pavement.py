# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Pavement (road / sidewalk / path) and lawn polygons from a classified point set.

Each kind is rasterised into an occupancy grid, cleaned with morphological close/open,
vectorised and simplified. Everything is computed in the local metric frame (metres).
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from rasterio import features
from rasterio.transform import Affine
from scipy import ndimage
import shapely
from shapely import contains_xy
from shapely.geometry import LineString, Polygon, shape
from shapely.ops import unary_union
from shapely.validation import make_valid

from samcloud.drone import contracts as c
from samcloud.environment.pavement_edges import clean_pavement_edges

LOGGER = logging.getLogger(__name__)

#: LAS codes that make up one pavement kind. Markings and manholes lie inside the road surface.
KIND_CODES: dict[str, tuple[int, ...]] = {
    "road": (c.ROAD, c.SEALED_TERRAIN, c.ROAD_MARKING, c.MANHOLE),
    "sidewalk": (c.SIDEWALK,),
    "path": (c.PATH,),
}
LAWN_CODES: tuple[int, ...] = (c.LOW_VEGETATION,)

#: ``pavement.road_break``: a road polygon never spans an embankment or two height levels. Road cells steeper than
#: ``max_grade`` (35 %: steeper than any drivable street, flatter than an embankment ~67 %) that also drop by
#: ``min_drop_m`` within 1.5 m are cut out, so the road splits along the height break before it is smoothed.
#: A break must run at least ``min_length_m`` and reach the road outline (a lone steep blob inside the road is a car or an
#: object classified road, no level change; cutting it would punch a hole into the road).
#: Cells within ``curb_clear_m`` of a curb axis are never cut: the drop there is the curb (its own TIN step); cutting the
#: road away beside it moved the outline onto the embankment and the curb top off the surface (R8 O1d, QA 19 0.09 -> 0.26 m).
ROAD_BREAK_DEFAULTS: dict = {"enabled": True, "cell_m": 0.5, "max_grade": 0.35, "min_drop_m": 0.25, "min_length_m": 3.0,
                             "curb_clear_m": 1.0}

#: Defaults of ``pavement.fill_under_objects`` (config/drone_outdoor.yaml); read defensively, the file may lack them.
FILL_UNDER_OBJECTS_DEFAULTS: dict = {
    "enabled": True,
    # movable objects that hide the ground from above: vehicles, construction machinery, loose objects / material
    "classes": [91, 151, 180],
    # classes whose cells say "here is terrain" (ground, low/medium vegetation, shrub, water); every other
    # non-pavement class (buildings, trees, curbs, poles, unclassified ...) carries no surface label
    "terrain_classes": [c.GROUND, c.LOW_VEGETATION, c.MEDIUM_VEGETATION, c.SHRUB, 9],
    "close_m": 0.3,            # close small gaps inside one object's footprint
    "grow_m": 0.2,             # the footprint is grown by this (wheels, shadows, the edge cells of the object)
    "max_area_m2": 150.0,      # larger footprints (depots, material yards) are left as they are
    "max_fill_distance_m": 4.0,  # cells farther than this from any visible surface stay unfilled
    "occlusion_m": 0.8,        # cells without any point this close to an object are hidden by it too (oblique views)
    "uniform_share": 0.7,      # surroundings at least this much one kind: the whole object takes that kind
    "ring_m": 1.0,             # width of the surroundings ring that votes
    "curb_barrier_m": 0.05,    # curb axes (half width) cut a footprint: the parts on either side vote separately
    # a pavement island almost completely hidden under objects (at most island_visible_m2 of it visible) and at most
    # island_max_m2 large takes the kind of the pavement it borders most; holes of a pavement hidden the same way are filled
    "island_max_m2": 12.0,
    "island_visible_m2": 1.0,
    "island_touch_m": 0.15,    # neighbours closer than this share the island's edge (raster polygons keep a gap of one cell)
    # an object footprint the pavement encloses or borders on at least gap_share of its outline (ring of gap_ring_m) is
    # closed with the pavement it touches: no gap under a parked vehicle where the nearest visible surface was terrain
    "gap_share": 0.5,
    "gap_ring_m": 0.3,
}


def fill_under_objects_settings(config: dict | None) -> dict:
    """``pavement.fill_under_objects`` merged over :data:`FILL_UNDER_OBJECTS_DEFAULTS`."""
    raw = ((config or {}).get("pavement") or {}).get("fill_under_objects")
    cfg = dict(FILL_UNDER_OBJECTS_DEFAULTS)
    if isinstance(raw, dict):
        cfg.update({k: v for k, v in raw.items() if v is not None})
    elif isinstance(raw, bool):
        cfg["enabled"] = raw
    return cfg


@dataclass(frozen=True)
class RasterGrid:
    """Axis-aligned raster grid. Row 0 is the smallest Y, column 0 the smallest X."""

    x0: float
    y0: float
    resolution: float
    nx: int
    ny: int

    @property
    def transform(self) -> Affine:
        """Affine transform (col,row) -> (x,y) with a positive Y step."""
        return Affine(self.resolution, 0.0, self.x0, 0.0, self.resolution, self.y0)

    @property
    def shape(self) -> tuple[int, int]:
        """Array shape (rows, cols)."""
        return (self.ny, self.nx)


def _cloud_bounds(ps: c.PointSet) -> tuple[float, float, float, float]:
    xy = ps.xyz[:, :2]
    return (float(xy[:, 0].min()), float(xy[:, 1].min()), float(xy[:, 0].max()), float(xy[:, 1].max()))


def class_raster(
    ps: c.PointSet,
    codes,
    resolution: float = 0.10,
    bounds: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, RasterGrid]:
    """Occupancy raster of all points whose class is in ``codes``.

    ``bounds`` = (xmin, ymin, xmax, ymax); default is the extent of the whole point set so
    rasters of different kinds share one grid. Returns (bool mask of shape (ny, nx), grid).
    """
    if len(ps) == 0:
        raise ValueError("empty point set")
    xmin, ymin, xmax, ymax = bounds if bounds is not None else _cloud_bounds(ps)
    x0 = math.floor(xmin / resolution) * resolution
    y0 = math.floor(ymin / resolution) * resolution
    nx = int(math.floor((xmax - x0) / resolution)) + 1
    ny = int(math.floor((ymax - y0) / resolution)) + 1
    grid = RasterGrid(x0, y0, resolution, nx, ny)
    mask = np.zeros(grid.shape, dtype=bool)
    sel = np.isin(ps.classes, np.asarray(list(codes), dtype=ps.classes.dtype))
    if sel.any():
        xy = ps.xyz[sel][:, :2]
        col = np.floor((xy[:, 0] - x0) / resolution).astype(np.int64)
        row = np.floor((xy[:, 1] - y0) / resolution).astype(np.int64)
        ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
        mask[row[ok], col[ok]] = True
    return mask, grid


def _disk(radius_cells: int) -> np.ndarray:
    r = max(int(radius_cells), 1)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy) <= r * r


def _clean_mask(mask: np.ndarray, resolution: float, close_radius: float, open_radius: float) -> np.ndarray:
    """Close then open ``mask``; padded so that borders are not eroded."""
    rc = int(round(close_radius / resolution))
    ro = int(round(open_radius / resolution))
    pad = max(rc, ro) + 2
    padded = np.pad(mask, pad, mode="constant", constant_values=False)
    if rc > 0:
        padded = ndimage.binary_closing(padded, structure=_disk(rc), border_value=0)
    if ro > 0:
        padded = ndimage.binary_opening(padded, structure=_disk(ro), border_value=0)
    return padded[pad:-pad, pad:-pad]


def _explode(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for g in geom.geoms:
            out.extend(_explode(g))
        return out
    return []


def _drop_small_holes(poly: Polygon, min_area: float) -> Polygon:
    holes = [h for h in poly.interiors if Polygon(h).area >= min_area]
    return Polygon(poly.exterior, holes)


def _vectorise(mask: np.ndarray, grid: RasterGrid) -> list[Polygon]:
    if not mask.any():
        return []
    polys = []
    for geom, val in features.shapes(mask.astype(np.uint8), mask=mask, transform=grid.transform):
        if val:
            polys.append(shape(geom))
    return polys


def _kind_polygons(
    ps: c.PointSet,
    codes,
    *,
    resolution: float,
    min_area: float,
    close_radius: float,
    open_radius: float | None,
    simplify: float,
    bounds: tuple[float, float, float, float] | None,
    extra: np.ndarray | None = None,
    remove: np.ndarray | None = None,
) -> tuple[list[Polygon], list[dict]]:
    """Polygons for one class group; second result lists the dropped (too small) polygons.

    ``extra`` (bool raster on the same grid) adds cells to the class occupancy before the clean-up, e.g. the
    ground hidden under a parked car that belongs to this kind (:func:`under_object_fill`).
    """
    open_r = close_radius / 2.0 if open_radius is None else open_radius
    mask, grid = class_raster(ps, codes, resolution, bounds)
    if extra is not None and extra.shape == mask.shape:
        mask |= extra
    mask = _clean_mask(mask, resolution, close_radius, open_r)
    if remove is not None and remove.shape == mask.shape:
        mask &= ~remove  # after the closing, which would bridge the cut again
    kept: list[Polygon] = []
    dropped: list[dict] = []
    for raw in _vectorise(mask, grid):
        # Occupied cells overshoot the true extent by half a cell on average: compensate.
        poly = raw.buffer(-resolution / 2.0, join_style="mitre", mitre_limit=2.0)
        for part in _explode(make_valid(poly)):
            part = _drop_small_holes(part, min_area)
            if simplify > 0:
                part = part.simplify(simplify, preserve_topology=True)
            for fixed in _explode(make_valid(part)):
                if fixed.area < min_area:
                    dropped.append({"area": float(fixed.area), "centroid": (fixed.centroid.x, fixed.centroid.y),
                                    "reason": f"area < min_area ({min_area} m2)"})
                else:
                    kept.append(fixed)
    return kept, dropped


def road_break_mask(ps: c.PointSet, grid_shape: tuple[int, int], resolution: float, bounds, config: dict | None = None,
                    report: dict | None = None, curbs=None) -> np.ndarray | None:
    """Fine-grid cells of the road class that lie on a height break (see :data:`ROAD_BREAK_DEFAULTS`), or None.

    ``curbs``: curb axes ((N, 2+) arrays or objects with ``points``); cells near them are kept as road."""
    cfg = {**ROAD_BREAK_DEFAULTS, **(((config or {}).get("pavement") or {}).get("road_break") or {})}
    if not cfg["enabled"]:
        return None
    sel = np.isin(ps.classes, np.asarray(KIND_CODES["road"], dtype=ps.classes.dtype))
    if not sel.any():
        return None
    f = max(int(round(float(cfg["cell_m"]) / resolution)), 1)
    cell = f * resolution
    x0 = math.floor(bounds[0] / resolution) * resolution
    y0 = math.floor(bounds[1] / resolution) * resolution
    ny, nx = (grid_shape[0] + f - 1) // f, (grid_shape[1] + f - 1) // f
    xyz = ps.xyz[sel]
    col = np.clip(np.floor((xyz[:, 0] - x0) / cell).astype(np.int64), 0, nx - 1)
    row = np.clip(np.floor((xyz[:, 1] - y0) / cell).astype(np.int64), 0, ny - 1)
    flat = row * nx + col
    n = np.bincount(flat, minlength=nx * ny)
    z = np.where(n >= 3, np.bincount(flat, xyz[:, 2], nx * ny) / np.maximum(n, 1), np.nan).reshape(ny, nx)
    gy, gx = np.gradient(z, cell)  # NaN next to empty cells: no break there
    grade = np.hypot(gx, gy)
    hi = ndimage.maximum_filter(np.where(np.isfinite(z), z, -np.inf), size=3)
    lo = ndimage.minimum_filter(np.where(np.isfinite(z), z, np.inf), size=3)
    drop = np.where(np.isfinite(hi) & np.isfinite(lo), hi - lo, 0.0)
    coarse = np.isfinite(grade) & (grade > float(cfg["max_grade"])) & (drop > float(cfg["min_drop_m"]))
    axes = [np.asarray(getattr(cb, "points", cb), float) for cb in (curbs or ())]
    axes = [LineString(a[:, :2]) for a in axes if a.ndim == 2 and len(a) >= 2]
    if axes and coarse.any() and float(cfg["curb_clear_m"]) > 0:
        rr, cc = np.nonzero(coarse)
        near = shapely.dwithin(shapely.points(x0 + (cc + 0.5) * cell, y0 + (rr + 0.5) * cell), unary_union(axes), float(cfg["curb_clear_m"]))
        coarse[rr[near], cc[near]] = False
    labels, count = ndimage.label(coarse, structure=np.ones((3, 3), bool))
    empty = np.pad((n < 3).reshape(ny, nx), 1, constant_values=True)  # beyond the grid is no road either
    outline = ndimage.binary_dilation(empty, iterations=2)[1:-1, 1:-1]  # cells near the edge of the road points
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        part = labels[sl] == k
        if max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * cell < float(cfg["min_length_m"]) or not outline[sl][part].any():
            coarse[sl][part] = False
    if report is not None:
        report["road_break"] = {"cells": int(coarse.sum()), "area_m2": round(float(coarse.sum()) * cell * cell, 1)}
    if not coarse.any():
        return None
    fine = np.repeat(np.repeat(coarse.astype(np.float32), f, axis=0), f, axis=1)[: grid_shape[0], : grid_shape[1]]
    return ndimage.gaussian_filter(fine, f / 2.0) > 0.5  # rounded, not the blocks of the coarse grid


def _points_inside(poly: Polygon, xy: np.ndarray) -> int:
    xmin, ymin, xmax, ymax = poly.bounds
    near = (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)
    sub = xy[near]
    if len(sub) == 0:
        return 0
    return int(contains_xy(poly, sub[:, 0], sub[:, 1]).sum())


def pavement_polygons(
    ps: c.PointSet,
    *,
    resolution: float = 0.10,
    min_area: float = 2.0,
    close_radius: float = 0.3,
    simplify: float = 0.03,
    open_radius: float | None = None,
    dropped: list[dict] | None = None,
    config: dict | None = None,
    report: dict | None = None,
    barriers=None,
) -> list[c.PavementPolygon]:
    """Clean 2D polygons per pavement kind (road, sidewalk, path).

    The ground under movable objects (``pavement.fill_under_objects``: parked cars, machines, material) is
    given the kind of its surroundings (:func:`under_object_fill`), so a road continues under a car instead of
    getting a car-shaped hole; ``report`` receives the fill statistics under ``"fill_under_objects"``.

    Road = ROAD + SEALED_TERRAIN + ROAD_MARKING + MANHOLE (so markings and manholes create no
    holes); sidewalk = SIDEWALK; path = PATH. Per kind: raster, close/open, vectorise,
    make_valid, simplify (topology preserving), drop < ``min_area`` m2. Holes smaller than
    ``min_area`` are filled. Dropped polygons are logged and, if ``dropped`` is given, appended
    to it as dicts with ``kind``, ``area``, ``centroid`` and ``reason``. Evidence.points is the
    number of kind points inside the polygon.
    """
    if len(ps) == 0:
        return []
    bounds = _cloud_bounds(ps)
    fill_cfg = fill_under_objects_settings(config)
    extras: dict[str, np.ndarray] = {}
    fill_report: dict = {"enabled": bool(fill_cfg.get("enabled", True))}
    if fill_report["enabled"]:
        try:
            extras, fill_report = under_object_fill(ps, resolution=resolution, bounds=bounds, config=fill_cfg, barriers=barriers)
        except Exception as exc:  # noqa: BLE001 - the fill is an improvement; without it the polygons are as before
            LOGGER.warning("ground fill under movable objects skipped: %s", exc)
            extras, fill_report = {}, {"enabled": True, "error": f"{type(exc).__name__}: {exc}"}
    if report is not None:
        report["fill_under_objects"] = fill_report
    out: list[c.PavementPolygon] = []
    pid = 0
    grid_shape = class_raster(ps, (), resolution, bounds)[0].shape
    breaks = {"road": road_break_mask(ps, grid_shape, resolution, bounds, config, report, curbs=barriers)}
    for kind in c.PAVEMENT_KINDS:
        codes = KIND_CODES[kind]
        kept, drops = _kind_polygons(
            ps, codes, resolution=resolution, min_area=min_area, close_radius=close_radius,
            open_radius=open_radius, simplify=simplify, bounds=bounds, extra=extras.get(kind), remove=breaks.get(kind),
        )
        for d in drops:
            d["kind"] = kind
            LOGGER.info("pavement %s polygon dropped: area %.2f m2 at (%.1f, %.1f)", kind, d["area"], *d["centroid"])
            if dropped is not None:
                dropped.append(d)
        xy = ps.xyz[np.isin(ps.classes, np.asarray(list(codes), dtype=ps.classes.dtype))][:, :2]
        for poly in kept:
            out.append(c.PavementPolygon(
                pavement_id=pid, kind=kind, polygon=poly,
                evidence=c.Evidence(points=_points_inside(poly, xy)), status="ok",
            ))
            pid += 1
    if fill_report.get("enabled") and float(fill_cfg.get("island_max_m2") or 0.0) > 0.0 and out:
        try:
            mask, grid = movable_footprint_mask(ps, fill_cfg["classes"], resolution=resolution, bounds=bounds,
                                                close_m=float(fill_cfg["close_m"]), grow_m=float(fill_cfg["grow_m"]))
            hidden = unary_union(_vectorise(mask, grid)) if mask.any() else None
            out = absorb_hidden_islands(out, hidden, max_area_m2=float(fill_cfg["island_max_m2"]),
                                        max_visible_m2=float(fill_cfg.get("island_visible_m2", 1.0)),
                                        touch_m=float(fill_cfg.get("island_touch_m", 0.15)), report=fill_report)
        except Exception as exc:  # noqa: BLE001 - an improvement; without it the polygons stay as they are
            LOGGER.warning("hidden pavement islands not absorbed: %s", exc)
            fill_report["islands_error"] = f"{type(exc).__name__}: {exc}"
    if fill_report.get("enabled") and float(fill_cfg.get("gap_share") or 0.0) > 0.0 and out:
        try:
            out = close_object_gaps(out, movable_footprints(ps, config, resolution=resolution), ring_m=float(fill_cfg["gap_ring_m"]),
                                    share=float(fill_cfg["gap_share"]), touch_m=float(fill_cfg.get("island_touch_m", 0.15)), report=fill_report)
        except Exception as exc:  # noqa: BLE001 - an improvement; without it the polygons stay as they are
            LOGGER.warning("pavement gaps under objects not closed: %s", exc)
            fill_report["gaps_error"] = f"{type(exc).__name__}: {exc}"
    # Classification votes remain the source of the surfaces; this only removes
    # sub-threshold raster artefacts and aligns nearby edges to measured curbs.
    edge_report: dict = {}
    try:
        out = clean_pavement_edges(out, config=config, curbs=barriers, report=edge_report)
    except Exception as exc:  # noqa: BLE001 - retain classified polygons when optional clean-up cannot run
        LOGGER.warning("pavement edge clean-up skipped: %s", exc)
        edge_report = {"enabled": True, "error": f"{type(exc).__name__}: {exc}"}
    if report is not None:
        report["edge_clean"] = edge_report
    path_report: dict = {}
    try:
        from samcloud.environment.path_edges import snap_path_edges
        out = snap_path_edges(out, ps, barriers, config=config, report=path_report)
    except Exception as exc:  # noqa: BLE001 - an improvement; without it the cleaned polygons stay
        LOGGER.warning("path edge snapping skipped: %s", exc)
        path_report = {"enabled": True, "error": f"{type(exc).__name__}: {exc}"}
    if report is not None:
        report["path_edges"] = path_report
    return out


def absorb_hidden_islands(polygons: list[c.PavementPolygon], hidden, *, max_area_m2: float = 12.0, max_visible_m2: float = 1.0,
                          touch_m: float = 0.15, report: dict | None = None) -> list[c.PavementPolygon]:
    """The surface continues under parked objects: pavement islands and holes hidden under them are closed.

    ``hidden`` is the top-view footprint of the movable objects. A pavement polygon of at most ``max_area_m2`` with at
    most ``max_visible_m2`` outside ``hidden`` is an island the under-object fill guessed from a few visible cells
    (e.g. sidewalk under a group of parked vehicles inside a road): it is merged into the pavement of another kind that
    shares most of its edge. A hole of a pavement polygon up to ``max_area_m2`` with at most ``max_visible_m2`` visible
    is filled with that pavement (the car-shaped hole of a road). Real islands -- a traffic island, a planted strip --
    are visible from above and stay. ``report`` receives ``islands_absorbed``, ``holes_filled`` and ``island_area_m2``.
    """
    stats = {"islands_absorbed": 0, "holes_filled": 0, "island_area_m2": 0.0}
    items = list(polygons)
    if hidden is None or hidden.is_empty or not items:
        if report is not None:
            report.update(stats)
        return items
    removed: set[int] = set()
    for i in sorted(range(len(items)), key=lambda k: items[k].polygon.area):
        island = items[i].polygon
        if island.area > max_area_m2:
            break
        if island.difference(hidden).area > max_visible_m2:
            continue
        ring = island.exterior
        reach = island.buffer(touch_m, join_style="mitre")
        best: tuple[float, int] | None = None
        for j, other in enumerate(items):
            if j == i or j in removed or other.kind == items[i].kind or not other.polygon.intersects(reach):
                continue
            shared = float(ring.intersection(other.polygon.buffer(touch_m, join_style="mitre")).length)
            if best is None or shared > best[0]:
                best = (shared, j)
        if best is None or best[0] < 0.25 * ring.length:
            continue
        host = items[best[1]]
        bridge = reach.intersection(host.polygon.buffer(touch_m, join_style="mitre"))
        parts = _explode(make_valid(unary_union([host.polygon, island, bridge])))
        if not parts:
            continue
        main = max(parts, key=lambda p: p.area)
        items[best[1]] = c.PavementPolygon(pavement_id=host.pavement_id, kind=host.kind, polygon=main, evidence=host.evidence,
                                           status=host.status, reason=host.reason)
        removed.add(i)
        stats["islands_absorbed"] += 1
        stats["island_area_m2"] += float(island.area)
    items = [item for k, item in enumerate(items) if k not in removed]
    others = [item.polygon for item in items]
    for k, item in enumerate(items):
        poly = item.polygon
        if not poly.interiors:
            continue
        keep = []
        filled = 0
        for interior in poly.interiors:
            hole = Polygon(interior)
            inside_other = any(o is not poly and hole.buffer(touch_m).contains(o) for o in others)
            if hole.area <= max_area_m2 and not inside_other and hole.difference(hidden).area <= max_visible_m2:
                filled += 1
                stats["island_area_m2"] += float(hole.area)
            else:
                keep.append(interior)
        if filled:
            items[k] = c.PavementPolygon(pavement_id=item.pavement_id, kind=item.kind, polygon=Polygon(poly.exterior, keep),
                                         evidence=item.evidence, status=item.status, reason=item.reason)
            stats["holes_filled"] += filled
    stats["island_area_m2"] = round(stats["island_area_m2"], 2)
    if report is not None:
        report.update(stats)
    return items


def close_object_gaps(polygons: list[c.PavementPolygon], footprints, *, ring_m: float = 0.3, share: float = 0.5,
                      touch_m: float = 0.15, min_width_m: float = 0.3, report: dict | None = None) -> list[c.PavementPolygon]:
    """The pavement continues under a parked object: the part of its footprint without any pavement is added to the
    neighbouring pavement (same kind) when pavement covers at least ``share`` of a ``ring_m`` wide ring around the
    footprint (enclosed, or on most of its outline). A car on grass / gravel (little pavement around) stays terrain.
    ``report`` receives ``gaps_closed`` and ``gap_area_m2``."""
    stats = {"gaps_closed": 0, "gap_area_m2": 0.0}
    items = list(polygons)
    covered = unary_union([i.polygon for i in items]) if items else None
    for fp in footprints:
        if covered is None:
            break
        gap = fp.difference(covered)
        if gap.area < 0.05:
            continue
        ring = fp.buffer(ring_m, join_style="mitre").difference(fp)
        if ring.area <= 0.0 or ring.intersection(covered).area < share * ring.area:
            continue
        for piece in (g for g in _explode(gap) if not g.buffer(-min_width_m / 2.0).is_empty):   # a curb band / sliver is no object gap
            reach = piece.buffer(touch_m, join_style="mitre")
            overlap = [(reach.intersection(i.polygon.buffer(touch_m, join_style="mitre")).area, k) for k, i in enumerate(items)]
            best, k = max(overlap, default=(0.0, -1))
            if k < 0 or best <= 0.0:
                continue
            host = items[k]
            parts = _explode(make_valid(unary_union([host.polygon, piece, reach.intersection(host.polygon.buffer(touch_m, join_style="mitre")).difference(covered)])))
            if not parts:
                continue
            items[k] = c.PavementPolygon(pavement_id=host.pavement_id, kind=host.kind, polygon=max(parts, key=lambda p: p.area),
                                         evidence=host.evidence, status=host.status, reason=host.reason)
            stats["gaps_closed"] += 1
            stats["gap_area_m2"] += float(piece.area)
        covered = unary_union([i.polygon for i in items])
    stats["gap_area_m2"] = round(stats["gap_area_m2"], 2)
    if report is not None:
        report.update(stats)
    return items


def movable_footprint_mask(
    ps: c.PointSet, classes, *, resolution: float, bounds: tuple[float, float, float, float],
    close_m: float = 0.3, grow_m: float = 0.2,
) -> tuple[np.ndarray, RasterGrid]:
    """Top-view footprint raster of the movable-object points (closed, holes filled, grown), on the
    :func:`class_raster` grid."""
    mask, grid = class_raster(ps, classes, resolution, bounds)
    if not mask.any():
        return mask, grid
    rc = int(round(max(float(close_m), 0.0) / resolution))
    rg = int(round(max(float(grow_m), 0.0) / resolution))
    pad = rc + rg + 2
    padded = np.pad(mask, pad, mode="constant", constant_values=False)
    if rc > 0:
        padded = ndimage.binary_closing(padded, structure=_disk(rc), border_value=0)
    padded = ndimage.binary_fill_holes(padded)
    if rg > 0:
        padded = ndimage.binary_dilation(padded, structure=_disk(rg), border_value=0)
    return padded[pad:-pad, pad:-pad], grid


def movable_footprints(ps: c.PointSet, config: dict | None = None, *, resolution: float = 0.10) -> list[Polygon]:
    """Footprint polygons of the movable objects (``pavement.fill_under_objects``) up to ``max_area_m2``."""
    cfg = fill_under_objects_settings(config)
    if len(ps) == 0 or not cfg.get("enabled", True):
        return []
    mask, grid = movable_footprint_mask(ps, cfg["classes"], resolution=resolution, bounds=_cloud_bounds(ps),
                                        close_m=float(cfg["close_m"]), grow_m=float(cfg["grow_m"]))
    max_area = float(cfg["max_area_m2"])
    return [p for p in _vectorise(mask, grid) if p.area <= max_area]


def _line_mask(lines, grid: RasterGrid, resolution: float, half_width: float) -> np.ndarray:
    """Cells of the raster crossed by the polylines (XY of each ``(N, 2|3)`` point list), grown to ``half_width``."""
    mask = np.zeros((grid.ny, grid.nx), dtype=bool)
    for line in lines or ():
        pts = np.asarray(line, dtype=np.float64)
        if pts.ndim != 2 or len(pts) < 2:
            continue
        for a, b in zip(pts[:-1, :2], pts[1:, :2]):
            steps = max(int(math.ceil(float(np.hypot(*(b - a))) / (0.5 * resolution))), 1)
            q = a + (b - a) * np.linspace(0.0, 1.0, steps + 1)[:, None]
            col = np.floor((q[:, 0] - grid.x0) / resolution).astype(np.int64)
            row = np.floor((q[:, 1] - grid.y0) / resolution).astype(np.int64)
            ok = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.ny)
            mask[row[ok], col[ok]] = True
    radius = int(round(max(float(half_width), 0.0) / resolution))
    if radius > 0 and mask.any():
        mask = ndimage.binary_dilation(mask, structure=_disk(radius))
    return mask


def under_object_fill(
    ps: c.PointSet, *, resolution: float, bounds: tuple[float, float, float, float], config: dict | None = None,
    barriers=None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Pavement cells hidden under movable objects, per kind: ``({kind: bool raster}, report)``.

    The footprint of the movable objects (closed, holes filled, grown by ``grow_m``) is extended by the cells
    without any point within ``occlusion_m`` of it (ground the object hides from oblique views) and split into
    connected objects; objects larger than ``max_area_m2`` are skipped. The visible surface cells in a ring of
    ``ring_m`` around an object vote (road / sidewalk / path / terrain, by point count per cell): when one kind has
    at least ``uniform_share`` of the ring, the whole object takes it (a van parked at the road edge is road, not
    half terrain); otherwise every footprint cell takes the label of the nearest visible surface cell *outside*
    the footprints, so a car across a road edge is split along it. A car on a sidewalk becomes sidewalk, a car
    on gravel stays terrain. Cells farther than ``max_fill_distance_m`` from any visible surface stay unfilled.
    ``barriers`` (curb axes, point lists) cut the footprints along ``curb_barrier_m``: a car parked across a curb is
    two objects, its road side and its sidewalk side, so the fill never moves the pavement edge off the curb line.
    Terrain needs no polygon, so only the pavement kinds are returned. The raster grid is the one of
    :func:`class_raster` with the same bounds.
    """
    cfg = fill_under_objects_settings({"pavement": {"fill_under_objects": config or {}}})
    report: dict = {"enabled": True, "objects": 0, "objects_filled": 0, "objects_uniform": 0, "skipped_large": 0,
                    "occluded_area_m2": 0.0, "area_m2": {kind: 0.0 for kind in c.PAVEMENT_KINDS}, "terrain_area_m2": 0.0}
    foot, grid = movable_footprint_mask(ps, cfg["classes"], resolution=resolution, bounds=bounds,
                                        close_m=float(cfg["close_m"]), grow_m=float(cfg["grow_m"]))
    if not foot.any():
        return {}, report
    xy = ps.xyz[:, :2]
    col = np.floor((xy[:, 0] - grid.x0) / resolution).astype(np.int64)
    row = np.floor((xy[:, 1] - grid.y0) / resolution).astype(np.int64)
    inside = (col >= 0) & (col < grid.nx) & (row >= 0) & (row < grid.ny)
    cell_area = resolution * resolution
    occlusion = float(cfg.get("occlusion_m") or 0.0)
    if occlusion > 0.0:
        # ground the object hides from oblique views: cells without any point right next to it
        occupied = np.zeros(foot.shape, dtype=bool)
        occupied[row[inside], col[inside]] = True
        near = ndimage.distance_transform_edt(~foot) * resolution <= occlusion
        hidden = near & ~occupied & ~foot
        grown, _n = ndimage.label(foot | hidden, structure=np.ones((3, 3), dtype=bool))
        hidden &= np.isin(grown, np.unique(grown[foot]))   # only empty cells connected to an object, no stray gaps
        report["occluded_area_m2"] = round(float(hidden.sum() * cell_area), 2)
        foot = foot | hidden
    if barriers is not None and len(barriers):
        cut = _line_mask(barriers, grid, resolution, float(cfg.get("curb_barrier_m", 0.05) or 0.0)) & foot
        report["curb_cut_area_m2"] = round(float(cut.sum() * cell_area), 2)
        foot = foot & ~cut   # the curb itself is no fill: the pavement edges on both sides end at it
    labels, count = ndimage.label(foot, structure=np.ones((3, 3), dtype=bool))
    report["objects"] = int(count)
    sizes = np.bincount(labels.ravel(), minlength=count + 1) * cell_area
    large = np.flatnonzero(sizes > float(cfg["max_area_m2"]))
    large = large[large > 0]
    report["skipped_large"] = int(len(large))
    usable = foot & ~np.isin(labels, large) if len(large) else foot
    if not usable.any():
        return {}, report
    # surface label per visible cell: 1..3 = pavement kinds, 4 = terrain; the group with most points wins
    groups = [KIND_CODES[kind] for kind in c.PAVEMENT_KINDS] + [tuple(int(x) for x in cfg["terrain_classes"])]
    counts = np.zeros((len(groups), *foot.shape), dtype=np.int32)
    for g, codes in enumerate(groups):
        sel = inside & np.isin(ps.classes, np.asarray(codes, dtype=ps.classes.dtype))
        if sel.any():
            np.add.at(counts[g], (row[sel], col[sel]), 1)
    seen = counts.max(axis=0) > 0
    surface = np.where(seen, counts.argmax(axis=0) + 1, 0)
    seeds = seen & ~foot     # labels come from the surroundings, never from stray points under the object
    if not seeds.any():
        return {}, report
    dist, (near_r, near_c) = ndimage.distance_transform_edt(~seeds, return_indices=True)
    reach = usable & (dist * resolution <= float(cfg["max_fill_distance_m"]))
    fill_label = np.where(reach, surface[near_r, near_c], 0)
    share = float(cfg.get("uniform_share", 1.1))
    if share <= 1.0:
        # the visible surface around each object votes; a clear majority fills the whole object with its kind
        foot_dist, (foot_r, foot_c) = ndimage.distance_transform_edt(~foot, return_indices=True)
        ring = seeds & (foot_dist * resolution <= max(float(cfg.get("ring_m", 1.0)), resolution))
        votes = np.zeros((count + 1, len(groups) + 1), dtype=np.int64)
        np.add.at(votes, (labels[foot_r[ring], foot_c[ring]], surface[ring]), 1)
        total = votes.sum(axis=1)
        winner = votes.argmax(axis=1)
        uniform = (total > 0) & (votes.max(axis=1) >= share * np.maximum(total, 1))
        uniform[0] = False
        if len(large):
            uniform[large] = False
        report["objects_uniform"] = int(uniform.sum())
        whole = reach & uniform[labels]
        fill_label = np.where(whole, winner[labels], fill_label)
    extras: dict[str, np.ndarray] = {}
    filled_objects: set[int] = set()
    for number, kind in enumerate(c.PAVEMENT_KINDS, start=1):
        cells = fill_label == number
        if cells.any():
            extras[kind] = cells
            report["area_m2"][kind] = round(float(cells.sum() * cell_area), 2)
            filled_objects.update(int(v) for v in np.unique(labels[cells]))
    report["objects_filled"] = len(filled_objects - {0})
    report["terrain_area_m2"] = round(float((fill_label == len(groups)).sum() * cell_area), 2)
    return extras, report


def lawn_polygons(
    ps: c.PointSet,
    *,
    resolution: float = 0.10,
    min_area: float = 2.0,
    close_radius: float = 0.3,
    simplify: float = 0.03,
    open_radius: float | None = None,
    dropped: list[dict] | None = None,
) -> list[Polygon]:
    """Lawn area polygons (LOW_VEGETATION) built like :func:`pavement_polygons`."""
    if len(ps) == 0:
        return []
    kept, drops = _kind_polygons(
        ps, LAWN_CODES, resolution=resolution, min_area=min_area, close_radius=close_radius,
        open_radius=open_radius, simplify=simplify, bounds=_cloud_bounds(ps),
    )
    for d in drops:
        d["kind"] = "lawn"
        LOGGER.info("lawn polygon dropped: area %.2f m2", d["area"])
        if dropped is not None:
            dropped.append(d)
    return kept
