# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Resumable end-to-end outdoor environment pipeline."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import pickle
import time
import traceback
import threading
from typing import Any

import numpy as np
import psutil

from samcloud.drone import contracts as c
from samcloud.drone.contracts import PointSet, load_drone_config

LOGGER = logging.getLogger(__name__)

STEPS = ("load", "semantics", "terrain", "vegetation", "pavement", "tin", "buildings", "site", "scene", "ai_review", "export", "qa", "report")
# "site" builds the curb, marking and manhole elements from the pavement curbs on the final TIN, so a new pavement or TIN
# result must rebuild it (a stale site.pkl gives curb elements that no longer match the curbs of the DXF).
DEPENDENCIES = {"semantics": ("load",), "terrain": ("load",), "vegetation": ("terrain",), "pavement": ("terrain",),
                "tin": ("terrain", "pavement"), "buildings": ("terrain", "semantics", "tin"), "site": ("terrain", "pavement", "tin"),
                "scene": ("vegetation", "pavement", "tin", "buildings", "site"), "ai_review": ("scene",), "export": ("scene", "ai_review"),
                "qa": ("export",), "report": ("qa",)}


RESUMED = "resume: completed checkpoint"  # reason of a step taken over from an earlier run; it stays completed


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh: pickle.dump(value, fh)


def _load(path: Path, default=None):
    try:
        with path.open("rb") as fh: return pickle.load(fh)
    except FileNotFoundError: return default


def _json(path: Path, value: Any) -> None:
    from samcloud.drone.env_job import _write_json

    _write_json(path, value)


class _PeakRssMonitor:
    """Sample process RSS while a pipeline step runs."""

    def __init__(self, process: psutil.Process) -> None:
        self.process = process
        self.peak = process.memory_info().rss
        self.running = False
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while self.running:
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(.05)

    def start(self) -> None:
        self.running = True
        self.thread.start()

    def stop(self) -> float:
        self.running = False
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)
        return self.peak / (1024 * 1024)


def _sampler(report: dict):
    dtm = np.asarray(report["dtm"], float); bounds = tuple(report["bounds"]); resolution = float(report["resolution"])
    if not np.isfinite(dtm).all():
        from scipy import ndimage
        valid = np.isfinite(dtm)
        if not valid.any():
            raise ValueError("DTM has no finite samples")
        nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        dtm = dtm[tuple(nearest)]
    def sample(xy, y=None):
        scalar = y is not None and np.asarray(xy).ndim == 0 and np.asarray(y).ndim == 0
        values = np.asarray((xy, y) if y is not None else xy, float).reshape(-1, 2)
        col = np.clip(np.rint((values[:, 0] - bounds[0]) / resolution).astype(int), 0, dtm.shape[1] - 1)
        row = np.clip(np.rint((bounds[3] - values[:, 1]) / resolution).astype(int), 0, dtm.shape[0] - 1)
        sampled = dtm[row, col]
        return float(sampled[0]) if scalar else sampled
    return sample


def _dtm_support(report: dict, support_spacing_m: float | None = None) -> np.ndarray:
    """Return every valid DTM cell centre as the terrain-TIN candidate surface."""
    dtm = np.asarray(report["dtm"], dtype=float)
    validity = np.asarray(report["validity"])
    xmin, _ymin, _xmax, ymax = map(float, report["bounds"])
    resolution = float(report["resolution"])
    rows, cols = np.nonzero((validity > 0) & np.isfinite(dtm))
    if len(rows) < 3:
        raise ValueError("DTM has fewer than three valid support cells")
    xy = np.column_stack((xmin + (cols + 0.5) * resolution, ymax - (rows + 0.5) * resolution))
    return np.column_stack((xy, dtm[rows, cols]))


def _thin_pointset_voxels(pointset: PointSet, voxel_m: float) -> PointSet:
    """Keep one deterministic representative per 3-D voxel."""
    if voxel_m <= 0:
        raise ValueError("working voxel size must be positive")
    xyz = np.asarray(pointset.xyz, dtype=np.float64)
    if len(xyz) == 0:
        return pointset.subset(np.empty(0, dtype=np.int64))
    lower = xyz.min(axis=0)
    cells = np.floor((xyz - lower) / float(voxel_m)).astype(np.int64)
    _unique, selected = np.unique(cells, axis=0, return_index=True)
    return pointset.subset(np.sort(selected))


def _working_cloud(pointset: PointSet, environment: dict) -> tuple[PointSet, float | None]:
    """Build the bounded working cloud from the boundary-clipped source cloud."""
    maximum = int(environment.get("max_working_points", 8_000_000))
    if maximum < 1:
        raise ValueError("environment.max_working_points must be at least one")
    setting = environment.get("working_voxel_m", "auto")
    if len(pointset) <= maximum and setting == "auto":
        return pointset, None
    if setting != "auto":
        voxel = float(setting)
        return _thin_pointset_voxels(pointset, voxel), voxel
    voxel = float(environment.get("min_working_voxel_m", 0.03))
    if voxel <= 0:
        raise ValueError("environment.min_working_voxel_m must be positive")
    while True:
        working = _thin_pointset_voxels(pointset, voxel)
        if len(working) <= maximum:
            return working, voxel
        voxel *= 1.25


def _working_pointset(cache: Path) -> PointSet:
    """Return semantic classes when available, otherwise the raw working cloud."""
    semantic = _load(cache / "semantics.pkl")
    if isinstance(semantic, dict) and isinstance(semantic.get("pointset"), PointSet):
        return semantic["pointset"]
    return _load(cache / "load.pkl")[0]


def _step_load(project: Path, out: Path, cfg: dict, cache: Path):
    from samcloud.drone.io import load_environment_pointset
    from samcloud.core.scale_estimate import ensure_estimate
    ensure_estimate(project)  # unreferenced project without scale evidence: estimate (cached) so the frame below carries it
    ps, frame = load_environment_pointset(project / "products", project_dir=project)
    info = {"points": len(ps)}
    if frame.epsg is None:
        info.update(c.frame_metadata(frame), note="lokales Koordinatensystem, keine Georeferenz",
                    export_grids={"status": "skipped", "reason": "LOCAL coordinates need no LV95 height grids."})
    from samcloud.drone import perimeter as per
    poly, binfo = per.processing_boundary(project, frame, cfg)
    (cache / "boundary.pkl").parent.mkdir(parents=True, exist_ok=True)
    _dump(cache / "boundary.pkl", poly)
    if poly is not None:
        before = len(ps)
        ps, _mask = per.clip_pointset(ps, poly, 0.0)
        per.write_perimeter_geojson(poly, frame, out / "boundary.geojson")
        info["boundary"] = {**binfo, "points_before": before, "points_after": len(ps), "geojson": str(out / "boundary.geojson")}
        info["points"] = len(ps)
    elif binfo.get("mode") != "none":
        info["boundary"] = binfo
    full = ps
    working, voxel = _working_cloud(full, cfg.get("environment", {}))
    _dump(cache / "load.pkl", (working, frame))
    if voxel is not None:
        _dump(cache / "load_full.pkl", (full, frame))
    elif (cache / "load_full.pkl").is_file():
        _dump(cache / "load_full.pkl", None)
    info.update({"points": len(working), "points_full": len(full), "points_working": len(working),
                 "working_voxel_m": voxel})
    return info


def _step_semantics(project, out, cfg, cache):
    ps, frame = _load(cache / "load.pkl")
    try:
        from samcloud.drone.semantics import run_semantics
        result = run_semantics(project / "products", out / "semantics", config=cfg, pointset=ps, frame=frame)
    except ImportError:
        result = {"pointset": ps, "instances": []}
    _dump(cache / "semantics.pkl", result); return {"available": True}


def _step_terrain(project, out, cfg, cache):
    from samcloud.terrain.rasters import export_terrain
    from samcloud.terrain.clean import clean_dtm, protect_mask
    semantic = _load(cache / "semantics.pkl")
    ps = semantic["pointset"] if isinstance(semantic, dict) and isinstance(semantic.get("pointset"), PointSet) else _load(cache / "load.pkl")[0]
    frame = _load(cache / "load.pkl")[1]
    instances = (semantic.get("instances", semantic.get("buildings", [])) if isinstance(semantic, dict) else []) or []
    del semantic
    raw = export_terrain(ps, out, frame, cfg)
    # Retain the arrays needed by later steps even when the public report only lists files.
    terrain = dict(raw)
    ground = None
    if not isinstance(terrain.get("dtm"), np.ndarray):
        from samcloud.terrain.rasters import build_dtm_raster, ground_mask
        ground = ps.xyz[ground_mask(ps, method="pmf")]
        resolution = float(cfg.get("terrain", {}).get("dtm_resolution_m", .25))
        lo, hi = ps.xyz[:, :2].min(0), ps.xyz[:, :2].max(0)
        bounds = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        terrain["dtm"], terrain["validity"], _ = build_dtm_raster(ground, resolution=resolution, bounds=bounds)
        terrain.update(bounds=bounds, resolution=resolution)
    # residual non-ground bumps are re-interpolated; pavement/curb cells and long steps stay untouched
    clean_cfg = cfg.get("terrain", {}).get("clean", {})
    dtm_raw = np.asarray(terrain["dtm"], dtype=float)
    pave_codes = (c.ROAD, c.SIDEWALK, c.PATH, c.CURB, c.MANHOLE, c.SEALED_TERRAIN, c.ROAD_MARKING)
    protect = protect_mask(ps.xyz[np.isin(ps.classes, pave_codes)], terrain["bounds"], float(terrain["resolution"]),
                           dtm_raw.shape, float(clean_cfg.get("protect_dilate_m", .5)))
    # wall-foot / green-roof points in the building footprints and shrub points are no ground
    from samcloud.terrain.footprints import ground_under_objects
    footprints = [getattr(item, "footprint", None) for item in instances]
    # Shrubs / hedges are *low vegetation* in the classification; low vegetation standing 0.5..3 m above the ground
    # model is a shrub volume (outdoor_model vegetation element), so the terrain runs underneath it (not on its top)
    from samcloud.terrain.clean import _cell_flat
    low_mask = ps.classes == c.LOW_VEGETATION
    raised_low = np.zeros(len(ps), dtype=bool)
    shrub_band = (cfg.get("vegetation") or {}).get("shrub_raised_m", (0.5, 3.0))
    # measured on a drone test project: vegetation_in_tin 0.914 -> 0.93 only, but building-2 lost 8 facades / ~110 windows and
    # QA rule 18 (terrain flush at pavement) failed, so the terrain lowering under shrub volumes is opt-in
    if low_mask.any() and shrub_band and bool((cfg.get("vegetation") or {}).get("shrub_lower_terrain", False)):
        flat, inside = _cell_flat(ps.xyz[low_mask], terrain["bounds"], float(terrain["resolution"]), dtm_raw.shape)
        ground_z = np.full(int(low_mask.sum()), np.nan)
        ground_z[inside] = np.asarray(dtm_raw, dtype=float).ravel()[flat[inside]]
        rel = ps.xyz[low_mask, 2] - ground_z
        raised_low[np.flatnonzero(low_mask)] = np.isfinite(rel) & (rel >= float(shrub_band[0])) & (rel < float(shrub_band[1]))
        from samcloud.terrain.clean import points_in_mask as _in_mask
        from scipy.ndimage import binary_dilation as _dilate
        margin = max(1, int(np.ceil(float((cfg.get("vegetation") or {}).get("shrub_pavement_margin_m", 1.0)) / float(terrain["resolution"]))))
        near_pavement = _dilate(protect, iterations=margin) if protect.any() else protect
        raised_low &= ~_in_mask(ps.xyz, near_pavement, terrain["bounds"], float(terrain["resolution"]))  # pavement edges stay flush
        shapes = [fp for fp in (getattr(item, "footprint", None) for item in instances) if fp is not None and not fp.is_empty]
        if shapes and raised_low.any():  # vegetation in / at a building (green roof edge, courtyard over a basement) is no shrub on the ground
            import shapely
            from shapely.ops import unary_union
            near_building = unary_union(shapes).buffer(float((cfg.get("vegetation") or {}).get("shrub_building_margin_m", 1.0)))
            idx = np.flatnonzero(raised_low)
            raised_low[idx[shapely.contains_xy(near_building, ps.xyz[idx, 0], ps.xyz[idx, 1])]] = False
    shrub_xyz = ps.xyz[np.isin(ps.classes, (c.SHRUB, c.MEDIUM_VEGETATION, c.TREE)) | raised_low]  # shrubs, bushes and low crowns (often labelled tree)
    dtm_raw, validity, no_wall, ground_report = ground_under_objects(
        dtm_raw, terrain["validity"], terrain["bounds"], float(terrain["resolution"]), footprints=footprints, shrub_xyz=shrub_xyz,
        settings=cfg.get("terrain", {}).get("ground_under_objects"))
    not_ground = ground_report.pop("changed_mask")
    green_roof_points = np.zeros(len(ps), dtype=bool)
    try:  # Green roof (planted roof points, also beyond the footprint) is no ground and no lawn
        from samcloud.terrain.green_roof import green_roof_exclusion
        green_roof_points, green_extra, green_report = green_roof_exclusion(ps.xyz, ps.classes, instances, dtm_raw, terrain["bounds"], float(terrain["resolution"]),
                                                                            (cfg.get("buildings") or {}).get("green_roof"))
        if green_extra and bool(((cfg.get("buildings") or {}).get("green_roof") or {}).get("terrain_lower", False)):  # opt-in (measured): green roof sticking out of the footprint re-interpolated like footprint cells
            dtm_raw, validity, no_wall_extra, extra_report = ground_under_objects(
                dtm_raw, validity, terrain["bounds"], float(terrain["resolution"]), footprints=green_extra, settings=cfg.get("terrain", {}).get("ground_under_objects"))
            not_ground |= extra_report.pop("changed_mask"); no_wall |= no_wall_extra
            green_report["lowered_cells"] = extra_report.get("building_cells", 0)
        ground_report["green_roof"] = green_report
    except Exception as exc:  # noqa: BLE001 - the terrain stays as the footprint rule built it
        ground_report["green_roof"] = {"error": f"{type(exc).__name__}: {exc}"}
    terrain["validity"] = validity
    dtm_clean, clean_report = clean_dtm(dtm_raw, terrain["validity"], float(terrain["resolution"]), protect=protect, config=cfg, no_wall=no_wall)
    clean_report["ground_under_objects"] = ground_report
    terrain.update(dtm_raw=dtm_raw, dtm_clean=dtm_clean, dtm=dtm_clean.copy(), clean_report=clean_report)
    # former lawn: grass tops are not ground -> low robust percentile per cell, holes interpolated from the surrounding ground
    from samcloud.terrain.clean import lawn_ground_dtm, points_in_mask
    lawn_report: dict = {"cells": 0}
    from samcloud.terrain.clean import lawn_points
    low_vegetation = ps.xyz[lawn_points(ps.classes, getattr(ps, "rgb", None), cfg) & ~green_roof_points & ~raised_low]  # Shrub volumes are no lawn
    lawn_mask = None
    if len(low_vegetation):
        support = ps.xyz[np.isin(ps.classes, (c.GROUND, c.LOW_VEGETATION)) & ~green_roof_points & ~raised_low]
        lawn_dtm, lawn_mask, lawn_report = lawn_ground_dtm(dtm_clean, terrain["bounds"], float(terrain["resolution"]), low_vegetation, support, protect=protect | no_wall, config=cfg)
        terrain.update(dtm_clean=lawn_dtm, dtm=lawn_dtm.copy(), lawn_mask=lawn_mask, lawn_report=lawn_report)
    # terraces / ramps: dense, flat ground-class points clearly above the filtered DTM are ground (not a bump)
    from samcloud.terrain.clean import restore_raised_ground
    from samcloud.terrain.footprints import polygon_mask
    in_buildings = polygon_mask(footprints, terrain["bounds"], float(terrain["resolution"]), dtm_raw.shape)
    raised_dtm, raised_mask, raised_report = restore_raised_ground(
        terrain["dtm_clean"], terrain["bounds"], float(terrain["resolution"]), ps.xyz[ps.classes == c.GROUND],
        exclude=in_buildings | not_ground, config=cfg)
    if raised_mask.any():
        terrain.update(dtm_clean=raised_dtm, dtm=raised_dtm.copy(), raised_mask=raised_mask)
    clean_report["raised_ground"] = raised_report
    if ground is not None:
        if not_ground.any():  # green-roof / wall-foot / shrub points are not judged as ground
            ground = ground[~points_in_mask(ground, not_ground, terrain["bounds"], float(terrain["resolution"]))]
        if lawn_mask is not None and lawn_mask.any():  # the lawn cells are judged separately (grass tops would count as errors)
            ground = ground[~points_in_mask(ground, lawn_mask, terrain["bounds"], float(terrain["resolution"]))]
        step = int(np.ceil(len(ground) / int(cfg.get("terrain", {}).get("deviation", {}).get("max_points", 400_000))))
        terrain["ground_sample"] = np.asarray(ground[::max(step, 1)], dtype=np.float64)
    _dump(cache / "terrain.pkl", terrain); return {"files": terrain.get("files", {}), "clean": clean_report, "lawn": lawn_report,
                                                 "ground_under_objects": ground_report}


def _step_vegetation(project, out, cfg, cache):
    from samcloud.environment.vegetation import detect_shrubs, detect_trees
    from samcloud.outdoor_model.vegetation import build_vegetation
    ps, _frame = _working_pointset(cache), _load(cache / "load.pkl")[1]; terrain = _load(cache / "terrain.pkl"); sample = _sampler(terrain)
    from samcloud.environment.vegetation import shrubs_beside_trees
    trees, shrubs = detect_trees(ps, sample, config=cfg), detect_shrubs(ps, sample)
    shrubs = shrubs_beside_trees(shrubs, trees, sample)  # No shrub body under its own tree's crown
    result = build_vegetation(trees, shrubs, (), sample, config=cfg, points=ps.xyz)
    rejected = [{"shrub": s.shrub_id, "reason": s.reason} for s in shrubs if s.status != "ok"]
    _dump(cache / "vegetation.pkl", result); return {"trees": len(trees), "shrubs": len(shrubs), "shrubs_rejected": rejected}


def _step_pavement(project, out, cfg, cache):
    from samcloud.environment.pavement import movable_footprints, pavement_polygons
    from samcloud.environment.curbs import curb_axes
    from shapely.ops import unary_union
    ps, _frame = _working_pointset(cache), _load(cache / "load.pkl")[1]
    curb_report: dict = {}
    fill_report: dict = {}
    # the ground under parked cars / machines / material takes the kind of its surroundings, and curbs hidden by them are bridged
    footprints = movable_footprints(ps, cfg)
    occluders = unary_union(footprints) if footprints else None
    curbs = curb_axes(ps, config=cfg, report=curb_report, occluders=occluders)
    # the curbs (bridged ones too) are barriers of the fill: a car across a curb fills road and sidewalk up to the curb line
    result = {"polygons": pavement_polygons(ps, config=cfg, report=fill_report, barriers=[cb.points for cb in curbs]), "lawns": [],
              "curbs": curbs,  # lawn is no output category: former lawn is plain terrain
              "movable_footprints": footprints}
    plugin_report: dict = {}
    try:  # expert-script plugin slot pavement_boundary (P3); off unless scripts_tournament, undo = SAMCLOUD_SLOT_PLUGINS=0
        from samcloud.assistant.scripts.plugins import run_step_plugins
        result["polygons"], plugin_report = run_step_plugins("pavement", result["polygons"], project=project, ps=ps,
                                                             extra={"curbs": curbs}, log=LOGGER.info)
    except Exception as exc:  # noqa: BLE001 - the step keeps its own polygons
        plugin_report = {"error": f"{type(exc).__name__}: {exc}"}
    ortho_info = _write_ortho(ps, _frame, out, cfg, cache)
    if ortho_info:
        result["ortho_cache"] = ortho_info["cache"]
    _dump(cache / "pavement.pkl", result)
    counts = {k: len(v) for k, v in result.items() if k != "ortho_cache"}
    if ortho_info:
        counts["ortho"] = ortho_info
    counts["fill_under_objects"] = fill_report.get("fill_under_objects")
    counts["road_break"] = fill_report.get("road_break")  # road cells cut out along a height break (R8)
    counts["path_edges"] = fill_report.get("path_edges")  # path / sidewalk outlines snapped and smoothed (R8)
    if plugin_report:
        counts["slot_plugins"] = plugin_report
    return {**counts, **{f"curb_{k}": v for k, v in curb_report.items() if k != "removed_axes"}}


def _write_ortho(ps, frame, out: Path, cfg: dict, cache: Path):
    """Top-down RGB raster of the coloured cloud for the image edge refinement (None without colours)."""
    from samcloud.environment.image_edges import image_settings
    from samcloud.environment.ortho_rgb import build_ortho_rgb
    icfg = image_settings(cfg)
    if not icfg["enabled"] or getattr(ps, "rgb", None) is None:
        return None
    started = time.perf_counter()
    ortho = build_ortho_rgb(ps.xyz, ps.rgb, cell_m=float(icfg["cell_m"]), z_percentile=float(icfg["z_percentile"]),
                            hole_fill_cells=int(icfg["hole_fill_cells"]))
    if ortho is None:
        return None
    tif = ortho.to_geotiff(out / "ortho_rgb.tif", frame)
    _dump(cache / "ortho_rgb.pkl", ortho)
    return {"cache": str(cache / "ortho_rgb.pkl"), "tif": str(tif), "cell_m": ortho.cell, "shape": list(ortho.shape),
            "valid_fraction": round(float(ortho.valid.mean()), 3), "seconds": round(time.perf_counter() - started, 1)}


def _refine_with_image(kinds: dict, regions: dict, pave: dict, cfg: dict):
    """Move the boundaries between road/sidewalk/path/terrain onto the image edges (falls back to the input)."""
    from dataclasses import replace
    from samcloud.environment.image_edges import clean_settings, image_settings, refine_partition
    from samcloud.environment.ortho_rgb import OrthoRGB
    ortho = _load(Path(pave["ortho_cache"])) if pave.get("ortho_cache") and image_settings(cfg)["enabled"] else None
    if not isinstance(ortho, OrthoRGB):
        ortho = None   # no colours: only the geometric clean-up acts
    if ortho is None and not clean_settings(cfg)["enabled"]:
        return kinds, regions
    result = refine_partition(regions, ortho, pave.get("curbs", ()), config=cfg)
    pave["image_edges"] = result.report
    if "fallback" in result.report:
        return kinds, regions
    new_kinds = {}
    for kind, items in kinds.items():
        new_kinds[kind] = []
        for item, faces in zip(items, result.regions[kind]):
            for n, face in enumerate(faces, start=1):
                new_kinds[kind].append(replace(item, polygon=face, pavement_id=item.pavement_id if len(faces) == 1 else f"{item.pavement_id}_{n}"))
    new_regions = {**{k: [p.polygon for p in v] for k, v in new_kinds.items()}, "lawn": [f for faces in result.regions.get("lawn", []) for f in faces]}
    return new_kinds, new_regions


def _apply_edge_fit(topo, pave: dict, cfg: dict):
    """Replace the cleaned polygons and curb axes by their line/arc fits (shared edges are fitted once)."""
    from dataclasses import replace
    from samcloud.environment import topology as env_topology
    from samcloud.terrain.edges import fit_surfaces
    from shapely.errors import GEOSException
    kinds = {k: [p for p in topo.polygons if p.kind == k] for k in c.PAVEMENT_KINDS}
    regions = {**{k: [p.polygon for p in v] for k, v in kinds.items()}, "lawn": list(topo.lawns)}
    image_error = None
    try:
        kinds, regions = _refine_with_image(kinds, regions, pave, cfg)
    except GEOSException as error:  # a label-dependent non-noded intersection must not stop the TIN step
        image_error = f"{type(error).__name__}: {error}"
        LOGGER.warning("Image edge refinement skipped, unrefined polygons kept (%s)", image_error)
    fit = fit_surfaces(regions, pave.get("curbs", ()), config=cfg)
    if image_error is not None:
        fit.report["image_edge_refinement_skipped"] = image_error
    if "fallback" in fit.report:
        return fit
    from samcloud.environment.image_edges import close_slivers
    fit.report["slivers_closed"] = close_slivers(fit.regions)  # refitting can leave cm-wide slivers between neighbours
    polygons = []
    for kind, items in kinds.items():
        for item, faces in zip(items, fit.regions[kind]):
            for n, face in enumerate(faces, start=1):
                polygons.append(replace(item, polygon=face, pavement_id=item.pavement_id if len(faces) == 1 else f"{item.pavement_id}_{n}"))
    topo.polygons = polygons
    topo.lawns = [face for faces in fit.regions.get("lawn", []) for face in faces]
    named = {k: [p.polygon for p in polygons if p.kind == k] for k in c.PAVEMENT_KINDS}
    named["lawn"] = topo.lawns
    topo.report = {f"{a}|{b}": r for (a, b), r in env_topology.pairwise_report({k: v for k, v in named.items() if v}, tolerance=0.05).items()}
    by_id = {fc.curb_id: fc for fc in fit.curbs}
    from samcloud.environment.curbs import transfer_curb_section  # keeps foot height, road side and gutter data on the fitted axis
    pave["curbs"] = [transfer_curb_section(cb, by_id[cb.curb_id].dense_xyz) if cb.curb_id in by_id else cb for cb in pave.get("curbs", ())]
    return fit


def _label_stats(tin) -> dict:
    labels = np.asarray(tin.labels); tris = np.asarray(tin.triangles)
    return {name: {"triangles": int((labels == code).sum()),
                   "vertices": int(len(np.unique(tris[labels == code]))) if (labels == code).any() else 0}
            for name, code in c.TIN_LABELS.items()}


def _step_tin(project, out, cfg, cache):
    from samcloud.outdoor_model.pavement import pavement_topology
    from samcloud.terrain.clean import smooth_pavement_surfaces, tin_deviation
    from samcloud.terrain.tin import build_labeled_tin
    _ps, _frame = _working_pointset(cache), _load(cache / "load.pkl")[1]; terrain = _load(cache / "terrain.pkl"); pave = _load(cache / "pavement.pkl")
    topo = pavement_topology(pave["polygons"], [], pave["curbs"], config=cfg)  # no lawn regions (older caches may still hold some)
    fit = None
    if bool(cfg.get("edges", {}).get("enabled", False)):
        fit = _apply_edge_fit(topo, pave, cfg)
    pave.update(polygons=topo.polygons, lawns=topo.lawns, topology_qa=topo.dropped, edge_fit=fit,
                edge_report=getattr(fit, "report", None))
    _dump(cache / "pavement.pkl", pave)
    # smooth the pavement surfaces on the bump-cleaned DTM (the boundary clip of the terrain step is kept)
    if isinstance(terrain.get("dtm_clean"), np.ndarray):
        base = np.where(np.isfinite(np.asarray(terrain["dtm"], float)), terrain["dtm_clean"], np.nan)
    else:
        base = np.asarray(terrain["dtm"], float)
    smooth_report = {"enabled": False}
    if cfg.get("terrain", {}).get("smooth", {}).get("enabled", True):
        base, smooth_report = smooth_pavement_surfaces(base, terrain["bounds"], float(terrain["resolution"]), topo.polygons, config=cfg)
    terrain["dtm"] = base; terrain["smooth_report"] = smooth_report
    _dump(cache / "terrain.pkl", terrain)
    sample = _sampler(terrain)
    regions = topo.regions()
    tin_cfg = cfg.get("terrain", {}).get("tin", {})
    ground = _dtm_support(terrain, tin_cfg.get("support_spacing_m"))
    tol_terrain = float(tin_cfg.get("tolerance_terrain_m", tin_cfg.get("tolerance_m", .04)))
    tol_pavement = float(tin_cfg.get("tolerance_pavement_m", tol_terrain))
    by_label = {"road": tol_pavement, "sidewalk": tol_pavement, "path": tol_pavement, "terrain": tol_terrain}
    # manholes are TIN constraints (the terrain lies 1 mm below the cover) and vertical steps get a top and a bottom edge
    from samcloud.outdoor_model.civil import manhole_detections
    from samcloud.terrain import steps as terrain_steps
    terrain_cfg = cfg.get("terrain", {})
    manholes = [(float(m.center[0]), float(m.center[1]), float(m.center[2]), float(m.diameter)) for m in manhole_detections(_ps) if m.status == "ok"]
    from samcloud.environment.curbs import measured_curb_levels
    step_runs = terrain_steps.detect_steps(regions, sample, curbs=pave.get("curbs", ()), dtm=terrain["dtm"], dtm_bounds=terrain["bounds"], dtm_resolution=terrain["resolution"], config=cfg,
                                           curb_levels=measured_curb_levels(_ps, pave.get("curbs", ()), cfg.get("curb")))
    from samcloud.terrain.flush import plan_flush
    flush_plan = plan_flush(regions, sample, step_runs, config=cfg)   # pavement edges are flush with the terrain (no lip)
    started = time.perf_counter()
    tin = build_labeled_tin(ground, regions=regions, dtm_sampler=sample,
        manholes=manholes, manhole_ring_segments=int(terrain_cfg.get("manhole_ring_segments", 16)),
        manhole_below_m=float(terrain_cfg.get("manhole_below_m", .001)), steps=step_runs, step_config=terrain_cfg.get("step"), flush=flush_plan,
        buffer=float(tin_cfg.get("constraint_buffer_m", .05)), min_angle_deg=float(tin_cfg.get("min_angle_deg", 20)),
        max_steiner_per_edge=int(tin_cfg.get("max_steiner_per_edge", 50)),
        thin_spacing=tin_cfg.get("thin_spacing_m"), tolerance=tol_terrain, tolerance_by_label=by_label,
        initial_spacing=tin_cfg.get("initial_spacing_m"), max_vertices=tin_cfg.get("max_vertices"),
        max_refinement_rounds=int(tin_cfg.get("max_refinement_rounds", 2)))
    from samcloud.terrain.holes import close_surface_holes  # small / explained surface holes closed, possible structures marked
    hole_report = close_surface_holes(tin, _ps, config=cfg)
    _dump(cache / "tin.pkl", tin)
    dev_cfg = cfg.get("terrain", {}).get("deviation", {})
    deviation = tin_deviation(tin, terrain["ground_sample"], max_points=int(dev_cfg.get("max_points", 400_000))) if isinstance(terrain.get("ground_sample"), np.ndarray) else {}
    for name, row in deviation.get("labels", {}).items():
        limit = float(dev_cfg.get("max_rms_pavement_m", .04)) if name in c.PAVEMENT_KINDS else float(dev_cfg.get("max_rms_terrain_m", .06))
        row["limit_rms_m"] = limit; row["ok"] = bool(row["rms_m"] <= limit)
    report = {"clean": terrain.get("clean_report"), "smooth": smooth_report, "deviation": deviation, "labels": _label_stats(tin),
              "edges": getattr(fit, "report", None), "topology_worst_cm2": topo.worst_cm2(),
              "lawn": terrain.get("lawn_report"), "steps": getattr(tin, "step_report", None), "flush": getattr(tin, "flush_report", None),
              "step_sources": {src: sum(1 for r in step_runs if r.source == src) for src in ("curb", "pavement", "wall")}, "manholes": len(manholes)}
    (out / "terrain_clean_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return {"triangles": len(tin.triangles), "vertices": len(tin.vertices),
            "simplify_report": getattr(tin, "simplify_report", None), "seconds": round(time.perf_counter() - started, 3),
            "support_cells": int(len(ground)), "constraint_report": getattr(tin, "constraint_report", None),
            "deviation": deviation, "labels": report["labels"], "edges": report["edges"], "smooth": smooth_report,
            "steps": report["steps"], "flush": report["flush"], "step_sources": report["step_sources"], "manholes": len(manholes), "lawn": report["lawn"],
            "holes": {k: v for k, v in hole_report.items() if k != "details"}}


def _building_lod1_fallback(inst, points: PointSet, building_id: int, sampler, reason: str):
    """Create a recoverable LoD1 envelope when one building derivation fails."""
    from shapely.geometry import Polygon
    from samcloud.buildings.extrude import extrude_lod1
    from samcloud.drone.contracts import BuildingModel

    footprint = getattr(inst, "footprint", None)
    if not isinstance(footprint, Polygon) or footprint.is_empty or footprint.area <= 1e-8:
        return None
    ground = float(sampler(footprint.representative_point().x, footprint.representative_point().y))
    xyz = np.asarray(points.xyz, dtype=float)
    # extrude_lod1 takes the ABSOLUTE roof height (it got the height above the ground before, a roof shifted by the
    # ground level), and the roof follows the roof points: levels when there are several (steps, a parapet is no
    # level), else their median - not the 95th percentile of all points (gcp building-6: roof p90 2.7 m above its points)
    classes = np.asarray(getattr(points, "classes", None) if getattr(points, "classes", None) is not None else np.zeros(len(xyz)))
    roof_xyz = xyz[np.isin(classes, (c.ROOF_FLAT, c.ROOF_INCLINED))] if len(classes) == len(xyz) else xyz[:0]
    if len(roof_xyz) < 20:
        roof_xyz = xyz[xyz[:, 2] >= np.nanpercentile(xyz[:, 2], 80)] if len(xyz) else xyz
    model = None
    try:
        from samcloud.assistant.domains.outdoor_rebuild import build_model, roof_levels_from_points

        import shapely as _shapely
        inside = roof_xyz[_shapely.contains_xy(footprint, roof_xyz[:, 0], roof_xyz[:, 1])] if len(roof_xyz) else roof_xyz
        levels = [level for level in roof_levels_from_points(footprint, inside) if level["z"] >= ground + 2.0]
        if len(levels) >= 2:
            model = build_model(building_id, footprint, ground, {"type": "flat_multi", "eave": min(lv["z"] for lv in levels), "levels": levels})
    except Exception:  # noqa: BLE001 - the flat box below
        model = None
    if model is not None:
        return BuildingModel(building_id, "1.3", model.vertices, model.faces, model.face_roles, "lod1_fallback", reason,
                             heights={"ground": ground, "eave": float(model.heights["eave"]), "ridge": float(model.heights["ridge"]),
                                      "levels": len(levels)})
    top = max(float(np.nanmedian(roof_xyz[:, 2])) if len(roof_xyz) else ground + 3.0, ground + 1.0)
    vertices, faces, roles = extrude_lod1(footprint, top, ground)
    if len(vertices) < 4 or len(faces) == 0:
        return None
    return BuildingModel(building_id, "1.2", vertices, faces, roles, "lod1_fallback", reason,
                         heights={"ground": ground, "height": top - ground, "eave": top, "ridge": top})


def _other_footprints(instances, inst, without=()):
    """Union of the source footprints of every other building instance (None without) except the positions ``without``."""
    from shapely.ops import unary_union
    others = [getattr(item, "footprint", None) for number, item in enumerate(instances) if item is not inst and number not in without]
    others = [item for item in others if item is not None and not item.is_empty]
    return unary_union(others) if others else None


def _step_buildings(project, out, cfg, cache):
    import rasterio
    from shapely.geometry import Point
    from samcloud.outdoor_model.buildings import build_building_elements
    from samcloud.buildings.reconstruct import reconstruct_building
    from samcloud.buildings.facades import facade_surfaces
    from samcloud.buildings.openings import detect_building_openings, load_local_lines
    from samcloud.drone import contracts as c
    ps, _frame = _working_pointset(cache), _load(cache / "load.pkl")[1]; terrain = _load(cache / "terrain.pkl"); sample = _sampler(terrain)
    semantic = _load(cache / "semantics.pkl", {})
    instances = semantic.get("instances", semantic.get("buildings", [])) if isinstance(semantic, dict) else []
    plugin_report: dict = {}
    try:  # expert-script plugin slots facade_plane / roof_faces (P3); off unless scripts_tournament, undo = SAMCLOUD_SLOT_PLUGINS=0
        from samcloud.assistant.scripts.plugins import run_step_plugins
        instances, plugin_report = run_step_plugins("buildings", list(instances), project=project, ps=ps, log=LOGGER.info)
    except Exception as exc:  # noqa: BLE001 - the step keeps its own instances
        plugin_report = {"error": f"{type(exc).__name__}: {exc}"}
    from samcloud.buildings.base import make_tin_sampler
    tin_now = _load(cache / "tin.pkl", None)
    settle_report = None
    settle_cfg = (cfg.get("terrain") or {}).get("wall_foot_settle") or {}
    if settle_cfg.get("enabled") and tin_now is not None and instances:  # No raised strip up the walls in the TIN
        try:
            from samcloud.outdoor_model.terrain import settle_tin_at_walls
            tin_now, settle_report = settle_tin_at_walls(tin_now, [getattr(item, "footprint", None) for item in instances], settle_cfg)
            if settle_report.get("lowered"):
                _dump(cache / "tin.pkl", tin_now)  # walls, terrain, curbs and markings of this run follow the settled ground
        except Exception as exc:  # noqa: BLE001 - the TIN stays as built
            settle_report = {"error": f"{type(exc).__name__}: {exc}"}
    base_sampler = make_tin_sampler(tin_now, fallback=sample)  # wall bottoms follow the final TIN (DTM when absent)
    dsm_points = np.empty((0, 3), dtype=float)
    dsm_resolution = float(cfg.get("terrain", {}).get("dsm_resolution_m", 0.10))
    try:
        with rasterio.open(out / "dsm.tif") as source:
            dsm = source.read(1, masked=True).filled(np.nan).astype(float)
            transform = source.transform
            dsm_resolution = float(abs(transform.a))
        validity_path = out / "dsm_validity.tif"
        measured = np.isfinite(dsm)
        if validity_path.is_file():
            with rasterio.open(validity_path) as source:
                measured &= source.read(1) == 1
        rows, columns = np.nonzero(measured)
        east, north = transform * (columns + 0.5, rows + 0.5)
        dsm_points = _frame.from_lv95(np.column_stack((east, north, dsm[rows, columns])))
    except Exception as exc:
        LOGGER.warning("DSM roof sampling is unavailable, falling back to point-cloud roofs: %s", exc)
    boundary = _load(cache / "boundary.pkl", None)
    merge_report: list = []
    try:  # roof closure: instances that split one continuous roof are one building (no roof hole between them)
        from samcloud.buildings.roof_closure import merge_split_instances
        instances, merge_report = merge_split_instances(list(instances), dsm_points, sample, (cfg.get("buildings") or {}).get("roof_closure"))
    except Exception as exc:  # noqa: BLE001 - the instances stay as they are
        merge_report = [{"error": f"{type(exc).__name__}: {exc}"}]
    separation_cfg = (cfg.get("buildings") or {}).get("separation")
    separation_report: dict = {}
    originals = list(instances)
    order, higher = list(range(len(instances))), {}
    try:  # every roof to one building: overhang strips back to their house, the lower of two touching houses is built after the higher
        from samcloud.buildings.separation import build_order, far_below, in_order, seam_of, settle_roof_strips
        from samcloud.buildings.wall_choice import build_settled
        instances, separation_report["strips"] = settle_roof_strips(instances, ps.xyz, dsm_points, separation_cfg)
        higher = build_order(instances, ps.xyz, dsm_points, separation_cfg)
        order = in_order(len(instances), higher)
    except Exception as exc:  # noqa: BLE001 - the instances stay as they are
        separation_report["error"] = f"{type(exc).__name__}: {exc}"
        order, higher = list(range(len(instances))), {}
    built: dict[int, object] = {}  # models by position in ``instances``
    corner_photos, corner_photo_report = None, "none (no photo label source: corners decided on the points)"
    try:  # SAM label rasters of the photos as corner evidence, when a source is registered (no GPU here)
        from samcloud.assistant.photo_evidence import source_for
        corner_photos = source_for(project, "site", None, kind="outdoor")
        if corner_photos is not None:
            corner_photo_report = f"{len(corner_photos.views)} labelled views"
    except Exception as exc:  # noqa: BLE001 - photos are optional evidence
        corner_photos, corner_photo_report = None, f"none ({type(exc).__name__})"
    facade_lines = load_local_lines(project, _frame)  # measured 3D lines (samcloud/lines3d): window edges and mullions; None without
    models=[]; opens={}; facades={}; qa=[]; facade_reports={}; failure_reasons=[]; roof_reports={}
    fallback_count = dropped_count = 0
    photo_detector = None
    if ((cfg.get("openings") or {}).get("photo") or {}).get("enabled"):
        from samcloud.buildings.facade_photos import FacadePhotoDetector
        photo_detector = FacadePhotoDetector(project, _frame, (cfg.get("openings") or {}).get("photo"))
    ortho_builder, ortho_windows, ortho_counts, ortho_openings = None, None, {}, {}
    ortho_cfg = cfg.get("facade_ortho") or {}
    if ortho_cfg.get("enabled"):  # Rectified facade orthophotos (products/environment/facades) + windows / doors on them
        from samcloud.buildings.facade_ortho import FacadeOrthoBuilder
        from samcloud.buildings.facade_windows import ortho_windows_for
        ortho_builder = FacadeOrthoBuilder(project, _frame, ortho_cfg, out_dir=out / "facades")
        if (ortho_cfg.get("windows") or {}).get("enabled", True):
            ortho_windows = ortho_windows_for(ortho_cfg.get("windows"), photo_detector)  # One SAM3 copy on the GPU

    def roof_window(footprint):
        """The DSM points around a source footprint."""
        if footprint is None or footprint.is_empty or not len(dsm_points):
            return np.empty((0, 3), dtype=float)
        min_x, min_y, max_x, max_y = footprint.bounds
        return dsm_points[(dsm_points[:, 0] >= min_x - 1.0) & (dsm_points[:, 0] <= max_x + 1.0) & (dsm_points[:, 1] >= min_y - 1.0) & (dsm_points[:, 1] <= max_y + 1.0)]

    separated = bool(separation_report.get("strips") or higher)
    for number in order:
        inst = instances[number]
        bid = int(getattr(inst, "building_id", -1))
        building_points = ps.subset(inst.point_indices)
        source_footprint = getattr(inst, "footprint", None)
        building_dsm = roof_window(source_footprint)

        def build(item, config, seam, before=False, number=number):
            footprint = getattr(item, "footprint", None)
            cut = False
            if footprint is not None and boundary is not None:
                ring = list(footprint.exterior.coords)[:-1]
                cut = bool(ring and sum(boundary.boundary.distance(Point(x, y)) <= dsm_resolution * 1.5 for x, y in ring) / len(ring) >= 0.45)
            return reconstruct_building(
                ps.subset(item.point_indices),
                int(getattr(item, "building_id", -1)),
                dtm_sampler=sample,
                base_sampler=base_sampler,
                config=config,
                dsm_roof_points=roof_window(footprint),
                dsm_cell_area_m2=dsm_resolution * dsm_resolution,
                cut_by_boundary=cut,
                context_points=ps,  # facade points of buildings.facade_inset (facade points may lie outside the instance)
                corner_photos=corner_photos,
                # the roof extension never enters another building
                exclude_footprints=_other_footprints(originals, item) if before else _other_footprints(instances, item, far_below(number, higher) if higher else ()),
                **({"seam": seam} if seam is not None else {}),
            )

        try:
            seam = seam_of([built.get(other) for other in higher[number]], source_footprint, separation_cfg) if number in higher and source_footprint is not None else None
            original = next((item for item in originals if getattr(item, "building_id", None) == bid), None) if separated else None
            model = build_settled(build, inst, original, cfg, separation_report["strips"], seam, points=building_points, context=ps, sampler=sample,
                                  dsm=building_dsm, freed=bool(far_below(number, higher))) if separated else build(inst, cfg, None)
            if model.status == "failed":
                if model.reason.startswith("plausibility rejected:"):
                    plausibility = model.heights.get("plausibility", {})
                    qa.append(c.QAEntry("building", f"building-{bid}", model.reason, plausibility))
                    roof_reports[str(bid)] = {"status": "rejected", "reason": model.reason, "roof_points": len(building_dsm), "plausibility": plausibility}
                    dropped_count += 1
                    continue
                raise RuntimeError(model.reason or "reconstruction failed")
            facade_report: dict = {}
            surfaces = facade_surfaces(model, getattr(inst, "facades", []), report=facade_report)
            photo = None
            if photo_detector is not None:  # openings.photo: SAM3 windows / doors on the rectified facade photos
                try:
                    photo = photo_detector.detect(model, surfaces)
                except Exception as exc:  # noqa: BLE001 - the point grid stays alone
                    photo_detector.report.setdefault("errors", []).append(f"building {bid}: {type(exc).__name__}: {exc}")
            if ortho_builder is not None:  # facade orthos; their windows / doors join the photo evidence where they add something
                try:
                    orthos = ortho_builder.build(model, surfaces)
                    if ortho_windows is not None and orthos:
                        from samcloud.buildings.facade_windows import combine_with_photo
                        photo, counts = combine_with_photo(photo, ortho_windows.detect(orthos), ortho_windows.settings)
                        for key, value in counts.items():
                            ortho_counts[key] = ortho_counts.get(key, 0) + value
                    del orthos
                except Exception as exc:  # noqa: BLE001 - the openings stay as without the orthos
                    ortho_builder.report.setdefault("errors", []).append(f"building {bid}: {type(exc).__name__}: {exc}")
            detected, opening_qa = detect_building_openings(building_points, model, getattr(inst, "facades", []), dtm_sampler=sample, config=cfg, context_points=ps, lines=facade_lines,
                                                            photo=photo)
            if ortho_builder is not None:
                for opening in detected:
                    ortho_openings.setdefault(f"building-{bid}_facade-{opening.facade_index}", []).append(
                        {"kind": opening.kind, "u0": opening.u0, "u1": opening.u1, "z0": opening.z0, "z1": opening.z1,
                         "source": str((opening.evidence.notes or {}).get("source", "grid"))})
            models.append(model); built[number] = model; facades[bid] = surfaces; opens[bid] = detected; qa.extend(opening_qa)
            facade_reports[bid] = facade_report
            plausibility = model.heights.get("plausibility", {})
            roof_reports[str(bid)] = {
                "status": model.status,
                "faces": int(len(model.faces)),
                "roof_rmse": model.rmse,
                "rmse_lod2": model.heights.get("rmse_lod2"),
                "rmse_all": model.heights.get("rmse_all"),
                "superstructures": model.heights.get("superstructures", {}),
                "roof_planes": model.heights.get("roof_planes", []),
                "partition_cells": model.heights.get("partition_cells", 0),
                "labels": model.heights.get("labels", []),
                "roof_points": len(building_dsm),
                "plausibility": plausibility,
                "regularization": model.heights.get("regularization", {}),
                "roof_choice": model.heights.get("roof_choice"),
                "seam": model.heights.get("seam"),
                "wall_choice": model.heights.get("wall_choice"),
                "straighten": {key: value for key, value in (model.heights.get("straighten") or {}).items() if key != "directions_deg"},
            }
            if plausibility.get("cut_by_boundary"):
                qa.append(c.QAEntry("building", f"building-{bid}", "cut_by_boundary", plausibility))
            if facade_report.get("degenerate_wall_triangles", 0):
                qa.append(c.QAEntry("facade", f"building-{bid}", "degenerate wall triangles skipped", facade_report))
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            failure_reasons.append(f"building {bid}: {message}")
            fallback = _building_lod1_fallback(inst, building_points, bid, sample, f"LoD1 fallback after: {message}")
            if fallback is None:
                qa.append(c.QAEntry("building", f"building-{bid}", message))
                dropped_count += 1
                continue
            models.append(fallback); built[number] = fallback; facades[bid] = []; opens[bid] = []
            qa.append(c.QAEntry("building", f"building-{bid}", f"LoD1 fallback after: {message}"))
            fallback_count += 1
    models = [built[number] for number in sorted(built)]  # as the instances are listed, whatever was built first
    photo_report = None
    if photo_detector is not None:  # every building is handled above (errors are caught per building): SAM3 off the GPU now
        if ortho_windows is not None:
            ortho_windows.close()  # drops its reference to the shared SAM3 first, so the release below frees the memory
        photo_detector.close()
        photo_report = photo_detector.report
        LOGGER.info("facade photos: %s", photo_report)
    ortho_report = None
    if ortho_builder is not None:
        ortho_builder.close()
        ortho_report = {**ortho_builder.report, "combine": ortho_counts}
        if ortho_windows is not None:
            ortho_windows.close()
            regularities = ortho_windows.report.pop("regularity", [])
            ortho_report["windows"] = {**ortho_windows.report, "mean_regularity": round(float(np.mean(regularities)), 3) if regularities else None}
        try:
            from samcloud.buildings.facade_ortho import mark_stale, write_overview
            # An older index.html is rewritten even when this run wrote no image (it shows only current ones);
            # images of earlier runs are kept but listed as stale (facades/stale.json + this report)
            ortho_report["stale"] = mark_stale(out / "facades", ortho_builder.written)
            if ortho_builder.written or (out / "facades" / "index.html").exists():
                ortho_report["overview"] = str(write_overview(out / "facades", ortho_builder.written, ortho_openings))
        except Exception as exc:  # noqa: BLE001 - the images stand without the overview page
            ortho_report["overview_error"] = f"{type(exc).__name__}: {exc}"
    try:  # canopies (Vordächer) beside the facades: thin roof slabs with free space below; candidates only go to the AI review
        from samcloud.buildings.canopies import attach_canopies
        canopy_counts = attach_canopies(models, dsm_points, ps, sample, cfg, resolution=dsm_resolution)
        # A "building" open underneath (walkway roof between two buildings) is a canopy of its host, not a box
        from samcloud.buildings.canopies import convert_open_buildings
        models, canopy_counts["open_below"] = convert_open_buildings(models, ps, sample, cfg)
    except Exception as exc:  # noqa: BLE001 - the buildings are complete without canopies
        canopy_counts = {"error": f"{type(exc).__name__}: {exc}"}
    for model in models:  # A model re-extruded as open-below slab has a new mesh: facades / openings of the old one are stale
        if model.heights.get("open_below"):
            facades[model.building_id] = []; opens[model.building_id] = []
    from samcloud.buildings.green_roof import apply_green_roof, green_roof_settings
    green_cfg = green_roof_settings((cfg.get("buildings") or {}).get("green_roof")); green_roofs: dict = {}
    elements = []
    for model in models:
        try:
            made, more = build_building_elements([model], opens, facades, config=cfg)
            for item in made:  # Green roof = roof; evidence["green_roof"] and the green roof faces of params.roof_slabs
                if type(item).__name__ == "BuildingElement":
                    try:
                        found = apply_green_roof(item, model, green_cfg)
                        if found: green_roofs[item.id] = {k: found[k] for k in ("area_m2", "share", "points")}
                    except Exception as exc:  # noqa: BLE001 - the building stays without the green-roof record
                        green_roofs[item.id] = {"error": f"{type(exc).__name__}: {exc}"}
            elements.extend(made); qa.extend(more)
        except Exception as exc:
            qa.append(c.QAEntry("building", f"building-{model.building_id}", f"element build failed: {exc}"))
            dropped_count += 1
    _dump(cache / "buildings.pkl", {"elements": elements, "qa": qa})
    produced = sum(type(item).__name__ == "BuildingElement" for item in elements)
    if instances and not produced:
        detail = "; ".join(failure_reasons) or "no reconstruction result was usable"
        raise RuntimeError(f"no building could be produced: {detail}")
    beam_count = sum(type(item).__name__ == "BeamElement" for item in elements)
    return {"buildings": produced, "fallback": fallback_count, "dropped": dropped_count, "qa": len(qa),
            "facade_report": facade_reports, "roof_report": roof_reports, "beams": beam_count, "canopies": canopy_counts,
            "instance_merges": merge_report, "separation": separation_report, "corner_photo_evidence": corner_photo_report,
            **({"green_roofs": green_roofs} if green_roofs else {}),
            **({"slot_plugins": plugin_report} if plugin_report else {}), **({"facade_photos": photo_report} if photo_report is not None else {}),
            **({"facade_ortho": ortho_report} if ortho_report is not None else {}),
            **({"wall_foot_settle": settle_report} if settle_report is not None else {})}


def _marking_obstacles(project, frame, pave, manholes, marking_cfg) -> list:
    """Footprints (local frame) where no road marking may lie: the movable objects of the pavement step (vehicles,
    machines, material), the manhole covers and the control point targets of the project (white targets on the road)."""
    from shapely.geometry import Point
    from samcloud.environment.ortho_markings import marking_settings
    out = list(pave.get("movable_footprints", ()) or ())
    out += [Point(float(m.center[0]), float(m.center[1])).buffer(0.5 * float(m.diameter) + 0.1) for m in manholes if m.status != "rejected"]
    table = Path(project) / "control_points" / "control_points.csv"
    if frame.epsg is not None and table.is_file():
        try:
            from samcloud.control_points.repository import read_control_points
            points = read_control_points(table)
            local = frame.from_lv95(points[["x", "y", "z"]].to_numpy(dtype=float))
            radius = float(marking_settings(marking_cfg)["control_point_radius_m"])
            out += [Point(float(x), float(y)).buffer(radius) for x, y in local[:, :2]]
        except Exception as exc:  # noqa: BLE001 - the markings are searched without the targets
            LOGGER.warning("control point targets not excluded from the markings: %s", exc)
    return out


def _marking_source(ps: PointSet, cache: Path) -> PointSet:
    """Cloud to trace road paint in. A working voxel can be wider than a painted stripe, so the full-resolution cloud is
    used, but only when the working cloud holds paint points at all (it is not read for the others: RAM and time)."""
    if not (np.asarray(ps.classes) == c.ROAD_MARKING).any():
        return ps
    full = _load(cache / "load_full.pkl")
    return full[0] if full is not None else ps


def _step_site(project, out, cfg, cache):
    from samcloud.outdoor_model.site_walls import build_site_elements, fence_features, site_wall_features
    from samcloud.outdoor_model.civil import build_civil_elements, manhole_detections, marking_features
    ps, _frame = _working_pointset(cache), _load(cache / "load.pkl")[1]; sample = _sampler(_load(cache / "terrain.pkl")); pave = _load(cache / "pavement.pkl")
    from copy import deepcopy
    from shapely.ops import unary_union
    from samcloud.terrain.tin import tin_sampler
    tin = _load(cache / "tin.pkl", None)
    surface = tin_sampler(tin) if tin is not None and len(getattr(tin, "triangles", ())) else None  # the final TIN: fences, walls and curbs sit flush on it
    ground, site_cfg = sample, cfg
    if surface is not None:
        def ground(xy, _surface=surface, _dtm=sample):
            z = np.asarray(_surface(xy), float); gap = ~np.isfinite(z)
            if gap.any(): z[gap] = np.asarray(_dtm(np.asarray(xy, float).reshape(-1, 2)[gap]), float)
            return z
        site_cfg = deepcopy(cfg)
        site_cfg.setdefault("site", {}).setdefault("wall", {})["terrain_radius_m"] = 0.0  # TIN sampled directly, no disc median; fences keep the disc (low quantile: not up on a TIN spike)
    paved = [p.polygon for p in pave.get("polygons", ()) if getattr(p, "kind", "") in ("road", "sidewalk")]
    outline = unary_union([p.polygon.boundary for p in pave.get("polygons", ())]) if pave.get("polygons") else None  # where terrain.step puts curb steps
    site, qa = build_site_elements(site_wall_features(ps, ground, config=site_cfg), fence_features(ps, ground, config=site_cfg), config=site_cfg)
    markings = marking_features(_marking_source(ps, cache))
    manholes = manhole_detections(ps)
    marking_report: dict = {"from_points": sum(1 for m in markings if m.status != "rejected")}
    ortho_cfg = (cfg.get("markings") or {}).get("ortho") or {}
    marked_area = None
    if ortho_cfg.get("enabled"):  # Markings from the colour ortho on the pavement (class 82 is often empty)
        try:
            from samcloud.environment.ortho_markings import marking_settings, ortho_marking_features
            from samcloud.environment.ortho_rgb import OrthoRGB
            ortho = _load(cache / "ortho_rgb.pkl")
            kinds = set(marking_settings(ortho_cfg)["kinds"])
            marked = [p.polygon for p in pave.get("polygons", ()) if getattr(p, "kind", "") in kinds]
            marked_area = unary_union(marked) if marked else None
            ortho_report: dict = {}
            markings += ortho_marking_features(ortho if isinstance(ortho, OrthoRGB) else None, list(pave.get("polygons", ())), ortho_cfg,
                                               height=lambda xy: ground(np.asarray(xy, float)), existing=markings,
                                               objects=_marking_obstacles(project, _frame, pave, manholes, ortho_cfg), report=ortho_report)
            marking_report["from_ortho"] = ortho_report
        except Exception as exc:  # noqa: BLE001 - the point markings stay alone
            marking_report["from_ortho"] = {"error": f"{type(exc).__name__}: {exc}"}
    civil, civil_qa = build_civil_elements(pave["curbs"], markings, manholes, config=cfg, surface=surface,
                                           pavement=unary_union(paved) if paved else None, outline=outline)
    try:  # Every marking 7 mm above the final TIN (0 below the road) and on the pavement
        from samcloud.environment.ortho_markings import marking_checks
        marking_report["checks"] = marking_checks(civil, surface, marked_area if marked_area is not None else (unary_union(paved) if paved else None))
    except Exception as exc:  # noqa: BLE001
        marking_report["checks"] = {"error": f"{type(exc).__name__}: {exc}"}
    stairs_report: dict = {"count": 0}
    stair_elements: list = []
    try:  # Outdoor stairs (class "stairs" clusters and stepped terrain with evidence: >= min_risers equal risers / treads)
        from samcloud.outdoor_model.stairs import detect_stairs
        found = detect_stairs(ps.xyz, ps.classes, config=cfg)
        stair_elements, qa = list(found.elements), qa + found.qa
        stairs_report = dict(found.report)
    except Exception as exc:  # noqa: BLE001 - no stairs, the rest of the site stays
        LOGGER.warning("outdoor stairs skipped: %s", exc)
        stairs_report = {"count": 0, "error": f"{type(exc).__name__}: {exc}"}
    _dump(cache / "site.pkl", {"elements": site + civil + stair_elements, "qa": qa + civil_qa})
    return {"elements": len(site) + len(civil) + len(stair_elements), "markings": marking_report, "stairs": stairs_report}


def _boundary_dxf_entities(boundary, frame) -> dict:
    """Closed LWPOLYLINE(s) of the processing boundary on layer S-ANNO-GRENZE (LV95 like all DXF entities)."""
    if boundary is None or boundary.geom_type not in ("Polygon", "MultiPolygon"): return {}
    rings = [boundary] if boundary.geom_type == "Polygon" else list(boundary.geoms)
    items = []
    for ring in rings:
        xy = np.asarray(ring.exterior.coords)[:-1]
        items.append({"type": "lwpolyline", "closed": True, "elevation": float(frame.origin_lv95[2]),
                      "points": frame.to_lv95(np.column_stack([xy, np.zeros(len(xy))])).tolist()})
    return {"S-ANNO-GRENZE": items}


def _step_scene(project, out, cfg, cache):
    scene, dxf, qa = build_scene_outputs(project, cfg, cache)
    _dump(cache / "scene.pkl", {"scene": scene, "dxf": dxf, "qa": qa}); return {"elements": len(scene.elements)}


def _step_ai_review(project, out, cfg, cache, *, ai_review=None, cad_only=False, provider=None, model=None, fresh=False, progress=None):
    """Automatic AI review of the site scene (``samcloud.dxf.ai_review``), between ``scene`` and ``export``.

    Never raises: an inactive, unavailable, failing or timed-out review only gives a report, and the export uses the
    scene exactly as without AI. A review that applied edits rebuilds ``scene.pkl`` (the edits reach the scene through
    ``_assistant_scene_plan``), so DXF and IFC of this run contain them. A ``cad_only`` run (the fast export after a chat
    edit) never starts a review unless ``ai_review`` is True. ``ai_review.pkl`` is always written, so the export's
    dependency check passes. ``fresh`` (``--ai-review-fresh 1``) first undoes the earlier automatic-review edits of the
    site (History, undoable; user edits stay); the scene is then rebuilt even when the new review changes nothing.
    """
    def log(text):
        LOGGER.info(text)
        try:
            print(text, flush=True)
        except UnicodeEncodeError:  # console in a legacy code page
            print(str(text).encode("ascii", "replace").decode("ascii"), flush=True)

    try:
        from samcloud.dxf.ai_review import empty_report, format_summary_line, record_in_run_summary, run_review_step
    except Exception as exc:  # noqa: BLE001 - the chain never needs the review
        report = {"status": "skipped", "reason": f"AI review unavailable: {exc}", "line": ""}
        _dump(cache / "ai_review.pkl", report)
        return report
    try:
        if cad_only and ai_review is not True:
            report = empty_report("skipped", "cad-only export", scope="site")
            report["line"] = format_summary_line(report)
        else:
            report = run_review_step(project, "site", "outdoor", ai_review=ai_review, provider=provider, model=model, logger=log,
                                     fresh=fresh, progress=progress)
            record_in_run_summary(project, [str(report.get("line") or "")])
        if (int(report.get("applied_edits") or 0) > 0 or int(report.get("undone_edits") or 0) > 0
                or int(report.get("auto_applied_edits") or 0) > 0):  # auto-stage edits reach the scene too
            try:
                scene, dxf, qa = build_scene_outputs(project, cfg, cache)
                _dump(cache / "scene.pkl", {"scene": scene, "dxf": dxf, "qa": qa})
                report["scene_rebuilt"] = True
            except Exception as exc:  # noqa: BLE001 - the previous scene stays; the edits apply on the next run
                report["scene_rebuilt"] = False
                report["scene_error"] = f"{type(exc).__name__}: {exc}"
                log(f"AI review edits could not be applied to the scene: {exc}")
    except Exception as exc:  # noqa: BLE001
        report = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "line": f"AI review failed: {exc}"}
        log(report["line"])
    _dump(cache / "ai_review.pkl", report)
    if report.get("status") == "incomplete":
        reason = str(report.get("reason") or report.get("stop_reason") or "-")
        report["ai_review_incomplete"] = ["site"]
        report["ai_review_incomplete_reason"] = f"site: {reason}"
    keys = ("status", "reason", "stop_reason", "stop_error_kind", "provider", "model", "turns", "applied_edits", "rejected_edits", "input_tokens", "output_tokens",
            "cache_read_tokens", "cache_write_tokens", "cost_usd", "seconds", "limit_wait_seconds", "limit_waits", "line", "scene_rebuilt", "scene_error",
            "undone_edits", "ollama_context", "ollama_unloaded", "score_before", "score_after", "context_overflows",
            "ai_review_incomplete", "ai_review_incomplete_reason", "auto_stage", "auto_applied_edits")
    return {key: report.get(key) for key in keys if key in report}


def _review_switched_on(project, previous, *, ai_review, cad_only, provider, model) -> bool:
    """True when the review step completed without a review (AI off or not set up) and the review is active now."""
    if (previous.get("outputs") or {}).get("status") != "skipped" or (cad_only and ai_review is not True):
        return False
    try:
        from samcloud.dxf.ai_review import check_active, resolve_settings, run_override

        override = run_override(ai_review, project)
        return check_active(override, resolve_settings(ai_review=override, provider=provider, model=model, project_dir=project))[0]
    except Exception as exc:  # noqa: BLE001 - the chain never needs the review
        LOGGER.warning("AI review state unknown: %s", exc)
        return False


def _assistant_scene_plan(project, scene, groups, edited_scene=None):
    """AI-assistant edits of the site (``products/assistant/site/edits.json``) as a ``ScenePlan``; None without edits.

    Without ``edits.json`` (and without ``edited_scene``) nothing of the assistant is imported: the output is unchanged.
    """
    if edited_scene is None and not (Path(project) / "products" / "assistant" / "site" / "edits.json").is_file():
        return None
    try:
        from samcloud.assistant.domains.outdoor_pipeline import scene_plan
    except Exception as exc:  # noqa: BLE001 - the assistant never breaks the chain
        LOGGER.warning("assistant edits not applied: %s", exc)
        return None
    if edited_scene is not None:
        return scene_plan(project, scene, groups, edited_scene=edited_scene, logger=LOGGER)
    try:
        return scene_plan(project, scene, groups, logger=LOGGER)
    except Exception as exc:  # noqa: BLE001 - the assistant never breaks the chain
        LOGGER.warning("assistant edits not applied: %s", exc)
        return None


def _attach_dxf_attributes(entities, scene) -> int:
    """Give every tagged DXF entity dict the important attributes of its scene element (``_attributes``, written as
    XDATA ``SAMCLOUD_ATTR`` by the DXF writer); derived keys (``<building>-roof``) take the attributes of their element."""
    from samcloud.outdoor_model.attributes import dxf_attributes
    cache: dict[str, dict] = {}
    count = 0
    for layers in entities.values():
        for items in (layers or {}).values():
            for entity in items:
                key = entity.get("_element_id") if isinstance(entity, dict) else None
                if not key or entity.get("_attributes"):
                    continue
                if key not in cache:
                    element = scene.elements.get(key)
                    if element is None and "-" in key:  # derived part: <building id>-roof, <curb id>-gutter, ...
                        element = next((scene.elements[key[:i]] for i in range(len(key) - 1, 0, -1) if key[i] == "-" and key[:i] in scene.elements), None)
                    cache[key] = dxf_attributes(element, scene) if element is not None else {}
                if cache[key]:
                    entity["_attributes"] = cache[key]
                    count += 1
    return count


def build_scene_outputs(project, cfg, cache, *, edited_scene=None, frame=None):
    """``(scene, neutral DXF result, QA entries)`` of the scene step from the step checkpoints.

    The AI-assistant edits of the site are applied to the elements before any DXF builder runs, so DXF and IFC come from
    the edited elements; ``edited_scene`` (the assistant's proposal QA) replaces the stored edits.  ``frame`` saves
    loading ``load.pkl`` when the caller knows the local frame.
    """
    from samcloud.outdoor_model.scene import assemble_dxf, assemble_scene
    from samcloud.outdoor_model import buildings, site_walls, vegetation, pavement, civil, terrain as terrain_builder
    from samcloud.outdoor_model import stairs as stair_builder
    frame = _load(cache / "load.pkl")[1] if frame is None else frame; veg = _load(cache / "vegetation.pkl"); pave = _load(cache / "pavement.pkl"); tin = _load(cache / "tin.pkl"); bld = _load(cache / "buildings.pkl"); site = _load(cache / "site.pkl"); terrain_data = _load(cache / "terrain.pkl")
    from samcloud.cad_snap.outdoor import snap_outdoor_safely  # optional snap to measured 3D lines (config/cad_snap.yml, off = inputs unchanged)
    pave, bld, site = snap_outdoor_safely(project, frame, pave, bld, site, Path(cache).parent)
    pavement_elements, pavement_qa = pavement.build_pavement_elements(
        pave["polygons"], [], pave["curbs"], tin, config=cfg, topology_ready=True,
    )
    cut = terrain_builder.wall_footprints(bld["elements"]) if (cfg.get("terrain", {}).get("ground_under_objects") or {}).get("cut_buildings", True) else []
    terrain_elements, terrain_qa = terrain_builder.build_terrain_elements(tin, dtm=terrain_data["dtm"], validity=terrain_data["validity"], resolution=terrain_data["resolution"], config=cfg,
                                                                          measured_ground=terrain_data.get("raised_mask"), bounds=terrain_data["bounds"],
                                                                          footprints=cut,  # The terrain ends at the walls
                                                                          site_walls=site["elements"] if (cfg.get("terrain", {}).get("ground_under_objects") or {}).get("cut_site_walls", True) else ())
    if tin is not None: veg.elements = vegetation.rebase_trees_on_tin(veg.elements, tin)  # trunk base flush with the final TIN
    groups=[veg.elements, pavement_elements, terrain_elements, bld["elements"], site["elements"]]
    scene=assemble_scene(*groups, frame=frame)
    plan = _assistant_scene_plan(project, scene, groups, edited_scene)
    if plan is not None:
        scene = plan.scene
    veg_elements, pavement_elements, terrain_elements, building_elements, site_elements = plan.dxf_groups if plan is not None else groups
    manholes = [tuple(item.params.center[:2]) for item in site_elements if hasattr(item.params, "center")]
    terrain_dxf, _terrain_info = terrain_builder.terrain_dxf_entities(terrain_elements, frame,
        dtm=terrain_data["dtm"], validity=terrain_data["validity"], dtm_bounds=tuple(terrain_data["bounds"]),
        resolution=terrain_data["resolution"], curbs=pave["curbs"], manholes=manholes, footprints=terrain_builder.building_footprints(building_elements), config=cfg)
    entities={"vegetation": vegetation.to_dxf_entities(veg_elements, frame, config=cfg), "pavement": pavement.to_dxf_entities(pavement_elements, frame, config=cfg, edge_fit=pave.get("edge_fit")), "terrain": terrain_dxf, "buildings": buildings.to_dxf_entities(building_elements, frame), "site": site_walls.to_dxf_entities(site_elements, frame), "civil": civil.to_dxf_entities(site_elements, frame, config=cfg),
              "stairs": stair_builder.to_dxf_entities(site_elements, frame, config=cfg)}
    fitted_curbs = getattr(pave.get("edge_fit"), "curbs", None)  # curbs as lines/arcs (bulges), fitted with the outlines
    if fitted_curbs and plan is not None: fitted_curbs = plan.fitted_curbs(fitted_curbs)  # a deleted curb is not drawn from the fit
    if fitted_curbs:
        fitted_curbs = civil.apply_curb_heights(fitted_curbs, site_elements)  # DXF z = the surface-snapped curb top of the IFC body
        skip, clipped = civil.curbs_off_the_fit(site_elements, fitted_curbs, cfg)  # clipped / unfitted curbs keep their element axis
        fitted_dxf = pavement.curb_dxf_entities(fitted_curbs, frame, config=cfg, exclude_ids=skip)
        element_dxf = civil.to_dxf_entities(clipped, frame, config=cfg).get("S-CURB", [])
        if fitted_dxf or element_dxf: entities["civil"] = {**entities["civil"], "S-CURB": fitted_dxf.get("S-CURB", []) + element_dxf}
    if entities["civil"].get("S-CURB"):
        from samcloud.buildings.openings import load_local_lines
        from samcloud.environment.curb_edges import replace_curb_axes

        replace_curb_axes(entities["civil"], site_elements, frame, load_local_lines(project, frame), tin, cfg, points=_working_pointset(cache))
    boundary_dxf = _boundary_dxf_entities(_load(cache / "boundary.pkl"), frame)
    if boundary_dxf: entities["boundary"] = boundary_dxf
    try:  # survey-plan labels (buildings, pavement areas, walls, fences, curbs); the same text goes to the IFC property "Beschriftung"
        from samcloud.drone.project_settings import apply_overrides
        from samcloud.outdoor_model.labels import label_entities
        labelled = [*veg_elements, *pavement_elements, *building_elements, *site_elements]
        label_cfg = apply_overrides(cfg, project)  # the project's label switch (DXF/IFC page) also for the assistant's QA builds
        label_dxf = label_entities(labelled, frame, config=label_cfg, entities=entities, scene_elements=scene.elements)
        if label_dxf: entities["labels"] = label_dxf
    except Exception as exc:  # noqa: BLE001 - labels are an addition; the plan is complete without them
        LOGGER.warning("outdoor plan labels skipped: %s", exc)
    if plan is not None: entities = plan.add_manual_entities(entities, frame, cfg)  # elements without evidence: <layer>-MANUAL
    _attach_dxf_attributes(entities, scene)  # The element attributes as SAMCLOUD_ATTR XDATA on every DXF entity
    dxf=assemble_dxf(entities, frame, cfg)
    if plan is not None: plan.style(dxf)
    return scene, dxf, pave.get("topology_qa", []) + pavement_qa + terrain_qa + bld["qa"] + site["qa"]


def _element_category(element) -> str:
    """Map model elements to the viewer's stable, explicit mesh categories."""
    name = type(element).__name__.lower()
    if "building" in name or name in {"windowelement", "doorelement"}:
        return "building"
    if "terrain" in name:
        return "terrain"
    if "pavement" in name:
        return "pavement"
    if "tree" in name or "shrub" in name or "vegetation" in name:
        return "vegetation"
    return "other"


def _dsm_mesh(path: Path, frame) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a decimated local DSM grid mesh, capped at 200k triangles."""
    import rasterio

    with rasterio.open(path) as src:
        dsm = src.read(1, masked=True).filled(np.nan).astype(float)
        transform = src.transform
    rows, cols = dsm.shape
    if rows < 2 or cols < 2:
        return None
    step = max(1, int(np.ceil(np.sqrt((2 * (rows - 1) * (cols - 1)) / 200_000))))
    rr = np.arange(0, rows, step)
    cc = np.arange(0, cols, step)
    if rr[-1] != rows - 1: rr = np.r_[rr, rows - 1]
    if cc[-1] != cols - 1: cc = np.r_[cc, cols - 1]
    grid = dsm[np.ix_(rr, cc)]
    valid = np.isfinite(grid)
    if valid.sum() < 4:
        return None
    cc_grid, rr_grid = np.meshgrid(cc, rr)
    east, north = transform @ (cc_grid + .5, rr_grid + .5)
    world = np.column_stack((east.ravel(), north.ravel(), grid.ravel()))
    vertices = frame.from_lv95(world)
    width = len(cc)
    faces = []
    for row in range(len(rr) - 1):
        for col in range(width - 1):
            quad = np.array([row * width + col, row * width + col + 1, (row + 1) * width + col, (row + 1) * width + col + 1])
            if np.isfinite(world[quad, 2]).all():
                faces.extend(((quad[0], quad[2], quad[1]), (quad[1], quad[2], quad[3])))
    return _finite_mesh(vertices, np.asarray(faces, dtype=np.int64)) if faces else None


def _finite_mesh(vertices, faces) -> tuple[np.ndarray, np.ndarray] | None:
    """Drop faces touching non-finite vertices, remove unreferenced vertices and reindex."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(vertices) == 0 or len(faces) == 0:
        return None
    ok = np.isfinite(vertices).all(axis=1)
    if ((faces < 0) | (faces >= len(vertices))).any():
        return None
    faces = faces[ok[faces].all(axis=1)]
    if len(faces) == 0:
        return None
    used = np.unique(faces)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return vertices[used], remap[faces]


def _write_environment_glb(nodes, path: Path, frame) -> None:
    import trimesh

    scene = trimesh.Scene()
    nodes = dict(nodes)
    for name in list(nodes):
        vertices, faces, category = nodes[name]
        cleaned = _finite_mesh(vertices, faces)
        if cleaned is None:
            LOGGER.warning("environment GLB: skipping node %s (no finite geometry)", name)
            del nodes[name]
        else:
            nodes[name] = (*cleaned, category)
    for name, (vertices, faces, category) in nodes.items():
        scene.add_geometry(trimesh.Trimesh(vertices=vertices, faces=faces, process=False), node_name=name, geom_name=name)

    def decorate(document):
        document.setdefault("asset", {}).setdefault("extras", {}).update(c.frame_metadata(frame))
        for node in document.get("nodes", []):
            if "mesh" in node:
                node.setdefault("extras", {})["category"] = nodes[str(node.get("name"))][2]
    path.write_bytes(trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=decorate))


def _transfer_classes_nearest(full: PointSet, working: PointSet, *, chunk_size: int = 2_000_000) -> PointSet:
    """Copy refined working-cloud classes to every full-resolution point."""
    from scipy.spatial import cKDTree

    result = full.subset(np.arange(len(full)))
    tree = cKDTree(np.asarray(working.xyz, dtype=np.float64))
    for start in range(0, len(result), chunk_size):
        stop = min(start + chunk_size, len(result))
        indices = tree.query(result.xyz[start:stop], workers=-1)[1]
        transferred = working.classes[indices]
        original = full.classes[start:stop]
        # Thinning must neither erase a narrow stripe nor spread its colour into neighbouring asphalt.
        keep = (original == c.ROAD_MARKING) | (transferred == c.ROAD_MARKING)
        result.classes[start:stop] = np.where(keep, original, transferred)
    return result


def write_cad_exports(scene, dxf_result, frame, cfg, ifc_path, dxf_path):
    """Write the IFC and the DXF of a scene-step result (export step, ``cad_only`` export and the assistant QA)."""
    from samcloud.bim.core.ifc.writer import write_ifc
    from samcloud.dxf.writer import build_dxf_document, ensure_outdoor_layers
    write_ifc(scene, ifc_path)
    from samcloud.dxf.text_language import current_dxf_language, localize_result, record_dxf_language, translate_document_notes
    dxf_language = current_dxf_language()  # DXF texts in the app language, like the DXF page export
    doc=build_dxf_document(localize_result(dxf_result, dxf_language), coordinates="local", local_origin=bool(cfg.get("dxf", {}).get("local_origin", False)), origin_offset=frame.origin_lv95)
    if dxf_language: translate_document_notes(doc, dxf_language)
    ensure_outdoor_layers(doc, tin_frozen=bool(cfg.get("dxf", {}).get("tin_layer_frozen", True)))
    if getattr(frame, "scale_estimated", False):  # lengths are metres by an ESTIMATED scale: say so on the drawing
        note = next((t for t in doc.modelspace().query("TEXT") if t.dxf.layer == "X-NOTE"), None)
        at = (note.dxf.insert[0], note.dxf.insert[1] - 0.3) if note is not None else (0.0, -0.3)
        doc.modelspace().add_text(f"SCALE ESTIMATED (+-{float(frame.scale_uncertainty or 0.15):.0%}, no measurement): {frame.scale_source}",
                                  dxfattribs={"height": 0.12, "layer": "X-NOTE"}).set_placement(at)
    doc.saveas(dxf_path)
    if dxf_language and Path(dxf_path).is_file(): record_dxf_language(dxf_path, dxf_language)  # outdoor.dxf.lang.json, copied on publish


def _publish_exports(project, exports):
    """``publish_environment_exports`` that never raises: (published, error)."""
    try:
        from samcloud.drone.publish import publish_environment_exports
    except ImportError:
        LOGGER.info("environment export publishing is unavailable")
        return None, None
    try:
        published = publish_environment_exports(project, exports)
    except Exception as exc:
        LOGGER.warning("environment export publishing failed: %s", exc)
        return None, str(exc)
    try:  # building view of the IFC viewer (products/bim/building) from the published site IFC; never fatal
        from samcloud.bim.building_export import export_single_level_building

        export_single_level_building(project)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("building viewer assets could not be written: %s", exc)
    return published, None


def _step_export_cad_only(project, out, cfg, cache):
    """Fast export after an AI-assistant edit: IFC + DXF + publish (viewer assets from the IFC); LAZ, OBJ and
    environment.glb of the last full export stay as they are."""
    frame = _load(cache / "load.pkl")[1]; data = _load(cache / "scene.pkl")
    ifc_path=out / "outdoor.ifc"; dxf_path=out / "outdoor.dxf"; glb_path=out / "environment.glb"
    write_cad_exports(data["scene"], data["dxf"], frame, cfg, ifc_path, dxf_path)
    exports = {"ifc": ifc_path, "dxf": dxf_path}
    if glb_path.is_file(): exports["glb"] = glb_path  # fallback viewer model only when the IFC gives none
    published, publish_error = _publish_exports(project, {**exports, "coordinates": "LOCAL" if frame.epsg is None else "LV95"})
    result = {"ifc": str(ifc_path), "dxf": str(dxf_path), "cad_only": True, "published": published}
    if publish_error is not None:
        result["publish_error"] = publish_error
    return result


def _step_export(project, out, cfg, cache, cad_only=False):
    if cad_only:
        return _step_export_cad_only(project, out, cfg, cache)
    from samcloud.bim.core.model import BuildingElement
    from samcloud.drone.export import export_mesh, export_point_cloud
    ps, frame = _working_pointset(cache), _load(cache / "load.pkl")[1]; data = _load(cache / "scene.pkl")
    full = _load(cache / "load_full.pkl")
    source = "working"
    if full is not None:
        ps = _transfer_classes_nearest(full[0], ps)
        source = "full_transferred"
    clip_info = None
    boundary = _load(cache / "boundary.pkl", None)
    if boundary is not None and bool(cfg.get("environment", {}).get("clip_point_cloud", True)):
        from samcloud.drone import perimeter as per
        before = len(ps)
        ps, _mask = per.clip_pointset(ps, boundary, 0.0)  # local frame polygon, local frame cloud
        clip_info = {"points_before": before, "points_after": len(ps)}
        if len(ps) == 0:
            raise ValueError("processing boundary contains no points; cannot export classified.laz")
    ifc_path=out / "outdoor.ifc"; dxf_path=out / "outdoor.dxf"; laz_path=out / "classified.laz"; glb_path=out / "environment.glb"
    write_cad_exports(data["scene"], data["dxf"], frame, cfg, ifc_path, dxf_path)
    extras={name: getattr(ps, name) for name in ("confidence", "margin", "view_count", "adjusted") if getattr(ps, name) is not None}
    extras.update({"hag": np.zeros(len(ps), np.float32), "building_id": np.zeros(len(ps), np.int32), "tree_id": np.zeros(len(ps), np.int32)})
    export_point_cloud(ps, laz_path, frame, extra=extras)
    nodes = {}
    for element in data["scene"].elements.values():
        if getattr(element.params, "triangles", None) and getattr(element.params, "vertices", None):
            vertices=np.asarray(element.params.vertices, float); faces=np.asarray(element.params.triangles, int)
            nodes[element.id]=(vertices, faces, _element_category(element))
            if isinstance(element, BuildingElement): export_mesh(vertices, faces, out / f"{element.id}.obj", frame, node_name=element.id)
    dsm = _dsm_mesh(out / "dsm.tif", frame)
    if dsm is not None:
        nodes["dsm-surface"] = (*dsm, "dsm")
    if nodes: _write_environment_glb(nodes, glb_path, frame)
    else: glb_path.write_bytes(b"glTF")
    published, publish_error = _publish_exports(project, {"ifc": ifc_path, "dxf": dxf_path, "glb": glb_path, "laz": laz_path,
                                                           "coordinates": "LOCAL" if frame.epsg is None else "LV95"})
    result = {"ifc": str(ifc_path), "dxf": str(dxf_path), "laz": str(laz_path), "glb": str(glb_path),
              "nodes": len(nodes), "point_source": source, "published": published}
    if clip_info is not None:
        result["point_cloud_clip"] = clip_info
    if publish_error is not None:
        result["publish_error"] = publish_error
    return result


def _step_qa(project, out, cfg, cache):
    from samcloud.drone.export import validate_exports
    from samcloud.drone.qa_cad import check_dxf, check_ifc, count_consistency, write_qa_report
    from samcloud.outdoor_model import buildings, civil, pavement, stairs, vegetation
    data=_load(cache / "scene.pkl")
    elements = list(data["scene"].elements.values())
    counts = {}
    for getter in (buildings.category_counts, civil.category_counts, pavement.category_counts, vegetation.category_counts, stairs.category_counts):
        counts.update(getter(elements))
    crs = data["scene"].settings.crs
    local_options = {"local": True} if crs is not None and crs.name == "LOCAL" else {}
    results=check_dxf(out / "outdoor.dxf", cfg, **local_options)+check_ifc(out / "outdoor.ifc", cfg, **local_options)+count_consistency(counts, out / "outdoor.dxf", out / "outdoor.ifc")
    if (Path(project) / "products" / "assistant" / "site" / "edits.json").is_file():  # AI-assistant elements on <layer>-MANUAL count with their category
        try:
            from samcloud.assistant.domains.outdoor_pipeline import adjust_manual_qa
            results = adjust_manual_qa(results, out / "outdoor.dxf")
        except Exception as exc:  # noqa: BLE001 - the assistant never breaks the chain
            LOGGER.warning("assistant QA adjustment skipped: %s", exc)
        from samcloud.dxf.assistant_hooks import user_specified_elements
        specified = [row["element"] for row in user_specified_elements(project, "site")]
        if specified:  # a note, not a rule that can fail
            results.append({"rule": "user_specified", "ok": True, "value": f"vom Benutzer angegeben: {', '.join(specified)}", "threshold": "Hinweis: nicht durch die Punktwolke belegt", "offenders": []})
    try:  # DXF = IFC element by element (custom elements 2 cm / 0.5 deg); also stored in reports/ai_review_site.json
        from samcloud.dxf.ai_review import record_outdoor_consistency
        _consistency, consistency_row = record_outdoor_consistency(project, "site", out / "outdoor.dxf", out / "outdoor.ifc", logger=LOGGER.info)
        if consistency_row:
            results.append(consistency_row)
    except Exception as exc:  # noqa: BLE001 - the QA report stands without the row
        LOGGER.warning("DXF = IFC check skipped: %s", exc)
        results.append({"rule": "22_dxf_ifc_consistency", "ok": False, "value": {"error": str(exc)[:200]}, "threshold": "check ran", "offenders": [f"check failed: {exc}"[:200]]})
    validation = validate_exports({"ifc": out / "outdoor.ifc", "dxf": out / "outdoor.dxf", "laz": out / "classified.laz", "glb": out / "environment.glb"}, **local_options)
    results += [{"rule": "exports", "ok": all(item.get("ok", False) for item in validation.values()), "value": validation, "threshold": "all exports valid", "offenders": []}]
    write_qa_report(results, out); _dump(cache / "qa.pkl", results); return {"results": len(results)}


def _step_report(project, out, cfg, cache, state):
    data={"steps": state.get("steps", {}), "qa": _load(cache / "qa.pkl", []), "rejected": [q.__dict__ for q in _load(cache / "scene.pkl", {}).get("qa", [])] if (cache / "scene.pkl").exists() else []}
    load_info = data["steps"].get("load", {}).get("outputs") or {}
    note = []
    if load_info.get("coordinates") == "LOCAL":
        data["coordinate_system"] = {key: load_info[key] for key in ("coordinates", "note", "units_per_metre", "scale_source",
                                                                    "scale_estimated", "scale_uncertainty") if key in load_info}
        note = ["", load_info["note"], load_info["scale_source"]]
        if load_info.get("scale_estimated"):
            note.append("**ESTIMATED SCALE**: lengths are metres only to +-%.0f %% (camera height / object sizes), not measured." % (100 * float(load_info.get("scale_uncertainty") or 0.15)))
    _json(out / "environment_report.json", data)
    lines=["# Environment report", *note, "", "## Steps", *[f"- {n}: {v.get('status')} ({v.get('seconds', 0):.2f}s)" for n,v in data["steps"].items()]]
    (out / "environment_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8"); return {"report": str(out / "environment_report.json")}


HANDLERS={"load":_step_load,"semantics":_step_semantics,"terrain":_step_terrain,"vegetation":_step_vegetation,"pavement":_step_pavement,"tin":_step_tin,"buildings":_step_buildings,"site":_step_site,"scene":_step_scene,"export":_step_export,"qa":_step_qa}


_MIN_CLIPPED_LINE_M = 0.5


def _clip_polyline(points, poly, min_len: float = _MIN_CLIPPED_LINE_M):
    """Inside parts of a 2D/3D polyline as arrays (extra dims interpolated along the line); parts < min_len dropped."""
    from shapely.geometry import LineString, Point
    pts = np.asarray(points, float)
    if len(pts) < 2: return []
    line = LineString(pts[:, :2])
    if line.length <= 0: return []
    inter = line.intersection(poly)
    if inter.is_empty: return []
    geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1); cum = np.concatenate([[0.0], np.cumsum(seg)])
    parts = []
    for g in geoms:
        if g.geom_type != "LineString" or g.length < min_len: continue
        xy = np.asarray(g.coords, float)[:, :2]
        s = np.array([line.project(Point(x, y)) for x, y in xy])
        cols = [xy] + [np.interp(s, cum, pts[:, d])[:, None] for d in range(2, pts.shape[1])]
        parts.append(np.hstack(cols))
    return parts


def _clipped_vertex_data(params, line_attr, new_pts) -> dict:
    """Per-vertex lists (foot_z, bottom_z, top_z_axis, base_z_axis) re-sampled onto a clipped axis."""
    from shapely.geometry import LineString, Point
    old = np.asarray(getattr(params, line_attr), float)[:, :2]
    if len(old) < 2: return {}
    line = LineString(old); cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(old, axis=0).T))]
    along = np.array([line.project(Point(float(q[0]), float(q[1]))) for q in new_pts])
    data = {a: [float(v) for v in np.interp(along, cum, getattr(params, a))]
            for a in ("foot_z", "bottom_z", "top_z_axis", "base_z_axis")
            if getattr(params, a, None) is not None and len(getattr(params, a)) == len(old)}
    if getattr(params, "gutter_axis", None) is not None: data["gutter_axis"] = None  # dense stations of the whole curb: the clipped part falls back to axis + foot_z
    return data


def _is_unchanged(parts, pts) -> bool:
    return len(parts) == 1 and len(parts[0]) == len(pts) and np.allclose(parts[0], pts)


def _clip_elements(elements, poly, counts):
    """Clip/drop outdoor scene elements: trees, manholes (point rule), walls, fences, curbs, open markings
    (line clipping, split into parts), shrubs, vegetation areas, closed markings (outline clipping)."""
    from shapely import contains_xy
    from shapely.geometry import LineString, Polygon
    out = []
    on_edge = poly.buffer(0.02)  # a curb on a pavement outline that ends at the boundary lies on it: not cut into pieces
    for el in elements:
        p = el.params; kind = type(el).__name__.replace("Element", "").lower()
        def renamed(k, pts, attr, _el=el):
            new = _el.model_copy(update={"params": _el.params.model_copy(update={attr: [tuple(map(float, q)) for q in pts], **_clipped_vertex_data(_el.params, attr, pts)})})
            return new.model_copy(update={"id": f"{_el.id}-p{k}"}) if k else new
        if getattr(p, "trunk_xy", None) is not None or getattr(p, "center", None) is not None:
            xy = p.trunk_xy if getattr(p, "trunk_xy", None) is not None else p.center
            if contains_xy(poly, float(xy[0]), float(xy[1])): out.append(el)
            else: counts[f"{kind}s_dropped"] += 1
            continue
        line_attr = "axis" if getattr(p, "axis", None) is not None else ("points" if getattr(p, "points", None) is not None and not getattr(p, "closed", False) else None)
        if line_attr:
            pts = np.asarray(getattr(p, line_attr), float)
            if len(pts) >= 2 and on_edge.covers(LineString(pts[:, :2])): out.append(el); continue
            parts = _clip_polyline(pts, poly)
            if not parts: counts[f"{kind}s_dropped"] += 1
            elif _is_unchanged(parts, pts): out.append(el)
            else:
                counts[f"{kind}s_clipped"] += 1
                out.extend(renamed(k, part, line_attr) for k, part in enumerate(parts))
            continue
        attr = next((a for a in ("outline", "footprint", "points") if getattr(p, a, None)), None)
        ring = getattr(p, attr) if attr else None
        if not ring or len(ring) < 3: out.append(el); continue
        if kind == "marking" and p.closed:
            import shapely
            original = Polygon(ring, getattr(p, "holes", ()))
            if poly.covers(original):
                out.append(el)
                continue
            parts = [part for part in shapely.get_parts(original.intersection(poly))
                     if part.geom_type == "Polygon" and part.area > 1e-6]
            counts["markings_clipped" if parts else "markings_dropped"] += 1
            for k, part in enumerate(parts):
                data = {"points": list(part.exterior.coords)[:-1], "holes": [list(h.coords)[:-1] for h in part.interiors]}
                out.append(el.model_copy(update={"id": f"{el.id}-p{k}" if k else el.id, "params": p.model_copy(update=data)}))
            continue
        geom = Polygon([tuple(q[:2]) for q in ring])
        if not geom.is_valid: geom = geom.buffer(0)
        clipped = geom.intersection(poly)
        if clipped.geom_type == "MultiPolygon": clipped = max(clipped.geoms, key=lambda g: g.area)
        if clipped.is_empty or clipped.geom_type != "Polygon" or clipped.area < 1e-6:
            counts[f"{kind}s_dropped"] += 1; continue
        if abs(clipped.area - geom.area) > 1e-9:
            new_ring = [(float(x), float(y)) for x, y in list(clipped.exterior.coords)[:-1]]
            out.append(el.model_copy(update={"params": p.model_copy(update={attr: new_ring})})); counts[f"{kind}s_clipped"] += 1
        else: out.append(el)
    return out


def _apply_boundary(name: str, out: Path, cache: Path) -> dict | None:
    """Restrict terrain rasters, pavement/lawn polygons, curbs, vegetation, site elements and TIN triangles to the processing boundary.
    Buildings are intentionally not clipped. Returns clip counters for pavement/vegetation/site."""
    poly = _load(cache / "boundary.pkl")
    if poly is None: return None
    from collections import defaultdict
    from shapely import contains_xy
    counts: dict = defaultdict(int)
    if name == "terrain":
        from shapely.affinity import translate
        from samcloud.drone.perimeter import mask_geotiff_outside
        terrain = _load(cache / "terrain.pkl"); frame = _load(cache / "load.pkl")[1]
        if isinstance(terrain, dict) and isinstance(terrain.get("dtm"), np.ndarray) and "bounds" in terrain:
            dtm = np.array(terrain["dtm"], float); b = terrain["bounds"]; res = float(terrain["resolution"])
            gx, gy = np.meshgrid(b[0] + np.arange(dtm.shape[1]) * res, b[3] - np.arange(dtm.shape[0]) * res)
            inside = contains_xy(poly, gx, gy)
            if inside.any():
                dtm[~inside] = np.nan; terrain["dtm"] = dtm; _dump(cache / "terrain.pkl", terrain)
        lv95_poly = translate(poly, float(frame.origin_lv95[0]), float(frame.origin_lv95[1]))
        for tif in ("dtm.tif", "dsm.tif"):
            if (out / tif).is_file(): mask_geotiff_outside(out / tif, lv95_poly)
    elif name == "pavement":
        from dataclasses import replace
        pave = _load(cache / "pavement.pkl"); kept = []
        for item in pave["polygons"]:
            clipped = item.polygon.intersection(poly)
            if not clipped.is_empty and clipped.geom_type in ("Polygon", "MultiPolygon"):
                kept.append(replace(item, polygon=clipped))
        pave["polygons"] = kept
        pave["lawns"] = [g for g in (lawn.intersection(poly) for lawn in pave["lawns"]) if not g.is_empty]
        if pave.get("curbs"):
            next_id = max(int(c.curb_id) for c in pave["curbs"]) + 1
            curbs = []
            for c in pave["curbs"]:
                pts = np.asarray(c.points, float); parts = _clip_polyline(pts, poly)
                if not parts: counts["curbs_dropped"] += 1; continue
                if _is_unchanged(parts, pts): curbs.append(c); continue
                counts["curbs_clipped"] += 1
                for k, part in enumerate(parts):
                    cid = c.curb_id if k == 0 else next_id
                    if k: next_id += 1
                    from samcloud.environment.curbs import transfer_curb_section  # keeps foot height / road side / gutter on the clipped part
                    curbs.append(replace(transfer_curb_section(c, part), curb_id=cid))
            pave["curbs"] = curbs
        _dump(cache / "pavement.pkl", pave)
    elif name == "vegetation":
        veg = _load(cache / "vegetation.pkl")
        if veg is not None:
            veg.elements = _clip_elements(veg.elements, poly, counts)
            if getattr(veg, "lawn_areas", None):
                veg.lawn_areas = [a for a in veg.lawn_areas if not a.polygon.intersection(poly).is_empty]
            _dump(cache / "vegetation.pkl", veg)
    elif name == "site":
        site = _load(cache / "site.pkl")
        if site is not None:
            site["elements"] = _clip_elements(site["elements"], poly, counts)
            _dump(cache / "site.pkl", site)
    elif name == "tin":
        tin = _load(cache / "tin.pkl"); tris = np.asarray(tin.triangles)
        cen = np.asarray(tin.vertices)[tris][:, :, :2].mean(1)
        keep = contains_xy(poly, cen[:, 0], cen[:, 1])
        if keep.any() and not keep.all(): _dump(cache / "tin.pkl", tin._filter(keep))
    return dict(counts) if name in ("pavement", "vegetation", "site") else None


def _ai_progress(out: Path, forward):
    """Progress of the AI in the outdoor chain: ``ai_progress.json`` for the page (:func:`env_job.environment_job_status`),
    then ``forward`` of the caller."""
    def progress(fraction, text):
        try:
            _json(out / "ai_progress.json", {"fraction": round(float(fraction), 4), "text": str(text or ""), "updated_at": time.time()})
        except OSError as exc:  # only shown
            LOGGER.info("AI progress not written: %s", exc)
        if forward is not None:
            forward(fraction, text)

    return progress


def run_environment(project_dir, *, out_dir=None, config=None, steps=None, resume=True, cad_only=False, ai_review=None,
                    ai_provider=None, ai_model=None, ai_review_fresh=False, progress=None) -> dict:
    """Run the resumable outdoor chain (:func:`_run_environment`) with the AI co-decision of the run
    (:func:`samcloud.assistant.advisor.codecide_run`: on with the AI review, never for a ``cad_only`` rebuild unless
    ``ai_review`` is True; the geometry scripts fall back to their own rules without it).  ``progress(fraction, text)``
    hears what the AI does."""
    from samcloud.assistant.advisor import codecide_run

    out = Path(out_dir) if out_dir else Path(project_dir) / "products" / "environment"
    cache, progress = out / "cache", _ai_progress(out, progress)
    frame: dict = {}

    def load_frame():  # the photos need the load frame; read once, only when a question has photos
        if "frame" not in frame:
            frame["frame"] = (_load(cache / "load.pkl", None) or (None, None))[1]
        return frame["frame"]

    codecide = ai_review if (ai_review is not None or not cad_only) else False
    if ai_review_fresh and codecide is None:
        codecide = True
    from samcloud.dxf.ai_review import pin_run_model

    ai_provider, ai_model = pin_run_model(project_dir, codecide, ai_provider, ai_model)
    with codecide_run(project_dir, "site", ai_review=codecide, provider=ai_provider, model=ai_model, log=print, frame=load_frame,
                      tick=lambda text: progress(0.0, text)):
        return _run_environment(project_dir, out_dir=out_dir, config=config, steps=steps, resume=resume, cad_only=cad_only, ai_review=ai_review,
                                ai_provider=ai_provider, ai_model=ai_model, ai_review_fresh=ai_review_fresh, progress=progress)


def _run_environment(project_dir, *, out_dir=None, config=None, steps=None, resume=True, cad_only=False, ai_review=None,
                     ai_provider=None, ai_model=None, ai_review_fresh=False, progress=None) -> dict:
    """Run the resumable outdoor chain; failures are recorded and independent steps continue.

    ``cad_only`` (used after AI-assistant edits, typically with ``steps="scene,export,qa"``) makes the export step write
    only IFC + DXF and publish them; LAZ, OBJ and environment.glb of the last full export are kept. It also skips the
    automatic AI review (step ``ai_review``) unless ``ai_review`` is True. ``ai_review`` (CLI ``--ai-review 0|1``)
    switches the review off / on for this run (None = the user's AI settings); ``ai_provider`` / ``ai_model`` replace the
    stored provider / model for this run only. ``ai_review_fresh`` (CLI ``--ai-review-fresh 1``) reruns the review step
    even on a resumed run, after undoing the earlier automatic-review edits (user edits stay); it implies ``ai_review``
    unless that is False.
    """
    from samcloud.assistant.limit_wait import working_clock  # waiting for the AI usage limit is no computing time

    if ai_review_fresh and ai_review is None:
        ai_review = True
    project=Path(project_dir); out=Path(out_dir) if out_dir else project / "products" / "environment"; out.mkdir(parents=True, exist_ok=True); cache=out / "cache"; cache.mkdir(exist_ok=True)
    if config is None:  # the yaml plus the project's own settings from the app (products/environment/settings.json)
        from samcloud.drone.project_settings import apply_overrides
        cfg = apply_overrides(load_drone_config(), project)
    else:
        cfg = config
    state_path=out / "state.json"; state=json.loads(state_path.read_text(encoding="utf-8")) if resume and state_path.exists() else {"steps": {}}
    previous_load = state["steps"].get("load", {})
    if not steps and previous_load and (project / "products" / "classified" / "classified.ply").is_file():
        from samcloud.drone.frames import has_project_reference, unreferenced_frame

        cached = previous_load.get("outputs") or {}
        if has_project_reference(project):
            frame_changed = cached.get("coordinates") == "LOCAL"
        else:
            expected = c.frame_metadata(unreferenced_frame(project))
            frame_changed = any(cached.get(key) != value for key, value in expected.items())
        if frame_changed:
            state = {"steps": {}}  # every dependent checkpoint uses the load frame
    requested=set(STEPS if not steps else ([x.strip() for x in steps.split(",")] if isinstance(steps,str) else steps)); active=set()
    for wanted in requested:
        if wanted not in STEPS: raise ValueError(f"unknown step {wanted!r}")
        active.add(wanted)
    # A targeted run invalidates only the requested checkpoints and their true descendants,
    # never merely the steps that happen to occur later in the display order.
    changed = True
    while changed:
        changed = False
        for name, dependencies in DEPENDENCIES.items():
            if name not in active and any(item in active for item in dependencies):
                active.add(name); changed = True
    rebuilt=set()  # dependencies changed by a review or an interrupted recomputation
    for name in STEPS:
        if name not in active: continue
        previous=state["steps"].get(name, {})
        completed = previous.get("status") == "done" or (previous.get("status") == "skipped" and previous.get("reason") == RESUMED)
        # a fresh review reruns even on a resumed run, and so does one that was switched off when its step completed
        fresh_review = name == "ai_review" and (bool(ai_review_fresh) or (completed and _review_switched_on(
            project, previous, ai_review=ai_review, cad_only=cad_only, provider=ai_provider, model=ai_model)))
        if resume and completed and not steps and not any(d in rebuilt for d in DEPENDENCIES.get(name, ())) and not fresh_review:
            state["steps"][name]={**previous,"status":"skipped","reason":RESUMED}; _json(state_path,state); continue
        failed=[] if name == "report" else [d for d in DEPENDENCIES.get(name, ()) if state["steps"].get(d,{}).get("status") in ("failed","skipped") and not (cache / f"{d}.pkl").exists()]
        if failed:
            state["steps"][name]={"status":"skipped","reason":"dependency unavailable: "+", ".join(failed),"seconds":0}; _json(state_path,state); continue
        # A stopped recomputation must not leave an earlier success pointing at a partial checkpoint.
        state["steps"][name] = {"status": "pending"}
        _json(state_path, state)
        started=working_clock()
        monitor = _PeakRssMonitor(psutil.Process())
        monitor.start()
        try:
            if name == "ai_review":
                outputs=_step_ai_review(project,out,cfg,cache,ai_review=ai_review,cad_only=cad_only,provider=ai_provider,model=ai_model,
                                        fresh=ai_review_fresh, progress=progress)
                if progress is not None: progress(1.0, "")
            else:
                outputs=_step_report(project,out,cfg,cache,state) if name=="report" else (_step_export(project,out,cfg,cache,cad_only=True) if name=="export" and cad_only else HANDLERS[name](project,out,cfg,cache))
            if name in ("terrain", "pavement", "tin", "vegetation", "site"):
                clip = _apply_boundary(name, out, cache)
                if clip is not None and isinstance(outputs, dict): outputs["boundary_clip"] = clip
            peak_rss_mb = monitor.stop()
            state["steps"][name]={"status":"done","seconds":round(working_clock()-started,3),"peak_rss_mb":round(peak_rss_mb,3),"outputs":outputs}
            if (previous.get("status") == "pending" or (name == "ai_review" and isinstance(outputs, dict) and outputs.get("scene_rebuilt"))
                    or any(d in rebuilt for d in DEPENDENCIES.get(name, ()))):
                rebuilt.add(name)
        except Exception as exc:
            peak_rss_mb = monitor.stop()
            state["steps"][name]={"status":"failed","seconds":round(working_clock()-started,3),"peak_rss_mb":round(peak_rss_mb,3),"error":str(exc),"traceback":traceback.format_exc(limit=3)}
        _json(state_path,state)
    review_out=state["steps"].get("ai_review",{}).get("outputs")
    if state["steps"].get("ai_review",{}).get("status")=="done" and state["steps"].get("export",{}).get("status")=="done" and isinstance(review_out,dict) and review_out.get("score_before") is not None:
        from samcloud.dxf.ai_review import rescore_after_export
        # the export checks of the quality score read the files just written: score after = after the export
        if rescore_after_export(project,"site","outdoor",review_out,logger=print) is not None: _json(state_path,state)
    return {"out_dir":str(out), **state}


def main(argv=None):
    parser=argparse.ArgumentParser(); parser.add_argument("--project",required=True); parser.add_argument("--steps"); parser.add_argument("--no-resume",action="store_true")
    parser.add_argument("--cad-only",action="store_true",help="export step: only IFC + DXF + publish (after AI-assistant edits)")
    parser.add_argument("--ai-review",choices=["0","1"],default=None,help="automatic AI review off (0) / on (1) for this run (default: AI settings)")
    parser.add_argument("--ai-provider",default=None,help="AI provider of the review for this run only")
    parser.add_argument("--ai-model",default=None,help="AI model of the review for this run only")
    parser.add_argument("--ai-review-fresh",choices=["0","1","open"],default=None,
                        help="1 = fresh AI review: undo the earlier automatic-review edits (undoable, user edits stay) and rerun the review step; "
                             "open = continue the last review with the elements it left open")
    args=parser.parse_args(argv)
    from samcloud.core.processes import record_run

    record_run(Path(args.project) / "products", "splat")
    review=None if args.ai_review is None else args.ai_review=="1"
    print(json.dumps(run_environment(args.project,steps=args.steps,resume=not args.no_resume,cad_only=args.cad_only,ai_review=review,
                                     ai_provider=args.ai_provider,ai_model=args.ai_model,ai_review_fresh="open" if args.ai_review_fresh=="open" else args.ai_review_fresh=="1"),
                     indent=2,default=str))

if __name__ == "__main__": main()
