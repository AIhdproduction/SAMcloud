# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The class refinement rules (outdoor R1-R9, indoor I1-I3) and the fixed rule order.

Each rule reads ``ctx.labels`` (as left by the previous rule), relabels points through ``ctx.assign`` and returns a
small report dict. A rule never adds, moves or deletes points. Thresholds come from ``config/class_refine.yml``;
see ``docs/class_refine.md`` for their origin (Metashape AI Classifier rule) and the SAMcloud extensions.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
from scipy import ndimage

from samcloud.engine.class_refine.context import UNKNOWN_ID, RefineContext
from samcloud.engine.geometry.outdoor_cleanup.common import VoxelGrid, lookup, same_class_components
from samcloud.engine.geometry.terrain import build_dtm, bulk_mask, sample_dtm


class SkipRule(Exception):
    """A rule cannot run on this cloud (missing classes, no terrain); recorded as skipped."""


# --------------------------------------------------------------------------- shared helpers
def _group_quantile(group: np.ndarray, values: np.ndarray, count: int, q: float) -> np.ndarray:
    """Per-group quantile (nearest rank) of ``values``; NaN for empty groups."""
    result = np.full(count, np.nan)
    if len(group) == 0:
        return result
    order = np.lexsort((values, group))
    g, v = group[order], values[order]
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    sizes = np.diff(np.r_[starts, len(g)])
    result[g[starts]] = v[starts + np.floor((sizes - 1) * q).astype(np.int64)]
    return result


MAX_RASTER_CELLS = 50_000_000  # ~0.4 GB per float64 raster; bigger -> the raster rule is skipped (reported)


def _bulk(ctx: RefineContext) -> np.ndarray:
    """Points inside the bulk box of the cloud (``bulk_mask``), cached; far outliers outside take no part in rasters."""
    if "bulk" not in ctx.cache:
        ctx.cache["bulk"] = bulk_mask(ctx.xyz[:, :2])
    return ctx.cache["bulk"]


def _subset(ctx: RefineContext, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(bulk, xyz, mask) restricted to the bulk points (no copy when there are no outliers)."""
    bulk = _bulk(ctx)
    if bulk.all():
        return bulk, ctx.xyz, mask
    return bulk, ctx.xyz[bulk], mask[bulk]


class _Grid2D:
    """Dense xy raster over the bulk of the points (cell index per point). Points outside the bulk box (``inside``
    False: far photogrammetry outliers) get a clamped cell and must be masked out by the caller. More than
    ``max_cells`` cells -> SkipRule (reported)."""

    def __init__(self, ctx: RefineContext, cell: float, report: dict, max_cells: int | None = None):
        self.cell = float(cell)
        self.inside = _bulk(ctx)
        xy = ctx.xyz[:, :2]
        box = xy if self.inside.all() else xy[self.inside]
        lo, hi = box.min(axis=0), box.max(axis=0)
        self.origin = lo - cell
        dims = np.floor((hi - self.origin) / cell).astype(np.int64) + 2
        outside = int(len(xy) - int(self.inside.sum()))
        if outside:
            report["outside_raster_points"] = outside
        cells, limit = int(dims[0]) * int(dims[1]), int(max_cells or MAX_RASTER_CELLS)
        if cells > limit:
            raise SkipRule(f"raster too large ({cells:,} cells of {cell} m, limit {limit:,})")
        ij = np.floor((np.clip(xy, lo, hi) - self.origin) / cell).astype(np.int64)
        self.shape = (int(dims[0]), int(dims[1]))
        self.i, self.j = ij[:, 0], ij[:, 1]

    def flat(self, idx: np.ndarray | None = None) -> np.ndarray:
        i, j = (self.i, self.j) if idx is None else (self.i[idx], self.j[idx])
        return i * self.shape[1] + j


def terrain_height(ctx: RefineContext, classes: list[str] | None = None) -> np.ndarray:
    """Height above the terrain model (outdoor, PMF on the terrain classes of the input labels); NaN without one.
    ``classes``: only these input classes, without the fallback classes (R3: pavement never lies on a roof)."""
    cache_key = "hag" if classes is None else "hag_" + ",".join(sorted(classes))
    if cache_key in ctx.cache:
        return ctx.cache[cache_key]
    options = ctx.section.get("terrain") or {}
    fallback = classes is None
    ids = ctx.ids(options.get("classes", ["ground", "road", "sidewalk"]) if classes is None else classes)
    ground = np.isin(ctx.input_labels, ids)
    fallback_ids = ctx.ids(options.get("fallback_classes")) if fallback else ctx.ids([])
    if len(fallback_ids):
        # Cells without terrain-class points (meadows and slopes the model calls low vegetation) take the fallback
        # classes; the PMF then removes raised objects (shrubs) from them. Without this the terrain is interpolated
        # from far-away ground and whole vegetated slopes look metres high.
        cell = float(options.get("fallback_cell_m", 2.0))
        keys = np.floor(ctx.xyz[:, :2] / cell).astype(np.int64)
        key = keys[:, 0] * 4_000_003 + keys[:, 1]
        covered = np.unique(key[ground])
        position = np.minimum(np.searchsorted(covered, key), max(len(covered) - 1, 0))
        has_terrain = (covered[position] == key) if len(covered) else np.zeros(len(key), bool)
        fallback = np.isin(ctx.input_labels, fallback_ids) & ~has_terrain
        ctx.cache["terrain_fallback_points"] = int(fallback.sum())
        ground = ground | fallback
    hag = np.full(len(ctx.xyz), np.nan)
    bulk, xyz, ground = _subset(ctx, ground)  # far outliers would blow up the terrain raster; they keep NaN
    if int(ground.sum()) >= 50:
        try:
            dtm, origin, cell = build_dtm(xyz, ground, float(options.get("cell_m", 0.5)),
                                          float(options.get("percentile", 5)), int(options.get("min_points", 3)),
                                          float(options.get("opening_window_m", 40.0)), method="pmf",
                                          pmf=options.get("pmf"))
            hag[bulk] = xyz[:, 2] - sample_dtm(dtm, origin, cell, xyz[:, :2])
        except ValueError:
            pass
    ctx.cache[cache_key] = hag
    return hag


def support_height(ctx: RefineContext) -> np.ndarray:
    """Height above the local support surface (outdoor): the lowest surface of terrain, low vegetation and roof-like
    building points, opened with a small window so shrubs narrower than ``window_m`` are removed but roofs and
    green roofs stay. Vegetation on a roof is therefore low above its support even though it is high above the
    terrain. NaN without support points."""
    if "has" in ctx.cache:
        return ctx.cache["has"]
    options = ctx.section.get("support") or {}
    mask = np.isin(ctx.input_labels, ctx.ids(options.get("classes", ["ground", "road", "sidewalk", "low vegetation"])))
    roof_ids = ctx.ids(options.get("roof_classes", ["building"]))
    if len(roof_ids):
        nz = ctx.features()["normal_z"]
        mask |= np.isin(ctx.input_labels, roof_ids) & np.isfinite(nz) & (nz >= float(options.get("roof_min_normal_z", 0.8)))
    has = np.full(len(ctx.xyz), np.nan)
    bulk, xyz, mask = _subset(ctx, mask)
    if int(mask.sum()) >= 50:
        surface, origin, cell = build_dtm(xyz, mask, float(options.get("cell_m", 0.5)),
                                          float(options.get("percentile", 5)), int(options.get("min_points", 3)),
                                          float(options.get("window_m", 3.0)), method="opening")
        has[bulk] = xyz[:, 2] - sample_dtm(surface, origin, cell, xyz[:, :2])
    ctx.cache["has"] = has
    return has


def floor_height(ctx: RefineContext) -> np.ndarray:
    """Height above the floor level (indoor, morphologically opened low-percentile floor raster); NaN when the
    floor spans several levels (``max_level_span_m``) or is missing."""
    if "hof" in ctx.cache:
        return ctx.cache["hof"]
    options = ctx.section.get("floor") or {}
    ids = ctx.ids(options.get("classes", ["floor"]))
    floor = np.isin(ctx.input_labels, ids)
    hof = np.full(len(ctx.xyz), np.nan)
    reason = None
    bulk, xyz, floor = _subset(ctx, floor)
    if int(floor.sum()) < 50:
        reason = "no floor"
    else:
        dtm, origin, cell = build_dtm(xyz, floor, float(options.get("cell_m", 0.25)),
                                      float(options.get("percentile", 10)), int(options.get("min_points", 3)),
                                      float(options.get("opening_m", 1.0)), method="opening")
        # the level span is measured on the opened floor model (table tops labelled floor are already removed)
        level = sample_dtm(dtm, origin, cell, xyz[floor, :2])
        span = float(np.percentile(level, 95) - np.percentile(level, 5))
        if span > float(options.get("max_level_span_m", 0.6)):
            reason = f"floor spans {span:.2f} m (several levels)"
        else:
            hof[bulk] = xyz[:, 2] - sample_dtm(dtm, origin, cell, xyz[:, :2])
    ctx.cache["hof"] = hof
    ctx.cache["hof_skip_reason"] = reason
    return hof


def _shrub_evidence(ctx: RefineContext, p: dict, idx: np.ndarray, comp: np.ndarray, ncomp: int,
                    report: dict) -> np.ndarray:
    """Per raised component, True when it is a woody / leafy volume (a trimmed hedge or shrub strip whose flat top
    the model called ground). Needs ``min_votes`` of: rough top, green, SAM vegetation views, see-through (points far
    below the top in the same cells: gaps between leaves / several returns). A solid terrace or ramp has none."""
    result = np.zeros(ncomp, dtype=bool)
    if not p.get("enabled", True) or len(idx) == 0:
        return result
    count = np.maximum(np.bincount(comp, minlength=ncomp).astype(np.float64), 1)
    rough = np.nan_to_num(ctx.features()["roughness"][idx], nan=0.0)
    rough_share = np.bincount(comp, weights=rough >= float(p.get("min_roughness_m", 0.03)), minlength=ncomp) / count
    exg = np.bincount(comp, weights=ctx.excess_green()[idx], minlength=ncomp) / count
    veg_ids = ctx.ids(p.get("vegetation_classes", ["low vegetation", "tree"]))
    seen = np.bincount(comp, weights=ctx.evidence_views(veg_ids)[idx] >= 1, minlength=ncomp) / count
    # see-through: in the interior cells of the component (edge cells see the ground beside it) the lowest point of
    # the whole cloud lies clearly below the component's points
    size = float(p.get("gap_cell_m", 0.25))
    origin = ctx.xyz[idx, :2].min(axis=0)
    ij = np.floor((ctx.xyz[idx, :2] - origin) / size).astype(np.int64) + 1
    code = (comp.astype(np.int64) << 42) | (ij[:, 0] << 21) | ij[:, 1]
    occupied = np.unique(code)
    interior = np.ones(len(idx), dtype=bool)
    for shift in (1 << 21, -(1 << 21), 1, -1):
        interior &= np.isin(code + shift, occupied)
    allij = np.floor((ctx.xyz[:, :2] - origin) / size).astype(np.int64) + 1
    inside_box = (allij >= 0).all(axis=1) & (allij < (1 << 21)).all(axis=1)
    cell_all = np.where(inside_box, (allij[:, 0] << 21) | np.clip(allij[:, 1], 0, None), -1)
    cell_idx = (ij[:, 0] << 21) | ij[:, 1]
    wanted = np.unique(cell_idx[interior])
    porous = np.zeros(ncomp)
    if len(wanted):
        pick = np.isin(cell_all, wanted)
        lowest = np.full(len(wanted), np.inf)
        np.minimum.at(lowest, np.searchsorted(wanted, cell_all[pick]), ctx.xyz[pick, 2])
        sel = np.flatnonzero(interior)
        depth = ctx.xyz[idx[sel], 2] - lowest[np.searchsorted(wanted, cell_idx[sel])]
        inner = np.maximum(np.bincount(comp[sel], minlength=ncomp).astype(np.float64), 1)
        porous = np.bincount(comp[sel], weights=depth >= float(p.get("min_gap_m", 0.3)), minlength=ncomp) / inner
        porous[np.bincount(comp[sel], minlength=ncomp) < 4] = 0.0
    green = exg >= float(p.get("min_mean_excess_green", 0.02))
    seen_veg = seen >= float(p.get("min_seen_share", 0.2))
    votes = (rough_share >= float(p.get("min_rough_share", 0.3))).astype(int) + green + seen_veg \
        + (porous >= float(p.get("min_see_through_share", 0.3)))
    # rough and see-through alone also fit gravel / material piles: one sign must be vegetation-specific
    result = (votes >= int(p.get("min_votes", 2))) & (green | seen_veg)
    report["shrub_components"] = int(result.sum())
    return result


# --------------------------------------------------------------------------- outdoor rules
def rule_ground_lift(ctx: RefineContext, p: dict, report: dict) -> None:
    """R1: terrain-class points standing clearly above the terrain.

    Metashape: ground height outliers against a local ground plane become unclassified. SAMcloud: the PMF terrain
    model gives the height; whole raised components are judged at once. Green or multi-view vegetation evidence ->
    vegetation (a shrub labelled ground), otherwise SAM evidence / neighbour majority among the recipients. Large
    flat non-green plateaus (terraces, ramps) are left alone."""
    hag = terrain_height(ctx)
    if not np.isfinite(hag).any():
        raise SkipRule("no terrain model")
    feats = ctx.features()
    cand = ctx.mask(p.get("source_classes")) & (hag >= float(p.get("min_hag", 0.3))) \
        & (hag <= float(p.get("max_hag", 2.5)))
    idx, comp, size = ctx.components(cand, float(p.get("link_voxel_m", 0.3)))
    if len(idx) == 0:
        return
    big = size[comp] >= int(p.get("min_component_points", 20))
    idx, comp = idx[big], comp[big]
    if len(idx) == 0:
        return
    ncomp = int(comp.max()) + 1
    veg_ids = ctx.ids([p.get("vegetation_class", "low vegetation"), p.get("tall_vegetation_class", "tree")])
    vegetation = ctx.green()[idx] | (ctx.evidence_views(veg_ids)[idx] >= int((ctx.section.get("evidence") or {})
                                                                            .get("min_views", 2)))
    count = np.bincount(comp, minlength=ncomp).astype(np.float64)
    veg_share = np.bincount(comp, weights=vegetation, minlength=ncomp) / np.maximum(count, 1)
    nz = np.nan_to_num(feats["normal_z"][idx], nan=0.0)
    flat_share = np.bincount(comp, weights=nz >= 0.9, minlength=ncomp) / np.maximum(count, 1)
    cell = 0.5
    cells = np.floor(ctx.xyz[idx, :2] / cell).astype(np.int64)
    key = np.unique(np.column_stack((comp, cells)), axis=0)
    area = np.bincount(key[:, 0], minlength=ncomp) * cell * cell
    shrub = _shrub_evidence(ctx, p.get("shrub") or {}, idx, comp, ncomp, report)
    plateau = (flat_share >= 0.8) & (area >= float(p.get("max_flat_area_m2", 25.0))) & (veg_share < 0.5) & ~shrub
    report["components"] = int(ncomp)
    report["plateaus_kept"] = int(plateau.sum())
    is_veg = (veg_share >= 0.5)[comp] | shrub[comp]
    keep = ~plateau[comp]
    # The wall of a raised planter (vertical, planar, not green) is a retaining wall, its planting low vegetation
    wall_id = ctx.cid((p.get("shrub") or {}).get("wall_class", "outdoor wall"))
    if wall_id is not None and shrub.any():
        wall = shrub[comp] & keep & np.isfinite(feats["planarity"][idx]) & (nz <= 0.35) \
            & (feats["planarity"][idx] >= 0.5) & ~ctx.green()[idx]
        report["to_planter_wall"] = ctx.assign("ground_lift", idx[wall], wall_id, report)
        keep &= ~wall
    low_id = ctx.cid(p.get("vegetation_class", "low vegetation"))
    tall_id = ctx.cid(p.get("tall_vegetation_class", "tree"))
    veg_idx = idx[is_veg & keep]
    if len(veg_idx) and low_id is not None:
        target = np.full(len(veg_idx), low_id, dtype=np.int64)
        if tall_id is not None:
            target[hag[veg_idx] >= float(p.get("tall_min_hag", 2.0))] = tall_id
        report["to_vegetation"] = ctx.assign("ground_lift", veg_idx, target, report)
    other_idx = idx[~is_veg & keep]
    if len(other_idx):
        target = ctx.reassign(other_idx, ctx.ids(p.get("recipients")), float(p.get("link_voxel_m", 0.3)) * 2,
                              evidence_only_ids=ctx.ids(p.get("evidence_only_recipients")))
        found = target > 0
        report["to_objects"] = ctx.assign("ground_lift", other_idx[found], target[found], report)
        report["kept_without_target"] = int((~found).sum())


def rule_raised_vegetation(ctx: RefineContext, p: dict, report: dict) -> None:
    """R1b: hedges and shrub strips that the terrain model swallowed (a wide trimmed hedge survives the PMF
    windows, so its flat top lies at "terrain level" and R3 / R9 paint it ground).

    The terrain-level surface points are rasterised (``cell_m``, median height per cell) and split into smooth patches
    (neighbour cells differ by less than ``max_step_m``). A patch is raised when at least ``min_lower_share`` of the
    occupied cells around it (``ring_cells`` wide) lie ``min_rise_m`` or more below its median height; the test is
    local, so slopes and terraces of a hilly site are no raised patches. A raised patch that is a woody / leafy volume
    (the shrub votes of R1: rough, green, SAM vegetation, see-through) becomes ``target_class``; R3 and R9 leave
    its points alone."""
    hag = terrain_height(ctx)
    target = ctx.cid(p.get("target_class", "low vegetation"))
    if target is None or not np.isfinite(hag).any():
        raise SkipRule("no terrain model or target class")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    cand = ctx.mask(p.get("classes", ["ground", "road", "sidewalk", "low vegetation"])) & np.isfinite(hag) \
        & (np.abs(hag) <= float(p.get("max_hag", 0.5)))
    grid = _Grid2D(ctx, float(p.get("cell_m", 0.25)), report, p.get("max_cells"))
    cand &= grid.inside
    idx = np.flatnonzero(cand)
    if len(idx) < 100:
        return
    flat = grid.flat(idx)
    cells, inverse = np.unique(flat, return_inverse=True)
    inverse = inverse.ravel()
    z = _group_quantile(inverse, ctx.xyz[idx, 2], len(cells), 0.5)
    size = grid.shape[0] * grid.shape[1]
    zr = np.full(size, np.nan)
    zr[cells] = z
    zr = zr.reshape(grid.shape)
    occ = np.isfinite(zr)
    # smooth patches: 4-connected cells whose heights differ by less than max_step_m
    node = np.full(grid.shape, -1, dtype=np.int64)
    node[occ] = np.arange(int(occ.sum()))
    step = float(p.get("max_step_m", 0.15))
    rows, cols = [], []
    for a, b in (((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                 ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
        link = occ[a] & occ[b] & (np.abs(zr[a] - zr[b]) < step)
        rows.append(node[a][link])
        cols.append(node[b][link])
    count = int(occ.sum())
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    _, patch_of_node = connected_components(coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(count, count)),
                                            directed=False)
    patch = np.full(grid.shape, -1, dtype=np.int64)
    patch[occ] = patch_of_node
    npatch = int(patch_of_node.max()) + 1
    cell_area = grid.cell * grid.cell
    area = np.bincount(patch_of_node, minlength=npatch) * cell_area
    test = np.flatnonzero((area >= float(p.get("min_area_m2", 1.0))) & (area <= float(p.get("max_area_m2", 500.0))))
    ring_cells = int(p.get("ring_cells", 2))
    rise = float(p.get("min_rise_m", 0.4))
    raised = np.zeros(npatch, dtype=bool)
    labelled = np.where(np.isin(patch, test), patch + 1, 0)
    for number, box in enumerate(ndimage.find_objects(labelled)):
        if box is None:
            continue
        pid = number
        lo = [max(s.start - ring_cells, 0) for s in box]
        hi = [min(s.stop + ring_cells, n) for s, n in zip(box, grid.shape)]
        window = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        member = patch[window] == pid
        ring = ndimage.binary_dilation(member, structure=np.ones((3, 3), bool), iterations=ring_cells) & ~member \
            & occ[window]
        if int(ring.sum()) < 4:
            continue
        level = float(np.median(zr[window][member]))
        lower = zr[window][ring] <= level - rise
        raised[pid] = lower.mean() >= float(p.get("min_lower_share", 0.6))
    report["raised_patches"] = int(raised.sum())
    point_patch = patch.ravel()[flat]
    pick = raised[point_patch]
    if not pick.any():
        return
    pidx, pcomp = idx[pick], point_patch[pick]
    ids, comp = np.unique(pcomp, return_inverse=True)
    comp = comp.ravel()
    shrub = _shrub_evidence(ctx, p.get("shrub") or {}, pidx, comp, len(ids), report)
    report["vegetation_patches"] = int(shrub.sum())
    volume = pidx[shrub[comp]]
    mask = np.zeros(len(ctx.xyz), dtype=bool)
    mask[volume] = True
    ctx.cache["raised_vegetation"] = mask  # R3 / R9 skip these points
    ctx.assign("raised_vegetation", volume, target, report)


def rule_vegetation_split(ctx: RefineContext, p: dict, report: dict) -> None:
    """R2: shrub / tree crown / trunk per vegetation component (height above terrain).

    Metashape: vegetation below 0.45 m is low vegetation, above 0.55 m tree (a strong SAM tree keeps tree from
    0.4 m). SAMcloud: decided per connected vegetation object instead of per point, so a hedge or shrub stays one
    class and the low skirt of a tree is not cut off as low vegetation; trunks are the thin, vertical, non-green
    columns under a crown. Heights are taken above the local support surface (terrain, meadow or roof), so a green
    roof is low vegetation on its roof and not a 20 m tall tree."""
    hag = support_height(ctx)
    if not np.isfinite(hag).any():
        raise SkipRule("no support surface")
    low_id, tree_id = ctx.cid(p.get("low_class", "low vegetation")), ctx.cid(p.get("tree_class", "tree"))
    trunk_id = ctx.cid(p.get("trunk_class", "tree trunk"))
    if low_id is None or tree_id is None:
        raise SkipRule("vegetation classes missing")
    veg = ctx.mask(p.get("classes")) & np.isfinite(hag)
    idx, comp, _size = ctx.components(veg, float(p.get("link_voxel_m", 0.3)))
    if len(idx) == 0:
        return
    ncomp = int(comp.max()) + 1
    # the height of an object is that of its raised part: a lawn linked to a tree must not pull the 98th percentile of the
    # whole component under the shrub limit (the tree turned into low vegetation); few raised points (noise) = no tree
    raised = hag[idx] >= float(p.get("low_max_hag", 0.5))
    raised &= np.bincount(comp[raised], minlength=ncomp)[comp] >= int(p.get("min_raised_points", 30))
    height = np.nan_to_num(_group_quantile(comp[raised], hag[idx][raised], ncomp, 0.98), nan=0.0)
    # a tree has a real share of its raised points at tree height (min_tree_share) or a crown clearly above the shrub limit
    # (median of the tall points >= limit + min_crown_rise_m: a crown over a dense hedge is a small share), and a few
    # tall points (min_tree_points): the rim of a green roof (support surface blends into the terrain there) puts a dozen
    # points just above the limit (a few outliers up to 4 m), it stays low
    shrub_max = float(p.get("shrub_max_height_m", 2.0))
    is_tall = hag[idx] >= shrub_max
    tall = np.bincount(comp[is_tall], minlength=ncomp)
    crown_top = np.nan_to_num(_group_quantile(comp[is_tall], hag[idx][is_tall], ncomp, 0.50), nan=0.0)
    is_tree = (tall >= int(p.get("min_tree_points", 8))) & (
        (tall >= float(p.get("min_tree_share", 0.10)) * np.bincount(comp[raised], minlength=ncomp))
        | (crown_top >= shrub_max + float(p.get("min_crown_rise_m", 1.0))))
    height = np.where(is_tree, height, 0.0)
    shrub = height[comp] < shrub_max
    labels = ctx.labels[idx]
    report["shrub_components"] = int(np.count_nonzero(height < shrub_max))
    report["tree_components"] = int(ncomp - report["shrub_components"])
    # shrubs / hedges: one low-vegetation object
    to_low = shrub & ((labels == tree_id) | ((labels == trunk_id) if trunk_id is not None else False))
    report["tree_to_shrub"] = ctx.assign("vegetation_split", idx[to_low], low_id, report)
    # trees: crown points labelled low vegetation become tree; low tree points away from the trunk are undergrowth
    tree_obj = ~shrub
    h = hag[idx]
    crown = tree_obj & (labels == low_id) & (h >= float(p.get("crown_min_hag", 2.0)))
    report["low_to_crown"] = ctx.assign("vegetation_split", idx[crown], tree_id, report)
    trunk_cfg = p.get("trunk") or {}
    trunk_mask = np.zeros(len(idx), dtype=bool)
    if trunk_id is not None and trunk_cfg.get("enabled", True):
        feats = ctx.features()
        nz = feats["normal_z"][idx]
        cand = tree_obj & (h >= float(trunk_cfg.get("min_hag", 0.3))) & (h <= float(trunk_cfg.get("max_hag", 3.0))) \
            & np.isfinite(nz) & (nz <= float(trunk_cfg.get("max_normal_z", 0.4))) \
            & (ctx.excess_green()[idx] <= float(trunk_cfg.get("max_excess_green", 0.03)))
        cell = float(trunk_cfg.get("cell_m", 0.5))
        if cand.any():
            cij = np.floor(ctx.xyz[idx[cand], :2] / cell).astype(np.int64)
            cij -= cij.min(axis=0) - 1
            raster = np.zeros(tuple(cij.max(axis=0) + 2), dtype=bool)
            raster[cij[:, 0], cij[:, 1]] = True
            blobs, nblobs = ndimage.label(raster, structure=np.ones((3, 3), bool))
            blob = blobs[cij[:, 0], cij[:, 1]]
            cells_per_blob = np.bincount(blobs[raster], minlength=nblobs + 1)
            hmin = np.full(nblobs + 1, np.inf)
            hmax = np.full(nblobs + 1, -np.inf)
            np.minimum.at(hmin, blob, h[cand])
            np.maximum.at(hmax, blob, h[cand])
            thin = (cells_per_blob <= int(trunk_cfg.get("max_footprint_cells", 4))) & (hmax - hmin >= 1.0)
            trunk_mask[np.flatnonzero(cand)[thin[blob]]] = True
        report["to_trunk"] = ctx.assign("vegetation_split", idx[trunk_mask], trunk_id, report)
        # trunk labels high in the green crown are crown
        stray = tree_obj & (labels == trunk_id) & (h > float(trunk_cfg.get("max_hag", 3.0))) & ctx.green()[idx]
        report["trunk_to_crown"] = ctx.assign("vegetation_split", idx[stray], tree_id, report)
    under = tree_obj & (ctx.labels[idx] == tree_id) & (h < float(p.get("low_max_hag", 0.5))) & ~trunk_mask
    report["tree_skirt_to_low"] = ctx.assign("vegetation_split", idx[under], low_id, report)


def rule_vegetation_on_terrain(ctx: RefineContext, p: dict, report: dict) -> None:
    """R3: a mowed lawn / meadow is ground, not low vegetation.

    Low-vegetation points at terrain level (|height above terrain| <= ``max_hag``, so green roofs stay) that lie at
    most ``max_height_m`` above the lowest surface point of their ``cell_m`` cell become ground, unless a raised
    vegetation volume (``min_raised_points`` vegetation points ``max_height_m``..``raised_max_m`` above the lowest
    surface) stands in that cell or within ``buffer_cells`` around it: hedges, shrubs and planting volumes (R1)
    keep their class including their skirt; tree crowns above ``raised_max_m`` do not block the lawn under them."""
    hag = terrain_height(ctx)
    target = ctx.cid(p.get("target_class", "ground"))
    if target is None or not np.isfinite(hag).any():
        raise SkipRule("no terrain model or target class")
    source = ctx.mask(p.get("source_classes", ["low vegetation"])) & np.isfinite(hag) \
        & (np.abs(hag) <= float(p.get("max_hag", 0.3)))
    # green roofs: the fallback model lies on a large one (no terrain-class point in its cells) and the input often calls
    # parts of a roof ground, so the guard is the terrain of the pavement alone (never on a roof): on a drone test project moss
    # and sedum roofs 3-8 m up. Cells without pavement nearby are judged by the interpolated pavement terrain.
    strict = terrain_height(ctx, classes=list(p.get("strict_terrain_classes", ["road", "sidewalk", "curb", "manhole"])))
    source &= ~np.isfinite(strict) | (strict <= float(p.get("max_strict_hag", 1.5)))
    if "raised_vegetation" in ctx.cache:  # Hedge tops the terrain model swallowed stay vegetation
        source &= ~ctx.cache["raised_vegetation"]
    if not source.any():
        return
    grid = _Grid2D(ctx, float(p.get("cell_m", 0.5)), report, p.get("max_cells"))
    source &= grid.inside
    flat = grid.flat()
    size = grid.shape[0] * grid.shape[1]
    # lowest surface per cell: a low quantile of the terrain-like points (soil between the blades, not the grass top)
    surface = (ctx.mask(p.get("surface_classes", ["ground", "road", "sidewalk", "low vegetation"])) | source) & grid.inside
    sidx = np.flatnonzero(surface)
    lowest = np.full(size, np.nan)
    cells, inverse = np.unique(flat[sidx], return_inverse=True)
    lowest[cells] = _group_quantile(inverse.ravel(), ctx.xyz[sidx, 2], len(cells), float(p.get("lowest_quantile", 0.02)))
    above = np.where(grid.inside, ctx.xyz[:, 2] - lowest[flat], np.nan)
    max_height = float(p.get("max_height_m", 0.3))
    vegetation = ctx.mask(p.get("raised_classes", ["low vegetation", "tree", "tree trunk"]))
    raised = vegetation & np.isfinite(above) & (above > max_height) & (above <= float(p.get("raised_max_m", 2.5)))
    count = np.bincount(flat[raised], minlength=size).reshape(grid.shape)
    blocked = count >= int(p.get("min_raised_points", 10))
    buffer = int(p.get("buffer_cells", 1))
    if buffer > 0 and blocked.any():
        blocked = ndimage.binary_dilation(blocked, structure=np.ones((3, 3), bool), iterations=buffer)
    lawn = source & np.isfinite(above) & (above <= max_height)
    # Flat, non-green "vegetation" at terrain level is paving or soil (the strip between a hedge and a facade):
    # it becomes ground even next to raised vegetation and at the wall foot; R9 then decides ground / sidewalk
    bare = np.zeros(len(ctx.xyz), dtype=bool)
    bare_cfg = p.get("bare") or {}
    if bare_cfg.get("enabled", True) and ctx.rgb is not None:
        nz = np.nan_to_num(ctx.features()["normal_z"], nan=0.0)
        bare = lawn & (ctx.excess_green() < float(bare_cfg.get("max_excess_green", 0.0)))             & (nz >= float(bare_cfg.get("min_normal_z", 0.9)))
        report["bare_points"] = int(bare.sum())
    held = lawn & blocked.ravel()[flat] & ~bare  # hedge skirt and shrub foot: the surface rules after R3 leave them alone
    ctx.cache["vegetation_held"] = held
    lawn &= ~blocked.ravel()[flat] | bare
    report["blocked_cells"] = int(blocked.sum())
    # green roofs and planted podiums inside a building outline (building points >= building_min_hag up, walls included,
    # closed and filled, plus building_margin_cells) stay low vegetation, also where the input called parts of the roof
    # ground (a drone test project, building-1); the strip at the wall foot stays too (its relabelling raised the terrain at
    # the walls: terrain_in_building spikes)
    # shortcut: a lawn courtyard enclosed by buildings on all sides stays low vegetation too; upgrade with a per-cell
    # roof height test when courtyards matter
    building = ctx.cid(p.get("building_class", "building"))
    if building is not None and lawn.any():
        walls = (ctx.labels == building) & np.isfinite(hag) & (hag >= float(p.get("building_min_hag", 0.5))) & grid.inside
        if int(walls.sum()) >= 20:
            occupied = np.zeros(size, dtype=bool)
            occupied[flat[walls]] = True
            outline = ndimage.binary_fill_holes(ndimage.binary_closing(occupied.reshape(grid.shape), iterations=2))
            margin = int(p.get("building_margin_cells", 2))
            if margin > 0:
                outline = ndimage.binary_dilation(outline, structure=np.ones((3, 3), bool), iterations=margin)
            on_roof = lawn & outline.ravel()[flat]
            if margin > 0 and bare.any():  # Bare paving at the wall foot is no green roof
                core = ndimage.binary_fill_holes(ndimage.binary_closing(occupied.reshape(grid.shape), iterations=2))
                on_roof &= ~(bare & ~core.ravel()[flat])
            report["kept_at_buildings"] = int(on_roof.sum())
            lawn &= ~on_roof
    ctx.assign("vegetation_on_terrain", np.flatnonzero(lawn), target, report)


def _roof_rasters(ctx: RefineContext, p: dict, grid: _Grid2D, roof: np.ndarray):
    """Building outline (closed, holes filled) and the roof height per cell (median, gaps filled inside)."""
    flat = grid.flat(np.flatnonzero(roof))
    z = ctx.xyz[roof, 2]
    order = np.lexsort((z, flat))
    flat, z = flat[order], z[order]
    starts = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
    counts = np.diff(np.r_[starts, len(flat)])
    good = counts >= int(p.get("min_roof_points_per_cell", 3))
    cells = flat[starts][good]
    median = z[starts + counts // 2][good]
    occupancy = np.zeros(grid.shape[0] * grid.shape[1], dtype=bool)
    occupancy[cells] = True
    occupancy = occupancy.reshape(grid.shape)
    close = int(p.get("close_cells", 2))
    outline = ndimage.binary_fill_holes(ndimage.binary_closing(occupancy, iterations=close) if close > 0 else occupancy)
    height = np.full(grid.shape[0] * grid.shape[1], np.nan)
    height[cells] = median
    height = height.reshape(grid.shape)
    for _ in range(close + 1):  # fill outline cells without roof points from their neighbours
        missing = outline & ~np.isfinite(height)
        if not missing.any():
            break
        # 3x3 mean of the finite neighbours (vectorised; a nan-median filter is too slow for big rasters)
        values = np.where(np.isfinite(height), height, 0.0)
        weight = np.isfinite(height).astype(np.float64)
        total = ndimage.uniform_filter(values, size=3, mode="constant") * 9
        number = ndimage.uniform_filter(weight, size=3, mode="constant") * 9
        filled = np.where(number > 0.5, total / np.maximum(number, 1e-9), np.nan)
        height = np.where(missing, filled, height)
    return outline, height


def rule_roof(ctx: RefineContext, p: dict, report: dict) -> None:
    """R4: terrain or vegetation labels on a roof become building.

    Metashape: ground-like points inside the roof outline that lie on a supported roof plane and are well above the
    surrounding terrain become building. SAMcloud: outline and roof height per 0.5 m cell from the building points
    with roof-like normals; candidates must be above the terrain (PMF), roof-like (normal) and within ``max_offset_m``
    of the roof surface. Vegetation sources must be non-green and without multi-view vegetation evidence (moss and
    gravel roofs yes, overhanging trees no)."""
    target = ctx.cid(p.get("target_class", "building"))
    hag = terrain_height(ctx)
    if target is None or not np.isfinite(hag).any():
        raise SkipRule("no terrain model or building class")
    nz = ctx.features()["normal_z"]
    min_nz = float(p.get("min_normal_z", 0.42))
    min_hag = float(p.get("min_hag", 2.0))
    roof = (ctx.labels == target) & np.isfinite(nz) & (nz >= min_nz) & (hag >= min_hag)
    if int(roof.sum()) < 20:
        raise SkipRule("no roof points")
    grid = _Grid2D(ctx, float(p.get("cell_m", 0.5)), report, p.get("max_cells"))
    outline, height = _roof_rasters(ctx, p, grid, roof & grid.inside)
    cand = ctx.mask(p.get("source_classes")) & np.isfinite(nz) & (nz >= min_nz) & (hag >= min_hag)
    cand_idx = np.flatnonzero(cand)
    flat = grid.flat(cand_idx)
    inside = outline.ravel()[flat] & grid.inside[cand_idx]
    surface = height.ravel()[flat]
    ok = inside & np.isfinite(surface) & (np.abs(ctx.xyz[cand_idx, 2] - surface) <= float(p.get("max_offset_m", 0.5)))
    # open roof edges (Metashape: matches connected to a building seed): candidates outside the outline join when
    # they are connected to roof points through a chain of roof-like points
    link = float(p.get("edge_link_m", 0.5))
    if link > 0:
        joint = np.zeros(len(ctx.xyz), dtype=bool)
        joint[cand_idx] = True
        joint |= roof
        jidx, jcomp, _ = ctx.components(joint, link)
        seeded = np.zeros(int(jcomp.max()) + 1 if len(jcomp) else 0, dtype=bool)
        seeded[np.unique(jcomp[roof[jidx]])] = True
        position = np.searchsorted(jidx, cand_idx)
        connected = seeded[jcomp[position]]
        report["edge_points"] = int((connected & ~ok).sum())
        ok |= connected
    veg_ids = ctx.ids(["low vegetation", "tree", "tree trunk"])
    is_veg_label = np.isin(ctx.labels[cand_idx], veg_ids)
    veg_like = (ctx.excess_green()[cand_idx] > float(p.get("vegetation_max_excess_green", 0.05))) \
        | (ctx.evidence_views(veg_ids)[cand_idx] >= int((ctx.section.get("evidence") or {}).get("min_views", 2)))
    ok &= ~(is_veg_label & veg_like)
    report["outline_cells"] = int(outline.sum())
    ctx.assign("roof", cand_idx[ok], target, report)
    _roof_surface_classes(ctx, p, report, grid, outline, height, target, nz, hag)


def _roof_surface_classes(ctx: RefineContext, p: dict, report: dict, grid: _Grid2D, outline: np.ndarray,
                          height: np.ndarray, target: int, nz: np.ndarray, hag: np.ndarray) -> None:
    """R4b: every class lying on the roof surface (inside the outline, roof-like normal, within ``max_offset_m``
    of the roof height) becomes building, not only the terrain classes: steel / manhole / material scatter on tiled
    roofs. ``keep_classes`` stay; green or SAM-vegetation points stay (green roofs, overhanging crowns). A window
    stays only in a coherent window area that SAM saw (window share per cell) and that looks like glass (smoother
    than the roof) or like a hole (much sparser than the roof); its whole area becomes window, scatter becomes roof."""
    min_nz, min_hag = float(p.get("min_normal_z", 0.42)), float(p.get("min_hag", 2.0))
    base = ~ctx.frozen & np.isfinite(nz) & (nz >= min_nz) & (hag >= min_hag) & grid.inside \
        & ~np.isin(ctx.labels, ctx.ids(p.get("keep_classes")))
    idx = np.flatnonzero(base)
    flat = grid.flat(idx)
    level = height.ravel()[flat]
    on = outline.ravel()[flat] & np.isfinite(level) \
        & (np.abs(ctx.xyz[idx, 2] - level) <= float(p.get("max_offset_m", 0.5)))
    idx = idx[on]
    surface = np.zeros(len(ctx.xyz), dtype=bool)
    surface[idx] = True
    ctx.cache["roof_surface"] = surface  # metric roof_foreign_share
    if not p.get("all_classes", True) or not len(idx):
        return
    veg_ids = ctx.ids(["low vegetation", "tree", "tree trunk"])
    veg_like = np.isin(ctx.labels[idx], veg_ids) & (
        (ctx.excess_green()[idx] > float(p.get("vegetation_max_excess_green", 0.05)))
        | (ctx.evidence_views(veg_ids)[idx] >= int((ctx.section.get("evidence") or {}).get("min_views", 2))))
    window_id = ctx.cid(p.get("window_class", "window"))
    to_window = np.zeros(len(idx), dtype=bool)
    if window_id is not None and (ctx.labels[idx] == window_id).any():
        wp = p.get("window") or {}
        cell = float(wp.get("cell_m", 0.25))
        ij = np.floor((ctx.xyz[idx, :2] - ctx.xyz[idx, :2].min(axis=0)) / cell).astype(np.int64) + 1
        shape = tuple(ij.max(axis=0) + 2)
        count = np.zeros(shape)
        np.add.at(count, (ij[:, 0], ij[:, 1]), 1.0)
        windows = np.zeros(shape)
        is_window = ctx.labels[idx] == window_id
        np.add.at(windows, (ij[is_window, 0], ij[is_window, 1]), 1.0)
        seed = (windows >= float(wp.get("min_share", 0.2)) * np.maximum(count, 1)) & (windows >= 2)
        regions, nreg = ndimage.label(ndimage.binary_closing(seed, iterations=1) | seed, structure=np.ones((3, 3), bool))
        region = regions[ij[:, 0], ij[:, 1]]
        rough = ctx.features()["roughness"][idx]
        roof_rough = float(np.nanmedian(rough)) if np.isfinite(rough).any() else np.nan
        density = float(count[count > 0].mean())
        # mean roughness per cell: a real window area grows over the adjacent smooth (glass) cells
        finite = np.isfinite(rough)
        rough_sum = np.zeros(shape)
        rough_n = np.zeros(shape)
        np.add.at(rough_sum, (ij[finite, 0], ij[finite, 1]), rough[finite])
        np.add.at(rough_n, (ij[finite, 0], ij[finite, 1]), 1.0)
        # the roof around (``context_m``), not the whole site: a smooth metal roof next to a rough tiled one
        size = 2 * int(round(float(wp.get("context_m", 4.0)) / cell)) + 1
        local = ndimage.uniform_filter(rough_sum, size=size, mode="constant")             / np.maximum(ndimage.uniform_filter(rough_n, size=size, mode="constant"), 1e-9)
        local = np.where(np.isfinite(local) & (local > 0), local, roof_rough)
        ratio = float(wp.get("glass_max_roughness_ratio", 0.7))
        smooth = (rough_n > 0) & (rough_sum / np.maximum(rough_n, 1) <= ratio * local)
        real = 0
        for r in range(1, nreg + 1):
            members = region == r
            cells = int((regions == r).sum())
            if cells * cell * cell < float(wp.get("min_area_m2", 0.5)):
                continue
            r_rough = np.nanmedian(rough[members]) if np.isfinite(rough[members]).any() else np.nan
            glass = np.isfinite(r_rough) and r_rough <= ratio * float(np.median(local[regions == r]))
            hole = members.sum() / cells <= float(wp.get("hole_max_density_ratio", 0.25)) * density
            if glass or hole:
                area = regions == r
                if glass:  # grow over the connected smooth cells (the whole pane, not only where SAM said window)
                    for _ in range(int(wp.get("grow_cells", 8))):
                        grown = ndimage.binary_dilation(area, structure=np.ones((3, 3), bool)) & smooth & (count > 0)
                        if not (grown & ~area).any():
                            break
                        area |= grown
                to_window |= area[ij[:, 0], ij[:, 1]]
                real += 1
        report["roof_windows"] = real
    cand = (ctx.labels[idx] != target) & ~veg_like & ~to_window
    report["surface_to_building"] = ctx.assign("roof", idx[cand], target, report)
    if window_id is not None:
        report["surface_to_window"] = ctx.assign("roof", idx[to_window & ~veg_like], window_id, report)


def rule_facade(ctx: RefineContext, p: dict, report: dict) -> None:
    """R5: vertical planar surfaces at building facades become building (or outdoor wall / window by majority).

    Metashape: facade holes are filled from supporting vertical building planes (normal alignment, plane offset).
    SAMcloud: facade cells from vertical building points (dilated by ``buffer_cells``), the candidate must be
    vertical and planar (voxel PCA) inside the facade's height range."""
    targets = ctx.ids(p.get("targets", ["building"]))
    building = ctx.cid("building")
    hag = terrain_height(ctx)
    if building is None or not np.isfinite(hag).any():
        raise SkipRule("no terrain model or building class")
    feats = ctx.features()
    nz, planarity = feats["normal_z"], feats["planarity"]
    max_nz = float(p.get("max_normal_z", 0.35))
    vertical = np.isfinite(nz) & (nz <= max_nz)
    facade = (ctx.labels == building) & vertical
    if int(facade.sum()) < 20:
        raise SkipRule("no facade points")
    grid = _Grid2D(ctx, float(p.get("cell_m", 0.5)), report, p.get("max_cells"))
    size = grid.shape[0] * grid.shape[1]
    fidx = np.flatnonzero(facade & grid.inside)
    flat = grid.flat(fidx)
    zmin = np.full(size, np.inf)
    zmax = np.full(size, -np.inf)
    np.minimum.at(zmin, flat, ctx.xyz[fidx, 2])
    np.maximum.at(zmax, flat, ctx.xyz[fidx, 2])
    buffer = int(p.get("buffer_cells", 1))
    footprint = max(1, 2 * buffer + 1)
    zmin = ndimage.minimum_filter(zmin.reshape(grid.shape), size=footprint, mode="constant", cval=np.inf).ravel()
    zmax = ndimage.maximum_filter(zmax.reshape(grid.shape), size=footprint, mode="constant", cval=-np.inf).ravel()
    source = p.get("source_classes", [])
    cand = ctx.mask([name for name in source if name != "unknown"])
    if "unknown" in source:
        cand |= (ctx.labels == UNKNOWN_ID) & ~ctx.frozen
    cand &= vertical & np.isfinite(planarity) & (planarity >= float(p.get("min_planarity", 0.3))) \
        & (hag >= float(p.get("min_hag", 0.5))) & grid.inside
    if ctx.rgb is not None:
        cand &= ctx.excess_green() <= float(p.get("max_excess_green", 0.05))
    idx = np.flatnonzero(cand)
    cflat = grid.flat(idx)
    margin = float(p.get("z_margin_m", 0.5))
    z = ctx.xyz[idx, 2]
    ok = np.isfinite(zmin[cflat]) & (z >= zmin[cflat] - margin) & (z <= zmax[cflat] + margin)
    idx = idx[ok]
    # sources that are real objects in front of facades (containers, scaffold sheeting) need SAM evidence for a
    # facade class in at least one view
    needs = np.isin(ctx.labels[idx], ctx.ids(p.get("evidence_required_for")))
    if needs.any():
        seen = ctx.evidence_views(targets)[idx] >= 1 if ctx.scores is not None else np.zeros(len(idx), bool)
        report["kept_without_evidence"] = int((needs & ~seen).sum())
        idx = idx[~needs | seen]
    target = ctx.neighbour_majority(idx, targets, float(p.get("cell_m", 0.5)))
    target[target == 0] = building
    ctx.assign("facade", idx, target, report)


def _stair_polygon(params: Any, pad: float = 0.0):
    """Footprint of a detected stair (``StairParams``: foot start, climbing direction, width, risers x tread +
    landings), optionally padded."""
    from shapely.geometry import Polygon

    angle = np.radians(float(params.direction))
    d = np.array([np.cos(angle), np.sin(angle)])
    n = np.array([-d[1], d[0]])
    landings = sum(float(f.landing_length) for f in (params.flights or []))
    run = max(int(params.step_count) - 1, 1) * float(params.tread_length) + landings + float(params.tread_length)
    start = np.asarray(params.start, dtype=np.float64) - d * 0.05
    half = float(params.width) / 2.0
    corners = [start - n * half, start + d * run - n * half, start + d * run + n * half, start + n * half]
    return Polygon([(float(x), float(y)) for x, y in corners]).buffer(pad, join_style=2), d


def _stair_landings(ctx: RefineContext, p: dict, elements: list, source: np.ndarray, stair_points: np.ndarray) -> int:
    """Two flights found separately (detector pass 2) that continue each other (same climbing direction within
    ``landing_max_angle_deg``, gap <= ``max_landing_m``, the upper foot at the lower top within ``landing_max_step_m``)
    are one stair: the ground-like points of the landing between them (common width, at the landing level within
    ``surface_band_m``) become stairs too (marked in ``stair_points``). Returns the number of landings."""
    import shapely
    from shapely.geometry import Polygon

    band = float(p.get("surface_band_m", 0.12))
    flights = []
    for element in elements:
        prm = element.params
        polygon, d = _stair_polygon(prm)
        landings = sum(float(f.landing_length) for f in (prm.flights or []))
        run = max(int(prm.step_count) - 1, 1) * float(prm.tread_length) + landings + float(prm.tread_length)
        start = np.asarray(prm.start, dtype=np.float64)
        flights.append((start, d, run, float(prm.width), float(prm.base_offset),
                        float(prm.base_offset) + int(prm.step_count) * float(prm.riser_height)))
    count = 0
    for a, (sa, da, ra, wa, fa, ta) in enumerate(flights):
        for b, (sb, db, rb, wb, fb, tb) in enumerate(flights):
            if a == b or float(da @ db) < np.cos(np.radians(float(p.get("landing_max_angle_deg", 10)))):
                continue
            end = sa + da * ra  # top of flight a
            gap = float((sb - end) @ da)
            lateral = abs(float((sb - end) @ np.array([-da[1], da[0]])))
            if not (0.0 <= gap <= float(p.get("max_landing_m", 4.0))) or lateral > min(wa, wb) / 2                     or abs(fb - ta) > float(p.get("landing_max_step_m", 0.5)):
                continue
            n = np.array([-da[1], da[0]])
            half = min(wa, wb) / 2
            corners = [end - n * half, end + da * gap - n * half, end + da * gap + n * half, end + n * half]
            landing = Polygon([(float(x), float(y)) for x, y in corners]).buffer(0.05, join_style=2)
            x0, y0, x1, y1 = landing.bounds
            box = np.flatnonzero((ctx.xyz[:, 0] >= x0) & (ctx.xyz[:, 0] <= x1) & (ctx.xyz[:, 1] >= y0)
                                 & (ctx.xyz[:, 1] <= y1))
            on = box[shapely.contains_xy(landing, ctx.xyz[box, 0], ctx.xyz[box, 1])]
            level = (ta + fb) / 2
            stair_points[on[(np.abs(ctx.xyz[on, 2] - level) <= band + abs(fb - ta) / 2) & source[on]]] = True
            count += 1
    return count


def rule_stairs(ctx: RefineContext, p: dict, report: dict) -> None:
    """R8: outdoor stairs and their handrails.

    The step geometry is found by the outdoor stair detector (``outdoor_model.stairs.detect_stairs``: at least
    ``min_risers`` equal risers of 0.12-0.20 m with treads of 0.25-0.40 m along one direction) on the ground-like
    points plus the SAM ``stairs`` points. Ground-like points on an accepted flight become ``stairs``; thin linear
    structures 0.6-1.3 m above the steps along the flight (handrails, often called vegetation) become ``fence``
    (the outdoor class set has no railing class)."""
    import shapely

    from samcloud.bim.core.model import StairFlight
    from samcloud.outdoor_model.stairs import detect_stairs

    stairs_id = ctx.cid(p.get("target_class", "stairs"))
    if stairs_id is None:
        raise SkipRule("no stairs class")
    hag = terrain_height(ctx)
    source = ctx.mask(p.get("source_classes")) | (ctx.labels == stairs_id)
    source &= ~np.isfinite(hag) | (hag <= float(p.get("max_hag", 4.0)))
    idx = np.flatnonzero(source)
    if len(idx) < 60:
        raise SkipRule("no ground-like points")
    # thin to one point per voxel (the detector works on 2.5 cm profile bins; 24 M points are not needed)
    voxel = float(p.get("voxel_m", 0.02))
    _, first = np.unique(VoxelGrid(ctx.xyz[idx], voxel).code, return_index=True)
    sample = idx[np.sort(first)]
    # only the lowest surface per 0.25 m cell (handrails, shrubs and people over the steps would blur the profile)
    cij = np.floor(ctx.xyz[sample, :2] / 0.25).astype(np.int64)
    ukeys, group = np.unique(cij[:, 0] * 4_000_003 + cij[:, 1], return_inverse=True)
    group = group.ravel()
    floor_z = _group_quantile(group, ctx.xyz[sample, 2], len(ukeys), 0.1)[group]
    sample = sample[ctx.xyz[sample, 2] - floor_z <= 2 * float(p.get("surface_band_m", 0.12))]
    codes = np.where(ctx.labels[sample] == stairs_id, 105, 2)
    found = detect_stairs(ctx.xyz[sample], codes, config=p.get("detector") or {})
    elements = list(found.elements)
    report["candidates"] = int(found.report.get("candidates", 0))
    # One candidate cluster can hold two flights (a long stair with a short landing); the detector keeps the
    # dominant one. Further passes on the points outside the found footprints pick up the rest of the stair.
    for _ in range(max(int(p.get("passes", 2)) - 1, 0)):
        if not elements:
            break
        taken = shapely.union_all([_stair_polygon(e.params, 0.05)[0] for e in elements])
        rest = ~shapely.contains_xy(taken, ctx.xyz[sample, 0], ctx.xyz[sample, 1])
        if int(rest.sum()) < 60:
            break
        more = detect_stairs(ctx.xyz[sample[rest]], codes[rest], config=p.get("detector") or {}).elements
        if not more:
            break
        elements += list(more)
        sample, codes = sample[rest], codes[rest]
    report["stairs"] = len(elements)
    if not elements:
        return
    fence_id = ctx.cid(p.get("railing_class", "fence"))
    rail_src = ctx.mask(p.get("railing_source_classes"))
    veg_green = ctx.mask(["low vegetation", "tree"]) & ctx.green()
    feats = ctx.features()
    stair_points = np.zeros(len(ctx.xyz), dtype=bool)
    rails = 0
    for element in elements:
        prm = element.params
        polygon, d = _stair_polygon(prm)
        foot = float(prm.base_offset)
        x0, y0, x1, y1 = polygon.buffer(1.0).bounds
        box = np.flatnonzero((ctx.xyz[:, 0] >= x0) & (ctx.xyz[:, 0] <= x1) & (ctx.xyz[:, 1] >= y0) & (ctx.xyz[:, 1] <= y1))
        on = box[shapely.contains_xy(polygon, ctx.xyz[box, 0], ctx.xyz[box, 1])]
        # the step model along the flight: riser i at s_i (flights joined across landings), height foot + i x riser
        risers, position = [], 0.0
        for number, flight in enumerate(prm.flights or [StairFlight(riser_count=int(prm.step_count))]):
            for r in range(int(flight.riser_count)):
                if risers:
                    position += float(prm.tread_length) if r else float(prm.flights[number - 1].landing_length)
                risers.append(position)
        risers = np.asarray(risers)
        origin = float(np.asarray(prm.start, dtype=np.float64) @ d)

        def model(points: np.ndarray) -> np.ndarray:
            passed = np.searchsorted(risers, ctx.xyz[points, :2] @ d - origin, side="right")
            return foot + passed * float(prm.riser_height)

        band_m = float(p.get("surface_band_m", 0.12))
        dz = ctx.xyz[on, 2] - model(on)
        step = on[(np.abs(dz) <= band_m) & source[on]]
        # Everything ground-like inside the stair solid (above the foot, not above the step surface: risers,
        # nosings, noisy treads) is stairs too; green vegetation below the surface (planting at the flanks) stays
        solid = on[(dz < -band_m) & (ctx.xyz[on, 2] >= foot - band_m) & source[on] & ~veg_green[on]] \
            if p.get("solid", True) else on[:0]
        stair_points[step] = True
        stair_points[solid] = True
        if fence_id is None or not len(step):
            continue
        # handrails: thin, linear, 0.6-1.3 m above the step model, inside the flight padded by railing_reach_m
        band = polygon.buffer(float(p.get("railing_reach_m", 0.6)), join_style=2)
        near = box[shapely.contains_xy(band, ctx.xyz[box, 0], ctx.xyz[box, 1]) & rail_src[box]]
        if not len(near):
            continue
        above = ctx.xyz[near, 2] - model(near)
        lo, hi = (float(v) for v in p.get("railing_height_m", [0.6, 1.3]))
        cand = near[(above >= lo) & (above <= hi)]
        if len(cand) < 10:
            continue
        rail_mask = np.zeros(len(ctx.xyz), dtype=bool)
        rail_mask[cand] = True
        cidx, ccomp, _ = ctx.components(rail_mask, 0.15)
        for k in range(int(ccomp.max()) + 1 if len(ccomp) else 0):
            members = cidx[ccomp == k]
            if len(members) < 10:
                continue
            xy = ctx.xyz[members, :2] - ctx.xyz[members, :2].mean(axis=0)
            values, vectors = np.linalg.eigh(np.cov(xy.T))
            length = 4.0 * np.sqrt(max(values[1], 0.0))
            parallel = abs(float(vectors[:, 1] @ d)) >= np.cos(np.radians(float(p.get("railing_max_angle_deg", 25))))
            thin = np.sqrt(max(values[0], 0.0)) <= float(p.get("railing_max_halfwidth_m", 0.12))
            lin = np.nanmedian(feats["linearity"][members]) if np.isfinite(feats["linearity"][members]).any() else 0.0
            if length >= float(p.get("railing_min_length_m", 1.0)) and parallel and (thin or lin >= 0.5):
                rails += ctx.assign("stairs", members, fence_id, report)
    if p.get("landings", True):
        report["landings"] = _stair_landings(ctx, p, elements, source, stair_points)
    ctx.cache["stair_inside"] = stair_points.copy()  # metric stairs_foreign_share
    report["to_stairs"] = ctx.assign("stairs", np.flatnonzero(stair_points), stairs_id, report)
    report["to_railing"] = rails


def _shift(raster: np.ndarray, di: int, dj: int, fill) -> np.ndarray:
    """``raster`` moved by (di, dj): result[i, j] = raster[i + di, j + dj] (``fill`` outside)."""
    out = np.full_like(raster, fill)
    h, w = raster.shape[:2]
    out[max(-di, 0):h + min(-di, 0), max(-dj, 0):w + min(-dj, 0)] =         raster[max(di, 0):h + min(di, 0), max(dj, 0):w + min(dj, 0)]
    return out


def rule_surface_regions(ctx: RefineContext, p: dict, report: dict) -> None:
    """R9: ground, low vegetation, road and sidewalk decided per area, not per point.

    The terrain-level points (|height above terrain| <= ``max_hag``) are rasterised (``cell_m``); every cell votes
    with its labels and the SAM multi-view evidence. A Potts MRF (iterated conditional modes) smooths the votes;
    the pairwise weight drops at colour edges of the point colours (the ortho) and at height steps (curbs), and curb
    cells are barriers, so the areas keep their real edges. Regions smaller than ``min_region_m2`` join the class
    around them (opt-in ``keep_evidence_share``: unless that share of their points has SAM multi-view evidence for
    their class). Foreign classes lying flat at
    terrain level (tree points on a path) receive the area's class but never vote."""
    hag = terrain_height(ctx)
    if not np.isfinite(hag).any():
        raise SkipRule("no terrain model")
    surface_ids = ctx.ids(p.get("classes", ["ground", "road", "sidewalk", "low vegetation"]))
    if len(surface_ids) < 2:
        raise SkipRule("surface classes missing")
    max_hag = float(p.get("max_hag", 0.3))
    feats = ctx.features()
    level = np.isfinite(hag) & (np.abs(hag) <= max_hag)
    voters = ctx.mask(p.get("classes", ["ground", "road", "sidewalk", "low vegetation"])) & level
    if "raised_vegetation" in ctx.cache:  # Hedge tops (R1b) neither vote nor take the area's class
        voters &= ~ctx.cache["raised_vegetation"]
    # foreign points flat at terrain level without own multi-view evidence take the area's class
    foreign = ctx.mask(p.get("foreign_classes")) & np.isfinite(hag) & (np.abs(hag) <= float(p.get("foreign_max_hag", 0.15)))
    nz = np.nan_to_num(feats["normal_z"], nan=0.0)
    foreign &= nz >= float(p.get("foreign_min_normal_z", 0.8))
    if foreign.any() and ctx.scores is not None:
        own = ctx.evidence_views_of(ctx.labels.astype(np.int64)) >= int((ctx.section.get("evidence") or {}).get("min_views", 2))
        foreign &= ~own
    if int(voters.sum()) < 100:
        raise SkipRule("too few terrain-level points")
    cell = float(p.get("cell_m", 0.25))
    grid = _Grid2D(ctx, cell, report, p.get("max_cells"))
    voters &= grid.inside
    foreign &= grid.inside
    size = grid.shape[0] * grid.shape[1]
    k = len(surface_ids)
    lut = np.full(256, -1, dtype=np.int64)
    lut[surface_ids] = np.arange(k)
    vidx = np.flatnonzero(voters)
    vflat = grid.flat(vidx)
    votes = np.zeros((size, k))
    np.add.at(votes, (vflat, lut[ctx.labels[vidx]]), 1.0)
    evidence = ctx.evidence_class(surface_ids)[vidx] if ctx.scores is not None else np.zeros(len(vidx), np.int64)
    has_ev = evidence > 0
    np.add.at(votes, (vflat[has_ev], lut[evidence[has_ev]]), float(p.get("evidence_weight", 0.5)))
    # points per cell with multi-view SAM evidence for a class (a small region where most points have it is real)
    sure = np.zeros((size, k))
    np.add.at(sure, (vflat[has_ev], lut[evidence[has_ev]]), 1.0)
    points = np.bincount(vflat, minlength=size).astype(np.float64)
    total = votes.sum(axis=1)
    occupied = total > 0
    # cell colour (ortho) and height (median would be nicer; the mean of terrain-level points is enough per 25 cm)
    count = np.maximum(np.bincount(vflat, minlength=size), 1)
    z = np.bincount(vflat, weights=ctx.xyz[vidx, 2], minlength=size) / count
    if ctx.rgb is not None:
        colour = np.stack([np.bincount(vflat, weights=ctx.rgb[vidx, c].astype(np.float64), minlength=size) / count
                           for c in range(3)], axis=1)
    else:
        colour = np.zeros((size, 3))
    curb_ids = ctx.ids(p.get("barrier_classes", ["curb"]))
    barrier = np.zeros(size, dtype=bool)
    if len(curb_ids):
        cidx = np.flatnonzero(np.isin(ctx.labels, curb_ids) & ~ctx.frozen & grid.inside)
        barrier[grid.flat(cidx)] = True
    prior = 0.5
    unary = -np.log((votes + prior) / (total[:, None] + prior * k))
    shape = grid.shape
    unary = unary.reshape(shape + (k,))
    occ = occupied.reshape(shape)
    zr, col, bar = z.reshape(shape), colour.reshape(shape + (3,)), barrier.reshape(shape)
    label = np.where(occ, np.argmax(votes, axis=1).reshape(shape), -1)
    smooth = float(p.get("smoothness", 1.5))
    sigma_c, sigma_z = float(p.get("colour_sigma", 50.0)), float(p.get("height_sigma_m", 0.05))
    offsets = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    weights = []
    for di, dj in offsets:
        other_occ = _shift(occ, di, dj, False)
        dcol = np.linalg.norm(col - _shift(col, di, dj, 0.0), axis=2)
        dz = zr - _shift(zr, di, dj, 0.0)
        w = smooth * np.exp(-(dcol / sigma_c) ** 2) * np.exp(-(dz / sigma_z) ** 2) / (np.hypot(di, dj))
        w[~(occ & other_occ) | bar | _shift(bar, di, dj, True)] = 0.0
        weights.append(w)
    for _ in range(int(p.get("iterations", 15))):
        agree = np.zeros(shape + (k,))
        for (di, dj), w in zip(offsets, weights):
            other = _shift(label, di, dj, -1)
            for c in range(k):
                agree[..., c] += w * (other == c)
        new = np.where(occ, np.argmin(unary - agree, axis=2), -1)
        if np.array_equal(new, label):
            break
        label = new
    # small regions join the surrounding class
    min_cells = int(np.ceil(float(p.get("min_region_m2", 3.0)) / (cell * cell)))
    merged = 0
    for c in range(k):
        regions, nreg = ndimage.label(label == c, structure=np.ones((3, 3), bool))
        if nreg == 0:
            continue
        sizes = np.bincount(regions.ravel(), minlength=nreg + 1)
        small = np.flatnonzero(sizes[1:] < min_cells) + 1
        keep_share = p.get("keep_evidence_share")
        if len(small) and keep_share is not None:  # opt-in: keep small regions backed by SAM multi-view evidence
            sure_sum = ndimage.sum(sure[:, c].reshape(shape), regions, index=small)
            point_sum = ndimage.sum(points.reshape(shape), regions, index=small)
            real = np.asarray(sure_sum) >= float(keep_share) * np.maximum(np.asarray(point_sum), 1)
            report["kept_small_regions"] = report.get("kept_small_regions", 0) + int(real.sum())
            small = small[~real]
        if not len(small):
            continue
        mask = np.isin(regions, small)
        ring = ndimage.binary_dilation(mask, structure=np.ones((3, 3), bool)) & ~mask & occ & (label != c)
        if not ring.any():
            continue
        # nearest surrounding label through a distance transform of the ring cells
        _, (ii, jj) = ndimage.distance_transform_edt(~ring, return_indices=True)
        label = np.where(mask, label[ii, jj], label)
        merged += int(mask.sum())
    report["merged_cells"] = merged
    report["cells"] = int(occ.sum())
    final = label.ravel()
    take = voters | foreign
    tidx = np.flatnonzero(take)
    cls = final[grid.flat(tidx)]
    ok = cls >= 0
    tidx, cls = tidx[ok], cls[ok]
    own = lut[ctx.labels[tidx]]  # -1 for foreign classes
    cls = _refine_edges(ctx, p.get("point_refine") or {}, grid, label, tidx, cls, own,
                        lut[ctx.evidence_class(surface_ids)[tidx]] if ctx.scores is not None else None, report)
    ctx.assign("surface_regions", tidx, surface_ids[cls], report)


def _refine_edges(ctx: RefineContext, cfg: dict, grid: _Grid2D, label: np.ndarray, tidx: np.ndarray, cls: np.ndarray,
                  own: np.ndarray, evidence: np.ndarray | None, report: dict) -> np.ndarray:
    """R9b: the cell vote leaves tile-shaped edges (every point of a 25 cm cell gets the cell's class). Points in
    the edge cells (``band_cells`` around a class change) are decided again per point: a Potts MRF over the kNN graph
    of the points (iterated conditional modes) with a colour and height term per class (the mean colour / height of
    that class's pure cells within ``ref_cells``, i.e. the ortho colour and the curb step), a small pull to the point's
    own label, its SAM evidence and the cell vote; the pairwise weight drops across colour and height edges. Only
    classes present around the cell compete, so the edge moves at most ``band_cells`` cells. Returns the new classes."""
    if not cfg.get("enabled", True) or len(tidx) == 0:
        return cls
    from scipy.spatial import cKDTree

    shape = label.shape
    k = int(label.max()) + 1
    if k < 2:
        return cls
    band = int(cfg.get("band_cells", 1))
    occ = label >= 0
    present = np.stack([ndimage.maximum_filter(label == c, size=2 * band + 1) for c in range(k)], axis=-1)
    edge = occ & (present.sum(axis=-1) >= 2)
    tflat = grid.flat(tidx)
    free = edge.ravel()[tflat]
    report["edge_cells"] = int(edge.sum())
    if not free.any():
        return cls
    # per-class colour / height reference from the pure (non-edge) cells nearby; edge cells only as a fallback.
    # Kept only for the cells that hold free points (not the whole raster x classes x 4: memory on large sites).
    size = shape[0] * shape[1]
    has_rgb = ctx.rgb is not None
    values = np.column_stack([ctx.rgb[tidx].astype(np.float64) if has_rgb else np.zeros((len(tidx), 3)),
                              ctx.xyz[tidx, 2]])
    fidx = np.flatnonzero(free)
    ucells, cell_of = np.unique(tflat[fidx], return_inverse=True)
    cell_of = cell_of.ravel()
    counts = np.bincount(tflat, minlength=size).astype(np.float64)
    sums = [np.bincount(tflat, weights=values[:, q], minlength=size) for q in range(4)]
    width = 2 * int(cfg.get("ref_cells", 3)) + 1
    ref = np.full((len(ucells), k, 4), np.nan)
    flat_label, flat_edge = label.ravel(), edge.ravel()
    for c in range(k):
        for pure in (True, False):
            use = (flat_label == c) & (~flat_edge if pure else True)
            n = ndimage.uniform_filter(np.where(use, counts, 0.0).reshape(shape), size=width,
                                       mode="constant").ravel()[ucells]
            fill = np.isnan(ref[:, c, 0]) & (n > 1e-9)
            if not fill.any():
                continue
            for q in range(4):
                total = ndimage.uniform_filter(np.where(use, sums[q], 0.0).reshape(shape), size=width,
                                               mode="constant").ravel()[ucells]
                ref[fill, c, q] = total[fill] / n[fill]
    sigma_c, sigma_z = float(cfg.get("colour_sigma", 30.0)), float(cfg.get("height_sigma_m", 0.05))
    cap = float(cfg.get("cap", 4.0))
    classes = np.arange(k)[None, :]
    present_flat = present.reshape(size, k)
    # kNN graph of the free points among the points of the edge cells and their neighbours
    near = ndimage.binary_dilation(edge, structure=np.ones((3, 3), bool)).ravel()[tflat]
    nidx = np.flatnonzero(near)
    tree = cKDTree(ctx.xyz[tidx[nidx]])
    kk = int(cfg.get("neighbours", 9))
    unary = np.zeros((len(fidx), k))
    neighbour = np.zeros((len(fidx), kk), dtype=np.int64)
    weight = np.zeros((len(fidx), kk))
    block = max(int(cfg.get("block_points", 500_000)), 1)
    for begin in range(0, len(fidx), block):  # unary terms and kNN weights in blocks (bounded memory)
        rows = slice(begin, begin + block)
        bf, bref = fidx[rows], ref[cell_of[rows]]
        u = np.zeros((len(bf), k))
        if has_rgb:
            dcol = ((values[bf, None, :3] - bref[:, :, :3]) ** 2).sum(axis=-1) / sigma_c ** 2
            u += float(cfg.get("colour_weight", 1.0)) * np.minimum(np.nan_to_num(dcol, nan=cap), cap)
        dz = (values[bf, None, 3] - bref[:, :, 3]) ** 2 / sigma_z ** 2
        u += float(cfg.get("height_weight", 0.5)) * np.minimum(np.nan_to_num(dz, nan=cap), cap)
        u += float(cfg.get("label_weight", 0.3)) * ((own[bf, None] >= 0) & (own[bf, None] != classes))
        if evidence is not None:
            u += float(cfg.get("evidence_weight", 0.3)) * ((evidence[bf, None] >= 0) & (evidence[bf, None] != classes))
        u += float(cfg.get("cell_weight", 0.3)) * (cls[bf, None] != classes)
        u[~(present_flat[tflat[bf]] & np.isfinite(bref[:, :, 3]))] = np.inf
        unary[rows] = u
        distance, nb = tree.query(ctx.xyz[tidx[bf]], k=kk, distance_upper_bound=float(cfg.get("radius_m", 0.2)),
                                  workers=-1)
        nb = nb.reshape(len(bf), kk)
        valid = np.isfinite(distance.reshape(len(bf), kk)) & (nb < len(nidx))
        nb = nidx[np.minimum(nb, len(nidx) - 1)]  # -> index into tidx
        valid &= nb != bf[:, None]
        dcol = np.linalg.norm(values[nb, :3] - values[bf, None, :3], axis=-1) if has_rgb else 0.0
        dzn = values[nb, 3] - values[bf, None, 3]
        w = float(cfg.get("smoothness", 2.0)) * np.exp(-(dcol / sigma_c) ** 2) * np.exp(-(dzn / sigma_z) ** 2)
        neighbour[rows] = nb
        weight[rows] = np.where(valid, w, 0.0)
    current = cls.copy()
    for _ in range(int(cfg.get("iterations", 8))):
        nb = current[neighbour]
        agree = np.stack([(weight * (nb == c)).sum(axis=1) for c in range(k)], axis=1)
        new = np.argmin(unary - agree, axis=1)
        moved = new != current[fidx]
        if not moved.any():
            break
        current[fidx] = new
    report["edge_points"] = int(len(fidx))
    report["edge_points_changed"] = int((current != cls).sum())
    return current


def rule_spikes(ctx: RefineContext, p: dict, report: dict) -> None:
    """R6: points far below the terrain and isolated single points are artefacts -> unknown.

    Metashape: cluster filter (fewer than 4 same-class neighbours within 0.45 m -> unclassified). SAMcloud keeps that
    part in R7 (islands, relabelled to the surrounding class) and marks only true geometric outliers unknown."""
    exclude = ctx.ids(p.get("exclude_classes"))
    eligible = ~ctx.frozen & (ctx.labels != UNKNOWN_ID) & ~np.isin(ctx.labels, exclude)
    hag = terrain_height(ctx) if ctx.class_set == "outdoor" else np.full(len(ctx.xyz), np.nan)
    below = eligible & np.isfinite(hag) & (hag < -float(p.get("below_ground_m", 1.0)))
    report["below_ground"] = ctx.assign("spikes", np.flatnonzero(below), UNKNOWN_ID, report)
    grid = VoxelGrid(ctx.xyz, float(p.get("isolated_voxel_m", 0.25)))
    voxels, inverse, counts = np.unique(grid.code, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    sparse = counts <= int(p.get("isolated_max_points", 1))
    alone = sparse.copy()
    from samcloud.engine.geometry.outdoor_cleanup.common import NEIGHBOURS_26

    for offset in NEIGHBOURS_26:
        if not alone.any():
            break
        position = lookup(voxels, voxels[alone] + grid.delta(offset))
        hit = np.flatnonzero(alone)[position >= 0]
        alone[hit] = False
    isolated = eligible & alone[inverse]
    report["isolated"] = ctx.assign("spikes", np.flatnonzero(isolated), UNKNOWN_ID, report)


def rule_islands(ctx: RefineContext, p: dict, report: dict) -> None:
    """R7 / I3: same-class components smaller than ``min_points`` join the surrounding majority class.

    Metashape: per-class isolated / unclustered filter (too few same-class neighbours -> unclassified). SAMcloud:
    whole small connected components are relabelled to the neighbouring majority (thin classes protected)."""
    link = float(p.get("link_voxel_m", 0.2))
    labels = ctx.labels.copy()
    labels[ctx.frozen] = UNKNOWN_ID
    comp, comp_class, comp_size = same_class_components(ctx.xyz, labels, link)
    default_min = int(p.get("min_points", 30))
    per_class = {ctx.cid(name): int(value) for name, value in (p.get("per_class") or {}).items() if ctx.cid(name)}
    minimum = np.full(ctx.class_count, default_min, dtype=np.int64)
    for cid, value in per_class.items():
        minimum[cid] = value
    minimum[ctx.ids(p.get("protected_classes"))] = 0
    minimum[UNKNOWN_ID] = 0
    small_comp = comp_size < minimum[np.minimum(comp_class, ctx.class_count - 1)]
    small = small_comp[comp] & ~ctx.frozen
    idx = np.flatnonzero(small)
    report["small_components"] = int(small_comp.sum())
    if len(idx) == 0:
        return
    allowed = np.arange(1, ctx.class_count, dtype=np.int64)
    target = ctx.neighbour_majority(idx, allowed, float(p.get("neighbour_voxel_m", 0.5)))
    # surface classes (wall, floor, ceiling) only take points that lie in their plane: no off-plane fragment is
    # glued onto a wall (no double-thick walls)
    surfaces = ctx.ids(p.get("surface_targets"))
    if len(surfaces):
        blocked = np.zeros(len(idx), dtype=bool)
        for surface in surfaces.tolist():
            hit = np.flatnonzero(target == surface)
            if len(hit):
                inside = ctx.on_surface(idx[hit], surface, float(p.get("max_plane_offset_m", 0.03)))
                blocked[hit[~inside]] = True
        target[blocked] = 0
        report["blocked_off_plane"] = int(blocked.sum())
    found = target > 0
    ctx.assign("islands", idx[found], target[found], report)
    report["kept_without_target"] = int((~found).sum())


# --------------------------------------------------------------------------- indoor rules
def rule_floor_objects(ctx: RefineContext, p: dict, report: dict) -> None:
    """I1: floor-labelled points clearly above the floor level belong to the object standing there."""
    hof = floor_height(ctx)
    if not np.isfinite(hof).any():
        raise SkipRule(ctx.cache.get("hof_skip_reason") or "no floor level")
    cand = ctx.mask(p.get("source_classes", ["floor"])) & (hof >= float(p.get("min_height_m", 0.1)))
    idx, comp, _size = ctx.components(cand, float(p.get("link_voxel_m", 0.05)))
    voxel = float((ctx.section.get("features") or {}).get("voxel_m", 0.1))
    # per point: SAM evidence or neighbour majority; then one class per connected object (a table top far from
    # its legs still joins the legs)
    target = ctx.component_vote(comp, ctx.reassign(idx, ctx.ids(p.get("recipients")), voxel * 2))
    found = target > 0
    ctx.assign("floor_objects", idx[found], target[found], report)
    report["kept_without_target"] = int((~found).sum())


def rule_orientation(ctx: RefineContext, p: dict, report: dict) -> None:
    """I2: planar surface orientation must match the class (wall vertical, floor horizontal at floor level)."""
    hof = floor_height(ctx)
    if not np.isfinite(hof).any():
        raise SkipRule(ctx.cache.get("hof_skip_reason") or "no floor level")
    floor_id, wall_id = ctx.cid(p.get("floor_class", "floor")), ctx.cid(p.get("wall_class", "wall"))
    if floor_id is None or wall_id is None:
        raise SkipRule("floor or wall class missing")
    feats = ctx.features()
    nz, planarity = feats["normal_z"], feats["planarity"]
    planar = np.isfinite(nz) & np.isfinite(planarity) & (planarity >= float(p.get("min_planarity", 0.5)))
    horizontal = planar & (nz >= float(p.get("horizontal_min_normal_z", 0.9)))
    vertical = planar & (nz <= float(p.get("vertical_max_normal_z", 0.3)))
    wall_to_floor = (ctx.labels == wall_id) & ~ctx.frozen & horizontal & (np.abs(hof) <= float(p.get("floor_band_m", 0.05)))
    report["wall_to_floor"] = ctx.assign("orientation", np.flatnonzero(wall_to_floor), floor_id, report)
    floor_to_wall = (ctx.labels == floor_id) & ~ctx.frozen & vertical & (hof >= float(p.get("wall_min_height_m", 0.3)))
    idx = np.flatnonzero(floor_to_wall)
    voxel = float((ctx.section.get("features") or {}).get("voxel_m", 0.1))
    support = ctx.neighbour_majority(idx, np.array([wall_id]), voxel * 2)
    report["floor_to_wall"] = ctx.assign("orientation", idx[support == wall_id], wall_id, report)


from samcloud.engine.class_refine.rules_surface import rule_surface_fine, rule_surface_islands, rule_surface_mixed  # noqa: E402 - need the helpers above
from samcloud.engine.class_refine.rules_trees import rule_tree_whole  # noqa: E402


def rule_road_markings(ctx: RefineContext, p: dict, report: dict) -> None:
    """Recover flat paint on outdoor hard surfaces after the island cleanup."""
    from samcloud.environment.road_paint import paint_indices

    target = ctx.cid("road marking")
    if target is None or ctx.rgb is None:
        raise SkipRule("road marking class or point colours missing")
    eligible = ctx.mask(p.get("source_classes", ["ground", "road", "sidewalk", "path", "parking"]))
    xyz = ctx.xyz
    if p.get("local_frame"):
        sample = np.flatnonzero(eligible & np.isfinite(xyz).all(axis=1))
        if len(sample) < 25:
            raise SkipRule("Insufficient local ground support")
        ground = xyz[sample[::max(1, len(sample) // 50000)]]
        values, axes = np.linalg.eigh(np.cov(ground.T))
        if values[1] <= 0 or values[0] > 0.15 * values[1]:
            raise SkipRule("No stable local ground plane")
        xyz = (xyz - ground.mean(axis=0)) @ axes[:, ::-1]
    indices = paint_indices(xyz, ctx.rgb, eligible, p)
    ctx.assign("road_markings", indices, target, report)

OUTDOOR_RULES: dict[str, Callable[[RefineContext, dict, dict], None]] = {
    "ground_lift": rule_ground_lift,
    "raised_vegetation": rule_raised_vegetation,
    "vegetation_split": rule_vegetation_split,
    "tree_whole": rule_tree_whole,
    "vegetation_on_terrain": rule_vegetation_on_terrain,
    "roof": rule_roof,
    "facade": rule_facade,
    "stairs": rule_stairs,
    "surface_regions": rule_surface_regions,
    "surface_fine": rule_surface_fine,
    "surface_islands": rule_surface_islands,
    "surface_mixed": rule_surface_mixed,
    "spikes": rule_spikes,
    "islands": rule_islands,
    "road_markings": rule_road_markings,
}
INDOOR_RULES: dict[str, Callable[[RefineContext, dict, dict], None]] = {
    "floor_objects": rule_floor_objects,
    "orientation": rule_orientation,
    "islands": rule_islands,
}


def run_rules(ctx: RefineContext, only: list[str] | None = None, log: Callable[[str], None] | None = None
              ) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run the enabled rules of the context's class set in the fixed order; returns (labels, per-rule reports).

    A failing rule is recorded with its error and leaves the labels of the previous rule (never breaks the run)."""
    rules = OUTDOOR_RULES if ctx.class_set == "outdoor" else INDOOR_RULES
    settings = ctx.section.get("rules") or {}
    reports: list[dict[str, Any]] = []
    for name, function in rules.items():
        params = settings.get(name) or {}
        enabled = bool(params.get("enabled", False)) if only is None else name in only
        entry: dict[str, Any] = {"rule": name, "enabled": enabled}
        if not enabled:
            reports.append(entry)
            continue
        started = time.perf_counter()
        before = ctx.labels.copy()
        try:
            function(ctx, params, entry)
        except SkipRule as reason:
            entry["skipped"] = str(reason)
        except Exception as error:  # noqa: BLE001 - one broken rule must not lose the others
            ctx.labels[:] = before
            entry["error"] = f"{type(error).__name__}: {error}"
            entry.pop("transitions", None)
            entry["changed_points"] = 0
        entry.setdefault("changed_points", 0)
        entry["seconds"] = round(time.perf_counter() - started, 2)
        if log:
            log(f"class_refine {name}: {entry['changed_points']:,} points"
                + (f" (skipped: {entry['skipped']})" if "skipped" in entry else "")
                + (f" (error: {entry['error']})" if "error" in entry else ""))
        reports.append(entry)
    return ctx.labels, reports
