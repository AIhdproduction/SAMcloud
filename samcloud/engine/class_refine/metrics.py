# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Class quality metrics for before/after comparisons of the class refinement.

The reference geometry (terrain / floor height, voxel normals) is computed once from the *input* cloud and reused
for both label sets, so the comparison measures only the labels. All shares are 0..1; lower is better unless the
name says otherwise (``*_purity``, ``height_plausible_share``, ``sam_agreement`` are higher-better).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from samcloud.engine.class_refine.context import NEVER_CLASSIFIED_ID, UNKNOWN_ID, RefineContext
from samcloud.engine.geometry.outdoor_cleanup.common import VoxelGrid, same_class_components

# plausible height range (m) above terrain (outdoor) or floor (indoor) per class
OUTDOOR_HEIGHT_RANGES = {
    "ground": (-0.3, 0.3), "road": (-0.3, 0.3), "sidewalk": (-0.3, 0.4), "curb": (-0.3, 0.5), "water": (-0.5, 0.3),
    "manhole": (-0.3, 0.3), "low vegetation": (-0.3, 2.5), "tree": (0.5, 80.0), "tree trunk": (-0.2, 8.0),
    "building": (-0.5, 200.0), "vehicle": (-0.3, 4.5), "power line": (3.0, 80.0), "fence": (-0.3, 3.5),
}
INDOOR_HEIGHT_RANGES = {"floor": (-0.1, 0.1), "ceiling": (1.8, 6.0), "wall": (-0.2, 6.0)}
TERRAIN = ("ground", "road", "sidewalk", "curb", "water", "manhole")
VEGETATION = ("low vegetation", "tree", "tree trunk")


def reference_geometry(ctx: RefineContext) -> dict[str, np.ndarray]:
    """Height (terrain or floor) and voxel normals of the input cloud, shared by the before and after metrics."""
    from samcloud.engine.class_refine.rules import floor_height, support_height, terrain_height

    height = terrain_height(ctx) if ctx.class_set == "outdoor" else floor_height(ctx)
    feats = ctx.features()
    reference = {"height": height, "normal_z": feats["normal_z"], "planarity": feats["planarity"]}
    if ctx.class_set == "outdoor":
        reference["support"] = support_height(ctx)  # vegetation is judged above its support (green roofs)
        # raised vegetation volumes (vegetation_as_ground): 0.3-3 m above the terrain and green, seen as vegetation
        # by SAM, or in a 0.5 m cell whose input labels have raised vegetation
        raised = np.isfinite(height) & (height > 0.3) & (height <= 3.0)
        veg_ids = ctx.ids(VEGETATION)
        cells = np.floor(ctx.xyz[:, :2] / 0.5).astype(np.int64)
        key = cells[:, 0] * 4_000_003 + cells[:, 1]
        veg_cells = np.unique(key[raised & np.isin(ctx.input_labels, veg_ids)])
        reference["vegetation_volume"] = raised & (ctx.green() | (ctx.evidence_views(veg_ids) >= 1)
                                                   | np.isin(key, veg_cells))
        # Points inside the detected stair solids and on the roof surfaces (left by the stairs / roof rules)
        for key_name in ("stair_inside", "roof_surface"):
            if key_name in ctx.cache:
                reference[key_name] = ctx.cache[key_name]
    return reference


def superpoint_ids(xyz: np.ndarray, rgb: np.ndarray | None, max_points: int = 1_500_000,
                   settings: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Felzenszwalb superpoints (as the superpoint vote builds them) on an even subsample: (indices, ids)."""
    from samcloud.engine.profiles.segments import compute_superpoints

    step = max(1, int(np.ceil(len(xyz) / max_points)))
    idx = np.arange(0, len(xyz), step)
    ids = compute_superpoints(xyz[idx], None if rgb is None else rgb[idx], settings)
    return idx, ids


def _share(mask: np.ndarray, base: np.ndarray) -> float | None:
    total = int(base.sum())
    return None if total == 0 else round(float((mask & base).sum()) / total, 5)


def _purity(group: np.ndarray, labels: np.ndarray) -> float | None:
    """Point-weighted mean share of the majority class per group (groups with >= 5 points)."""
    if len(group) == 0:
        return None
    key = group.astype(np.int64) * 256 + labels.astype(np.int64)
    pairs, counts = np.unique(key, return_counts=True)
    _, group_index = np.unique(pairs // 256, return_inverse=True)
    group_index = group_index.ravel()
    total = np.bincount(group_index, weights=counts)
    best = np.zeros(len(total))
    np.maximum.at(best, group_index, counts)
    big = total >= 5
    if not big.any():
        return None
    return round(float(best[big].sum() / total[big].sum()), 5)


def wall_layers(xyz: np.ndarray, labels: np.ndarray, wall_id: int | None, voxel: float = 0.5,
                min_points: int = 30, layer_m: float = 0.05) -> dict[str, Any]:
    """Wall sharpness from the labels: per 0.5 m voxel of wall points, spread (p90 - p10) of the distances to the
    voxel's PCA plane. ``wall_multilayer_share`` = share of planar wall voxels with spread > ``layer_m``."""
    if wall_id is None:
        return {}
    idx = np.flatnonzero(labels == wall_id)
    if len(idx) < min_points:
        return {}
    pts = np.asarray(xyz[idx], dtype=np.float64)
    cells = np.floor((pts - pts.min(axis=0)) / voxel).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    n = len(counts)
    mean = np.stack([np.bincount(inverse, weights=pts[:, k], minlength=n) for k in range(3)], 1) / counts[:, None]
    d = pts - mean[inverse]
    cov = np.zeros((n, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            cov[:, i, j] = cov[:, j, i] = np.bincount(inverse, weights=d[:, i] * d[:, j], minlength=n) / counts
    values, vectors = np.linalg.eigh(cov)
    normal = vectors[:, :, 0]
    dist = np.einsum("ij,ij->i", d, normal[inverse])
    big = counts >= min_points
    planar = big & (values[:, 1] > 4 * np.maximum(values[:, 0], 1e-12))
    order = np.lexsort((dist, inverse))
    inv_sorted, dist_sorted = inverse[order], dist[order]
    starts = np.flatnonzero(np.r_[True, inv_sorted[1:] != inv_sorted[:-1]])
    sizes = np.diff(np.r_[starts, len(inv_sorted)])
    voxel_ids = inv_sorted[starts]
    p10 = dist_sorted[starts + np.floor((sizes - 1) * 0.1).astype(np.int64)]
    p90 = dist_sorted[starts + np.floor((sizes - 1) * 0.9).astype(np.int64)]
    spread = np.full(n, np.nan)
    spread[voxel_ids] = p90 - p10
    use = planar & np.isfinite(spread)
    if not use.any():
        return {}
    return {"wall_spread_median_m": round(float(np.median(spread[use])), 4),
            "wall_multilayer_share": round(float(np.mean(spread[use] > layer_m)), 5),
            "wall_voxels": int(use.sum())}


SURFACE = ("ground", "road", "sidewalk", "low vegetation")
PAVEMENT = ("road", "sidewalk")


def edge_blockiness(xy: np.ndarray, cls: np.ndarray, cell: float = 0.25, pixel: float = 0.05) -> float | None:
    """Share of the class-edge length that runs in straight axis-parallel pieces of at least ``cell`` (the R9
    raster size), measured on a fine ``pixel`` majority raster of the points. Tile-shaped areas give long straight
    x / y edges (high share); edges that follow colour and height edges are ragged or diagonal (low share)."""
    from scipy import ndimage

    if len(xy) < 100:
        return None
    k = int(cls.max()) + 1
    ij = np.floor((xy - xy.min(axis=0)) / pixel).astype(np.int64)
    shape = (int(ij[:, 0].max()) + 1, int(ij[:, 1].max()) + 1)
    if shape[0] * shape[1] > 200_000_000:  # shortcut: huge sites are not measured (memory); upgrade with tiling
        return None
    flat = ij[:, 0] * shape[1] + ij[:, 1]
    # majority label per pixel (ties -> lowest class); empty pixels inside the covered area take the nearest label
    keys, counts = np.unique(flat * k + cls, return_counts=True)
    pix, lab = keys // k, keys % k
    best = np.lexsort((-counts, pix))
    first = np.r_[True, pix[best][1:] != pix[best][:-1]]
    raster = np.full(shape[0] * shape[1], -1, dtype=np.int64)
    raster[pix[best][first]] = lab[best][first]
    raster = raster.reshape(shape)
    occupied = raster >= 0
    covered = ndimage.binary_closing(occupied, structure=np.ones((3, 3), bool), iterations=2) | occupied
    _, (ii, jj) = ndimage.distance_transform_edt(~occupied, return_indices=True)
    raster = np.where(covered, raster[ii, jj], -1)
    need = max(2, int(round(cell / pixel)))
    straight = total = 0
    for a in (raster, raster.T):
        boundary = (a[:-1] >= 0) & (a[1:] >= 0) & (a[:-1] != a[1:])
        # run lengths of consecutive boundary units along each raster line (row-major: starts / ends pair up)
        step = np.diff(np.pad(boundary, ((0, 0), (1, 1))).astype(np.int8), axis=1)
        lengths = np.nonzero(step == -1)[1] - np.nonzero(step == 1)[1]
        total += int(lengths.sum())
        straight += int(lengths[lengths >= need].sum())
    return None if total == 0 else round(straight / total, 5)


def surface_metrics(xyz: np.ndarray, labels: np.ndarray, names: list[str], height: np.ndarray,
                    cell: float = 0.25, radius: float = 0.5, max_hag: float = 0.3) -> dict[str, Any]:
    """Area coherence of the terrain-level surface classes (ground, low vegetation, road, sidewalk).

    * ``salt_pepper_share``: share of terrain-level surface points whose class differs from the majority of the
      surface points within ``radius`` (square window); ``salt_pepper_pavement_share`` only where that majority is
      road or sidewalk.
    * ``edge_m_per_m2``: class boundary length (m) per surface area (m2) of the majority raster (``cell``); per class
      in ``edge_m_per_m2_by_class`` (salt and pepper gives long ragged edges, clean areas short ones).
    * ``region_purity``: point-weighted majority share inside the connected regions of the majority raster;
      ``region_purity_pavement`` for the road / sidewalk regions.
    * ``edge_blockiness``: see :func:`edge_blockiness`."""
    from scipy import ndimage

    name_to_id = {name: index for index, name in enumerate(names)}
    surface = [name_to_id[n] for n in SURFACE if n in name_to_id]
    use = np.isin(labels, surface) & np.isfinite(height) & (np.abs(height) <= max_hag)
    if int(use.sum()) < 100 or len(surface) < 2:
        return {}
    k = len(surface)
    lut = np.full(256, -1, dtype=np.int64)
    lut[surface] = np.arange(k)
    pts, cls = xyz[use, :2], lut[labels[use]]
    ij = np.floor((pts - pts.min(axis=0)) / cell).astype(np.int64)
    shape = tuple(ij.max(axis=0) + 1)
    flat = ij[:, 0] * shape[1] + ij[:, 1]
    hist = np.zeros((shape[0] * shape[1], k), dtype=np.float32)
    np.add.at(hist, (flat, cls), 1.0)
    hist = hist.reshape(shape + (k,))
    window = 2 * int(round(radius / cell)) + 1
    local = np.stack([ndimage.uniform_filter(hist[..., c], size=window, mode="constant") for c in range(k)], axis=-1)
    majority_local = np.argmax(local, axis=-1)[ij[:, 0], ij[:, 1]]
    differs = cls != majority_local
    pave = np.array([lut[name_to_id[n]] for n in PAVEMENT if n in name_to_id], dtype=np.int64)
    in_pave = np.isin(majority_local, pave)
    occupied = hist.sum(axis=-1) > 0
    raster = np.where(occupied, np.argmax(hist, axis=-1), -1)
    edges = np.zeros(k)
    for axis in (0, 1):
        a = raster if axis == 0 else raster.T
        left, right = a[:-1], a[1:]
        boundary = (left >= 0) & (right >= 0) & (left != right)
        for c in range(k):
            edges[c] += float(((left == c) & boundary).sum() + ((right == c) & boundary).sum()) * cell
    area = np.array([float((raster == c).sum()) * cell * cell for c in range(k)])
    result: dict[str, Any] = {
        "salt_pepper_share": round(float(differs.mean()), 5),
        "salt_pepper_pavement_share": round(float(differs[in_pave].mean()), 5) if in_pave.any() else None,
        "edge_m_per_m2": round(float(edges.sum() / 2 / max(area.sum(), 1e-9)), 5),
        "edge_m_per_m2_by_class": {names[surface[c]]: round(float(edges[c] / max(area[c], 1e-9)), 5)
                                   for c in range(k) if area[c] > 0},
    }
    region = np.zeros(shape, dtype=np.int64)
    offset = 0
    for c in range(k):
        lab, count = ndimage.label(raster == c, structure=np.ones((3, 3), bool))
        region[lab > 0] = lab[lab > 0] + offset
        offset += count
    point_region = region[ij[:, 0], ij[:, 1]]
    result["region_purity"] = _purity(point_region, cls)
    pave_points = np.isin(raster[ij[:, 0], ij[:, 1]], pave)
    result["region_purity_pavement"] = _purity(point_region[pave_points], cls[pave_points]) if pave_points.any() else None
    result["surface_regions"] = int(offset)
    result["edge_blockiness"] = edge_blockiness(pts, cls, cell)
    return result


def quality_metrics(xyz: np.ndarray, labels: np.ndarray, names: list[str], class_set: str,
                    reference: dict[str, np.ndarray], scores: dict[str, np.ndarray] | None = None,
                    superpoints: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """Quality numbers of one label set (see the module docstring)."""
    labels = np.asarray(labels)
    name_to_id = {name: index for index, name in enumerate(names)}
    valid = labels != NEVER_CLASSIFIED_ID
    height = reference["height"]
    nz = reference["normal_z"]
    planarity = reference["planarity"]
    have_height = np.isfinite(height)

    def ids(group) -> np.ndarray:
        return np.array([name_to_id[name] for name in group if name in name_to_id], dtype=np.int64)

    def is_class(group) -> np.ndarray:
        return np.isin(labels, ids(group)) & valid

    result: dict[str, Any] = {"points": int(len(labels)),
                              "class_counts": {names[c] if c < len(names) else str(c): int(n)
                                               for c, n in enumerate(np.bincount(labels, minlength=256)) if n}}
    ranges = OUTDOOR_HEIGHT_RANGES if class_set == "outdoor" else INDOOR_HEIGHT_RANGES
    judged = np.zeros(len(labels), dtype=bool)
    plausible = np.zeros(len(labels), dtype=bool)
    per_class = {}
    support = reference.get("support")
    for name, (low, high) in ranges.items():
        values = support if (support is not None and name in VEGETATION) else height
        mask = is_class([name]) & np.isfinite(values)
        if not mask.any():
            continue
        inside = mask & (values >= low) & (values <= high)
        judged |= mask
        plausible |= inside
        per_class[name] = round(float(inside.sum()) / int(mask.sum()), 5)
    result["height_plausible_share"] = _share(plausible, judged)
    result["height_plausible_by_class"] = per_class
    if class_set == "outdoor":
        terrain, vegetation = is_class(TERRAIN) & have_height, is_class(VEGETATION) & have_height
        result["terrain_above_0_3m_share"] = _share(height > 0.3, terrain)        # shrubs / objects counted as ground
        result["terrain_on_roof_share"] = _share(height > 2.0, terrain)           # roofs labelled ground
        result["vegetation_in_terrain_share"] = _share(np.abs(height) < 0.1, vegetation)
        vheight = support if support is not None else height
        tree = is_class(["tree"]) & np.isfinite(vheight)
        result["tree_below_0_5m_share"] = _share(vheight < 0.5, tree)
        low = is_class(["low vegetation"]) & np.isfinite(vheight)
        result["low_vegetation_above_2_5m_share"] = _share(vheight > 2.5, low)
        building = is_class(["building"]) & have_height
        result["building_flat_at_ground_share"] = _share((height < 0.3) & np.nan_to_num(nz >= 0.9), building)
        # vegetation_as_ground: terrain-class points 0.3-3 m up inside raised vegetation volumes (reference
        # cells where the input had vegetation / shrub evidence at that height); lower is better
        volume = reference.get("vegetation_volume")
        if volume is not None:
            result["vegetation_as_ground_points"] = int((terrain & volume).sum())
            result["vegetation_as_ground_share"] = _share(terrain, volume)
        # ground-like labels left inside the stair solids, foreign classes on the roof surfaces
        stairs_id, building_id = name_to_id.get("stairs"), name_to_id.get("building")
        if reference.get("stair_inside") is not None and stairs_id is not None:
            result["stairs_foreign_share"] = _share(labels != stairs_id, reference["stair_inside"] & valid)
        if reference.get("roof_surface") is not None and building_id is not None:
            result["roof_foreign_share"] = _share(labels != building_id, reference["roof_surface"] & valid)
        result.update(surface_metrics(xyz, labels, names, height))
    else:
        floor, wall = is_class(["floor"]) & have_height, is_class(["wall"])
        result["floor_above_0_1m_share"] = _share(height > 0.1, floor)
        flat = np.isfinite(nz) & np.isfinite(planarity) & (planarity >= 0.5)
        result["wall_horizontal_share"] = _share(flat & (nz >= 0.9), wall)
        result["floor_vertical_share"] = _share(flat & (nz <= 0.3), is_class(["floor"]))
        result.update(wall_layers(xyz, labels, name_to_id.get("wall")))
    voxel = 0.25 if class_set == "outdoor" else 0.05
    grid = VoxelGrid(xyz[valid], voxel)
    result["voxel_purity"] = _purity(np.unique(grid.code, return_inverse=True)[1].ravel(), labels[valid])
    if superpoints is not None:
        idx, ids_ = superpoints
        result["superpoint_purity"] = _purity(ids_, labels[idx])
    work = labels.copy()
    work[~valid] = UNKNOWN_ID
    comp, comp_class, comp_size = same_class_components(xyz, work, 0.2 if class_set == "outdoor" else 0.05)
    small = (comp_size[comp] < 30) & (work != UNKNOWN_ID)
    result["small_component_share"] = round(float(small.mean()), 5)
    result["unknown_share"] = round(float(np.mean(labels == UNKNOWN_ID)), 5)
    if scores is not None and "win1_class" in scores:
        agree = np.zeros(len(labels), dtype=bool)
        for slot in (1, 2, 3):
            cls, views = scores.get(f"win{slot}_class"), scores.get(f"win{slot}_views")
            if cls is not None and views is not None:
                agree |= (cls == labels) & (views >= 1)
        seen = valid & (labels != UNKNOWN_ID)
        result["sam_agreement"] = _share(agree, seen)
    return result


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Scalar metric deltas (after - before)."""
    delta = {}
    for key, value in before.items():
        other = after.get(key)
        if isinstance(value, (int, float)) and isinstance(other, (int, float)) and key != "points":
            delta[key] = round(float(other) - float(value), 5)
    return delta
