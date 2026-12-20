# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shared state and geometry helpers of the indoor cleanup chain.

:class:`Context` holds one classified indoor cloud (positions in metres, current labels, score arrays,
per-point instance ids, the instance list, fitted floor/ceiling levels and wall planes) and builds the
label-independent geometry on first use: 5 cm sparse voxel grid, PCA normals / planarity / linearity of
the 3x3x3 voxel neighbourhood, height above the fitted floor level and the distance to the nearest
bounded wall plane. Every step reads the current labels from the context and returns a
:class:`StepResult`; the chain runner applies it.

All lengths are metres, all thresholds come from the step parameters.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

NEIGHBOURS_26 = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                          if (dx, dy, dz) != (0, 0, 0)], dtype=np.int64)
FORWARD_13 = np.array([offset for offset in NEIGHBOURS_26 if tuple(offset) > (0, 0, 0)], dtype=np.int64)
NO_WALL = 99.0


class CleanupError(ValueError):
    """Invalid indoor cleanup configuration or input."""


@dataclass
class StepResult:
    """What one step wants to change (None = unchanged)."""

    labels: np.ndarray | None = None
    delete: np.ndarray | None = None  # bool per point: remove at the end of the chain
    instance_id: np.ndarray | None = None
    instances: list[dict] | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    skipped: str | None = None
    recipient_exempt: np.ndarray | None = None  # bool per point: changes the recipient whitelist must not revert


# --------------------------------------------------------------------------- voxel helpers


class VoxelGrid:
    """Sparse voxel coordinates aligned to multiples of ``size`` with one cell of padding."""

    def __init__(self, xyz: np.ndarray, size: float):
        self.size = float(size)
        self.origin = np.floor(xyz.min(axis=0) / size) * size - size
        cells = np.floor((xyz - self.origin) / size).astype(np.int64)
        self.dims = cells.max(axis=0) + 2
        self.code = (cells[:, 0] * self.dims[1] + cells[:, 1]) * self.dims[2] + cells[:, 2]

    def delta(self, offset) -> int:
        dx, dy, dz = (int(value) for value in offset)
        return (dx * int(self.dims[1]) + dy) * int(self.dims[2]) + dz


def lookup(sorted_keys: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Position of each target in ``sorted_keys`` or -1."""
    if not len(sorted_keys):
        return np.full(len(targets), -1, dtype=np.int64)
    position = np.minimum(np.searchsorted(sorted_keys, targets), len(sorted_keys) - 1)
    return np.where(sorted_keys[position] == targets, position, -1)


def _cells(xyz: np.ndarray, voxel: float, origin: str) -> np.ndarray:
    if origin == "grid":  # multiples of the voxel size, padded (same cells as VoxelGrid)
        start = np.floor(xyz.min(axis=0) / voxel) * voxel - voxel
        return np.floor((xyz - start) / voxel).astype(np.int64)
    if origin == "div":  # floor(x / voxel)
        return np.floor(xyz / voxel).astype(np.int64)
    if origin == "min":  # anchored at the minimum of the given points
        return np.floor((xyz - xyz.min(axis=0)) / voxel).astype(np.int64)
    raise ValueError(f"unknown voxel origin {origin!r}")


def voxel_components(xyz: np.ndarray, voxel: float, origin: str = "grid") -> tuple[np.ndarray, np.ndarray]:
    """26-connected components of the occupied voxels of ``xyz``: (component per point, points per component)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    xyz = np.asarray(xyz)
    if not len(xyz):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    cells = _cells(xyz, voxel, origin)
    cells = cells - cells.min(axis=0) + 1
    dims = cells.max(axis=0) + 2
    code = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    keys, inverse, counts = np.unique(code, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    a_list, b_list = [], []
    for dx, dy, dz in FORWARD_13:
        position = lookup(keys, keys + (int(dx) * int(dims[1]) + int(dy)) * int(dims[2]) + int(dz))
        hit = position >= 0
        a_list.append(np.flatnonzero(hit))
        b_list.append(position[hit])
    a, b = np.concatenate(a_list), np.concatenate(b_list)
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(len(keys), len(keys)))
    n, cell_label = connected_components(graph, directed=False)
    sizes = np.bincount(cell_label, weights=counts, minlength=n).astype(np.int64)
    return cell_label[inverse].astype(np.int64), sizes


def pca_normals(xyz: np.ndarray, grid: VoxelGrid) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-point PCA normal (nz >= 0), planarity and linearity of the 3x3x3 voxel neighbourhood."""
    voxels, inverse, counts = np.unique(grid.code, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    centre = xyz.astype(np.float64) - xyz.mean(axis=0)
    sums = np.zeros((len(voxels), 3))
    outer = np.zeros((len(voxels), 6))
    for axis in range(3):
        sums[:, axis] = np.bincount(inverse, weights=centre[:, axis], minlength=len(voxels))
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for column, (i, j) in enumerate(pairs):
        outer[:, column] = np.bincount(inverse, weights=centre[:, i] * centre[:, j], minlength=len(voxels))
    agg_n = counts.astype(np.float64).copy()
    agg_s, agg_o = sums.copy(), outer.copy()
    for offset in NEIGHBOURS_26:
        position = lookup(voxels, voxels + grid.delta(offset))
        hit = np.flatnonzero(position >= 0)
        agg_n[hit] += counts[position[hit]]
        agg_s[hit] += sums[position[hit]]
        agg_o[hit] += outer[position[hit]]
    mean = agg_s / agg_n[:, None]
    cov = np.empty((len(voxels), 3, 3))
    for column, (i, j) in enumerate(pairs):
        value = agg_o[:, column] / agg_n - mean[:, i] * mean[:, j]
        cov[:, i, j] = value
        cov[:, j, i] = value
    values, vectors = np.linalg.eigh(cov)
    normal = vectors[:, :, 0]
    normal *= np.where(normal[:, 2:3] < 0, -1.0, 1.0)
    l1, l2, l3 = values[:, 2], values[:, 1], values[:, 0]
    safe = np.where(l1 > 0, l1, 1.0)
    planarity = np.where(agg_n >= 5, (l2 - l3) / safe, 0.0)
    linearity = np.where(agg_n >= 5, (l1 - l2) / safe, 0.0)
    return (normal[inverse].astype(np.float32), planarity[inverse].astype(np.float32),
            linearity[inverse].astype(np.float32))


def in_box(xyz: np.ndarray, lo, hi, pad: float | np.ndarray = 0.0) -> np.ndarray:
    lo = np.asarray(lo, dtype=float) - pad
    hi = np.asarray(hi, dtype=float) + pad
    return np.all((xyz >= lo) & (xyz <= hi), axis=1)


def in_box_xy(xyz: np.ndarray, lo, hi, pad: float = 0.0) -> np.ndarray:
    return in_box(xyz[:, :2], np.asarray(lo, float)[:2], np.asarray(hi, float)[:2], pad)


def box_gap(a: dict, b: dict) -> float:
    lo1, hi1 = np.asarray(a["bbox_min"], float), np.asarray(a["bbox_max"], float)
    lo2, hi2 = np.asarray(b["bbox_min"], float), np.asarray(b["bbox_max"], float)
    return float(np.linalg.norm(np.maximum(0, np.maximum(lo2 - hi1, lo1 - hi2))))


def ball_counts(tree, centres: np.ndarray, radius: float, values: np.ndarray, n_values: int) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of ``values`` (indexed like the tree's data) of the neighbours within ``radius`` of each centre.

    Returns (counts[len(centres), n_values], neighbours per centre)."""
    neighbours = tree.query_ball_point(centres, radius, workers=-1)
    lengths = np.fromiter((len(item) for item in neighbours), dtype=np.int64, count=len(neighbours))
    hist = np.zeros((len(centres), n_values), dtype=np.int64)
    if lengths.sum():
        rows = np.repeat(np.arange(len(centres)), lengths)
        flat = np.concatenate([np.asarray(item, dtype=np.int64) for item in neighbours if len(item)])
        np.add.at(hist, (rows, np.asarray(values)[flat].astype(np.int64)), 1)
    return hist, lengths


def first_argmax(hist: np.ndarray) -> np.ndarray:
    return hist.argmax(axis=1) if hist.shape[1] else np.zeros(len(hist), dtype=np.int64)


# --------------------------------------------------------------------------- levels


def _plane_levels(record: dict, unit: float) -> tuple[list[dict], str]:
    """All fitted levels of one ``planes`` entry as ``[{"z", "points"}]`` (metres, sorted by z) and how the main
    level can be chosen: "support" when every level has a snapped point count (``level_points``), else "unknown"."""
    raw = [float(value) for value in record["levels"]]
    if not raw:
        raise ValueError("no levels")
    support = record.get("level_points") or {}
    counted = {}
    for key, value in support.items():
        try:
            counted[round(float(key), 3)] = int(value)
        except (TypeError, ValueError):
            continue
    points = [counted.get(round(value, 3)) for value in raw]
    known = all(count is not None for count in points)
    levels = [{"z": value / unit, "points": count} for value, count in zip(raw, points)]
    levels.sort(key=lambda level: level["z"])
    return levels, ("support" if known else "unknown")


def dominant_level(levels: list[dict]) -> float:
    """z of the level with the most support (snapped points); ties -> the lower level. Without any support
    information the first level (old behaviour)."""
    if not levels:
        raise ValueError("no levels")
    if any(level.get("points") is None for level in levels):
        return float(levels[0]["z"])
    best = max(levels, key=lambda level: (int(level["points"]), -float(level["z"])))
    return float(best["z"])


def levels_from_planes(planes: dict | None, unit: float = 1.0) -> dict | None:
    """Floor/ceiling level, wall planes and mirrors (metres) from ``surface_fusion`` ``planes`` (+ mirrors).

    ``planes`` is ``summary.settings["surface_fusion"]["planes"]`` (optionally with a ``mirrors`` list added).
    The floor and the ceiling level are the *dominant* fitted levels (most snapped points, ``level_points``), not
    the first one in the list: surface fusion sorts its levels by height, so the first floor level can be a small
    patch (a step, a lowered strip, points seen through a glass floor) below the main floor. All levels are kept in
    ``floor_levels`` / ``ceiling_levels``; without support counts the choice is made on the cloud
    (:meth:`Context.resolve_levels`). Returns None when the floor or ceiling level is missing.
    """
    if not planes:
        return None
    try:
        floor_levels, floor_choice = _plane_levels(planes["floor"], unit)
        ceiling_levels, ceiling_choice = _plane_levels(planes["ceiling"], unit)
        floor_z = dominant_level(floor_levels) if floor_choice == "support" else float(planes["floor"]["levels"][0]) / unit
        ceil_z = dominant_level(ceiling_levels) if ceiling_choice == "support" else float(planes["ceiling"]["levels"][0]) / unit
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    walls = []
    for wall in ((planes.get("wall") or {}).get("walls") or []):
        try:
            normal = [float(v) for v in wall["normal"]]
            offset = float(wall["offset"]) / unit
        except (KeyError, TypeError, ValueError):
            continue
        extent = wall.get("extent")
        walls.append({"normal": normal, "offset": offset,
                      "extent": [float(extent[0]) / unit, float(extent[1]) / unit] if extent else None})
    mirrors = []
    for mirror in planes.get("mirrors") or []:
        try:
            mirrors.append({"normal": [float(v) for v in mirror["normal"]],
                            "centre": [float(v) / unit for v in mirror["centre"]],
                            "area": float(mirror["area"]) / unit / unit})
        except (KeyError, TypeError, ValueError):
            continue
    return {"floor_z": floor_z, "ceil_z": ceil_z, "Hc": ceil_z - floor_z, "walls": walls, "mirrors": mirrors,
            "floor_levels": floor_levels, "ceiling_levels": ceiling_levels,
            "floor_choice": floor_choice if len(floor_levels) > 1 else "single",
            "ceiling_choice": ceiling_choice if len(ceiling_levels) > 1 else "single"}


def resolve_levels(levels: dict | None, xyz: np.ndarray, labels: np.ndarray, ids: dict[str, int],
                   band: float = 0.03) -> dict | None:
    """Pick the floor/ceiling level on the cloud where ``levels_from_planes`` had no support counts: the level
    with the most points of the floor (ceiling) class within ``band`` of it. Returns a new dict (input unchanged)."""
    if not levels:
        return levels
    out = dict(levels)
    z = np.asarray(xyz)[:, 2]
    for key, class_name, target in (("floor", "floor", "floor_z"), ("ceiling", "ceiling", "ceil_z")):
        candidates = out.get(f"{key}_levels") or []
        if out.get(f"{key}_choice") != "unknown" or len(candidates) < 2 or class_name not in ids:
            continue
        own = z[np.asarray(labels) == ids[class_name]]
        counted = [{"z": float(level["z"]), "points": int((np.abs(own - level["z"]) <= band).sum())}
                   for level in candidates]
        out[f"{key}_levels"] = counted
        out[target] = dominant_level(counted)
        out[f"{key}_choice"] = "cloud"
    out["Hc"] = out["ceil_z"] - out["floor_z"]
    return out


# A floor level this far above a ceiling level is the next storey on its slab (reflections lie within a few cm).
SLAB_MIN_M, SLAB_MAX_M = 0.15, 1.0


def secondary_floor_levels(levels: dict | None, min_share: float, min_gap: float) -> list[float]:
    """Further real floor levels (split-level rooms, storeys of a stairwell): fitted floor levels with at least
    ``min_share`` of the main level's support, more than ``min_gap`` away from it and in the lower half of the room
    or on a slab, i.e. SLAB_MIN_M..SLAB_MAX_M above a fitted ceiling level (the storey below)."""
    if not levels or min_share <= 0:
        return []
    candidates = levels.get("floor_levels") or []
    main = levels["floor_z"]
    support = {round(float(level["z"]), 4): level.get("points") for level in candidates}
    main_points = support.get(round(float(main), 4))
    if not main_points:
        return []
    ceilings = [float(level["z"]) for level in levels.get("ceiling_levels") or []]
    out = []
    for level in candidates:
        points, z = level.get("points"), float(level["z"])
        on_slab = any(SLAB_MIN_M <= z - ceiling <= SLAB_MAX_M for ceiling in ceilings)
        if points is None or abs(z - main) <= min_gap or (z > main + 0.5 * float(levels["Hc"]) and not on_slab):
            continue
        if points >= min_share * main_points:
            out.append(z)
    return out


def pillar_mask(ctx: "Context", labels: np.ndarray, p: dict) -> tuple[np.ndarray, list[dict]]:
    """Points of real pillars (guard ``pillar``): points of ``p["classes"]`` grouped by 2D clusters (cells of cell_m merged
    within merge_m); a cluster is a pillar when its footprint is at most max_width_m, its points span at least min_span_m in
    height, its top (98th percentile) is within top_reach_m of the ceiling and it has min_points.  Needs levels."""
    import cv2

    out = np.zeros(ctx.N, dtype=bool)
    if not ctx.has_levels:
        return out, []
    member = np.isin(labels, ctx.cids(p["classes"]))
    idx = np.flatnonzero(member)
    if len(idx) < int(p["min_points"]):
        return out, []
    cell = float(p["cell_m"])
    xy = ctx.xyz[idx, :2].astype(np.float64)
    lo = xy.min(axis=0) - 2 * cell
    ij = np.floor((xy - lo) / cell).astype(np.int64)
    shape = (int(ij[:, 1].max()) + 3, int(ij[:, 0].max()) + 3)
    grid = np.zeros(shape, np.uint8)
    grid[ij[:, 1], ij[:, 0]] = 1
    radius = max(1, int(round(float(p["merge_m"]) / cell)))
    grid = cv2.dilate(grid, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    _, components = cv2.connectedComponents(grid, connectivity=8)
    label = components[ij[:, 1], ij[:, 0]]
    records = []
    z = ctx.xyz[idx, 2].astype(np.float64)
    for value in np.unique(label):
        part = label == value
        if part.sum() < int(p["min_points"]):
            continue
        width = float(np.max(np.percentile(xy[part], 95, axis=0) - np.percentile(xy[part], 5, axis=0)))
        z5, z98 = np.percentile(z[part], [2, 98])
        ok = width <= float(p["max_width_m"]) and z98 - z5 >= float(p["min_span_m"]) and ctx.ceil_z - z98 <= float(p["top_reach_m"])
        if ok:
            out[idx[part]] = True
        records.append({"points": int(part.sum()), "width_m": round(width, 2), "span_m": round(float(z98 - z5), 2),
                        "top_below_ceiling_m": round(float(ctx.ceil_z - z98), 2), "pillar": bool(ok),
                        "centre": np.round(xy[part].mean(axis=0), 2).tolist()})
    return out, records


def planes_with_mirrors(surface_fusion: dict | None) -> dict | None:
    """``surface_fusion["planes"]`` with the fusion's mirror records attached (for the mirror guard)."""
    if not surface_fusion or not surface_fusion.get("planes"):
        return None
    planes = dict(surface_fusion["planes"])
    if surface_fusion.get("mirrors"):
        planes["mirrors"] = surface_fusion["mirrors"]
    return planes


# --------------------------------------------------------------------------- context


class Context:
    """One indoor cloud during the chain. Geometry is label independent and computed once."""

    def __init__(self, xyz: np.ndarray, labels: np.ndarray, class_names: list[str], *,
                 scores: dict[str, np.ndarray] | None = None, instance_id: np.ndarray | None = None,
                 instances: list[dict] | None = None, levels: dict | None = None, rgb: np.ndarray | None = None,
                 geometry: dict | None = None):
        self.xyz = np.ascontiguousarray(np.asarray(xyz, dtype=np.float32))
        self.N = len(self.xyz)
        self.labels = np.asarray(labels).astype(np.uint8, copy=True)
        self.class_names = list(class_names)  # index 0 = unknown
        self.ids = {name: index for index, name in enumerate(self.class_names)}
        self.n_values = max(256, len(self.class_names))
        self.scores = {name: np.asarray(values) for name, values in (scores or {}).items()
                       if np.ndim(values) == 1 and len(values) == self.N}
        self.instance_id = (np.zeros(self.N, dtype=np.int64) if instance_id is None
                            else np.asarray(instance_id).astype(np.int64, copy=True))
        self.has_instances = instance_id is not None
        self.instances = copy.deepcopy(list(instances or []))
        self.levels = resolve_levels(levels, self.xyz, self.labels, self.ids)
        self.rgb = None if rgb is None else np.asarray(rgb)
        self.settings = {"voxel_m": 0.05, "horizontal_nz": 0.85, "horizontal_planarity": 0.2, "vertical_nz": 0.3,
                         "wall_extent_margin_m": 0.10, **(geometry or {})}
        self.shared: dict[str, Any] = {}  # results one step offers to later steps (e.g. the kitchen zone)
        self.recipients: np.ndarray | None = None  # bool per class id: classes a fallback may assign (None = any)
        self._order = None

    # ------------------------------------------------------------------ classes

    def cid(self, name: str) -> int:
        key = str(name).strip().lower()
        if key not in self.ids:
            raise CleanupError(f"unknown class name {name!r}")
        return self.ids[key]

    def cids(self, names) -> list[int]:
        return [self.cid(name) for name in (names or [])]

    def recipient_mask(self) -> np.ndarray:
        """Bool per class value (n_values): classes a fallback of the running step may assign."""
        if self.recipients is None:
            return np.ones(self.n_values, dtype=bool)
        mask = np.zeros(self.n_values, dtype=bool)
        mask[:len(self.recipients)] = self.recipients
        return mask

    def kitchen_map(self, idx: np.ndarray, new: np.ndarray) -> np.ndarray:
        """``new`` labels for points ``idx`` with furniture turned into appliances where the kitchen step would do it
        (so a later step does not leave furniture that a second run of the kitchen step would take)."""
        mask = self.shared.get("kitchen_appliance_mask")
        if mask is None or "furniture" not in self.ids:
            return new
        new = np.asarray(new).copy()
        hit = (new == self.ids["furniture"]) & mask[idx]
        new[hit] = self.ids["appliances"]
        return new

    def name(self, class_id: int) -> str:
        return self.class_names[class_id] if 0 <= class_id < len(self.class_names) else str(int(class_id))

    def counts(self, labels: np.ndarray, mask: np.ndarray, top: int = 6) -> dict[str, int]:
        values = np.bincount(labels[mask].astype(np.int64), minlength=self.n_values)
        return {self.name(int(i)): int(values[i]) for i in np.argsort(-values, kind="stable")[:top] if values[i]}

    # ------------------------------------------------------------------ instances

    def set_instances(self, instance_id: np.ndarray | None = None, instances: list[dict] | None = None) -> None:
        if instance_id is not None:
            self.instance_id = np.asarray(instance_id).astype(np.int64, copy=True)
            self._order = None
        if instances is not None:
            self.instances = instances

    def instance_points(self, instance: int) -> np.ndarray:
        """Indices of the points carrying ``instance`` (sorted)."""
        if self._order is None:
            order = np.argsort(self.instance_id, kind="stable")
            self._order = (order, self.instance_id[order])
        order, sorted_ids = self._order
        start, stop = np.searchsorted(sorted_ids, instance), np.searchsorted(sorted_ids, instance, "right")
        return order[start:stop]

    # ------------------------------------------------------------------ geometry (needs levels)

    @property
    def has_levels(self) -> bool:
        return self.levels is not None

    @cached_property
    def grid(self) -> VoxelGrid:
        return VoxelGrid(self.xyz, float(self.settings["voxel_m"]))

    @cached_property
    def _pca(self):
        return pca_normals(self.xyz, self.grid)

    @property
    def nz(self) -> np.ndarray:
        return self._nz

    @cached_property
    def _nz(self) -> np.ndarray:
        return np.abs(self._pca[0][:, 2])

    @property
    def planarity(self) -> np.ndarray:
        return self._pca[1]

    @property
    def linearity(self) -> np.ndarray:
        return self._pca[2]

    @cached_property
    def horiz(self) -> np.ndarray:
        return (self.nz > float(self.settings["horizontal_nz"])) & (self.planarity > float(self.settings["horizontal_planarity"]))

    @cached_property
    def vert(self) -> np.ndarray:
        return self.nz < float(self.settings["vertical_nz"])

    @cached_property
    def h(self) -> np.ndarray:
        return (self.xyz[:, 2] - self.levels["floor_z"]).astype(np.float32)

    @property
    def Hc(self) -> float:
        return float(self.levels["Hc"])

    @property
    def ceil_z(self) -> float:
        return float(self.levels["ceil_z"])

    @property
    def floor_z(self) -> float:
        return float(self.levels["floor_z"])

    @property
    def walls(self) -> list[dict]:
        return self.levels["walls"] if self.levels else []

    @cached_property
    def _wall_distance(self):
        p = self.xyz.astype(np.float64)
        distance = np.full(self.N, NO_WALL, dtype=np.float32)
        wall_id = np.full(self.N, -1, dtype=np.int16)
        margin = float(self.settings["wall_extent_margin_m"])
        for k, wall in enumerate(self.walls):
            normal = np.asarray(wall["normal"], dtype=float)
            dk = np.abs(p @ normal + float(wall["offset"])).astype(np.float32)
            if wall.get("extent"):
                t = p @ np.array([-normal[1], normal[0], 0.0])
                dk[(t < wall["extent"][0] - margin) | (t > wall["extent"][1] + margin)] = NO_WALL
            better = dk < distance
            distance[better] = dk[better]
            wall_id[better] = k
        return distance, wall_id

    @property
    def dwall(self) -> np.ndarray:
        return self._wall_distance[0]

    @property
    def wall_id(self) -> np.ndarray:
        return self._wall_distance[1]

    def interior_signs(self, labels: np.ndarray, radius: float = 2.0, floor_band: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        """Per wall plane: sign of (p.n + offset) on the room side (floor-point majority within ``radius`` inside
        the plane extent; 0 on a tie) and the majority share."""
        floor = self.ids.get("floor", 4)
        fp = self.xyz[(labels == floor) & (np.abs(self.h) <= floor_band)].astype(np.float64)
        signs, shares = [], []
        for wall in self.walls:
            normal = np.asarray(wall["normal"], dtype=float)
            sd = fp @ normal + float(wall["offset"])
            sel = np.abs(sd) < radius
            if wall.get("extent"):
                t = fp @ np.array([-normal[1], normal[0], 0.0])
                sel &= (t >= wall["extent"][0]) & (t <= wall["extent"][1])
            pos, neg = int((sd[sel] > 0).sum()), int((sd[sel] < 0).sum())
            total = pos + neg
            signs.append(0 if pos == neg else (1 if pos > neg else -1))
            shares.append(max(pos, neg) / total if total else 0.0)
        return np.asarray(signs, dtype=np.int64), np.asarray(shares, dtype=np.float64)

    def nearest_plane_side(self, idx: np.ndarray, signs: np.ndarray, valid: np.ndarray, extent_margin: float):
        """For points ``idx``: signed distance to the nearest wall plane whose extent (+margin) covers the point,
        multiplied by that plane's room sign (> 0 room side), the absolute distance, and whether that plane is
        ``valid``. Points without a covering plane get distance 1e9."""
        xyz = self.xyz[idx].astype(np.float64)
        best = np.full(len(idx), 1e9)
        signed = np.zeros(len(idx))
        usable = np.zeros(len(idx), dtype=bool)
        for k, wall in enumerate(self.walls):
            normal = np.asarray(wall["normal"], dtype=float)
            sd = xyz @ normal + float(wall["offset"])
            ok = np.ones(len(idx), dtype=bool)
            if wall.get("extent"):
                t = xyz @ np.array([-normal[1], normal[0], 0.0])
                ok = (t >= wall["extent"][0] - extent_margin) & (t <= wall["extent"][1] + extent_margin)
            a = np.abs(sd)
            better = ok & (a < best)
            best[better] = a[better]
            signed[better] = sd[better] * signs[k]
            usable[better] = bool(valid[k])
        return signed, best, usable

    def mirror_band(self, band: float, margin: float) -> np.ndarray:
        """Points within ``band`` of a mirror plane and inside its disc (radius sqrt(area)/2 + margin)."""
        out = np.zeros(self.N, dtype=bool)
        if not self.levels:
            return out
        p = self.xyz.astype(np.float64)
        for mirror in self.levels.get("mirrors") or []:
            normal = np.asarray(mirror["normal"], dtype=float)
            length = np.linalg.norm(normal)
            if not length or mirror["area"] <= 0:
                continue
            normal = normal / length
            centre = np.asarray(mirror["centre"], dtype=float)
            d = (p - centre) @ normal
            lateral = np.linalg.norm(p - centre - np.outer(d, normal), axis=1)
            out |= (np.abs(d) <= band) & (lateral <= np.sqrt(mirror["area"]) / 2 + margin)
        return out

    def voxel_neighbour_hist(self, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Class histogram of each point's voxel plus its 26 neighbours: (hist[n_voxels, n_classes+1], voxel per point)."""
        grid = self.grid
        voxels, inverse = np.unique(grid.code, return_inverse=True)
        inverse = inverse.ravel()
        width = len(self.class_names) + 1
        columns = np.minimum(labels.astype(np.int64), width - 1)
        hist = np.zeros((len(voxels), width), dtype=np.int32)
        np.add.at(hist, (inverse, columns), 1)
        agg = hist.copy()
        for offset in NEIGHBOURS_26:
            position = lookup(voxels, voxels + grid.delta(offset))
            hit = np.flatnonzero(position >= 0)
            agg[hit] += hist[position[hit]]
        return agg, inverse


def transitions(before: np.ndarray, after: np.ndarray, names, keep: np.ndarray | None = None, top: int | None = None):
    """Relabel matrix ``[{from, to, points}]`` sorted by points (deleted rows reported as ``to: deleted``)."""
    keep = np.ones(len(before), dtype=bool) if keep is None else keep
    changed = (before != after) & keep
    pairs = before[changed].astype(np.int64) * 256 + after[changed].astype(np.int64)
    values, counts = np.unique(pairs, return_counts=True)
    name = (lambda i: names[i] if 0 <= i < len(names) else str(i))
    rows = [{"from": name(int(v // 256)), "to": name(int(v % 256)), "points": int(c)} for v, c in zip(values, counts)]
    gone_values, gone_counts = np.unique(before[~keep], return_counts=True)
    rows += [{"from": name(int(v)), "to": "deleted", "points": int(c)} for v, c in zip(gone_values, gone_counts)]
    rows.sort(key=lambda row: (-row["points"], row["from"], row["to"]))
    return rows if top is None else rows[:top]
