# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Lazy per-segment features for class-profile checks.

:class:`FeatureContext` holds the whole cloud (positions, labels, colours, score/evidence columns,
height references) and builds shared structures on first use (global voxel histogram, local
floor/ceiling grids, DTM, Lab/HSV colours). :class:`SegmentFeatures` computes features for the
segments of one class only when a check asks for them, so a neutral profile costs nothing and a
profile with a few checks only pays for what it uses. Everything is vectorised (no per-point or
per-segment Python loops), so the outdoor clouds (~55 M points) stay feasible.

Lengths are returned in metres: cloud coordinates are divided by ``units_per_metre``.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any, Callable

import numpy as np

from samcloud.engine.profiles.schema import ClassNameResolver
from samcloud.engine.profiles.segments import Segments

EVIDENCE_COLUMNS = ("seen_valid", "win1_class", "win1_views", "win2_class", "win2_views", "win3_class", "win3_views")
HEIGHT_REFERENCES = ("local_floor", "local_ceiling", "ground", "support", "absolute")
_RING_OFFSETS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
_BELOW_OFFSETS = [(dx, dy, -1) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
_CHUNK = 5_000_000


# --------------------------------------------------------------------------- colour conversion


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (uint8) to CIE Lab (D65), float32."""
    c = np.asarray(rgb, dtype=np.float32) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1).astype(np.float32)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """sRGB (uint8) to HSV: hue degrees 0..360, saturation and value 0..1 (float32)."""
    c = np.asarray(rgb, dtype=np.float32) / 255.0
    high, low = c.max(axis=1), c.min(axis=1)
    delta = high - low
    safe = np.where(delta > 0, delta, 1.0)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    hue = np.where(high == r, ((g - b) / safe) % 6, np.where(high == g, (b - r) / safe + 2, (r - g) / safe + 4)) * 60.0
    hue = np.where(delta > 0, hue, 0.0)
    saturation = np.where(high > 0, delta / np.where(high > 0, high, 1.0), 0.0)
    return np.stack([hue, saturation, high], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- grids


def _quantile_grid(xy: np.ndarray, z: np.ndarray, origin: np.ndarray, cell: float, shape: tuple[int, int],
                   q: float) -> np.ndarray | None:
    """Per-cell ``q`` quantile of z, empty cells filled from the nearest known cell."""
    from scipy import ndimage

    if not len(z):
        return None
    idx = np.floor((xy - origin) / cell).astype(np.int64)
    idx[:, 0] = idx[:, 0].clip(0, shape[0] - 1)
    idx[:, 1] = idx[:, 1].clip(0, shape[1] - 1)
    flat = idx[:, 0] * shape[1] + idx[:, 1]
    order = np.lexsort((z, flat))
    flat_sorted, z_sorted = flat[order], z[order]
    cells, starts, counts = np.unique(flat_sorted, return_index=True, return_counts=True)
    grid = np.full(shape, np.nan)
    grid.flat[cells] = z_sorted[starts + np.floor(q * (counts - 1)).astype(np.int64)]
    known = np.isfinite(grid)
    nearest = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return grid[nearest[0], nearest[1]]


def _sample_grid(grid: np.ndarray, xy: np.ndarray, origin: np.ndarray, cell: float) -> np.ndarray:
    idx = np.floor((xy - origin) / cell).astype(np.int64)
    return grid[idx[:, 0].clip(0, grid.shape[0] - 1), idx[:, 1].clip(0, grid.shape[1] - 1)]


class VoxelGrid:
    """Global sparse voxel grid with a class histogram per voxel."""

    def __init__(self, xyz: np.ndarray, columns: np.ndarray, n_cols: int, voxel: float):
        self.voxel = float(voxel)
        self.origin = xyz.min(axis=0).astype(np.float64)
        span = np.floor((xyz.max(axis=0).astype(np.float64) - self.origin) / self.voxel).astype(np.int64)
        self.dims = span + 3  # one empty cell of padding on both sides, so offsets never wrap
        code = np.empty(len(xyz), dtype=np.int64)
        for start in range(0, len(xyz), _CHUNK):
            cells = np.floor((xyz[start:start + _CHUNK].astype(np.float64) - self.origin) / self.voxel).astype(np.int64) + 1
            code[start:start + _CHUNK] = (cells[:, 0] * self.dims[1] + cells[:, 1]) * self.dims[2] + cells[:, 2]
        self.codes, self.inverse = np.unique(code, return_inverse=True)
        del code
        self.inverse = self.inverse.astype(np.int64, copy=False).reshape(-1)
        self.V = len(self.codes)
        self.n_cols = int(n_cols)
        combined = self.inverse * self.n_cols + columns
        cells, counts = np.unique(combined, return_counts=True)
        del combined
        self.counts = np.zeros((self.V, self.n_cols), dtype=np.int32)
        self.counts[cells // self.n_cols, cells % self.n_cols] = counts
        self.points = self.counts.sum(axis=1)
        self.centroid = np.stack(
            [np.bincount(self.inverse, weights=xyz[:, axis], minlength=self.V) for axis in range(3)], axis=1
        ) / np.maximum(self.points, 1)[:, None]
        self.dominant = self.counts.argmax(axis=1)

    def delta(self, offset: tuple[int, int, int]) -> int:
        return int((offset[0] * self.dims[1] + offset[1]) * self.dims[2] + offset[2])

    def neighbours(self, voxels: np.ndarray, offset: tuple[int, int, int]) -> np.ndarray:
        """Voxel index of ``voxels + offset`` or -1 where unoccupied."""
        target = self.codes[voxels] + self.delta(offset)
        position = np.minimum(np.searchsorted(self.codes, target), self.V - 1)
        return np.where(self.codes[position] == target, position, -1)


# --------------------------------------------------------------------------- context


class FeatureContext:
    """Cloud-wide data shared by the segment features of all classes."""

    def __init__(self, xyz: np.ndarray, labels: np.ndarray, class_entries: list[str], *,
                 rgb: np.ndarray | None = None, scores: dict[str, np.ndarray] | None = None,
                 instances: np.ndarray | None = None, superpoints: np.ndarray | None = None,
                 fine_terms: np.ndarray | None = None, fine_labels: list[str] | None = None,
                 height_refs: dict[str, np.ndarray] | None = None, units_per_metre: float = 1.0,
                 settings: dict[str, Any] | None = None, class_set: str = "indoor",
                 geometry_config: dict | None = None, note: Callable[[str], None] | None = None):
        self.xyz = np.asarray(xyz)
        self.labels = np.asarray(labels)
        self.N = len(self.labels)
        self.resolver = ClassNameResolver(list(class_entries))
        self.n_classes = len(self.resolver.names)
        self.n_cols = self.n_classes + 2  # 0 unknown, 1..n classes, n+1 anything else (e.g. 255 never classified)
        self.rgb = None if rgb is None else np.asarray(rgb)
        self.scores = {name: np.asarray(values) for name, values in (scores or {}).items()
                       if np.ndim(values) == 1 and len(values) == self.N}
        self.instances, self.superpoints = instances, superpoints
        self.fine_terms = None if fine_terms is None else np.asarray(fine_terms)
        self.fine_labels = [str(label).strip().lower() for label in (fine_labels or [])]
        self.unit = float(units_per_metre) if units_per_metre else 1.0
        self.settings = dict(settings or {})
        self.class_set = class_set
        self.geometry_config = geometry_config
        self._height = {name: np.asarray(values, dtype=np.float64) for name, values in (height_refs or {}).items()}
        self.messages: list[str] = []
        self._note = note

    def note(self, message: str) -> None:
        if message not in self.messages:
            self.messages.append(message)
            if self._note is not None:
                self._note(message)

    def resolve_ids(self, names) -> list[int]:
        return [self.resolver.resolve(name) for name in names]

    @cached_property
    def columns(self) -> np.ndarray:
        labels = self.labels.astype(np.int64)
        return np.where(labels <= self.n_classes, labels, self.n_classes + 1)

    @cached_property
    def grid(self) -> VoxelGrid:
        voxel = float(self.settings.get("neighbour_voxel_m", 0.05)) * self.unit
        return VoxelGrid(self.xyz, self.columns, self.n_cols, voxel)

    @cached_property
    def lab(self) -> np.ndarray | None:
        return None if self.rgb is None else rgb_to_lab(self.rgb)

    @cached_property
    def hsv(self) -> np.ndarray | None:
        return None if self.rgb is None else rgb_to_hsv(self.rgb)

    @cached_property
    def lab_voxel_sums(self) -> np.ndarray | None:
        if self.lab is None:
            return None
        return np.stack([np.bincount(self.grid.inverse, weights=self.lab[:, k], minlength=self.grid.V)
                         for k in range(3)], axis=1)

    def has_evidence(self) -> bool:
        return all(name in self.scores for name in EVIDENCE_COLUMNS)

    # ------------------------------------------------------------------ heights (metres)

    def height(self, reference: str) -> np.ndarray:
        if reference not in HEIGHT_REFERENCES:
            raise ValueError(f"Unknown height reference {reference!r}")
        if reference not in self._height:
            self._height[reference] = self._compute_height(reference)
        return self._height[reference]

    def _xy_grid(self) -> tuple[np.ndarray, float, tuple[int, int]]:
        cell = float(self.settings.get("floor_cell_m", 1.0)) * self.unit
        origin = self.xyz[:, :2].min(axis=0).astype(np.float64)
        shape = tuple(int(v) for v in np.floor((self.xyz[:, :2].max(axis=0) - origin) / cell).astype(np.int64) + 1)
        return origin, cell, shape

    def _class_surface(self, name: str, q: float) -> np.ndarray | None:
        try:
            class_id = self.resolver.resolve(name)
        except ValueError:
            return None
        mask = self.labels == class_id
        if not mask.any():
            return None
        origin, cell, shape = self._xy_grid()
        grid = _quantile_grid(self.xyz[mask, :2].astype(np.float64), self.xyz[mask, 2].astype(np.float64),
                              origin, cell, shape, q)
        return None if grid is None else _sample_grid(grid, self.xyz[:, :2].astype(np.float64), origin, cell)

    def _compute_height(self, reference: str) -> np.ndarray:
        z = self.xyz[:, 2].astype(np.float64)
        nan = np.full(self.N, np.nan)
        if reference == "absolute":
            return z / self.unit
        if reference == "local_floor" or (reference == "ground" and self.class_set == "indoor"):
            surface = self._class_surface("floor", 0.10)
            if surface is None:
                self.note("height reference local_floor unavailable (no floor points): height checks pass")
                return nan
            return (z - surface) / self.unit
        if reference == "local_ceiling":
            surface = self._class_surface("ceiling", 0.90)
            if surface is None:
                self.note("height reference local_ceiling unavailable (no ceiling points): height checks pass")
                return nan
            return (surface - z) / self.unit
        if self.class_set != "outdoor":
            self.note(f"height reference {reference} is outdoor-only: height checks pass")
            return nan
        if reference == "ground":
            return self._outdoor_ground()
        return self._outdoor_support()

    def _geometry(self) -> dict:
        if self.geometry_config is None:
            import yaml

            from samcloud.engine.profiles.schema import PROJECT_ROOT

            path = PROJECT_ROOT / "config" / "geometry.yml"
            self.geometry_config = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
        return self.geometry_config or {}

    def _outdoor_ground(self) -> np.ndarray:
        from samcloud.engine.geometry.terrain import build_dtm, height_above_ground

        terrain = self._geometry().get("terrain", {})
        names = terrain.get("ground_classes", ["ground", "road", "sidewalk", "curb", "low vegetation", "water"])
        ids = [cid for cid in (self._safe_id(name) for name in names) if cid]
        mask = np.isin(self.labels, ids)
        if not mask.any():
            self.note("height reference ground unavailable (no ground-class points): height checks pass")
            return np.full(self.N, np.nan)
        xyz = self.xyz.astype(np.float64)
        dtm, origin, cell = build_dtm(
            xyz, mask, float(terrain.get("cell_size", 0.5)) * self.unit, float(terrain.get("percentile", 5)),
            int(terrain.get("min_points", 5)), float(terrain.get("opening_window_m", 40)) * self.unit,
            method=str(terrain.get("method", "opening")), pmf=terrain.get("pmf"),
        )
        return height_above_ground(xyz, dtm, origin, cell) / self.unit

    def _outdoor_support(self) -> np.ndarray:
        from samcloud.engine.geometry.features import compute_voxel_features
        from samcloud.engine.geometry.support import build_local_support, height_above_support

        config = self._geometry()
        feature_cfg, support_cfg = config.get("features", {}), config.get("support", {})
        xyz = self.xyz.astype(np.float64)
        values, _, _ = compute_voxel_features(xyz, float(feature_cfg.get("voxel_size", 0.5)) * self.unit,
                                              int(feature_cfg.get("min_points", 6)))
        names = [*config.get("terrain", {}).get("ground_classes", []), "building"]
        ids = [cid for cid in (self._safe_id(name) for name in names) if cid]
        horizontal = np.isfinite(values["normal_z"]) & (values["normal_z"] >= 0.9)
        try:
            support, origin, cell = build_local_support(
                xyz, horizontal & np.isin(self.labels, ids), float(support_cfg.get("cell_size", 1.0)) * self.unit,
                float(support_cfg.get("percentile", 5)), int(support_cfg.get("min_points", 3)),
                float(support_cfg.get("window_m", 3)) * self.unit,
            )
        except ValueError:
            self.note("height reference support unavailable: height checks pass")
            return np.full(self.N, np.nan)
        return height_above_support(xyz, support, origin, cell) / self.unit

    def _safe_id(self, name: str) -> int | None:
        try:
            return self.resolver.resolve(name)
        except ValueError:
            return None


# --------------------------------------------------------------------------- segment features


FEATURE_NAMES = (
    "count", "centroid", "eigvals", "eigvecs", "normal", "principal", "linearity", "planarity", "scatter",
    "length", "width", "thickness", "height", "footprint", "neighbour_hist", "support_hist", "host_offset",
    "lab_mean", "hsv_mean", "ring_lab", "conf_mean", "fine_dominant", "fine_share",
    *[f"height_{stat}:{ref}" for stat in ("min", "max", "mean", "median") for ref in HEIGHT_REFERENCES],
)


class SegmentFeatures:
    """Features of the segments of one class, computed on first access and cached."""

    def __init__(self, ctx: FeatureContext, segments: Segments, class_id: int):
        self.ctx, self.segments, self.class_id = ctx, segments, int(class_id)
        self.S = segments.S
        self._cache: dict[str, Any] = {}

    # ------------------------------------------------------------------ reductions

    def seg_sum(self, entry_values: np.ndarray) -> np.ndarray:
        if not self.S:
            return np.zeros((0,) + np.shape(entry_values)[1:])
        return np.add.reduceat(np.asarray(entry_values, dtype=np.float64), self.segments.starts, axis=0)

    def seg_mean(self, entry_values: np.ndarray) -> np.ndarray:
        sums = self.seg_sum(entry_values)
        counts = self.segments.counts.reshape((-1,) + (1,) * (sums.ndim - 1))
        return sums / np.maximum(counts, 1)

    def seg_median(self, entry_values: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
        values = np.asarray(entry_values, dtype=np.float64)
        seg = self.segments.segment_id
        ok = np.isfinite(values) if valid is None else (valid & np.isfinite(values))
        values, seg = values[ok], seg[ok]
        out = np.full(self.S, np.nan)
        if not len(values):
            return out
        order = np.lexsort((values, seg))
        values, seg = values[order], seg[order]
        present, starts, counts = np.unique(seg, return_index=True, return_counts=True)
        low = values[starts + (counts - 1) // 2]
        high = values[starts + counts // 2]
        out[present] = 0.5 * (low + high)
        return out

    def entries(self, values: np.ndarray) -> np.ndarray:
        """Per-point array restricted to (and ordered like) the segment entries."""
        return np.asarray(values)[self.segments.point_index]

    # ------------------------------------------------------------------ access

    def get(self, name: str):
        if name not in self._cache:
            self._cache[name] = self._compute(name)
        return self._cache[name]

    def compute_all(self, timings: dict[str, float] | None = None) -> None:
        """Compute every feature; ``timings`` accumulates seconds per feature (shared work counts once)."""
        import time

        for name in FEATURE_NAMES:
            started = time.perf_counter()
            self.get(name)
            if timings is not None:
                timings[name] = round(timings.get(name, 0.0) + time.perf_counter() - started, 3)

    def _compute(self, name: str):
        if name == "count":
            return self.segments.counts.astype(np.int64)
        if name in ("centroid",):
            return self.seg_mean(self.entries(self.ctx.xyz).astype(np.float64))
        if name in ("eigvals", "eigvecs", "normal", "principal", "linearity", "planarity", "scatter"):
            self._pca()
            return self._cache[name]
        if name in ("length", "width", "thickness", "height", "footprint"):
            self._extents()
            return self._cache[name]
        if name.startswith("height_"):
            stat, reference = name[len("height_"):].split(":", 1)
            values = self.entries(self.ctx.height(reference))
            if stat == "median":
                return self.seg_median(values)
            return self._seg_reduce(values, stat)
        if name == "neighbour_hist":
            return self._ring_hist(_RING_OFFSETS)
        if name == "support_hist":
            return self._ring_hist(_BELOW_OFFSETS)
        if name == "host_offset":
            return self._host_offset()
        if name == "lab_mean":
            return self._colour_mean(self.ctx.lab)
        if name == "hsv_mean":
            return self._hsv_mean()
        if name == "ring_lab":
            return self._ring_lab()
        if name == "conf_mean":
            if "top1_conf" not in self.ctx.scores:
                self.ctx.note("top1_conf missing: confidence checks pass")
                return np.full(self.S, np.nan)
            return self.seg_mean(self.entries(self.ctx.scores["top1_conf"]).astype(np.float64))
        if name in ("fine_dominant", "fine_share"):
            self._fine()
            return self._cache[name]
        raise KeyError(f"Unknown segment feature {name!r}")

    def _seg_reduce(self, values: np.ndarray, stat: str) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        out = np.full(self.S, np.nan)
        if not self.S:
            return out
        finite = np.isfinite(values)
        if stat == "mean":
            sums = np.add.reduceat(np.where(finite, values, 0.0), self.segments.starts)
            counts = np.add.reduceat(finite.astype(np.int64), self.segments.starts)
            np.divide(sums, counts, out=out, where=counts > 0)
            return out
        fill = np.inf if stat == "min" else -np.inf
        ufunc = np.minimum if stat == "min" else np.maximum
        result = ufunc.reduceat(np.where(finite, values, fill), self.segments.starts)
        return np.where(np.isfinite(result), result, np.nan)

    # ------------------------------------------------------------------ geometry

    def _pca(self) -> None:
        if "eigvals" in self._cache:
            return
        S = self.S
        xyz = self.entries(self.ctx.xyz).astype(np.float64) / self.ctx.unit
        centroid = self.seg_mean(xyz)
        d = xyz - centroid[self.segments.segment_id]
        products = np.stack([d[:, 0] * d[:, 0], d[:, 0] * d[:, 1], d[:, 0] * d[:, 2],
                             d[:, 1] * d[:, 1], d[:, 1] * d[:, 2], d[:, 2] * d[:, 2]], axis=1)
        sums = self.seg_sum(products) / np.maximum(self.segments.counts, 1)[:, None]
        cov = np.empty((S, 3, 3))
        cov[:, 0, 0], cov[:, 0, 1], cov[:, 0, 2] = sums[:, 0], sums[:, 1], sums[:, 2]
        cov[:, 1, 0], cov[:, 1, 1], cov[:, 1, 2] = sums[:, 1], sums[:, 3], sums[:, 4]
        cov[:, 2, 0], cov[:, 2, 1], cov[:, 2, 2] = sums[:, 2], sums[:, 4], sums[:, 5]
        if S:
            values, vectors = np.linalg.eigh(cov)
            values, vectors = values[:, ::-1].clip(min=0.0), vectors[:, :, ::-1]  # descending
        else:
            values, vectors = np.zeros((0, 3)), np.zeros((0, 3, 3))
        valid = (self.segments.counts >= 3) & (values[:, 0] > 1e-18) if S else np.zeros(0, bool)
        l1 = np.where(valid, values[:, 0], np.nan) if S else np.zeros(0)
        nan_vec = np.full((S, 3), np.nan)
        self._cache["eigvals"] = values
        self._cache["eigvecs"] = vectors
        self._cache["normal"] = np.where(valid[:, None], vectors[:, :, 2], nan_vec) if S else nan_vec
        self._cache["principal"] = np.where(valid[:, None], vectors[:, :, 0], nan_vec) if S else nan_vec
        self._cache["linearity"] = (values[:, 0] - values[:, 1]) / l1 if S else np.zeros(0)
        self._cache["planarity"] = (values[:, 1] - values[:, 2]) / l1 if S else np.zeros(0)
        self._cache["scatter"] = values[:, 2] / l1 if S else np.zeros(0)
        self._cache["_pca_centroid"] = centroid
        self._cache["_pca_offsets"] = d

    def _extents(self) -> None:
        self._pca()
        S = self.S
        d = self._cache["_pca_offsets"]
        vectors = self._cache["eigvecs"]
        if not S:
            for key in ("length", "width", "thickness", "height", "footprint"):
                self._cache[key] = np.zeros(0)
            return
        seg = self.segments.segment_id
        starts = self.segments.starts
        extents = []
        for axis in range(3):
            projection = np.einsum("ij,ij->i", d, vectors[seg, :, axis])
            extents.append(np.maximum.reduceat(projection, starts) - np.minimum.reduceat(projection, starts))
        self._cache["length"], self._cache["width"], self._cache["thickness"] = extents
        self._cache["height"] = np.maximum.reduceat(d[:, 2], starts) - np.minimum.reduceat(d[:, 2], starts)
        # xy footprint: oriented rectangle of the 2-D PCA of the horizontal coordinates
        sums = self.seg_sum(np.stack([d[:, 0] * d[:, 0], d[:, 0] * d[:, 1], d[:, 1] * d[:, 1]], axis=1))
        angle = 0.5 * np.arctan2(2 * sums[:, 1], sums[:, 0] - sums[:, 2])
        cos, sin = np.cos(angle)[seg], np.sin(angle)[seg]
        u = d[:, 0] * cos + d[:, 1] * sin
        v = -d[:, 0] * sin + d[:, 1] * cos
        self._cache["footprint"] = (np.maximum.reduceat(u, starts) - np.minimum.reduceat(u, starts)) * \
            (np.maximum.reduceat(v, starts) - np.minimum.reduceat(v, starts))
        self._cache.pop("_pca_offsets", None)  # per-point offsets are large and no longer needed

    # ------------------------------------------------------------------ neighbourhood

    def _segment_voxels(self) -> tuple[np.ndarray, np.ndarray]:
        if "_seg_voxels" not in self._cache:
            grid = self.ctx.grid
            voxels = grid.inverse[self.segments.point_index]
            pairs = np.unique(self.segments.segment_id * grid.V + voxels)
            self._cache["_seg_voxels"] = (pairs // grid.V, pairs % grid.V)
        return self._cache["_seg_voxels"]

    def _ring(self, offsets) -> tuple[np.ndarray, np.ndarray]:
        key = "_ring_all" if len(offsets) == 27 else "_ring_below"
        if key not in self._cache:
            grid = self.ctx.grid
            seg, vox = self._segment_voxels()
            collected = []
            for offset in offsets:
                neighbour = grid.neighbours(vox, offset)
                hit = neighbour >= 0
                collected.append(seg[hit] * grid.V + neighbour[hit])
            pairs = np.unique(np.concatenate(collected)) if collected else np.zeros(0, np.int64)
            self._cache[key] = (pairs // grid.V, pairs % grid.V)
        return self._cache[key]

    def _scatter_rows(self, seg: np.ndarray, rows: np.ndarray, width: int) -> np.ndarray:
        """Sum ``rows`` (sorted by ``seg``) into an S x width array."""
        out = np.zeros((self.S, width), dtype=np.float64)
        if len(seg):
            present, starts = np.unique(seg, return_index=True)
            out[present] = np.add.reduceat(rows.astype(np.float64), starts, axis=0)
        return out

    def _ring_hist(self, offsets) -> np.ndarray:
        """Points per class in the voxel ring (27-neighbourhood) or the voxel layer below the segment."""
        seg, vox = self._ring(offsets)
        return self._scatter_rows(seg, self.ctx.grid.counts[vox], self.ctx.n_cols).astype(np.int64)

    def foreign_hist(self, feature: str, cls: int, include_unknown: bool = False) -> np.ndarray:
        """Contact histogram without the segment's own class, the judged class and (optionally) unknown."""
        hist = self.get(feature).copy()
        hist[:, self.class_id if self.class_id <= self.ctx.n_classes else self.ctx.n_classes + 1] = 0
        if 0 < cls <= self.ctx.n_classes:
            hist[:, cls] = 0
        if not include_unknown:
            hist[:, 0] = 0
        hist[:, self.ctx.n_classes + 1] = 0
        return hist

    def _host_offset(self) -> np.ndarray:
        """Mean distance (m) of ring voxel centroids to the segment plane, per dominant ring-voxel class."""
        self._pca()
        grid = self.ctx.grid
        seg, vox = self._ring(_RING_OFFSETS)
        out = np.full((self.S, self.ctx.n_cols), np.nan)
        if not len(seg):
            return out
        normal = self._cache["normal"][seg]
        centroid = self._cache["_pca_centroid"][seg]
        distance = np.abs(np.einsum("ij,ij->i", grid.centroid[vox] / self.ctx.unit - centroid, normal))
        key = seg * self.ctx.n_cols + grid.dominant[vox]
        finite = np.isfinite(distance)
        sums = np.bincount(key[finite], weights=distance[finite], minlength=self.S * self.ctx.n_cols)
        counts = np.bincount(key[finite], minlength=self.S * self.ctx.n_cols)
        np.divide(sums, counts, out=out.reshape(-1), where=counts > 0)
        return out

    # ------------------------------------------------------------------ colour

    def _colour_mean(self, colours: np.ndarray | None) -> np.ndarray:
        if colours is None:
            self.ctx.note("no RGB colours: colour checks pass")
            return np.full((self.S, 3), np.nan)
        return self.seg_mean(self.entries(colours).astype(np.float64))

    def _hsv_mean(self) -> np.ndarray:
        hsv = self.ctx.hsv
        if hsv is None:
            self.ctx.note("no RGB colours: colour checks pass")
            return np.full((self.S, 3), np.nan)
        values = self.entries(hsv).astype(np.float64)
        radians = np.radians(values[:, 0])
        weight = values[:, 1]  # grey points carry no hue
        sin = self.seg_sum(np.sin(radians) * weight)
        cos = self.seg_sum(np.cos(radians) * weight)
        hue = np.degrees(np.arctan2(sin, cos)) % 360.0
        hue = np.where((np.abs(sin) + np.abs(cos)) > 1e-9, hue, np.nan)
        rest = self.seg_mean(values[:, 1:])
        return np.column_stack([hue, rest]) if self.S else np.zeros((0, 3))

    def _ring_lab(self) -> np.ndarray:
        """Mean Lab colour of the other-class points in the voxel ring around the segment."""
        if self.ctx.lab is None:
            self.ctx.note("no RGB colours: colour checks pass")
            return np.full((self.S, 3), np.nan)
        grid = self.ctx.grid
        seg, vox = self._ring(_RING_OFFSETS)
        own = self.ctx.labels == self.class_id
        own_sum = np.stack([np.bincount(grid.inverse[own], weights=self.ctx.lab[own, k], minlength=grid.V)
                            for k in range(3)], axis=1)
        own_col = self.class_id if self.class_id <= self.ctx.n_classes else self.ctx.n_classes + 1
        other_sum = self.ctx.lab_voxel_sums[vox] - own_sum[vox]
        other_count = (grid.points[vox] - grid.counts[vox, own_col]).astype(np.float64)
        sums = self._scatter_rows(seg, other_sum, 3)
        counts = self._scatter_rows(seg, other_count[:, None], 1)[:, 0]
        out = np.full((self.S, 3), np.nan)
        np.divide(sums, counts[:, None], out=out, where=counts[:, None] > 0)
        return out

    # ------------------------------------------------------------------ evidence

    def view_ratio(self, cls: int, stat: str = "mean", min_seen: int = 1) -> np.ndarray:
        key = f"_view_ratio:{cls}:{stat}:{min_seen}"
        if key in self._cache:
            return self._cache[key]
        if not self.ctx.has_evidence():
            self.ctx.note("evidence columns (seen_valid, winN_class, winN_views) missing: min_view_ratio passes")
            result = np.full(self.S, np.nan)
        else:
            scores = self.ctx.scores
            votes = np.zeros(len(self.segments.point_index), dtype=np.float64)
            for rank in (1, 2, 3):
                hit = self.entries(scores[f"win{rank}_class"]).astype(np.int64) == int(cls)
                votes += np.where(hit, self.entries(scores[f"win{rank}_views"]).astype(np.float64), 0.0)
            seen = self.entries(scores["seen_valid"]).astype(np.float64)
            valid = seen >= max(int(min_seen), 1)
            ratio = np.where(valid, votes / np.maximum(seen, 1.0), np.nan)
            if stat == "median":
                result = self.seg_median(ratio, valid)
            else:
                sums = self.seg_sum(np.where(valid, ratio, 0.0))
                counts = self.seg_sum(valid.astype(np.float64))
                result = np.full(self.S, np.nan)
                np.divide(sums, counts, out=result, where=counts > 0)
        self._cache[key] = result
        return result

    def majority(self, column: str, exclude: tuple[int, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
        """Most frequent class of an evidence column per segment (0 / own / excluded ignored) and its share
        of the segment's points."""
        key = f"_majority:{column}:{exclude}"
        if key in self._cache:
            return self._cache[key]
        classes = np.zeros(self.S, dtype=np.int64)
        share = np.zeros(self.S, dtype=np.float64)
        if column in self.ctx.scores and self.S:
            values = self.entries(self.ctx.scores[column]).astype(np.int64)
            ok = (values > 0) & (values <= self.ctx.n_classes) & (values != self.class_id) & ~np.isin(values, exclude)
            if ok.any():
                n = self.ctx.n_cols
                pairs, counts = np.unique(self.segments.segment_id[ok] * n + values[ok], return_counts=True)
                seg, cls = pairs // n, pairs % n
                order = np.lexsort((cls, -counts, seg))  # per segment: highest count, then smallest class id
                seg, cls, counts = seg[order], cls[order], counts[order]
                first = np.unique(seg, return_index=True)[1]
                classes[seg[first]] = cls[first]
                share[seg[first]] = counts[first] / self.segments.counts[seg[first]]
        elif column not in self.ctx.scores:
            self.ctx.note(f"evidence column {column} missing: on_fail step skipped")
        self._cache[key] = (classes, share)
        return classes, share

    def evidence_share(self, cls: int, kinds: tuple[str, ...]) -> np.ndarray:
        """Share of segment points whose evidence (top1/top2/win1..3) names ``cls``."""
        hit = np.zeros(len(self.segments.point_index), dtype=bool)
        columns = {"top1": ["top1_class"], "top2": ["top2_class"], "win": ["win1_class", "win2_class", "win3_class"]}
        for kind in kinds:
            for column in columns[kind]:
                if column in self.ctx.scores:
                    hit |= self.entries(self.ctx.scores[column]).astype(np.int64) == int(cls)
                else:
                    self.ctx.note(f"evidence column {column} missing for conflicts")
        return self.seg_sum(hit.astype(np.float64)) / np.maximum(self.segments.counts, 1)

    def _fine(self) -> None:
        dominant = np.zeros(self.S, dtype=np.int64)
        share = np.zeros(self.S, dtype=np.float64)
        if self.ctx.fine_terms is not None and self.S:
            values = self.entries(self.ctx.fine_terms).astype(np.int64)
            ok = values > 0
            if ok.any():
                n = int(values.max()) + 1
                pairs, counts = np.unique(self.segments.segment_id[ok] * n + values[ok], return_counts=True)
                seg, term = pairs // n, pairs % n
                order = np.lexsort((term, -counts, seg))
                seg, term, counts = seg[order], term[order], counts[order]
                first = np.unique(seg, return_index=True)[1]
                dominant[seg[first]] = term[first]
                share[seg[first]] = counts[first] / self.segments.counts[seg[first]]
        self._cache["fine_dominant"] = dominant
        self._cache["fine_share"] = share

    def fine_label(self, term: int) -> str | None:
        if term <= 0 or term > len(self.ctx.fine_labels):
            return None
        return self.ctx.fine_labels[term - 1]
