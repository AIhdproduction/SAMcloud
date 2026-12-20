# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shared state and helpers of the class refinement rules.

All arrays are per point and row-aligned with ``xyz`` (metres, z up). Expensive derived data (terrain model,
voxel features, colour index) is computed once on first use and cached. Everything is deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from samcloud.engine.geometry.outdoor_cleanup.common import VoxelGrid, neighbour_hist, same_class_components

UNKNOWN_ID = 0
NEVER_CLASSIFIED_ID = 255
WIN_SLOTS = 3


@dataclass
class RefineContext:
    """Inputs of the rules. ``labels`` is the working copy every rule reads and updates."""

    xyz: np.ndarray                         # (N, 3) float64, metres, z up
    rgb: np.ndarray | None                  # (N, 3) uint8 or None
    labels: np.ndarray                      # (N,) uint8 working labels
    names: list[str]                        # class id -> name; index 0 = "unknown"
    scores: dict[str, np.ndarray] | None    # per-point SAM score arrays (row-aligned) or None
    section: dict[str, Any]                 # settings of the class set (class_refine.yml section)
    class_set: str = "outdoor"
    cache: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float64)
        self.labels = np.asarray(self.labels).astype(np.uint8, copy=True)
        self.input_labels = self.labels.copy()
        self.frozen = self.labels == NEVER_CLASSIFIED_ID
        self.name_to_id = {name: index for index, name in enumerate(self.names)}

    # ------------------------------------------------------------------ class ids
    def ids(self, names: Iterable[str] | None) -> np.ndarray:
        """Ids of the given class names; names missing from the class set are skipped."""
        return np.array(sorted({self.name_to_id[name] for name in (names or []) if name in self.name_to_id}),
                        dtype=np.int64)

    def cid(self, name: str | None) -> int | None:
        return None if name is None else self.name_to_id.get(name)

    def mask(self, names: Iterable[str] | None) -> np.ndarray:
        """Points currently labelled with one of the classes (never-classified points excluded)."""
        return np.isin(self.labels, self.ids(names)) & ~self.frozen

    @property
    def class_count(self) -> int:
        return len(self.names)

    # ------------------------------------------------------------------ derived data
    def features(self) -> dict[str, np.ndarray]:
        """Voxel PCA features per point: normal_z, planarity, linearity, roughness (NaN for sparse voxels)."""
        if "features" not in self.cache:
            from samcloud.engine.geometry.features import compute_voxel_features

            options = self.section.get("features") or {}
            features, _coords, _origin = compute_voxel_features(
                self.xyz, float(options.get("voxel_m", 0.3)), int(options.get("min_points", 5)))
            self.cache["features"] = features
        return self.cache["features"]

    def excess_green(self) -> np.ndarray:
        """(2G - R - B) / (R + G + B) per point; zeros without colour."""
        if "exg" not in self.cache:
            if self.rgb is None:
                self.cache["exg"] = np.zeros(len(self.xyz), dtype=np.float32)
            else:
                rgb = self.rgb.astype(np.float32)
                self.cache["exg"] = (2 * rgb[:, 1] - rgb[:, 0] - rgb[:, 2]) / np.maximum(rgb.sum(axis=1), 1.0)
        return self.cache["exg"]

    def green(self) -> np.ndarray:
        if self.rgb is None:
            return np.zeros(len(self.xyz), dtype=bool)
        return self.excess_green() >= float(self.section.get("green_index_min", 0.05))

    def evidence_views(self, class_ids: np.ndarray) -> np.ndarray:
        """Number of SAM views won by any of ``class_ids`` per point (win1..3); 0 without score evidence."""
        result = np.zeros(len(self.xyz), dtype=np.int32)
        if self.scores is None or len(class_ids) == 0:
            return result
        for slot in range(1, WIN_SLOTS + 1):
            cls, views = self.scores.get(f"win{slot}_class"), self.scores.get(f"win{slot}_views")
            if cls is None or views is None:
                continue
            result += np.where(np.isin(cls, class_ids), views.astype(np.int32), 0)
        return result

    def evidence_class(self, allowed_ids: np.ndarray, min_views: int | None = None) -> np.ndarray:
        """Best SAM alternative per point among ``allowed_ids`` (0 = none).

        Multi-view winners (``win1..3_class`` with at least ``min_views`` views, most views first) are preferred;
        without them the second-best class ``top2_class`` is used."""
        count = len(self.xyz)
        best = np.zeros(count, dtype=np.int64)
        if self.scores is None or len(allowed_ids) == 0:
            return best
        min_views = int((self.section.get("evidence") or {}).get("min_views", 2) if min_views is None else min_views)
        best_views = np.zeros(count, dtype=np.int64)
        have_win = False
        for slot in range(1, WIN_SLOTS + 1):
            cls, views = self.scores.get(f"win{slot}_class"), self.scores.get(f"win{slot}_views")
            if cls is None or views is None:
                continue
            have_win = True
            views = views.astype(np.int64)
            take = np.isin(cls, allowed_ids) & (views >= min_views) & (views > best_views)
            best[take] = cls[take]
            best_views[take] = views[take]
        top2 = self.scores.get("top2_class")
        if top2 is not None:
            fill = (best == 0) & np.isin(top2, allowed_ids)
            if have_win:  # with view evidence the second class needs at least one won view
                fill &= self.evidence_views_of(top2) >= 1
            best[fill] = top2[fill]
        return best

    def evidence_views_of(self, per_point_class: np.ndarray) -> np.ndarray:
        """Views won by the given per-point class (win1..3)."""
        result = np.zeros(len(self.xyz), dtype=np.int64)
        if self.scores is None:
            return result
        for slot in range(1, WIN_SLOTS + 1):
            cls, views = self.scores.get(f"win{slot}_class"), self.scores.get(f"win{slot}_views")
            if cls is None or views is None:
                continue
            result += np.where(cls == per_point_class, views.astype(np.int64), 0)
        return result

    # ------------------------------------------------------------------ neighbourhoods
    def neighbour_majority(self, idx: np.ndarray, allowed_ids: np.ndarray, voxel: float,
                           exclude_own: bool = True) -> np.ndarray:
        """Most frequent allowed class in the 3x3x3 voxel neighbourhood of each point in ``idx`` (0 = none).

        Unknown and never-classified neighbours never vote; with ``exclude_own`` the point's own class does not
        vote either (an island cannot keep itself)."""
        result = np.zeros(len(idx), dtype=np.int64)
        if len(idx) == 0 or len(allowed_ids) == 0:
            return result
        voting = self.labels.astype(np.int64)
        voting[self.frozen] = UNKNOWN_ID
        hist = neighbour_hist(self.xyz, voting, idx, voxel, self.class_count, VoxelGrid(self.xyz, voxel))
        allowed = np.zeros(self.class_count, dtype=bool)
        allowed[allowed_ids[allowed_ids < self.class_count]] = True
        allowed[UNKNOWN_ID] = False
        hist[:, ~allowed] = 0
        if exclude_own:
            hist[np.arange(len(idx)), np.minimum(self.labels[idx], self.class_count - 1)] = 0
        best = np.argmax(hist, axis=1)
        found = hist[np.arange(len(idx)), best] > 0
        result[found] = best[found]
        return result

    def reassign(self, idx: np.ndarray, allowed_ids: np.ndarray, voxel: float, *, evidence_first: bool = True,
                 evidence_only_ids: np.ndarray | None = None) -> np.ndarray:
        """Target class per point of ``idx``: SAM multi-view evidence among ``allowed_ids`` first, then the
        neighbour majority among them (0 = no target found, the point keeps its class). Classes in
        ``evidence_only_ids`` are only taken with SAM evidence, never from the neighbourhood alone."""
        target = np.zeros(len(idx), dtype=np.int64)
        if len(idx) == 0:
            return target
        if evidence_first:
            evidence = self.evidence_class(allowed_ids)[idx]
            evidence[evidence == self.labels[idx]] = 0
            target = evidence
        missing = target == 0
        if missing.any():
            neighbour_ids = allowed_ids if evidence_only_ids is None else np.setdiff1d(allowed_ids, evidence_only_ids)
            target[missing] = self.neighbour_majority(idx[missing], neighbour_ids, voxel)
        return target

    def on_surface(self, idx: np.ndarray, surface_id: int, max_offset: float, radius: float = 0.3,
                   neighbours: int = 24) -> np.ndarray:
        """True where a point of ``idx`` lies on the local plane of the ``surface_id`` points (PCA of its nearest
        surface neighbours within ``radius``, distance <= ``max_offset``). Used so a wall, floor or ceiling only
        takes points that lie in its plane: no second point layer is glued onto a surface."""
        from scipy.spatial import cKDTree

        result = np.zeros(len(idx), dtype=bool)
        surface = np.flatnonzero(self.labels == surface_id)
        if len(idx) == 0 or len(surface) < 3:
            return result
        tree = cKDTree(self.xyz[surface])
        distance, nearest = tree.query(self.xyz[idx], k=min(neighbours, len(surface)), distance_upper_bound=radius,
                                       workers=-1)
        if nearest.ndim == 1:
            distance, nearest = distance[:, None], nearest[:, None]
        valid = np.isfinite(distance)
        count = valid.sum(axis=1)
        rows = np.flatnonzero(count >= 6)
        for start in range(0, len(rows), 200_000):  # batched PCA, bounded memory
            batch = rows[start:start + 200_000]
            weight = valid[batch].astype(np.float64)[:, :, None]
            pts = self.xyz[surface[np.minimum(nearest[batch], len(surface) - 1)]]
            centre = (pts * weight).sum(axis=1) / count[batch][:, None]
            offset = (pts - centre[:, None, :]) * weight
            cov = np.einsum("nki,nkj->nij", offset, offset) / count[batch][:, None, None]
            _, vectors = np.linalg.eigh(cov)
            normal = vectors[:, :, 0]
            result[batch] = np.abs(np.einsum("ni,ni->n", self.xyz[idx[batch]] - centre, normal)) <= max_offset
        return result

    @staticmethod
    def component_vote(comp: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Majority of the non-zero per-point targets of each component, given to every point of it (0 = none)."""
        result = np.zeros(len(comp), dtype=np.int64)
        found = target > 0
        if not found.any():
            return result
        pairs, counts = np.unique(np.column_stack((comp[found], target[found])), axis=0, return_counts=True)
        order = np.lexsort((-counts, pairs[:, 0]))
        pairs = pairs[order]
        first = np.r_[True, pairs[1:, 0] != pairs[:-1, 0]]
        best = dict(zip(pairs[first, 0].tolist(), pairs[first, 1].tolist()))
        lookup_table = np.zeros(int(comp.max()) + 1, dtype=np.int64)
        lookup_table[list(best)] = list(best.values())
        return lookup_table[comp]

    def components(self, mask: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """26-connected voxel components of the masked points: (indices, component id per index, sizes)."""
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return idx, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        comp, _cls, size = same_class_components(self.xyz[idx], np.zeros(len(idx), np.uint8), voxel)
        return idx, comp, size

    # ------------------------------------------------------------------ bookkeeping
    def assign(self, rule: str, idx: np.ndarray, target: np.ndarray, report: dict) -> int:
        """Relabel ``idx`` to ``target`` (scalar or per point; 0 = unknown, so callers drop 'no target' entries
        first). Never-classified points are never changed. Records the transitions in ``report``."""
        idx = np.asarray(idx, dtype=np.int64)
        target = np.broadcast_to(np.asarray(target, dtype=np.int64), idx.shape)
        keep = ~self.frozen[idx] & (self.labels[idx] != target)
        idx, target = idx[keep], target[keep]
        if len(idx) == 0:
            return 0
        transitions = report.setdefault("transitions", {})
        pairs, counts = np.unique(np.column_stack((self.labels[idx], target)), axis=0, return_counts=True)
        for (source, dest), count in zip(pairs.tolist(), counts.tolist()):
            key = f"{self.names[source] if source < len(self.names) else source} -> " \
                  f"{self.names[dest] if dest < len(self.names) else dest}"
            transitions[key] = transitions.get(key, 0) + int(count)
        self.labels[idx] = target.astype(np.uint8)
        report["changed_points"] = report.get("changed_points", 0) + int(len(idx))
        return int(len(idx))
