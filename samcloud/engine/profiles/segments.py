# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Segments of one class: instances, superpoints, sparse-voxel components or single points.

Every builder receives the indices of the points of ONE class and returns a :class:`Segments`
whose entries are sorted by segment and then by point index, so per-segment reductions are a
single ``np.add.reduceat`` over contiguous runs. Segment numbering is deterministic: segments
are ordered by their smallest point index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

SOURCE_CODES = {"point": 0, "component": 1, "instance": 2, "superpoint": 3}


@dataclass
class Segments:
    point_index: np.ndarray  # int64 indices into the cloud, sorted by segment then index
    segment_id: np.ndarray  # int64 segment per entry
    starts: np.ndarray  # int64 first entry of every segment
    counts: np.ndarray  # int64 points per segment
    source: np.ndarray  # uint8 SOURCE_CODES per segment

    @property
    def S(self) -> int:
        return int(len(self.counts))

    def subset(self, keep: np.ndarray) -> "Segments":
        """Only the segments where ``keep`` is True (renumbered in order)."""
        keep = np.asarray(keep, dtype=bool)
        entry_keep = keep[self.segment_id]
        new_ids = np.cumsum(keep) - 1
        return from_groups(self.point_index[entry_keep], new_ids[self.segment_id[entry_keep]],
                           self.source[self.segment_id[entry_keep]])


def empty_segments() -> Segments:
    zero = np.zeros(0, dtype=np.int64)
    return Segments(zero, zero, zero, zero, np.zeros(0, dtype=np.uint8))


def from_groups(indices: np.ndarray, groups: np.ndarray, source: np.ndarray | int) -> Segments:
    """Build segments from arbitrary group labels of ``indices`` (deterministic renumbering)."""
    indices = np.asarray(indices, dtype=np.int64)
    groups = np.asarray(groups, dtype=np.int64)
    if not len(indices):
        return empty_segments()
    source_per_entry = np.broadcast_to(np.asarray(source, dtype=np.uint8), indices.shape)
    uniq, inverse = np.unique(groups, return_inverse=True)
    first = np.full(len(uniq), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, inverse, indices)
    rank = np.empty(len(uniq), dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(len(uniq))
    segment = rank[inverse]
    order = np.lexsort((indices, segment))
    segment, indices = segment[order], indices[order]
    counts = np.bincount(segment, minlength=len(uniq)).astype(np.int64)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    seg_source = np.zeros(len(uniq), dtype=np.uint8)
    seg_source[segment] = source_per_entry[order]
    return Segments(indices, segment, starts, counts, seg_source)


def point_segments(indices: np.ndarray) -> Segments:
    """Every point its own segment."""
    indices = np.sort(np.asarray(indices, dtype=np.int64))
    return from_groups(indices, indices, SOURCE_CODES["point"])


_OFFSETS = {
    6: [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    18: [o for o in ((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1))
         if 0 < abs(o[0]) + abs(o[1]) + abs(o[2]) <= 2],
    26: [o for o in ((dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)) if o != (0, 0, 0)],
}


def voxel_component_labels(xyz: np.ndarray, voxel: float, connectivity: int = 26) -> np.ndarray:
    """Connected components of occupied voxels (sparse, vectorised); one label per point."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if not len(xyz):
        return np.zeros(0, dtype=np.int64)
    cells = np.floor((xyz - xyz.min(axis=0)) / float(voxel)).astype(np.int64) + 1
    dims = cells.max(axis=0) + 2
    if float(dims[0]) * float(dims[1]) * float(dims[2]) >= 2.0 ** 62:
        pairs = cKDTree(xyz).query_pairs(float(voxel) * np.sqrt(3.0), output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(len(xyz),) * 2)
        return connected_components(graph, directed=False)[1].astype(np.int64)
    code = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    unique_code, inverse = np.unique(code, return_inverse=True)
    edges_a, edges_b = [], []
    for dx, dy, dz in _OFFSETS[int(connectivity)]:
        delta = (dx * dims[1] + dy) * dims[2] + dz
        if delta <= 0:
            continue  # the forward half of a symmetric neighbourhood is enough
        target = unique_code + delta
        position = np.minimum(np.searchsorted(unique_code, target), len(unique_code) - 1)
        hit = unique_code[position] == target
        edges_a.append(np.flatnonzero(hit))
        edges_b.append(position[hit])
    a = np.concatenate(edges_a) if edges_a else np.zeros(0, dtype=np.int64)
    b = np.concatenate(edges_b) if edges_b else np.zeros(0, dtype=np.int64)
    graph = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(len(unique_code),) * 2)
    _, cell_label = connected_components(graph, directed=False)
    return cell_label[inverse].astype(np.int64)


def component_segments(xyz: np.ndarray, indices: np.ndarray, voxel: float, connectivity: int = 26) -> Segments:
    """Same-class connected components of the points ``indices`` (``voxel`` in cloud units)."""
    indices = np.sort(np.asarray(indices, dtype=np.int64))
    if not len(indices):
        return empty_segments()
    labels = voxel_component_labels(xyz[indices], voxel, connectivity)
    return from_groups(indices, labels, SOURCE_CODES["component"])


def id_segments(ids: np.ndarray, indices: np.ndarray, source: str, fallback: str, xyz: np.ndarray,
                voxel: float, connectivity: int = 26) -> Segments:
    """Group ``indices`` by per-point ``ids`` (>0); points with id 0 go to the fallback builder."""
    indices = np.sort(np.asarray(indices, dtype=np.int64))
    if not len(indices):
        return empty_segments()
    local = np.asarray(ids)[indices].astype(np.int64)
    with_id = local > 0
    groups = np.zeros(len(indices), dtype=np.int64)
    source_codes = np.zeros(len(indices), dtype=np.uint8)
    groups[with_id] = local[with_id]
    source_codes[with_id] = SOURCE_CODES[source]
    rest = np.flatnonzero(~with_id)
    if len(rest):
        offset = int(local.max(initial=0)) + 1
        if fallback == "component":
            labels = voxel_component_labels(xyz[indices[rest]], voxel, connectivity)
            source_codes[rest] = SOURCE_CODES["component"]
        else:
            labels = np.arange(len(rest), dtype=np.int64)
            source_codes[rest] = SOURCE_CODES["point"]
        groups[rest] = offset + labels
    return from_groups(indices, groups, source_codes)


def build_segments(source: str, indices: np.ndarray, xyz: np.ndarray, *, instances: np.ndarray | None = None,
                   superpoints: np.ndarray | None = None, fallback: str = "component", voxel: float = 0.05,
                   connectivity: int = 26, note=None) -> Segments:
    """Dispatch to the requested builder; a missing id source falls back (and is noted)."""
    if source == "instance":
        if instances is not None:
            return id_segments(instances, indices, "instance", fallback, xyz, voxel, connectivity)
        if note:
            note("instance ids unavailable: fallback segments used")
        source = fallback
    if source == "superpoint":
        if superpoints is not None:
            return id_segments(superpoints, indices, "superpoint", fallback, xyz, voxel, connectivity)
        if note:
            note("superpoint ids unavailable: fallback segments used")
        source = fallback
    if source == "component":
        return component_segments(xyz, indices, voxel, connectivity)
    return point_segments(indices)


def map_ids_by_nearest(source_xyz: np.ndarray, source_ids: np.ndarray, target_xyz: np.ndarray, radius: float,
                       source_class: np.ndarray | None = None, target_class: np.ndarray | None = None) -> np.ndarray:
    """Transfer per-point ids (>0) to another point set by nearest neighbour within ``radius``.

    With classes given, an id is only transferred onto a point of the same class (like
    ``samcloud.engine.instances.attach_instances``).
    """
    result = np.zeros(len(target_xyz), dtype=np.int64)
    source_ids = np.asarray(source_ids).astype(np.int64)
    valid = source_ids > 0
    if not valid.any() or not len(target_xyz):
        return result
    tree = cKDTree(np.asarray(source_xyz, dtype=np.float64)[valid])
    distance, nearest = tree.query(np.asarray(target_xyz, dtype=np.float64), distance_upper_bound=float(radius),
                                   workers=-1)
    found = np.isfinite(distance) & (nearest < int(valid.sum()))
    result[found] = source_ids[valid][nearest[found]]
    if source_class is not None and target_class is not None:
        kept = np.asarray(source_class)[valid]
        same = np.zeros(len(target_xyz), dtype=bool)
        same[found] = np.asarray(target_class)[found] == kept[nearest[found]]
        result[~same] = 0
    return result


def compute_superpoints(xyz: np.ndarray, rgb: np.ndarray | None, settings: dict | None = None,
                        progress=None) -> np.ndarray:
    """Felzenszwalb superpoints exactly as ``samcloud.colmap.superpoint_vote`` builds them (ids >= 1)."""
    from samcloud.colmap.superpoint_vote import DEFAULTS, build_graph, estimate_normals, segment_graph

    settings = {**DEFAULTS, **(settings or {})}
    geometry = np.asarray(xyz, dtype=np.float64)
    colours = np.full((len(geometry), 3), 200, np.uint8) if rgb is None else np.asarray(rgb)
    normals, tree = estimate_normals(geometry, int(settings["normal_k"]), int(settings["chunk_size"]), progress)
    left, right, weights = build_graph(geometry, colours, normals, tree, int(settings["graph_k"]),
                                       float(settings["max_edge_m"]), float(settings["color_weight"]),
                                       int(settings["chunk_size"]), progress)
    segment_ids, _ = segment_graph(len(geometry), left, right, weights, float(settings["k_thresh"]),
                                   int(settings["min_segment"]), progress)
    return segment_ids.astype(np.int64) + 1
