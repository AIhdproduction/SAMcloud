# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""The classified point cloud for the 3D lines: depth prior (z-buffer), per-line scores and the output frame.

The project's ``products/classified/classified.ply`` is stored in the frame of the dense COLMAP workspace (the
frame the lines are reconstructed in). The DXF/IFC exporters read it through ``samcloud.dxf.las_source``, which
applies the LAS export transform (CRS transform or, for LOCAL GPS-aligned projects, ENU -> target CRS through
``products/georeference.json``). The final line end points get exactly that transform, so they share the
coordinates of the exported cloud / LAS. Nothing is written into the project.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

NEVER_CLASSIFIED = 255


def classified_ply_path(project_dir: Path | str) -> Path | None:
    path = Path(project_dir) / "products" / "classified" / "classified.ply"
    return path if path.is_file() else None


def _iter_ply(path: Path, chunk: int = 2_000_000):
    from samcloud.engine.export_las import _ply_chunks, read_ply_header

    offset, count = read_ply_header(path)
    with path.open("rb") as handle:
        yield count
        yield from _ply_chunks(handle, offset, count, chunk)


def read_cloud_sample(path: Path, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Every k-th point (at most ``max_points``) as float64 xyz and uint8 class ids (COLMAP frame)."""
    iterator = _iter_ply(Path(path))
    count = int(next(iterator))
    step = max(1, int(np.ceil(count / max(int(max_points), 1))))
    xyz_parts, cls_parts = [], []
    position = 0
    for points in iterator:
        start = (-position) % step
        picked = points[start::step]
        position += len(points)
        xyz_parts.append(np.column_stack((picked["x"], picked["y"], picked["z"])).astype(np.float64))
        names = picked.dtype.names or ()
        cls_parts.append(np.asarray(picked["scalar_class"], dtype=np.uint8) if "scalar_class" in names
                         else np.zeros(len(picked), np.uint8))
    if not xyz_parts:
        return np.zeros((0, 3)), np.zeros(0, np.uint8)
    return np.concatenate(xyz_parts), np.concatenate(cls_parts)


def zbuffer(view, xyz: np.ndarray, scale: float) -> np.ndarray:
    """Nearest-point depth raster of ``xyz`` in ``view`` at ``scale`` x resolution (0 = empty); empty pixels take
    the nearest depth of their 3x3 neighbourhood. Background points seen through gaps only widen a segment's depth
    interval (safe for the prior)."""
    import cv2

    width = max(int(round(view.width * scale)), 1)
    height = max(int(round(view.height * scale)), 1)
    cam = xyz @ view.rotation.T + view.translation
    z = cam[:, 2]
    front = z > 1e-3
    cam, z = cam[front], z[front]
    u = ((view.fx * cam[:, 0] / z + view.cx) + 0.5) * scale - 0.5
    v = ((view.fy * cam[:, 1] / z + view.cy) + 0.5) * scale - 0.5
    ui = np.round(u).astype(np.int64)
    vi = np.round(v).astype(np.int64)
    inside = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    raster = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(raster, vi[inside] * width + ui[inside], z[inside].astype(np.float32))
    raster = raster.reshape(height, width)
    big = np.float32(3.0e38)
    filled = np.where(np.isfinite(raster), raster, big)
    eroded = cv2.erode(filled, np.ones((3, 3), np.uint8))
    filled = np.where(filled < big, filled, eroded)  # only empty pixels take the nearest neighbour depth
    return np.where(filled < big, filled, 0.0).astype(np.float32)


def frame_check(points: dict, xyz_sample: np.ndarray, units: float) -> dict[str, Any]:
    """Median distance of sparse model points to the cloud sample (sanity check that both share one frame)."""
    if not points or "xyz" not in points or not len(xyz_sample):
        return {"checked": False}
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    sparse = points["xyz"]
    pick = sparse[rng.choice(len(sparse), size=min(len(sparse), 3000), replace=False)]
    distance = cKDTree(xyz_sample).query(pick, k=1)[0]
    median_m = float(np.median(distance)) / units
    return {"checked": True, "sparse_points": int(len(pick)), "median_dist_m": median_m, "ok": bool(median_m < 0.25)}


@dataclass
class OutputFrame:
    """COLMAP/cloud-PLY coordinates -> coordinates of the exported cloud (what the DXF/IFC exporters read)."""

    transform: Callable[[np.ndarray], np.ndarray] | None
    description: dict[str, Any]

    @property
    def key(self) -> str:
        """Frame kind for consumers: ``cloud_file`` (cloud file coordinates, no transform applied) or the export
        CRS key (``lv95`` for EPSG:2056 / EPSG:2056+5728)."""
        if self.transform is None:
            return "cloud_file"
        crs = str(self.description.get("export_crs", "")).strip()
        if crs.upper().split("+")[0] in ("EPSG:2056", "LV95", "CH1903+"):
            return "lv95"
        return crs.lower() or "cloud_file"

    def apply(self, xyz: np.ndarray) -> np.ndarray:
        xyz = np.asarray(xyz, dtype=np.float64)
        if self.transform is None:
            return xyz.copy()
        flat = xyz.reshape(-1, 3)
        return np.asarray(self.transform(flat), dtype=np.float64).reshape(xyz.shape)


def output_frame(project_dir: Path | str, ply_path: Path | None) -> OutputFrame:
    """The LAS export transform of the project's classified PLY (identity for LOCAL -> LOCAL)."""
    base = {"source": "dense COLMAP workspace = products/classified/classified.ply coordinates"}
    if ply_path is None:
        return OutputFrame(None, {**base, "target": "COLMAP frame (no classified.ply; no export transform applied)",
                                  "transform": "identity"})
    try:
        from samcloud.dxf.las_source import classified_ply_source

        source = classified_ply_source(ply_path)
        georeference = Path(project_dir) / "products" / "georeference.json"
        info = {**base, "working_crs": source.source_crs, "export_crs": source.target_crs, "class_set": source.class_set}
        if source.source_crs.upper() == source.target_crs.upper():
            return OutputFrame(None, {**info, "target": f"classified cloud / LAS coordinates ({source.target_crs})",
                                      "transform": "identity"})
        if source.needs_georeference and not georeference.is_file():
            return OutputFrame(None, {**info, "target": "COLMAP frame (products/georeference.json missing; not created)",
                                      "transform": "identity", "warning": "export transform not applied"})
        transform = source.transformer()
        return OutputFrame(transform, {**info, "target": f"classified cloud / LAS coordinates ({source.target_crs})",
                                       "transform": "samcloud.dxf.las_source.ClassifiedPlySource.transformer (LAS export)",
                                       **({"georeference": "products/georeference.json"} if source.needs_georeference else {})})
    except Exception as error:  # noqa: BLE001 - lines stay usable in the COLMAP frame
        return OutputFrame(None, {**base, "target": "COLMAP frame (export transform unavailable)", "transform": "identity",
                                  "warning": f"{type(error).__name__}: {error}"})


def score_lines(ply_path: Path | None, endpoints: np.ndarray, units: float, settings: dict) -> dict[str, np.ndarray]:
    """Median distance (m) of points sampled along each line to the cloud, the two dominant classes within
    ``class_radius_m`` and the share of the second one (COLMAP frame, chunked read; only points near lines kept).

    Distances are exact up to ``2 * reach_m`` (0.6 m by default) and capped at that value beyond."""
    n = len(endpoints)
    result = {"cloud_dist_m": np.full(n, np.nan), "class_a": np.full(n, -1, np.int64), "class_b": np.full(n, -1, np.int64),
              "class_share_b": np.zeros(n)}
    if ply_path is None or n == 0 or not settings.get("enabled", True):
        return result
    from scipy.spatial import cKDTree

    step = float(settings.get("sample_step_m", 0.05)) * units
    radius = float(settings.get("class_radius_m", 0.15)) * units
    max_samples = int(settings.get("max_samples_per_line", 400))
    vec = endpoints[:, 1] - endpoints[:, 0]
    length = np.linalg.norm(vec, axis=1)
    counts = np.clip(np.ceil(length / max(step, 1e-12)).astype(np.int64) + 1, 2, max_samples)
    owner = np.repeat(np.arange(n), counts)
    fraction = np.concatenate([np.linspace(0.0, 1.0, c) for c in counts])
    samples = endpoints[owner, 0] + fraction[:, None] * vec[owner]
    # Only points in voxels touching the samples are kept (voxel >= 2 x class radius): distances are exact up to
    # one voxel (0.3 m by default) and an upper bound beyond, which keeps the k-d tree small on dense clouds.
    voxel = max(2.0 * radius, float(settings.get("reach_m", 0.3)) * units)
    origin = samples.min(axis=0) - voxel
    keys = np.floor((samples - origin) / voxel).astype(np.int64)
    neighbour = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    span = keys.max(axis=0) + 3

    def encode(k: np.ndarray) -> np.ndarray:
        k = k + 1
        return (k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2]

    wanted = np.unique(np.concatenate([encode(keys + d) for d in neighbour]))
    low = origin - voxel
    high = origin + (span - 1) * voxel
    xyz_parts, cls_parts = [], []
    iterator = _iter_ply(Path(ply_path))
    next(iterator)
    for points in iterator:
        xyz = np.column_stack((points["x"], points["y"], points["z"])).astype(np.float64)
        box = np.all((xyz >= low) & (xyz <= high), axis=1)
        if not box.any():
            continue
        xyz = xyz[box]
        k = np.floor((xyz - origin) / voxel).astype(np.int64)
        inside = np.all((k >= -1) & (k <= span - 2), axis=1)
        xyz, k = xyz[inside], k[inside]
        keep = np.isin(encode(k), wanted)
        if keep.any():
            xyz_parts.append(xyz[keep])
            names = points.dtype.names or ()
            classes = np.asarray(points["scalar_class"], np.uint8) if "scalar_class" in names else np.zeros(len(points), np.uint8)
            cls_parts.append(classes[box][inside][keep])
    if not xyz_parts:
        return result
    cloud = np.concatenate(xyz_parts)
    classes = np.concatenate(cls_parts)
    limit = int(settings.get("max_points", 6_000_000))
    if limit > 0 and len(cloud) > limit:  # dense clouds: an even subsample keeps distances within the point spacing
        stride = int(np.ceil(len(cloud) / limit))
        cloud, classes = cloud[::stride], classes[::stride]
    # unbalanced tree: much faster to build on clustered survey points, queries stay fast
    tree = cKDTree(cloud, balanced_tree=False, compact_nodes=False)
    cap = 2.0 * voxel
    distance = tree.query(samples, k=1, distance_upper_bound=cap, workers=-1)[0]
    distance = np.minimum(distance, cap)  # beyond the kept tube the value is "at least cap"
    order = np.argsort(owner, kind="stable")
    bounds = np.searchsorted(owner[order], np.arange(n + 1))
    neighbours_k = 32
    near_d, near_i = tree.query(samples[::2], k=min(neighbours_k, len(cloud)), distance_upper_bound=radius, workers=-1)
    near_d = near_d.reshape(len(near_d), -1)
    near_i = near_i.reshape(len(near_i), -1)
    near_owner = owner[::2]
    valid = np.isfinite(near_d) & (near_i < len(cloud))
    cls = np.where(valid, classes[np.minimum(near_i, len(cloud) - 1)], NEVER_CLASSIFIED).astype(np.int64)
    counted = valid & (cls != NEVER_CLASSIFIED)
    flat_owner = np.repeat(near_owner, cls.shape[1])[counted.ravel()]
    flat_cls = cls.ravel()[counted.ravel()]
    table = np.zeros((n, 256), dtype=np.int64)
    np.add.at(table, (flat_owner, flat_cls), 1)
    for i in range(n):
        d = distance[order[bounds[i]:bounds[i + 1]]]
        if len(d):
            result["cloud_dist_m"][i] = float(np.median(d)) / units
    total = table.sum(axis=1)
    top = np.argsort(-table, axis=1, kind="stable")[:, :2]
    first = table[np.arange(n), top[:, 0]]
    second = table[np.arange(n), top[:, 1]]
    result["class_a"] = np.where(first > 0, top[:, 0], -1).astype(np.int64)
    result["class_b"] = np.where(second > 0, top[:, 1], -1).astype(np.int64)
    result["class_share_b"] = np.where(total > 0, second / np.maximum(total, 1), 0.0)
    return result


def class_names(project_dir: Path | str, class_set: str | None) -> list[str] | None:
    """Short class names by SAMcloud scalar class id (index 0 = unknown), or None when unavailable."""
    try:
        import json

        from samcloud.classification.custom import migrate_classes_config, project_classes_path

        config = migrate_classes_config(json.loads(project_classes_path(Path(project_dir)).read_text(encoding="utf-8")))
        names = config.get(class_set or "outdoor") if isinstance(config, dict) else None
        if not isinstance(names, list):
            return None
        return ["unknown"] + [str(name).split(",", 1)[0].strip() for name in names]
    except Exception:  # noqa: BLE001 - names are only metadata
        return None
