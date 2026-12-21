# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Problem spots: 3D boxes with their best photos and fixed render cameras (YAML files)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import geometry as geo
from .cameras import load_dense_views, project_np, read_depth
from .common import project_layout
from .render import spot_cameras

KITCHEN_TERMS = ("kitchen", "stove", "cooktop", "oven", "range hood", "extractor hood", "dishwasher", "microwave",
                 "refrigerator", "fridge", "sink")
WASHBASIN_TERMS = ("washbasin", "wash basin", "bathroom sink")
SEAT_FURNITURE_CLASSES = ("furniture",)


# --------------------------------------------------------------------------- files
def load_spots(path: Path) -> dict:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    data.setdefault("spots", [])
    return data


def save_spots(path: Path, data: dict) -> Path:
    import yaml

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(_plain(data), sort_keys=False, allow_unicode=True, width=120),
                          encoding="utf-8")
    return Path(path)


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return round(float(value), 4)
    if isinstance(value, float):
        return round(value, 4)
    return value


def select_spots(spec: str) -> tuple[dict, list[dict]]:
    """``file.yml`` (all spots) or ``file.yml#id1,id2``."""
    path, _, ids = str(spec).partition("#")
    data = load_spots(Path(path))
    spots = data["spots"]
    if ids:
        wanted = [value.strip() for value in ids.split(",") if value.strip()]
        spots = [spot for spot in spots if spot["id"] in wanted]
        missing = set(wanted) - {spot["id"] for spot in spots}
        if missing:
            raise KeyError(f"Spots not found in {path}: {sorted(missing)}")
    return data, spots


# --------------------------------------------------------------------------- best views
def best_views(box_min, box_max, sample: np.ndarray, views, layout, k: int = 3, candidates: int = 16,
               abs_tol: float = 0.05, rel_tol: float = 0.02) -> list[dict]:
    """Rank dense views for a spot: frustum containment x incidence x size x not occluded (depth map)."""
    lo, hi = np.asarray(box_min, float), np.asarray(box_max, float)
    if len(sample) == 0:
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        sample = corners
    sample = sample.astype(np.float64)
    centre = sample.mean(axis=0)
    normal = np.array([0.0, 0.0, 1.0])
    if len(sample) >= 5:
        _, _, vt = np.linalg.svd(sample - centre, full_matrices=False)
        normal = vt[-1]
    scored = []
    for view in views:
        u, v, z = project_np(view, sample)
        inside = (z > 0.05) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
        contain = float(inside.mean())
        if contain < 0.3:
            continue
        ray = view.center - centre
        dist = float(np.linalg.norm(ray)) or 1.0
        incidence = abs(float(normal @ ray) / dist)
        if inside.sum() >= 2:
            diag = float(np.hypot(np.ptp(u[inside]), np.ptp(v[inside])))
        else:
            diag = 0.0
        size = min(1.0, diag / (0.35 * np.hypot(view.width, view.height)))
        score = contain ** 2 * (0.35 + 0.65 * incidence) * (0.2 + 0.8 * size)
        scored.append((score, view, contain, incidence, size, u, v, z, inside))
    scored.sort(key=lambda item: -item[0])
    ranked = []
    for score, view, contain, incidence, size, u, v, z, inside in scored[:candidates]:
        depth = read_depth(layout.depth_path(view.name)) if layout is not None else None
        visible = 1.0
        if depth is not None and inside.any():
            dh, dw = depth.shape
            measured = depth[np.clip((v[inside] * dh / view.height).astype(int), 0, dh - 1),
                             np.clip((u[inside] * dw / view.width).astype(int), 0, dw - 1)]
            ok = (measured <= 0) | (z[inside] <= measured + abs_tol + rel_tol * z[inside])
            visible = float(ok.mean())
        elif layout is not None and layout.depth_dir is not None:
            visible = 0.35  # occlusion cannot be checked; such views usually lack SAM rasters as well
        if layout is not None and layout.sam_labels is not None and layout.label_path(view.name) is None:
            visible *= 0.8
        ranked.append({"name": view.name, "score": round(score * visible, 4), "contain": round(contain, 3),
                       "incidence": round(incidence, 3), "size": round(size, 3), "visible": round(visible, 3)})
    ranked.sort(key=lambda item: -item["score"])
    return ranked[:k]


def make_spot(spot_id: str, kind: str, box_min, box_max, *, cloud=None, views=None, layout=None, margin: float = 0.3,
              class_name: str | None = None, note: str = "", numbers: dict | None = None, k: int = 3) -> dict:
    lo, hi = np.asarray(box_min, float), np.asarray(box_max, float)
    sample = np.zeros((0, 3))
    if cloud is not None:
        mask = geo.box_mask(cloud.xyz, lo, hi)
        if class_name is not None and cloud.extra.get("table") is not None:
            class_id = cloud.extra["table"].id_of(class_name)
            focus = mask & (cloud.cls == class_id)
            if focus.sum() >= 5:
                mask = focus
        idx = np.flatnonzero(mask)
        if len(idx) > 400:
            idx = np.random.default_rng(0).choice(idx, 400, replace=False)
        sample = cloud.xyz[idx]
    images = best_views(lo, hi, sample, views, layout, k=k) if views else []
    spot = {"id": spot_id, "kind": kind, "box_min": lo.round(4).tolist(), "box_max": hi.round(4).tolist(),
            "margin": margin, "images": [item["name"] for item in images], "image_scores": images,
            "cameras": spot_cameras(lo, hi, margin)}
    if class_name:
        spot["class"] = class_name
    if note:
        spot["note"] = note
    if numbers:
        spot["numbers"] = numbers
    return spot


# --------------------------------------------------------------------------- seeding
def _clusters(xyz: np.ndarray, voxel: float, min_points: int):
    """Connected clusters of a point subset; yields (indices, count) sorted by size."""
    if len(xyz) == 0:
        return []
    labels, _cc, sizes = geo.same_class_components(xyz, np.zeros(len(xyz), dtype=np.uint8), voxel)
    order = np.argsort(-sizes)
    out = []
    sort_idx = np.argsort(labels, kind="stable")
    starts = np.searchsorted(labels[sort_idx], np.arange(len(sizes) + 1))
    for comp in order:
        if sizes[comp] < min_points:
            break
        out.append(sort_idx[starts[comp]:starts[comp + 1]])
    return out


def _bbox(xyz: np.ndarray, pad: float = 0.0):
    return xyz.min(axis=0) - pad, xyz.max(axis=0) + pad


def _load_instances(project: Path) -> list[dict]:
    path = project / "products" / "classified" / "instances.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("instances", data) if isinstance(data, dict) else data


def _load_mirrors(project: Path) -> list[dict]:
    for path in (project / "products" / "dense" / "surface_fusion.json",
                 project / "processing_cache" / "dense" / "surface_fusion.json"):
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8")).get("mirrors", []) or []
            except ValueError:
                continue
    return []


def seed_candidates(cloud, table, project: Path, max_per_kind: int = 4, log=print) -> list[dict]:
    """Candidate problem regions: dicts with id, kind, box_min, box_max, class, numbers."""
    xyz, cls = cloud.xyz, cloud.cls
    found: list[dict] = []

    def add(kind, lo, hi, class_name, numbers, note=""):
        index = sum(1 for item in found if item["kind"] == kind) + 1
        found.append({"id": f"{kind}_{index:02d}", "kind": kind, "box_min": lo, "box_max": hi,
                      "class": class_name, "numbers": numbers, "note": note})

    if table.class_set == "outdoor":
        hag = geo.heights(xyz, cls, table)
        window = table.ids_of("window")
        mask = np.isin(cls, window)
        if mask.any():
            idx = np.flatnonzero(mask)
            normals, _p, _l = geo.pca_normals(xyz[idx], 0.5)
            pick = idx[(np.abs(normals[:, 2]) > 0.5) & (hag[idx] > 2.5)]
            log(f"seed: window points {len(idx):,}, flat & >2.5 m above ground {len(pick):,}")
            for members in _clusters(xyz[pick], 0.5, 30)[:max_per_kind]:
                lo, hi = _bbox(xyz[pick[members]], 0.3)
                add("window_flat_high", lo, hi, "window",
                    {"points": int(len(members)), "hag_median": float(np.median(hag[pick[members]]))})
        cm, fence = table.ids_of("construction material"), table.ids_of("fence")
        cm_idx, fence_idx = np.flatnonzero(np.isin(cls, cm)), np.flatnonzero(np.isin(cls, fence))
        if len(cm_idx) and len(fence_idx):
            from scipy.spatial import cKDTree

            tree = cKDTree(xyz[fence_idx[:: max(1, len(fence_idx) // 2_000_000)]])
            hits = 0
            for members in _clusters(xyz[cm_idx], 0.3, 30):
                points = xyz[cm_idx[members]]
                step = max(1, len(points) // 2000)
                distance, _ = tree.query(points[::step], k=1, distance_upper_bound=0.5, workers=-1)
                near = float(np.mean(np.isfinite(distance)))
                if near > 0:
                    lo, hi = _bbox(points, 0.3)
                    add("construction_material_at_fence", lo, hi, "construction material",
                        {"points": int(len(points)), "near_fence_share": round(near, 3)})
                    hits += 1
                    if hits >= max_per_kind:
                        break
        return found

    floor_h = geo.heights(xyz, cls, table)
    sanitary = table.ids_of("sanitary fixtures")
    san_idx = np.flatnonzero(np.isin(cls, sanitary))
    low = san_idx[floor_h[san_idx] < 0.02]
    log(f"seed: sanitary points {len(san_idx):,}, within 2 cm of the local floor {len(low):,}")
    for members in _clusters(xyz[low], 0.1, 20)[:max_per_kind]:
        lo, hi = _bbox(xyz[low[members]], 0.25)
        add("sanitary_on_floor", lo, hi, "sanitary fixtures", {"points": int(len(members))})
    instances = _load_instances(project)
    if instances:
        furniture_boxes = [inst for inst in instances if inst.get("class_name") in SEAT_FURNITURE_CLASSES]
        hits = []
        for inst in furniture_boxes:
            m = geo.box_mask(xyz[san_idx], inst["bbox_min"], inst["bbox_max"]) if len(san_idx) else np.zeros(0, bool)
            if m.sum() >= 20:
                hits.append((int(m.sum()), inst, san_idx[m]))
        for count, inst, members in sorted(hits, key=lambda item: -item[0])[:max_per_kind]:
            add("sanitary_in_furniture", np.asarray(inst["bbox_min"]) - 0.1, np.asarray(inst["bbox_max"]) + 0.1,
                "sanitary fixtures", {"points": count, "instance": inst["id"], "label": inst.get("label")})
        furniture = table.ids_of("furniture")
        fur_idx = np.flatnonzero(np.isin(cls, furniture))
        kitchen = [inst for inst in instances  # a fridge is a furniture term by design: not a kitchen host
                   if inst.get("class_name") not in SEAT_FURNITURE_CLASSES
                   and any(term in str(inst.get("label", "")).lower() for term in KITCHEN_TERMS)]
        hits = []
        for inst in kitchen:
            lo, hi = np.asarray(inst["bbox_min"]) - 0.15, np.asarray(inst["bbox_max"]) + 0.15
            m = geo.box_mask(xyz[fur_idx], lo, hi) if len(fur_idx) else np.zeros(0, bool)
            if m.sum() >= 50:
                hits.append((int(m.sum()), inst, lo, hi))
        for count, inst, lo, hi in sorted(hits, key=lambda item: -item[0])[:max_per_kind]:
            add("furniture_in_kitchen", lo, hi, "furniture",
                {"points": count, "instance": inst["id"], "label": inst.get("label")})
        basins = [inst for inst in instances
                  if any(term in str(inst.get("label", "")).lower() for term in WASHBASIN_TERMS)]
        for inst in basins[:max_per_kind]:
            add("washbasin", np.asarray(inst["bbox_min"]) - 0.15, np.asarray(inst["bbox_max"]) + 0.15,
                "sanitary fixtures", {"points": inst.get("point_count"), "instance": inst["id"]})
    for k, mirror in enumerate(_load_mirrors(project)[:max_per_kind]):
        half = max(0.4, float(np.sqrt(mirror.get("area", 0.5))) / 2 + 0.2)
        centre = np.asarray(mirror["centre"], float)
        add("mirror", centre - half, centre + half, None,
            {"area": mirror.get("area"), "removed": mirror.get("removed"), "views": mirror.get("views", [])[:5]})
    return found


def seed_spots(cloud, table, project: Path, out: Path, max_per_kind: int = 4, log=print,
               existing_manual: list[dict] | None = None) -> dict:
    layout = project_layout(project)
    views = load_dense_views(layout.sparse_dir) if layout.sparse_dir else []
    cloud.extra["table"] = table
    margin = 0.3 if table.class_set == "indoor" else 1.5
    spots = []
    for item in seed_candidates(cloud, table, project, max_per_kind, log):
        spots.append(make_spot(item["id"], item["kind"], item["box_min"], item["box_max"], cloud=cloud, views=views,
                               layout=layout, margin=margin, class_name=item.get("class"), note=item.get("note", ""),
                               numbers=item.get("numbers")))
    spots = [*(existing_manual or []), *spots]
    data = {"project": str(project), "cloud": str(cloud.path), "class_set": table.class_set,
            "created_at": datetime.now(timezone.utc).isoformat(), "spots": spots}
    save_spots(out, data)
    log(f"seed: {len(spots)} spots -> {out}")
    return data
