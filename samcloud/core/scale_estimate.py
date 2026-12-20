# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Scale estimate for unreferenced (LOCAL) projects without any metric evidence (no AprilTag, no georeference, no setting).

A photogrammetric cloud without a reference has an arbitrary unit.  The estimate combines independent hints, each giving
``units_per_metre`` (cloud units per metre, like ``settings.scale.units_per_metre``):

* ``camera height``: registered camera centres minus the local ground height below them, against a 360 camera on a pole,
  helmet or hand (prior 1.75 m, 1.6 .. 1.9 m);
* ``automobile length`` / ``automobile height``: the largest automobile instance (oriented extent of its points) against
  4.5 m / 1.5 m (outdoor);
* ``door height``: median of the door instances (indoor) against 2.05 m;
* ``storey height``: floor to ceiling (indoor) against 2.5 m (the heuristic of the indoor plan, weak).

The estimate is taken **only when at least two hints agree within +-15 %** and they out-number the hints that do not
(contradicting hints give "unknown", never a guess).  The result is written to ``reports/scale_estimate.json`` and read
by ``samcloud.core.metric_scale.metric_scale_decision`` as the last, weakest evidence (``source`` "estimated"): any real
evidence (AprilTag, GPS, DXF scale, project setting) wins.  The z axis must be up (gravity-levelled model).
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ESTIMATE_FILE = Path("reports") / "scale_estimate.json"
SOURCE_TEXT = "estimated (camera height + objects)"
AGREE = 0.15                         # hints within +-15 % of the cluster median agree
PRIORS = {                           # metres: (centre, low, high)
    "camera height": (1.75, 1.6, 1.9),
    "automobile length": (4.5, 3.6, 5.2),
    "automobile height": (1.5, 1.35, 1.8),
    "door height": (2.05, 1.95, 2.15),
    "storey height": (2.5, 2.3, 3.0),
}
_CAR_LABEL = re.compile(r"\b(auto|automobile|car|sedan|passenger car|hatchback|suv)\b", re.I)


@dataclass
class Hint:
    """One scale hint: ``units_per_metre`` from a measured size and the prior of that object."""

    name: str
    measured_units: float            # the size in cloud units
    units_per_metre: float           # measured / prior centre
    low: float                       # with the lowest / highest plausible real size
    high: float
    detail: str = ""
    used: bool = False


def _hint(name: str, measured: float, detail: str = "") -> Hint:
    centre, low, high = PRIORS[name]
    return Hint(name, float(measured), float(measured) / centre, float(measured) / high, float(measured) / low, detail)


def _source(hint: Hint) -> str:
    """Independence group: length and height of one automobile are one source, not two."""
    return hint.name.split()[0]


def combine(hints: list[Hint], tolerance: float = AGREE) -> dict[str, Any]:
    """Estimate from hints: the group of hints within ``tolerance`` of its median that holds >= 2 independent sources
    (camera, automobile, door, storey) and more of them than the sources that disagree."""
    usable = [h for h in hints if math.isfinite(h.units_per_metre) and h.units_per_metre > 0]
    values = [h.units_per_metre for h in usable]
    base: dict[str, Any] = {"hints": [asdict(h) for h in hints], "tolerance": tolerance}
    if len({_source(h) for h in usable}) < 2:
        return {**base, "status": "unknown", "reason": "fewer than two independent hints; two that agree are needed"}
    best: list[int] = []
    best_key: tuple | None = None
    for centre in values:
        group = [i for i, v in enumerate(values) if abs(v / centre - 1.0) <= tolerance]
        median = float(np.median([values[i] for i in group]))
        group = [i for i, v in enumerate(values) if abs(v / median - 1.0) <= tolerance]
        key = (len({_source(usable[i]) for i in group}), len(group), -float(np.ptp([values[i] for i in group])))
        if best_key is None or key > best_key:
            best, best_key = group, key
    inside = {_source(usable[i]) for i in best}
    outside = {_source(h) for i, h in enumerate(usable) if i not in best} - inside
    if len(inside) < 2:
        return {**base, "status": "unknown", "reason": "no two independent hints agree within +-%d %%" % round(tolerance * 100)}
    if len(outside) >= len(inside):
        return {**base, "status": "unknown", "reason": f"contradicting hints ({len(inside)} sources agree, {len(outside)} do not)"}
    used = [values[i] for i in best]
    value = float(np.median(used))
    for index, hint in enumerate(usable):
        hint.used = index in best
    base["hints"] = [asdict(h) for h in hints]
    # uncertainty: the spread of the agreeing hints, at least the prior range of a camera on a pole (+-9 %)
    spread = max(abs(v / value - 1.0) for v in used)
    return {**base, "status": "estimated", "units_per_metre": value, "relative_uncertainty": round(max(spread, 0.09), 3),
            "scale_source": SOURCE_TEXT, "used": [usable[i].name for i in best],
            "outliers": [h.name for h in usable if not h.used]}


# ---------------------------------------------------------------------------------------------
# hints from the data
# ---------------------------------------------------------------------------------------------

def camera_centres(project_dir) -> np.ndarray:
    """Registered camera centres (N, 3) of the final sparse model, cloud units (empty without a readable model)."""
    from samcloud.core.sparse_model import resolve_sparse_model

    model = resolve_sparse_model(Path(project_dir) / "products" / "sparse")
    if model is None:
        return np.zeros((0, 3))
    try:
        import pycolmap

        rec = pycolmap.Reconstruction(model)
        return np.array([np.asarray(rec.image(i).projection_center(), float) for i in rec.reg_image_ids()]).reshape(-1, 3)
    except Exception as error:  # noqa: BLE001 - no camera hint
        logger.warning("camera centres of %s unreadable: %s", model, error)
        return np.zeros((0, 3))


def camera_height_hint(xyz: np.ndarray, labels: np.ndarray, ground_ids, centres: np.ndarray, *, max_cameras: int = 300) -> Hint | None:
    """Height of the cameras above the ground below them (median over cameras), as a hint."""
    from scipy.spatial import cKDTree

    ground = np.flatnonzero(np.isin(labels, ground_ids))
    if len(ground) < 500 or len(centres) < 5:
        return None
    step = max(1, len(ground) // 300_000)
    g = xyz[ground[::step]].astype(np.float64)
    lo, hi = np.percentile(g[:, :2], 2, axis=0), np.percentile(g[:, :2], 98, axis=0)
    radius = 0.05 * float(np.hypot(*(hi - lo)))
    tree = cKDTree(g[:, :2])
    cams = centres[np.linspace(0, len(centres) - 1, min(len(centres), max_cameras)).astype(int)]
    heights = []
    for c in cams:
        near = tree.query_ball_point(c[:2], radius)
        if len(near) >= 30:
            heights.append(c[2] - float(np.median(g[near, 2])))
    heights = np.asarray([h for h in heights if h > 0])
    if len(heights) < 5:
        return None
    median = float(np.median(heights))
    if float(np.median(np.abs(heights - median))) > 0.25 * median:  # cameras at very different heights: no hint
        return None
    return _hint("camera height", median, f"{len(heights)} cameras, p10-p90 {np.percentile(heights, 10):.3g}-{np.percentile(heights, 90):.3g} units")


def _oriented_extent(points: np.ndarray) -> tuple[float, float, float]:
    """(length, width, height) of a point set: p1..p99 extent along its principal horizontal axes and in z."""
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(xy.T))
    along = xy @ vectors[:, ::-1]
    extent = np.percentile(along, 99, axis=0) - np.percentile(along, 1, axis=0)
    return float(extent[0]), float(extent[1]), float(np.percentile(points[:, 2], 99) - np.percentile(points[:, 2], 1))


def _instances(project_dir) -> list[dict]:
    path = Path(project_dir) / "products" / "classified" / "instances.json"
    try:
        return list(json.loads(path.read_text(encoding="utf-8")).get("instances", []))
    except (OSError, ValueError):
        return []


def object_hints(project_dir, vertex: np.ndarray, names: list[str], class_set: str) -> list[Hint]:
    """Hints from instances: the largest automobile (outdoor) or the doors (indoor); needs ``instance_id`` in the cloud."""
    out: list[Hint] = []
    if "instance_id" not in (vertex.dtype.names or ()):
        return vehicle_cluster_hints(np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float32),
                                     np.asarray(vertex["scalar_class"]), names) if class_set == "outdoor" else out
    instances = _instances(project_dir)
    ids = np.asarray(vertex["instance_id"])
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float64)
    if class_set == "outdoor":
        cars = [i for i in instances if i.get("class_name") == "vehicle" and _CAR_LABEL.search(str(i.get("label", "")))
                and int(i.get("point_count", 0)) >= 3000]
        if cars:
            car = max(cars, key=lambda i: int(i["point_count"]))
            points = xyz[ids == int(car["id"])]
            if len(points) >= 1000:
                length, width, height = _oriented_extent(points)
                out.append(_hint("automobile length", length, f"instance {car['id']} ({len(points)} points), width {width:.3g}"))
                out.append(_hint("automobile height", height, f"instance {car['id']}"))
        if not out:  # no (usable) automobile instance: the vehicle class points
            out = vehicle_cluster_hints(xyz.astype(np.float32), np.asarray(vertex["scalar_class"]), names)
    else:
        doors = sorted((i for i in instances if i.get("class_name") == "door" and int(i.get("point_count", 0)) >= 1000),
                       key=lambda i: -int(i["point_count"]))[:10]
        heights = []
        for door in doors:
            points = xyz[ids == int(door["id"])]
            if len(points) >= 500:
                heights.append(_oriented_extent(points)[2])
        if len(heights) >= 2:
            out.append(_hint("door height", float(np.median(heights)), f"{len(heights)} doors"))
    return out


def vehicle_cluster_hints(xyz: np.ndarray, labels: np.ndarray, names: list[str]) -> list[Hint]:
    """Automobile hints from the vehicle-class points when there are no instances: the largest connected vehicle cluster
    (2-D occupancy raster of an extent / 400 cell, 8 neighbours), oriented length and height, at least 3000 points."""
    from scipy import ndimage

    if "vehicle" not in names:
        return []
    idx = np.flatnonzero(labels == names.index("vehicle"))
    if len(idx) < 3000:
        return []
    all_xy = xyz[:, :2]
    lo, hi = np.percentile(all_xy, 2, axis=0), np.percentile(all_xy, 98, axis=0)
    cell = float(np.hypot(*(hi - lo))) / 400.0
    pts = xyz[idx].astype(np.float64)
    ij = np.floor((pts[:, :2] - pts[:, :2].min(axis=0)) / cell).astype(np.int64)
    raster = np.zeros(tuple(ij.max(axis=0) + 3), bool)
    raster[ij[:, 0] + 1, ij[:, 1] + 1] = True
    regions, _ = ndimage.label(raster, structure=np.ones((3, 3), bool))
    owner = regions[ij[:, 0] + 1, ij[:, 1] + 1]
    biggest = np.argmax(np.bincount(owner))
    cluster = pts[owner == biggest]
    if len(cluster) < 3000:
        return []
    length, width, height = _oriented_extent(cluster)
    return [_hint("automobile length", length, f"largest vehicle cluster ({len(cluster)} points), width {width:.3g}"),
            _hint("automobile height", height, "largest vehicle cluster")]


def storey_hint(xyz: np.ndarray, labels: np.ndarray, names: list[str]) -> Hint | None:
    """Indoor: median ceiling height above the median floor (the weak storey-height heuristic)."""
    ids = {n: i for i, n in enumerate(names)}
    if "floor" not in ids or "ceiling" not in ids:
        return None
    floor, ceiling = labels == ids["floor"], labels == ids["ceiling"]
    if floor.sum() < 500 or ceiling.sum() < 500:
        return None
    gap = float(np.median(xyz[ceiling, 2]) - np.median(xyz[floor, 2]))
    return _hint("storey height", gap) if gap > 0 else None


# ---------------------------------------------------------------------------------------------
# entry points
# ---------------------------------------------------------------------------------------------

def _class_set(project_dir) -> str:
    try:
        import yaml

        data = yaml.safe_load((Path(project_dir) / "project.samcloud.yml").read_text(encoding="utf-8")) or {}
        return str(((data.get("settings") or {}).get("classification") or {}).get("class_set") or "outdoor")
    except Exception:  # noqa: BLE001
        return "outdoor"


def estimate_scale(project_dir, *, class_set: str | None = None, classified=None) -> dict[str, Any]:
    """Run the hints on the project's classified cloud and combine them (see the module docstring)."""
    from samcloud.engine.class_refine.stage import class_names
    from samcloud.engine.profiles.cloud_io import read_cloud

    project = Path(project_dir)
    class_set = class_set or _class_set(project)
    if not (project / "reports" / "gravity_alignment.json").is_file():
        return {"status": "unavailable", "reason": "the model is not levelled to gravity (reports/gravity_alignment.json): heights are unreliable",
                "hints": []}
    ply = Path(classified) if classified else project / "products" / "classified" / "classified.ply"
    if not ply.is_file():
        return {"status": "unavailable", "reason": f"no classified cloud ({ply.name})", "hints": []}
    names = class_names(class_set, project / "config" / "classes.json" if (project / "config" / "classes.json").is_file() else None)
    vertex = read_cloud(ply)
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float32)
    labels = np.asarray(vertex["scalar_class"])
    ground = [i for i, n in enumerate(names) if n in (("ground", "road", "sidewalk") if class_set == "outdoor" else ("floor",))]
    hints: list[Hint] = []
    camera = camera_height_hint(xyz, labels, ground, camera_centres(project))
    if camera is not None:
        hints.append(camera)
    hints += object_hints(project, vertex, names, class_set)
    if class_set == "indoor":
        storey = storey_hint(xyz, labels, names)
        if storey is not None:
            hints.append(storey)
    return {**combine(hints), "class_set": class_set}


def _signature(project: Path) -> dict[str, Any]:
    sig = {}
    for key, path in (("model", project / "products" / "sparse" / "final_model.txt"),
                      ("instances", project / "products" / "classified" / "instances.json"),
                      ("gravity", project / "reports" / "gravity_alignment.json")):
        try:
            stat = path.stat()
            sig[key] = [stat.st_size, stat.st_mtime_ns]
        except OSError:
            sig[key] = None
    return sig


def load_estimate(project_dir) -> dict[str, Any] | None:
    """The cached estimate when it is still valid for the project files, else ``None``."""
    project = Path(project_dir)
    try:
        data = json.loads((project / ESTIMATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("signature") == _signature(project) else None


def ensure_estimate(project_dir, *, force: bool = False, classified=None) -> dict[str, Any] | None:
    """Cached estimate or a fresh one (written to ``reports/scale_estimate.json``); never raises.

    Only for unreferenced projects without metric evidence; with real evidence nothing is estimated (returns ``None``)."""
    from samcloud.core.metric_scale import metric_scale_decision

    project = Path(project_dir)
    if _class_set(project) == "indoor":  # indoor plans keep the storey-height heuristic: no estimate is produced for them
        return None
    if not force:
        cached = load_estimate(project)
        if cached is not None:
            return cached
    try:
        if (project / "products" / "georeference.json").is_file() or (project / "products" / "gps_ref.txt").is_file():
            return None
        if metric_scale_decision(project, use_evidence=True, with_estimate=False).known_scale:
            return None
        result = estimate_scale(project, classified=classified)
        if result.get("status") == "unavailable":  # inputs missing for now: nothing is cached
            return result
        result["signature"] = _signature(project)
        (project / ESTIMATE_FILE).parent.mkdir(parents=True, exist_ok=True)
        (project / ESTIMATE_FILE).write_text(json.dumps(result, indent=1), encoding="utf-8")
        return result
    except Exception as error:  # noqa: BLE001 - an unreadable project stays "unknown"
        logger.warning("scale estimate of %s failed: %s", project, error)
        return None
