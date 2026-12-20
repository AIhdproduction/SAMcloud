# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photo evidence: an object, an opening or a wall position confirmed by several camera views (second evidence path).

Where the classified point cloud is thin (:mod:`samcloud.assistant.cloud_quality`), the point evidence of
:mod:`samcloud.assistant.evidence` fails exactly where a fix is needed (a dining table and its chairs that are only a
few points, a wall that is half missing).  The photos usually show these objects clearly.  This module turns the SAM3
class masks of the oriented photos into metric evidence:

* :func:`measure_object` (furniture, doors, windows, passages): a visual hull.  The search box (plan metres) is filled
  with voxels; a voxel stays when at least :data:`MIN_VIEWS` views see it and (almost) every view that sees it shows the
  object's class there (and, where a depth map is valid, does not look *through* it).  The largest connected part is
  the object.  It counts as evidence only when at least :data:`MIN_VIEWS` views are *consistent*: the hull explains
  at least :data:`MIN_COVERAGE` of the object pixels the view shows inside the box.  Result: position, oriented size,
  height range (plan metres / metres above the floor).
* :func:`wall_offset_evidence` (walls): the multi-view consensus of the photo edges (else the depth) the realism
  measurement already has for every wall (:mod:`samcloud.assistant.visual.realism`, the same rows as the bounded
  photo fit of :mod:`samcloud.bim.photo_fit`): the signed shift of the wall along its normal.

Every measurement is registered (:func:`register`) and gets an id; the edit operations (``fit_furniture_from_photos``,
``refit_wall_from_photos``, ``add_opening`` with ``evidence_id``) look the measurement up by that id,
never take numbers from the model, and store it with the op so a replay needs no photos.  Applied edits carry
``evidence: photo``.

Sources (:class:`PhotoSource`): the realism state of the running review (its cached working rasters: SAM labels and
depth per view, the camera mapping; no GPU, no new masks) or a source registered with :func:`register_source` (tests,
other callers).  Only masks and cameras are read here: no photo pixels leave this module, so the privacy blur of every
image sent to a model is unaffected.
"""

from __future__ import annotations

import copy
import itertools
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

MIN_VIEWS = 2  # an object / opening / wall position must be seen consistently in at least this many views
VOXEL_M = 0.03
MAX_VOXELS = 250_000
HIT_SHARE = 0.75  # share of the views that see a voxel which must show the object there
MIN_MASK_PX = 12  # object pixels a view needs inside the box projection to count as a detection
MASK_DILATE_PX = 1
MIN_COVERAGE = 0.5  # share of those pixels the hull must explain for a consistent view
DEPTH_REL_TOL = 0.06  # a valid depth this much behind a voxel means: the camera sees through it (free space)
MIN_HEIGHT_M = 0.12  # same as the point evidence (evidence.EVIDENCE_MIN_HEIGHT_SPREAD_M)
MIN_VOXELS = 8
MAX_VIEWS = 16
MAX_FIT_VIEWS = 8  # views of the box fit (the largest object masks)
STANDING_MAX_BOTTOM_M = 0.15  # a standing object whose hull ends below this stands on the floor
MAX_WALL_SHIFT_M = 0.30  # photo wall refit: larger offsets are rejected, not clamped
MIN_WALL_SHIFT_M = 0.01
DEFAULT_STOREY_M = 2.6
SAMPLE_POINTS = 1500  # hull points kept for the furniture reconstruction
REGISTRY_SIZE = 256
NEAR = 1e-3

# SAM3 indoor classes (config/classes.json order, the same codes as the label rasters and the classified cloud)
CLASS_WALL = 2
CLASS_DOOR = 5
CLASS_WINDOW = 6
OPENING_CLASSES: dict[str, tuple[int, ...]] = {"door": (CLASS_DOOR,), "window": (CLASS_WINDOW,),
                                               "passage": (CLASS_DOOR,)}


# --------------------------------------------------------------------------------------------------------- views
@dataclass
class PhotoView:
    """One oriented photo at the resolution of its label raster (COLMAP convention: world -> camera ``R @ X + t``)."""

    name: str
    rotation: np.ndarray
    translation: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    labels: np.ndarray  # (height, width) int, -1 = no label map, 0 = no class
    depth: np.ndarray | None = None  # (height, width) camera units, 0 = invalid

    @classmethod
    def from_camera(cls, camera: Any, labels: np.ndarray, depth: np.ndarray | None = None,
                    name: str | None = None) -> "PhotoView":
        """A view from a full-size camera (``rotation`` / ``translation`` or ``R`` / ``t``) and its label raster."""
        labels = np.asarray(labels)
        height, width = labels.shape[:2]
        rotation = getattr(camera, "rotation", None)
        rotation = getattr(camera, "R") if rotation is None else rotation
        translation = getattr(camera, "translation", None)
        translation = getattr(camera, "t") if translation is None else translation
        sx, sy = width / float(camera.width), height / float(camera.height)
        if depth is not None:
            depth = np.asarray(depth, dtype=np.float32)
            if depth.shape[:2] != labels.shape[:2] or not np.any(depth > 0):
                depth = None
        return cls(str(name if name is not None else getattr(camera, "name", "")),
                   np.asarray(rotation, dtype=np.float64).reshape(3, 3), np.asarray(translation, dtype=np.float64).reshape(3),
                   float(camera.fx) * sx, float(camera.fy) * sy, float(camera.cx) * sx, float(camera.cy) * sy,
                   int(width), int(height), labels, depth)

    @property
    def center(self) -> np.ndarray:
        return -self.rotation.T @ self.translation

    def project(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cam = np.asarray(world, dtype=np.float64) @ self.rotation.T + self.translation
        z = cam[:, 2]
        safe = np.where(z > NEAR, z, np.inf)
        return self.fx * cam[:, 0] / safe + self.cx, self.fy * cam[:, 1] / safe + self.cy, z


@dataclass
class PhotoSource:
    """Views plus the mapping plan metres (x, y, z above the storey floor) -> camera world.

    ``wall_offsets`` (optional, ``{wall_id: {"move_m": [dx, dy], "views": n, "source": "edges"}}``) answers
    :func:`wall_offset_evidence` without a realism state; ``holder`` is the realism state the source came from."""

    views: list[PhotoView]
    to_camera: Callable[[np.ndarray], np.ndarray]
    kind: str = "indoor"
    holder: Any = None
    wall_offsets: dict[str, dict[str, Any]] = field(default_factory=dict)

    def candidate_views(self, corners_m: np.ndarray, limit: int = MAX_VIEWS) -> list[PhotoView]:
        """Views that see the box (centre in front, a part of it in the frame), largest projection first."""
        world = np.asarray(self.to_camera(np.asarray(corners_m, dtype=float)), dtype=float)
        scored = []
        for view in self.views:
            u, v, z = view.project(world)
            front = z > NEAR
            if not front.any():
                continue
            uu, vv = u[front], v[front]
            x0, x1 = max(0.0, float(uu.min())), min(float(view.width), float(uu.max()))
            y0, y1 = max(0.0, float(vv.min())), min(float(view.height), float(vv.max()))
            if x1 <= x0 or y1 <= y0:
                continue
            scored.append(((x1 - x0) * (y1 - y0), view.name, view))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[: max(1, int(limit))]]


# -------------------------------------------------------------------------------------------------------- registry
_LOCK = threading.Lock()
_REGISTRY: dict[str, dict[str, Any]] = {}
_COUNTER = itertools.count(1)
_SOURCES: dict[tuple[str, str], PhotoSource] = {}


def register(evidence: dict[str, Any]) -> str:
    """Store a measurement and return its id (``PE<n>``); the oldest entries are dropped beyond :data:`REGISTRY_SIZE`."""
    with _LOCK:
        identifier = f"PE{next(_COUNTER)}"
        stored = copy.deepcopy(evidence)
        stored["id"] = identifier
        _REGISTRY[identifier] = stored
        while len(_REGISTRY) > REGISTRY_SIZE:
            _REGISTRY.pop(next(iter(_REGISTRY)))
    return identifier


def lookup(identifier: Any) -> dict[str, Any] | None:
    """A copy of a registered measurement, None for an unknown id."""
    with _LOCK:
        found = _REGISTRY.get(str(identifier or "").strip())
        return None if found is None else copy.deepcopy(found)


def clear() -> None:
    with _LOCK:
        _REGISTRY.clear()
        _SOURCES.clear()


def _source_key(project: Any, level_id: Any) -> tuple[str, str]:
    try:
        resolved = str(Path(project).resolve()).lower()
    except (OSError, TypeError):
        resolved = str(project)
    return resolved, str(level_id or "")


def register_source(project: Any, level_id: Any, source: PhotoSource | None) -> None:
    """Use ``source`` for a project level (None removes it); takes precedence over the review's realism state."""
    with _LOCK:
        if source is None:
            _SOURCES.pop(_source_key(project, level_id), None)
        else:
            _SOURCES[_source_key(project, level_id)] = source


def source_from_holder(holder: Any, plan: Any) -> PhotoSource | None:
    """The photo source of a realism state (its cached SAM label and depth rasters, its camera mapping)."""
    state = getattr(holder, "state", None)
    model = getattr(holder, "model", None)
    if state is None or model is None or not getattr(state, "views", None):
        return None
    transform = model.transform
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    floor = float(getattr(plan, "floor_z", 0.0) or 0.0)

    def to_camera(points_m: np.ndarray) -> np.ndarray:
        points = np.asarray(points_m, dtype=float).reshape(-1, 3)
        local = np.column_stack((points[:, 0] * upm, points[:, 1] * upm, floor + points[:, 2] * upm))
        return np.asarray(transform(local), dtype=float)

    views = []
    for view in state.views:
        labels = getattr(view, "blabels", None)
        if labels is None or not np.any(np.asarray(labels) >= 0):
            continue
        views.append(PhotoView.from_camera(view.cam, labels, getattr(view, "bdepth", None), name=view.name))
    if not views:
        return None
    return PhotoSource(views, to_camera, kind=str(getattr(holder, "kind", "indoor")), holder=holder)


def source_for(project: Any, level_id: Any, plan: Any, kind: str = "indoor") -> PhotoSource | None:
    """A registered source, else the realism state of the running review (never built here: no GPU, no new work)."""
    with _LOCK:
        source = _SOURCES.get(_source_key(project, level_id))
    if source is not None:
        return source
    try:
        from samcloud.assistant.review_visual import holder_of

        holder = holder_of(project, str(level_id or ""), kind)
    except Exception:  # noqa: BLE001 - no realism state: no photo evidence
        holder = None
    return None if holder is None else source_from_holder(holder, plan)


# ---------------------------------------------------------------------------------------------------- the hull
def _box(box: dict[str, Any], storey_m: float) -> tuple[float, float, float, float, float, float]:
    from samcloud.assistant.pointcloud import parse_box

    x0, x1, y0, y1, z0, z1 = parse_box(box)
    if z0 is None:
        z0, z1 = 0.0, float(storey_m)
    return x0, x1, y0, y1, max(-0.05, float(z0)), float(z1)


def _grid(bounds: tuple[float, ...], voxel_m: float) -> tuple[np.ndarray, tuple[int, int, int], float]:
    x0, x1, y0, y1, z0, z1 = bounds
    size = float(voxel_m)
    while True:
        shape = tuple(max(1, int(math.ceil((hi - lo) / size))) for lo, hi in ((x0, x1), (y0, y1), (z0, z1)))
        if shape[0] * shape[1] * shape[2] <= MAX_VOXELS:
            break
        size *= 1.25
    axes = [lo + (np.arange(count) + 0.5) * size for (lo, _hi), count in zip(((x0, x1), (y0, y1), (z0, z1)), shape)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    return np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())), shape, size  # type: ignore[return-value]


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, iterations=int(radius))


def _splat(view: PhotoView, u: np.ndarray, v: np.ndarray, radius: int) -> np.ndarray:
    raster = np.zeros((view.height, view.width), dtype=bool)
    if len(u):
        raster[np.clip(v.astype(np.int64), 0, view.height - 1), np.clip(u.astype(np.int64), 0, view.width - 1)] = True
    return _dilate(raster, radius)


def _largest_component(keep: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    if not keep.any():
        return keep
    from scipy.ndimage import label

    labelled, count = label(keep.reshape(shape), structure=np.ones((3, 3, 3), dtype=bool))
    if count <= 1:
        return keep
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    return (labelled == int(np.argmax(sizes))).ravel()


def _rectangle(xy: np.ndarray, pad: float) -> tuple[list[list[float]], list[float], float, list[float]]:
    """(corners, [long, short], angle of the long side in degrees, centre) of the oriented box of ``xy``."""
    centre = xy.mean(axis=0)
    centred = xy - centre
    if len(xy) >= 3:
        _values, vectors = np.linalg.eigh(centred.T @ centred / len(xy))
        axis = vectors[:, -1]
    else:
        axis = np.asarray((1.0, 0.0))
    angle = math.atan2(float(axis[1]), float(axis[0]))
    snapped = round(angle / (math.pi / 2.0)) * (math.pi / 2.0)  # a grid-aligned hull keeps its axes
    if abs(angle - snapped) < math.radians(4.0):
        angle = snapped
    axis = np.asarray((math.cos(angle), math.sin(angle)))
    across = np.asarray((-axis[1], axis[0]))
    s, t = centred @ axis, centred @ across
    s0, s1 = float(s.min()) - pad, float(s.max()) + pad
    t0, t1 = float(t.min()) - pad, float(t.max()) + pad
    if (s1 - s0) < (t1 - t0):  # name the long side first
        axis, across = across, -axis
        s0, s1, t0, t1 = t0, t1, -s1, -s0
        angle = math.atan2(float(axis[1]), float(axis[0]))
    mid = centre + axis * (s0 + s1) / 2.0 + across * (t0 + t1) / 2.0
    corners = [centre + axis * a + across * b for a, b in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))]
    return ([[float(c[0]), float(c[1])] for c in corners], [s1 - s0, t1 - t0], math.degrees(angle) % 180.0,
            [float(mid[0]), float(mid[1])])


def _hull_box(points: np.ndarray, size: float, standing: bool) -> tuple[list[list[float]], list[float], float,
                                                                         list[float], float, float]:
    """Footprint, size, angle, centre, bottom and top of a visual hull (plan metres).

    A hull from few views is larger than the object: wedges reach in front of it at mid height and behind it at the top
    of the silhouettes.  A standing object therefore takes its footprint from the floor slice of the hull (the wedges
    do not reach the floor where another view looks across) and its top from the median column top inside that
    footprint; anything else (hanging units, openings) uses the hull trimmed by 5 % on each side."""
    lowest = float(points[:, 2].min())
    bottom = max(0.0, lowest - size / 2.0)
    floor_slice = points[points[:, 2] <= lowest + max(2.0 * size, 0.12)] if standing else points
    if standing and bottom <= STANDING_MAX_BOTTOM_M and len(floor_slice) >= 4:
        corners, dims, angle, centre = _rectangle(floor_slice[:, :2], size / 2.0)
        bottom = 0.0
    else:
        xy = points[:, :2]
        if len(xy) >= 40:
            lo, hi = np.percentile(xy, 5, axis=0), np.percentile(xy, 95, axis=0)
            inner = xy[np.all((xy >= lo) & (xy <= hi), axis=1)]
            xy = inner if len(inner) >= 4 else xy
        corners, dims, angle, centre = _rectangle(xy, size / 2.0)
    # column tops inside the footprint (the wedges above a corner do not move the median)
    from shapely import contains_xy
    from shapely.geometry import Polygon

    footprint = Polygon(corners).buffer(size * 0.51)
    inside = points[contains_xy(footprint, points[:, 0], points[:, 1])] if footprint.area > 0 else points
    inside = inside if len(inside) else points
    columns: dict[tuple[int, int], float] = {}
    for x, y, z in inside:
        key = (int(math.floor(x / size)), int(math.floor(y / size)))
        columns[key] = max(columns.get(key, -1e9), float(z))
    top = float(np.median(list(columns.values()))) + size / 2.0
    return corners, dims, angle, centre, bottom, max(top, bottom + size)


def _box_corners(centre: Iterable[float], dims: Iterable[float], angle_deg: float, bottom: float, top: float
                 ) -> tuple[list[list[float]], np.ndarray]:
    cx, cy = (float(v) for v in centre)
    length, width = (float(v) for v in dims)
    angle = math.radians(float(angle_deg))
    axis = np.asarray((math.cos(angle), math.sin(angle)))
    across = np.asarray((-axis[1], axis[0]))
    ring = [np.asarray((cx, cy)) + axis * a + across * b
            for a, b in ((-length / 2, -width / 2), (length / 2, -width / 2), (length / 2, width / 2), (-length / 2, width / 2))]
    solid = np.asarray([[x, y, z] for z in (bottom, top) for x, y in ring], dtype=float)
    return [[float(x), float(y)] for x, y in ring], solid


def _fit_box(fit_views: list[tuple[PhotoView, np.ndarray]], to_camera: Callable[[np.ndarray], np.ndarray],
             centre: list[float], dims: list[float], angle: float, bottom: float, top: float, *, standing: bool,
             iterations: int = 40) -> tuple[list[list[float]], list[float], float, list[float], float, float, float] | None:
    """Coordinate search of an oriented box (centre, size, angle, height; bottom fixed on the floor when standing) that
    maximises the mean IoU of its drawn silhouette with the object masks of the consistent views.  None without cv2."""
    try:
        import cv2
    except ImportError:  # pragma: no cover - cv2 is a SAMcloud dependency
        return None

    def score(params: np.ndarray) -> float:
        cx, cy, length, width, ang, low, high = (float(v) for v in params)
        if length < 0.05 or width < 0.05 or high - low < 0.05:
            return -1.0
        _ring, solid = _box_corners((cx, cy), (length, width), ang, low, high)
        world = np.asarray(to_camera(solid), dtype=float)
        total = 0.0
        for view, mask in fit_views:
            u, v, z = view.project(world)
            if np.any(z <= NEAR):
                return -1.0
            drawn = np.zeros(mask.shape, dtype=np.uint8)
            hull = cv2.convexHull(np.column_stack((u, v)).astype(np.float32))
            cv2.fillConvexPoly(drawn, np.round(hull).astype(np.int32), 1)
            drawn_mask = drawn.astype(bool)
            union = int((drawn_mask | mask).sum())
            total += float((drawn_mask & mask).sum()) / float(union) if union else 0.0
        return total / len(fit_views)

    free = [0, 1, 2, 3, 4, 6] if standing and bottom <= 0.0 else [0, 1, 2, 3, 4, 5, 6]

    def search(params: np.ndarray) -> tuple[np.ndarray, float]:
        best = score(params)
        steps = np.asarray([0.15, 0.15, 0.20, 0.20, 12.0, 0.08, 0.08])
        for _ in range(iterations):
            improved = False
            for index in free:
                for sign in (1.0, -1.0):
                    trial = params.copy()
                    trial[index] += sign * steps[index]
                    value = score(trial)
                    if value > best + 1e-6:
                        params, best, improved = trial, value, True
            if not improved:
                steps *= 0.5
                if steps[0] < 0.005:
                    break
        return params, best

    start = np.asarray([centre[0], centre[1], dims[0], dims[1], angle, bottom, top], dtype=float)
    shrunk = start.copy()
    shrunk[2:4] *= 0.7  # a hull from few views is too large: a second start from a smaller box
    params, best = max((search(candidate) for candidate in (start, shrunk)), key=lambda item: item[1])
    if best <= 0:
        return None
    cx, cy, length, width, ang, low, high = (float(v) for v in params)
    if width > length:
        length, width, ang = width, length, ang + 90.0
    ring, _solid = _box_corners((cx, cy), (length, width), ang, low, high)
    return ring, [length, width], ang % 180.0, [cx, cy], max(0.0, low), high, best


def _r(value: float, digits: int = 3) -> float:
    return float(round(float(value), digits))


def measure_object(source: PhotoSource | None, box: dict[str, Any], classes: Iterable[int], *, kind: str = "",
                   storey_m: float = DEFAULT_STOREY_M, voxel_m: float = VOXEL_M, use_depth: bool = True,
                   standing: bool = True, min_views: int = MIN_VIEWS, refine: bool = True) -> dict[str, Any]:
    """The visual hull of the ``classes`` pixels inside ``box`` (plan metres, z above the floor; default 0..storey).

    Returns a JSON-safe dict: ``ok``, ``reason``, ``views`` (consistent views), ``views_seen``, ``coverage`` per view,
    ``center_m``, ``size_m`` [long, short], ``angle_deg``, ``footprint_m``, ``z_m`` [bottom, top], ``height_m``,
    ``voxels``, ``voxel_m``, ``points_m`` (a sample of the hull for the shape reconstruction).  Never raises for an
    empty result."""
    codes = tuple(int(code) for code in classes)
    result: dict[str, Any] = {"ok": False, "kind": str(kind), "classes": list(codes), "box": copy.deepcopy(box),
                              "views": [], "views_seen": 0, "coverage": {}, "evidence": "photo"}
    if source is None or not source.views:
        result["reason"] = "no measured photos (photo realism / label rasters missing)"
        return result
    bounds = _box(box, storey_m)
    centres, shape, size = _grid(bounds, voxel_m)
    world = np.asarray(source.to_camera(centres), dtype=float)
    x0, x1, y0, y1, z0, z1 = bounds
    corners = np.asarray([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float)
    views = source.candidate_views(corners)
    seen = np.zeros(len(centres), dtype=np.int32)
    hits = np.zeros(len(centres), dtype=np.int32)
    projected: list[tuple[PhotoView, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for view in views:
        u, v, z = view.project(world)
        inside = (z > NEAR) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
        index = np.flatnonzero(inside)
        if not len(index):
            continue
        iu, iv = u[index].astype(np.int64), v[index].astype(np.int64)
        valid = view.labels[iv, iu] >= 0
        index, iu, iv = index[valid], iu[valid], iv[valid]
        if not len(index):
            continue
        # one pixel of tolerance: thin parts (legs, frames) and mask borders do not cut the hull apart
        hit = _dilate(np.isin(view.labels, codes), MASK_DILATE_PX)[iv, iu]
        if use_depth and view.depth is not None:
            measured = view.depth[iv, iu]
            hit &= ~((measured > 0) & (z[index] < measured * (1.0 - DEPTH_REL_TOL)))
        seen[index] += 1
        hits[index] += hit.astype(np.int32)
        projected.append((view, index, u[index], v[index], z[index]))
    result["views_seen"] = len(projected)
    if len(projected) < min_views:
        result["reason"] = f"only {len(projected)} photo(s) see the box (need {min_views})"
        return result
    needed = np.maximum(np.ceil(HIT_SHARE * seen), float(min_views))
    keep = (seen >= min_views) & (hits >= needed)
    keep = _largest_component(keep, shape)
    if int(keep.sum()) < MIN_VOXELS:
        result["reason"] = f"the views do not agree on an object of class {list(codes)} in the box"
        return result
    consistent: list[str] = []
    fit_views: list[tuple[PhotoView, np.ndarray]] = []
    for view, index, u, v, z in projected:
        median_z = float(np.median(z)) if len(z) else 1.0
        radius = max(1, int(math.ceil(view.fx * size / max(median_z, NEAR) / 2.0)))
        region = _splat(view, u, v, radius)
        mask = region & np.isin(view.labels, codes)
        pixels = int(mask.sum())
        kept = keep[index]
        hull = _splat(view, u[kept], v[kept], radius)
        share = float((mask & hull).sum()) / float(pixels) if pixels else 0.0
        result["coverage"][view.name] = _r(share, 3)
        if pixels >= MIN_MASK_PX and share >= MIN_COVERAGE:
            consistent.append(view.name)
            fit_views.append((view, mask))
    result["views"] = consistent
    points = centres[keep]
    corners_xy, dims, angle, centre, bottom, top = _hull_box(points, size, standing)
    if refine and len(fit_views) >= min_views:  # analysis by synthesis: the box that best redraws every mask
        fit_views = sorted(fit_views, key=lambda item: -int(item[1].sum()))[:MAX_FIT_VIEWS]
        fitted = _fit_box(fit_views, source.to_camera, centre, dims, angle, bottom, top, standing=standing)
        if fitted is not None:
            corners_xy, dims, angle, centre, bottom, top, score = fitted
            result["silhouette_iou"] = _r(score, 3)
    result.update(center_m=[_r(centre[0]), _r(centre[1])], size_m=[_r(dims[0]), _r(dims[1])], angle_deg=_r(angle, 1),
                  footprint_m=[[_r(x), _r(y)] for x, y in corners_xy], z_m=[_r(bottom), _r(top)],
                  height_m=_r(top - bottom), voxels=int(keep.sum()), voxel_m=_r(size, 4))
    sample = points if len(points) <= SAMPLE_POINTS else points[np.linspace(0, len(points) - 1, SAMPLE_POINTS).astype(int)]
    result["points_m"] = [[_r(x), _r(y), _r(z)] for x, y, z in sample]
    if len(consistent) < min_views:
        result["reason"] = (f"only {len(consistent)} consistent view(s) of {len(projected)} (need {min_views}: the hull "
                            f"must explain at least {MIN_COVERAGE:.0%} of the object pixels of a view)")
        return result
    if top - bottom < MIN_HEIGHT_M and str(kind) not in OPENING_CLASSES:
        result["reason"] = f"the object is only {top - bottom:.2f} m high (need {MIN_HEIGHT_M:.2f} m)"
        return result
    result["ok"] = True
    result["reason"] = (f"seen consistently in {len(consistent)} of {len(projected)} photos: "
                        f"{dims[0]:.2f} x {dims[1]:.2f} m, {bottom:.2f}-{top:.2f} m high")
    return result


def opening_box(plan: Any, wall: Any, *, center: list[float] | None = None, width_m: float | None = None,
                margin_m: float = 0.15) -> dict[str, Any]:
    """The search box of an opening in ``wall`` (plan metres): the wall band +- ``margin_m`` across, along the whole
    wall or around ``center`` (``width_m`` + 0.6 m each side)."""
    upm = float(plan.units_per_metre or 1.0)
    p0 = np.asarray(wall.centreline[0], dtype=float)[:2] / upm
    p1 = np.asarray(wall.centreline[-1], dtype=float)[:2] / upm
    length = float(np.linalg.norm(p1 - p0)) or 1.0
    u = (p1 - p0) / length
    n = np.asarray((-u[1], u[0]))
    s0, s1 = 0.0, length
    if center is not None:
        station = float((np.asarray(center[:2], dtype=float) - p0) @ u)
        reach = (float(width_m) / 2.0 if width_m else 0.6) + 0.6
        s0, s1 = max(0.0, station - reach), min(length, station + reach)
    half = float(wall.thickness_m) / 2.0 + margin_m
    corners = np.asarray([p0 + u * s + n * t for s in (s0, s1) for t in (-half, half)])
    return {"x": [_r(corners[:, 0].min()), _r(corners[:, 0].max())],
            "y": [_r(corners[:, 1].min()), _r(corners[:, 1].max())]}


def opening_along_wall(plan: Any, wall: Any, evidence: dict[str, Any]) -> dict[str, float] | None:
    """Station (centre, metres from the wall's start), width, sill and head of an opening measured by
    :func:`measure_object` in ``wall``'s band; None without a usable hull."""
    points = np.asarray(evidence.get("footprint_m") or [], dtype=float).reshape(-1, 2)
    if not len(points):
        points = np.asarray(evidence.get("points_m") or [], dtype=float).reshape(-1, 3)[:, :2]
    if not len(points):
        return None
    upm = float(plan.units_per_metre or 1.0)
    p0 = np.asarray(wall.centreline[0], dtype=float)[:2] / upm
    p1 = np.asarray(wall.centreline[-1], dtype=float)[:2] / upm
    length = float(np.linalg.norm(p1 - p0)) or 1.0
    u = (p1 - p0) / length
    stations = (points[:, :2] - p0) @ u
    low, high = float(stations.min()), float(stations.max())
    z = evidence.get("z_m") or [0.0, DEFAULT_STOREY_M]
    return {"position_m": _r((low + high) / 2.0), "width_m": _r(high - low), "sill_m": _r(max(0.0, float(z[0]))),
            "head_m": _r(float(z[1]))}


# ---------------------------------------------------------------------------------------------------------- walls
def _face_side_m(plan: Any, wall: Any) -> np.ndarray:
    from samcloud.assistant.edits import _face_a_side

    return np.asarray(_face_a_side(wall), dtype=float)


def wall_evidence(plan: Any, wall_id: str, move_m: Iterable[float], views: int, *, source: str = "edges",
                  informative: int | None = None) -> dict[str, Any]:
    """The photo evidence of a wall shift: ``move_m`` (plan metres, where the wall should go) projected on the wall
    normal (``offset_m``, positive = towards face_a, as ``move_wall``), ``ok`` with at least :data:`MIN_VIEWS` agreeing
    views and a shift in [:data:`MIN_WALL_SHIFT_M`, :data:`MAX_WALL_SHIFT_M`]."""
    from samcloud.assistant.edits import find_element

    result: dict[str, Any] = {"ok": False, "kind": "wall", "wall": str(wall_id), "evidence": "photo",
                              "source": str(source), "views": int(views or 0)}
    if informative is not None:
        result["views_seen"] = int(informative)
    found = find_element(plan, str(wall_id))
    if found is None or found[0] != "wall":
        result["reason"] = f"there is no wall {wall_id}"
        return result
    move = np.asarray(list(move_m)[:2], dtype=float)
    offset = float(move @ _face_side_m(plan, found[1]))
    result["offset_m"] = _r(offset)
    result["move_m"] = [_r(move[0]), _r(move[1])]
    if int(views or 0) < MIN_VIEWS:
        result["reason"] = f"only {int(views or 0)} photo(s) agree (need {MIN_VIEWS})"
    elif abs(offset) < MIN_WALL_SHIFT_M:
        result["reason"] = f"the photos confirm the wall (shift {offset:+.3f} m below {MIN_WALL_SHIFT_M:.2f} m)"
    elif abs(offset) > MAX_WALL_SHIFT_M:
        result["reason"] = (f"the photos ask for {offset:+.2f} m, more than the {MAX_WALL_SHIFT_M:.2f} m a photo refit "
                            "may move a wall (measure the points / overlays first)")
    else:
        result["ok"] = True
        result["reason"] = f"{int(views)} photos agree ({source}): move the wall {offset:+.3f} m along its normal"
    return result


def wall_offset_evidence(source: PhotoSource | None, plan: Any, wall_id: str) -> dict[str, Any]:
    """The photo evidence of one wall's position from the realism consensus (photo edges first, then depth)."""
    wall_id = str(wall_id)
    if source is not None and wall_id in source.wall_offsets:
        entry = source.wall_offsets[wall_id]
        return wall_evidence(plan, wall_id, entry.get("move_m") or [0.0, 0.0], int(entry.get("views") or 0),
                             source=str(entry.get("source") or "edges"), informative=entry.get("views_seen"))
    holder = None if source is None else source.holder
    result = getattr(getattr(holder, "state", None), "result", None)
    element = None if result is None else result.elements.get(wall_id)
    if element is None:
        return {"ok": False, "kind": "wall", "wall": wall_id, "evidence": "photo", "views": 0,
                "reason": "the photos do not measure this wall (no realism row)"}
    from samcloud.assistant.review_visual import correction

    for name, offset in (("edges", getattr(element, "edge_offset", None)), ("depth", getattr(element, "depth_offset", None))):
        if offset is None or not bool(getattr(offset, "consensus", False)):
            continue
        if int(getattr(offset, "agree_views", 0) or 0) < MIN_VIEWS:
            continue
        row = correction(holder, offset) or {}
        move = row.get("move_m")
        if not move:
            continue
        return wall_evidence(plan, wall_id, move, int(offset.agree_views), source=name,
                             informative=int(getattr(offset, "informative_views", 0) or 0))
    return wall_evidence(plan, wall_id, [0.0, 0.0], 0, source="none")


# ---------------------------------------------------------------------------------------------- window coverage
def window_coverage(plan: Any, cloud: Any) -> float:
    """Share of the window-class points of the cloud covered by the window openings of ``plan`` (2 cm reach), with
    :func:`samcloud.bim.photo_fit.window_point_coverage` (1.0 without window points)."""
    from types import SimpleNamespace

    from samcloud.bim.photo_fit import window_point_coverage

    if cloud is None:
        return 1.0
    upm = float(plan.units_per_metre or 1.0)
    selection = cloud.select(None, classes=(CLASS_WINDOW,))
    if not len(selection):
        return 1.0
    points = np.asarray(cloud.xyz)[selection, :2]
    openings = [SimpleNamespace(kind=str(o.kind).upper(), center=o.center, width=float(o.width_m) * upm,
                                wall_thickness=float(o.wall_thickness_m) * upm, axis_angle=float(o.axis_angle))
                for o in plan.openings]
    return float(window_point_coverage(openings, points, 0.02 * upm))


def compact(evidence: dict[str, Any], *, points: bool = False) -> dict[str, Any]:
    """The measurement without its hull sample (for the model and the stored op)."""
    return {key: copy.deepcopy(value) for key, value in evidence.items() if points or key != "points_m"}


__all__ = [
    "MIN_VIEWS", "OPENING_CLASSES", "PhotoSource", "PhotoView", "clear", "compact", "lookup", "measure_object",
    "opening_along_wall", "opening_box", "register", "register_source", "source_for", "source_from_holder",
    "wall_evidence", "wall_offset_evidence", "window_coverage",
]
