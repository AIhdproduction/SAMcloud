# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Depth evidence of the AI review: the model surfaces measured against metric depth maps of the photos.

The point cloud is photogrammetry only: where it is thin (white walls, dark furniture, glass) the point checks fail
exactly where a fix is needed.  The photos have more: every oriented photo of an indoor project has a dense
monocular depth map aligned to the COLMAP reconstruction (``processing_cache/dense/depth_prior/<view>.npy``, written
by :mod:`samcloud.colmap.depth_prior`; a view whose robust fit ``colmap ~= scale * prior + shift`` failed has no file),
and every dense project has COLMAP's own geometric depth maps (``stereo/depth_maps/<view>.geometric.bin``, sparse but
metric by construction; the only depth of a drone project).

This module turns them into one number per element and view ("depth evidence"):

* :func:`DepthSource.measure_triangles`: surface samples of a model element (its triangles; furniture boxes, walls,
  openings, roofs and facades, composed custom elements) are projected into the views that see them; per pixel the
  measured depth is compared with the model depth.  Robust: the median signed distance, the share of pixels within
  ``abs_tol + rel_tol * depth``, pixels where something stands in front (occluded) are left out, pixels where the
  camera sees *through* the surface count against it.  Indoor openings are holes: there the camera must see past the
  wall plane.  A view counts with at least :data:`MIN_VIEW_PIXELS` measured pixels; a measurement needs
  :data:`MIN_VIEWS` views.
* :func:`compare`: before / after of one element (``better`` | ``worse`` | ``same`` | ``unmeasured``) with the number
  of views that agree on the direction (``>= 2`` consistent views like the photo evidence).
* :func:`refine_box`: the position / height of a photo furniture box refined on the depth maps (bounded search).
* :class:`DepthJudge`: the measurement the score guard, the photo phase and the system check of declared photo edits
  use (the same for every provider: the system measures, no image goes to a model).

Sources: :func:`source_for` (a registered source for tests / other callers, else built from the realism state of the
running review: its views and camera mapping, never built here).  Preference: aligned depth priors when
``depth_prior.json`` is complete and its median fit error is at most ``max_fit_error`` (code default 0.06 as
:mod:`samcloud.colmap.depth_prior`); else COLMAP's geometric depth maps; else ``depth: unavailable (<reason>)`` and every
caller keeps the image check only.  With priors (indoor, and outdoor since the depth model runs there too) COLMAP's
depth maps are measured next to them as ``companion``: every row carries ``sources`` (score / views / offset per depth
source) and ``agreement`` (``agree`` | ``disagree`` | ``single``); before / after comparisons fall back to the COLMAP
rows when only those measure the surface (:func:`same_source`).  Only depth values and cameras are read: no photo pixel leaves this module, so the
privacy blur of every image sent to a model is unaffected.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

LOGGER = logging.getLogger(__name__)

ABS_TOL_M = 0.05  # a model pixel agrees with the depth map within abs + rel * depth (as the realism depth score)
REL_TOL = 0.02
WINDOW_M = 0.60  # |measured - model| beyond this: another surface (in front = occluded, behind = seen through)
MIN_VIEW_PIXELS = 20
MIN_VIEWS = 2
MAX_VIEWS = 8
MAX_SAMPLES = 900
MIN_SAMPLES = 120
SAMPLES_PER_M2 = 400.0
OCCLUSION_BLOCK_PX = 3  # self-occlusion of an element: only the nearest samples of each pixel block count
MAX_FIT_ERROR = 0.06  # depth_prior.json median_fit_error above this: the priors are not trusted
MIN_GAIN = 0.05  # depth score (0..1) an element must gain to count as better
MAX_DROP = 0.05  # depth score an element may lose before it counts as worse
VIEW_DELTA = 0.02  # a view agrees on the direction when its score moved by more than this
ADDED_MIN = 0.6  # a NEW element is confirmed by the depth maps with at least this score ...
ADDED_BAD = 0.35  # ... and contradicted below this
REFINE_MAX_SHIFT_M = 0.30
REFINE_STEP_M = 0.05
REFINE_TOP_M = 0.15
REFINE_MIN_GAIN = 0.05
CACHE_MAPS = 48
NEAR = 1e-3
SOURCE_PRIOR = "depth_prior"
SOURCE_STEREO = "colmap_stereo"
SOURCE_REGISTERED = "registered"
AGREE_SCORE_DELTA = 0.2  # depth prior and COLMAP agree when their scores differ by at most this (and offsets match)


# ------------------------------------------------------------------------------------------------------------ views
@dataclass
class DepthView:
    """One oriented photo (full-size COLMAP camera, world -> camera ``R @ X + t``) and its depth map (camera units,
    0 = invalid, any resolution: the projection is scaled to the map)."""

    name: str
    rotation: np.ndarray
    translation: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    depth: np.ndarray | None = None
    reader: Callable[[], np.ndarray | None] | None = None

    @classmethod
    def from_camera(cls, camera: Any, *, depth: np.ndarray | None = None,
                    reader: Callable[[], np.ndarray | None] | None = None, name: str | None = None) -> "DepthView":
        rotation = getattr(camera, "R", None)
        rotation = getattr(camera, "rotation") if rotation is None else rotation
        translation = getattr(camera, "t", None)
        translation = getattr(camera, "translation") if translation is None else translation
        return cls(str(name if name is not None else getattr(camera, "name", "")),
                   np.asarray(rotation, dtype=np.float64).reshape(3, 3),
                   np.asarray(translation, dtype=np.float64).reshape(3), float(camera.fx), float(camera.fy),
                   float(camera.cx), float(camera.cy), int(camera.width), int(camera.height), depth, reader)

    def project(self, world: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(u, v, z) of world points in the pixel grid of a depth map of ``shape`` (rows, cols)."""
        cam = np.asarray(world, dtype=np.float64) @ self.rotation.T + self.translation
        z = cam[:, 2]
        safe = np.where(z > NEAR, z, np.inf)
        sx, sy = shape[1] / float(self.width), shape[0] / float(self.height)
        return (self.fx * cam[:, 0] / safe + self.cx) * sx, (self.fy * cam[:, 1] / safe + self.cy) * sy, z


def unavailable(reason: str, **extra: Any) -> dict[str, Any]:
    """The status of a project without usable depth maps (the report line ``depth: unavailable (<reason>)``)."""
    return {"available": False, "reason": str(reason), **extra}


@dataclass
class DepthSource:
    """Views with depth maps plus the mapping model native coordinates -> camera world (indoor: plan units with the
    plan's floor height; outdoor: scene metres) and the metres per camera unit."""

    views: list[DepthView]
    transform: Callable[[np.ndarray], np.ndarray]
    metres_per_unit: float = 1.0
    kind: str = "indoor"
    status: dict[str, Any] = field(default_factory=lambda: {"available": True, "source": SOURCE_REGISTERED})
    abs_tol_m: float = ABS_TOL_M
    rel_tol: float = REL_TOL
    window_m: float = WINDOW_M
    companion: "DepthSource | None" = None  # COLMAP depth measured next to the priors (same views, cameras)
    _cache: "OrderedDict[str, np.ndarray | None]" = field(default_factory=OrderedDict, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ---------------------------------------------------------------------------------------------- depth maps
    def depth_of(self, view: DepthView) -> np.ndarray | None:
        if view.depth is not None:
            return view.depth
        if view.reader is None:
            return None
        with self._lock:
            if view.name in self._cache:
                self._cache.move_to_end(view.name)
                return self._cache[view.name]
        try:
            raw = view.reader()
            depth = None if raw is None else np.nan_to_num(np.asarray(raw, dtype=np.float32), nan=0.0, posinf=0.0,
                                                           neginf=0.0)
            if depth is not None and depth.ndim == 3:
                depth = depth[..., 0]
            if depth is not None and not np.any(depth > 0):
                depth = None
        except Exception as error:  # noqa: BLE001 - a broken depth map only loses this view
            LOGGER.info("depth evidence: depth map of %s unreadable (%s)", view.name, type(error).__name__)
            depth = None
        with self._lock:
            self._cache[view.name] = depth
            while len(self._cache) > CACHE_MAPS:
                self._cache.popitem(last=False)
        return depth

    # --------------------------------------------------------------------------------------------- measurement
    def _views_for(self, world: np.ndarray, limit: int = MAX_VIEWS) -> list[tuple[DepthView, np.ndarray]]:
        """The views that see most of the samples (centre in front, inside the frame), with their depth maps."""
        scored = []
        for view in self.views:
            cam = world @ view.rotation.T + view.translation
            z = cam[:, 2]
            front = z > NEAR
            if not front.any():
                continue
            u = view.fx * cam[front, 0] / z[front] + view.cx
            v = view.fy * cam[front, 1] / z[front] + view.cy
            inside = int(np.count_nonzero((u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)))
            if inside:
                scored.append((inside, view.name, view))
        scored.sort(key=lambda item: (-item[0], item[1]))
        found = []
        for _count, _name, view in scored:
            depth = self.depth_of(view)
            if depth is not None:
                found.append((view, depth))
            if len(found) >= limit:
                break
        return found

    def measure_points(self, points_native: np.ndarray, *, expect: str = "surface") -> dict[str, Any]:
        """Depth evidence of surface samples (model native coordinates).  ``expect``: ``surface`` (the camera must see
        the surface) or ``hole`` (an opening: the camera must see past it).  JSON-safe dict, never raises.

        With a ``companion`` (COLMAP depth next to the priors) both are measured: ``sources`` and ``agreement`` are
        added (:func:`with_companion`)."""
        primary = self._measure_points(points_native, expect)
        if self.companion is None:
            return primary
        try:
            second = self.companion._measure_points(points_native, expect)
        except Exception as error:  # noqa: BLE001 - the primary measurement stands alone
            LOGGER.info("depth evidence: companion measurement failed (%s)", type(error).__name__)
            return primary
        return with_companion(primary, second)

    def _measure_points(self, points_native: np.ndarray, expect: str) -> dict[str, Any]:
        result: dict[str, Any] = {"ok": False, "available": True, "source": str(self.status.get("source") or ""),
                                  "expect": expect, "score": None, "views_used": 0, "pixels": 0, "per_view": {}}
        points = np.asarray(points_native, dtype=np.float64).reshape(-1, 3)
        if not len(points):
            result["reason"] = "no surface to measure"
            return result
        try:
            world = np.asarray(self.transform(points), dtype=np.float64).reshape(-1, 3)
        except Exception as error:  # noqa: BLE001 - no camera mapping: nothing measured
            result["reason"] = f"no camera mapping ({type(error).__name__})"
            return result
        mpu = float(self.metres_per_unit or 1.0)
        total_px = total_good = 0
        residuals: list[np.ndarray] = []
        used = 0
        for view, depth in self._views_for(world):
            u, v, z = view.project(world, depth.shape[:2])
            inside = (z > NEAR) & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
            if not inside.any():
                continue
            iu, iv, zz = u[inside].astype(np.int64), v[inside].astype(np.int64), z[inside]
            measured = depth[iv, iu].astype(np.float64)
            valid = measured > 0
            iu, iv, zz, measured = iu[valid], iv[valid], zz[valid], measured[valid]
            if not len(zz):
                continue
            # self-occlusion: the far faces of a box project onto the pixels of its near faces
            block = (iv // OCCLUSION_BLOCK_PX) * (depth.shape[1] // OCCLUSION_BLOCK_PX + 1) + iu // OCCLUSION_BLOCK_PX
            order = np.lexsort((zz, block))
            block_sorted = block[order]
            starts = np.flatnonzero(np.r_[True, block_sorted[1:] != block_sorted[:-1]])
            nearest = np.minimum.reduceat(zz[order], starts)
            counts = np.diff(np.r_[starts, len(order)])
            front = np.empty(len(zz), dtype=np.float64)
            front[order] = np.repeat(nearest, counts)
            visible = zz <= front + np.maximum(0.03 / mpu, 0.01 * front)
            zz, measured = zz[visible], measured[visible]
            residual = (measured - zz) * mpu  # metres; positive = the real surface is behind the model surface
            depth_m = zz * mpu
            tol = self.abs_tol_m + self.rel_tol * depth_m
            occluded = residual < -self.window_m
            if expect == "hole":
                counted = ~occluded
                good = counted & (residual > tol)
            else:
                counted = ~occluded
                good = counted & (np.abs(residual) <= tol)
            px = int(np.count_nonzero(counted))
            if px < MIN_VIEW_PIXELS:
                result["per_view"][view.name] = {"px": px, "score": None}
                continue
            near = counted & (np.abs(residual) <= self.window_m)
            score = float(np.count_nonzero(good)) / float(px)
            signed = float(np.median(residual[near])) if near.any() else None
            result["per_view"][view.name] = {"px": px, "score": round(score, 3),
                                            "median_m": None if signed is None else round(signed, 3)}
            used += 1
            total_px += px
            total_good += int(np.count_nonzero(good))
            if near.any():
                residuals.append(residual[near])
        result["views_used"] = used
        result["pixels"] = total_px
        if used < MIN_VIEWS:
            result["reason"] = f"only {used} view(s) measure the surface in the depth maps (need {MIN_VIEWS})"
            if total_px:
                result["score"] = round(total_good / float(total_px), 3)
            return result
        result["score"] = round(total_good / float(total_px), 3)
        if residuals:
            joined = np.concatenate(residuals)
            result["offset_m"] = round(float(np.median(joined)), 3)
            result["median_abs_m"] = round(float(np.median(np.abs(joined))), 3)
        result["ok"] = True
        result["reason"] = (f"{used} views: {result['score']:.0%} of {total_px} pixels within tolerance"
                            + (f", median {result['offset_m']:+.3f} m" if "offset_m" in result else ""))
        return result

    def measure_triangles(self, triangles_native: np.ndarray, *, expect: str = "surface") -> dict[str, Any]:
        return self.measure_points(sample_triangles(triangles_native), expect=expect)


# ---------------------------------------------------------------------------------------------------- sampling
def _brief(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row.get(key) for key in ("ok", "score", "views_used", "offset_m") if row.get(key) is not None}


def with_companion(primary: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """The primary (depth prior) row with the COLMAP row next to it: ``sources``, ``agreement`` and the full
    ``companion_row`` (used by :meth:`DepthJudge.compare` when only COLMAP measures the surface before and after)."""
    sources = {str(primary.get("source") or SOURCE_PRIOR): _brief(primary),
               str(second.get("source") or SOURCE_STEREO): _brief(second)}
    if primary.get("ok") and second.get("ok"):
        offsets = [row.get("offset_m") for row in (primary, second)]
        offset_ok = None in offsets or abs(float(offsets[0]) - float(offsets[1])) <= ABS_TOL_M + WINDOW_M / 4
        agree = abs(float(primary["score"]) - float(second["score"])) <= AGREE_SCORE_DELTA and offset_ok
        agreement = "agree" if agree else "disagree"
    else:
        agreement = "single"
    out = dict(primary)
    out.update(sources=sources, agreement=agreement, companion_row=second)
    if second.get("ok"):
        note = f"COLMAP depth {float(second['score']):.0%} in {second.get('views_used')} views"
        out["reason"] = f"{out.get('reason')}; {note} ({agreement})"
    return out


def same_source(before: dict[str, Any] | None, after: dict[str, Any] | None
                ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Before / after rows of ONE depth source: the priors when they measure both, else COLMAP's companion rows when
    those measure both (a surface the priors miss is still judged), else the rows as they are."""
    if before is None or after is None or (before.get("ok") and after.get("ok")):
        return before, after
    first, second = before.get("companion_row"), after.get("companion_row")
    if isinstance(first, dict) and isinstance(second, dict) and first.get("ok") and second.get("ok"):
        return first, second
    return before, after


def sample_triangles(triangles: np.ndarray, count: int | None = None, seed: int = 0) -> np.ndarray:
    """Area-weighted, deterministic surface samples of triangles ``(n, 3, 3)`` (native units)."""
    tris = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    if not len(tris):
        return np.zeros((0, 3))
    areas = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    total = float(areas.sum())
    if total <= 0:
        return tris.mean(axis=1)
    if count is None:
        count = int(min(MAX_SAMPLES, max(MIN_SAMPLES, total * SAMPLES_PER_M2)))
    rng = np.random.default_rng(seed)
    index = rng.choice(len(tris), size=count, p=areas / total)
    a, b = rng.random(count), rng.random(count)
    flip = a + b > 1.0
    a[flip], b[flip] = 1.0 - a[flip], 1.0 - b[flip]
    chosen = tris[index]
    return chosen[:, 0] + a[:, None] * (chosen[:, 1] - chosen[:, 0]) + b[:, None] * (chosen[:, 2] - chosen[:, 0])


def box_triangles(ring: Iterable[Iterable[float]], bottom: float, top: float) -> np.ndarray:
    """The 12 triangles (sides + top + bottom) of a vertical prism over a convex ring (any units)."""
    xy = np.asarray([[float(p[0]), float(p[1])] for p in ring], dtype=np.float64)
    tris: list[list[list[float]]] = []
    count = len(xy)
    for index in range(count):
        a, b = xy[index], xy[(index + 1) % count]
        tris.append([[a[0], a[1], bottom], [b[0], b[1], bottom], [b[0], b[1], top]])
        tris.append([[a[0], a[1], bottom], [b[0], b[1], top], [a[0], a[1], top]])
    for index in range(1, count - 1):
        for z in (bottom, top):
            tris.append([[xy[0][0], xy[0][1], z], [xy[index][0], xy[index][1], z],
                         [xy[index + 1][0], xy[index + 1][1], z]])
    return np.asarray(tris, dtype=np.float64)


def plan_box_triangles(plan: Any, footprint_m: Iterable[Iterable[float]], z_m: Iterable[float]) -> np.ndarray:
    """A plan-metre box (footprint, [bottom, top] above the floor) in plan native units."""
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    floor = float(getattr(plan, "floor_z", 0.0) or 0.0)
    low, high = (float(value) for value in list(z_m)[:2])
    ring = [[float(x) * upm, float(y) * upm] for x, y in footprint_m]
    return box_triangles(ring, floor + low * upm, floor + high * upm)


# ------------------------------------------------------------------------------------------------ model elements
def _is_plan(model: Any) -> bool:
    return hasattr(model, "walls") and hasattr(model, "units_per_metre")


def element_triangles(model: Any, element_id: str) -> tuple[np.ndarray, str]:
    """(triangles in native units, expectation) of one element of a plan or scene; empty for an unknown element."""
    element_id = str(element_id)
    from samcloud.assistant.edits_custom import custom_triangles_of

    custom = custom_triangles_of(model, element_id)
    if custom is not None:
        return custom, "surface"
    from samcloud.assistant.visual import model_geometry as mg

    try:
        geometry = mg.geometry_from_plan(model) if _is_plan(model) else mg.geometry_from_scene(model)
    except Exception as error:  # noqa: BLE001 - no geometry: nothing measured
        LOGGER.info("depth evidence: model geometry failed (%s)", type(error).__name__)
        return np.zeros((0, 3, 3)), "surface"
    keep = [index for index, owner in enumerate(geometry.face_element_id)
            if owner == element_id or owner.startswith(element_id + ":")]
    if not keep:
        return np.zeros((0, 3, 3)), "surface"
    kinds = {geometry.face_kind[index] for index in keep}
    expect = "hole" if kinds == {"opening"} and _is_plan(model) else "surface"
    return geometry.faces[keep], expect


# ----------------------------------------------------------------------------------------------------- compare
def compare(before: dict[str, Any] | None, after: dict[str, Any] | None, *, min_gain: float = MIN_GAIN,
            max_drop: float = MAX_DROP, min_views: int = MIN_VIEWS) -> dict[str, Any]:
    """``{"verdict", "why", "before", "after", "views"}`` of one element's depth evidence before / after an edit."""
    def score(row: dict[str, Any] | None) -> float | None:
        return None if not row or row.get("score") is None or not row.get("ok") else float(row["score"])

    old, new = score(before), score(after)
    out: dict[str, Any] = {"before": old, "after": new, "views": 0}
    if new is None:
        out.update(verdict="unmeasured", why=str((after or {}).get("reason") or "no depth measurement after the edit"))
        return out
    views_after = {name: row for name, row in (after or {}).get("per_view", {}).items() if row.get("score") is not None}
    if before is None or old is None:  # a new element (or nothing measurable before): the depth maps agree with it
        if before is not None and before.get("views_used", 0) >= min_views:
            pass  # measured before but not ok: treat like a new element
        good = sum(1 for row in views_after.values() if row["score"] >= 0.5)
        bad = sum(1 for row in views_after.values() if row["score"] < 0.5)
        if new >= ADDED_MIN and good >= min_views:
            out.update(verdict="better", why=f"depth {new:.2f} in {good} views (new element)", views=good)
        elif new < ADDED_BAD and bad >= min_views:
            out.update(verdict="worse", why=f"depth {new:.2f}: {bad} views contradict the new element", views=bad)
        else:
            out.update(verdict="same", why=f"depth {new:.2f} of the new element", views=good)
        return out
    views_before = {name: row for name, row in (before or {}).get("per_view", {}).items()
                    if row.get("score") is not None}
    common = sorted(set(views_before) & set(views_after))
    up = sum(1 for name in common if views_after[name]["score"] - views_before[name]["score"] > VIEW_DELTA)
    down = sum(1 for name in common if views_before[name]["score"] - views_after[name]["score"] > VIEW_DELTA)
    delta = new - old
    if len(common) < min_views:  # the edit moved the element into other views: overall numbers, both measured
        up = down = min(int(before.get("views_used") or 0), int(after.get("views_used") or 0))
    if delta > min_gain and up >= min_views:
        out.update(verdict="better", why=f"depth {old:.2f} -> {new:.2f} ({up} views agree)", views=up)
    elif -delta > max_drop and down >= min_views:
        out.update(verdict="worse", why=f"depth {old:.2f} -> {new:.2f} ({down} views agree)", views=down)
    else:
        out.update(verdict="same", why=f"depth {old:.2f} -> {new:.2f}", views=max(up, down))
    return out


def compare_deleted(before: dict[str, Any] | None, *, min_views: int = MIN_VIEWS) -> dict[str, Any]:
    """The depth verdict of a DELETED element (nothing to measure after the edit): the depth maps that contradict
    the element before (score below :data:`ADDED_BAD` in >= ``min_views`` views) support the deletion (``better``);
    maps that confirm it (score from :data:`ADDED_MIN`) speak against it (``worse``); else ``same`` / ``unmeasured``."""
    out: dict[str, Any] = {"before": None, "after": None, "views": 0, "deleted": True}
    if not before or before.get("score") is None or not before.get("ok"):
        out.update(verdict="unmeasured", why=str((before or {}).get("reason") or "no depth measurement before the "
                                                                                  "deletion"))
        return out
    old = float(before["score"])
    out["before"] = old
    views = {name: row for name, row in (before.get("per_view") or {}).items() if row.get("score") is not None}
    bad = sum(1 for row in views.values() if row["score"] < ADDED_BAD)
    good = sum(1 for row in views.values() if row["score"] >= ADDED_MIN)
    if old < ADDED_BAD and bad >= min_views:
        out.update(verdict="better", why=f"deleted: depth {old:.2f}, {bad} views contradicted the element", views=bad)
    elif old >= ADDED_MIN and good >= min_views:
        out.update(verdict="worse", why=f"deleted although depth {old:.2f} in {good} views confirmed it", views=good)
    else:
        out.update(verdict="same", why=f"deleted: depth {old:.2f} undecided", views=max(bad, good))
    return out


# ------------------------------------------------------------------------------------------------------ refine
def refine_box(source: DepthSource, plan: Any, evidence: dict[str, Any], *, standing: bool = True,
               max_shift_m: float = REFINE_MAX_SHIFT_M, step_m: float = REFINE_STEP_M,
               min_gain: float = REFINE_MIN_GAIN) -> dict[str, Any] | None:
    """The photo box of ``evidence`` (footprint_m, z_m) moved / raised to fit the depth maps best: a bounded grid
    search of the shift (+-``max_shift_m``) and then of the top (+-:data:`REFINE_TOP_M`).  Returns
    ``{"footprint_m", "center_m", "z_m", "shift_m", "top_delta_m", "before", "after"}`` when the depth score rises by at
    least ``min_gain`` in >= 2 views, else None (the photo box stays)."""
    ring = [[float(x), float(y)] for x, y in evidence.get("footprint_m") or []]
    if len(ring) < 3:
        return None
    z_m = [float(v) for v in (evidence.get("z_m") or [0.0, 0.8])[:2]]

    def measure(dx: float, dy: float, top: float) -> dict[str, Any]:
        moved = [[x + dx, y + dy] for x, y in ring]
        return source.measure_triangles(plan_box_triangles(plan, moved, [z_m[0], top]))

    start = measure(0.0, 0.0, z_m[1])
    if start.get("views_used", 0) < MIN_VIEWS:
        return None
    best, best_row, best_shift = float(start.get("score") or 0.0), start, (0.0, 0.0)
    steps = int(round(max_shift_m / step_m))
    for ix in range(-steps, steps + 1):
        for iy in range(-steps, steps + 1):
            if ix == 0 and iy == 0:
                continue
            row = measure(ix * step_m, iy * step_m, z_m[1])
            value = float(row.get("score") or 0.0)
            if row.get("ok") and value > best + 1e-9:
                best, best_row, best_shift = value, row, (ix * step_m, iy * step_m)
    best_top = z_m[1]
    for index in range(-int(round(REFINE_TOP_M / step_m)), int(round(REFINE_TOP_M / step_m)) + 1):
        top = z_m[1] + index * step_m
        if index == 0 or top <= z_m[0] + 0.1:
            continue
        row = measure(best_shift[0], best_shift[1], top)
        value = float(row.get("score") or 0.0)
        if row.get("ok") and value > best + 1e-9:
            best, best_row, best_top = value, row, top
    verdict = compare(start, best_row, min_gain=min_gain)
    if verdict["verdict"] != "better":
        return None
    moved = [[round(x + best_shift[0], 3), round(y + best_shift[1], 3)] for x, y in ring]
    centre = np.asarray(moved, dtype=float).mean(axis=0)
    return {"footprint_m": moved, "center_m": [round(float(centre[0]), 3), round(float(centre[1]), 3)],
            "z_m": [round(z_m[0], 3), round(best_top, 3)], "shift_m": [round(best_shift[0], 3), round(best_shift[1], 3)],
            "top_delta_m": round(best_top - z_m[1], 3), "before": start.get("score"), "after": best_row.get("score"),
            "views": verdict["views"]}


def refined_evidence(evidence: dict[str, Any], refined: dict[str, Any]) -> dict[str, Any]:
    """A copy of a photo measurement with the depth-refined box (hull sample shifted with it) for :func:`register`."""
    import copy

    out = copy.deepcopy(evidence)
    out.pop("id", None)
    dx, dy = refined["shift_m"]
    out["footprint_m"] = refined["footprint_m"]
    out["center_m"] = refined["center_m"]
    out["z_m"] = refined["z_m"]
    out["height_m"] = round(float(refined["z_m"][1]) - float(refined["z_m"][0]), 3)
    out["points_m"] = [[round(float(x) + dx, 3), round(float(y) + dy, 3), float(z)]
                       for x, y, z in (evidence.get("points_m") or [])
                       if float(z) <= float(refined["z_m"][1]) + 1e-6]
    out["refined_from"] = str(evidence.get("id") or "")
    out["depth_refined"] = {key: refined[key] for key in ("shift_m", "top_delta_m", "before", "after", "views")}
    out["reason"] = (str(evidence.get("reason") or "") + f"; refined on the depth maps (shift {dx:+.2f}, {dy:+.2f} m, "
                     f"top {refined['top_delta_m']:+.2f} m, depth {refined['before']:.2f} -> {refined['after']:.2f})")
    return out


# ------------------------------------------------------------------------------------------------------- source
_LOCK = threading.Lock()
_REGISTERED: dict[tuple[str, str], tuple[DepthSource | None, dict[str, Any]]] = {}
_BUILT: dict[tuple[str, str, int], tuple[DepthSource | None, dict[str, Any]]] = {}


def _key(project: Any, level_id: Any) -> tuple[str, str]:
    try:
        resolved = str(Path(project).resolve()).lower()
    except (OSError, TypeError):
        resolved = str(project)
    return resolved, str(level_id or "")


def register_source(project: Any, level_id: Any, source: DepthSource | None, status: dict[str, Any] | None = None) -> None:
    """Use ``source`` for a project level; ``source=None`` with a ``status`` registers "unavailable (<reason>)";
    ``source=None`` without a status removes the entry."""
    with _LOCK:
        if source is None and status is None:
            _REGISTERED.pop(_key(project, level_id), None)
        else:
            _REGISTERED[_key(project, level_id)] = (source, dict(status or (source.status if source else {})))


def clear() -> None:
    with _LOCK:
        _REGISTERED.clear()
        _BUILT.clear()


def prior_status(dense_dir: Path | None, max_fit_error: float = MAX_FIT_ERROR) -> dict[str, Any]:
    """Whether the aligned depth priors of a dense folder may be used (``depth_prior.json`` complete, fit error ok)."""
    if dense_dir is None:
        return unavailable("no dense reconstruction")
    report_path = Path(dense_dir) / "depth_prior.json"
    if not report_path.is_file():
        return unavailable("no depth_prior.json (depth priors were not computed)")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return unavailable("depth_prior.json unreadable")
    if report.get("incomplete"):
        return unavailable("depth priors incomplete (interrupted run)")
    error = report.get("median_fit_error")
    aligned = int(report.get("aligned_views") or 0) + int(report.get("global_fit_views") or 0)
    if not aligned:
        return unavailable("no depth prior view is aligned to COLMAP")
    if error is None or float(error) > float(max_fit_error):
        return unavailable(f"depth prior fit error {error} above {max_fit_error:g}")
    if not (Path(dense_dir) / "depth_prior").is_dir():
        return unavailable("depth_prior folder missing")
    return {"available": True, "source": SOURCE_PRIOR, "fit_error": float(error), "aligned_views": aligned,
            "provider": str(report.get("provider") or ""), "model": str(report.get("model") or "")}


def source_from_holder(holder: Any, project: Any, *, max_fit_error: float = MAX_FIT_ERROR,
                       use_stereo: bool = True) -> tuple[DepthSource | None, dict[str, Any]]:
    """The depth source of a realism state: its measured views and camera mapping, aligned priors first, then COLMAP's
    geometric depth maps; ``(None, unavailable(...))`` when neither exists."""
    state = getattr(holder, "state", None)
    model = getattr(holder, "model", None)
    if state is None or model is None or not getattr(state, "views", None):
        return None, unavailable("no measured photos (photo realism not available)")
    from samcloud.tools.class_audit.common import find_depth_map, project_layout

    layout = project_layout(project)
    status = prior_status(layout.dense_dir, max_fit_error)
    views: list[DepthView] = []
    if status.get("available"):
        from samcloud.colmap.depth_prior import prior_path

        prior_dir = Path(layout.dense_dir) / "depth_prior"
        for view in state.views:
            path = prior_path(prior_dir, view.name)
            if path.is_file():  # no file = the view's fit to COLMAP failed: never used
                views.append(DepthView.from_camera(view.cam, name=view.name,
                                                   reader=lambda p=path: np.load(p).astype(np.float32)))
        if len(views) < MIN_VIEWS:
            status = unavailable(f"only {len(views)} measured photo(s) have an aligned depth prior")
            views = []
    stereo: list[DepthView] = []
    if use_stereo and layout.depth_dir is not None:
        from samcloud.tools.class_audit.cameras import read_depth

        for view in state.views:
            path = find_depth_map(layout.depth_dir, view.name)
            if path is not None:
                stereo.append(DepthView.from_camera(view.cam, name=view.name, reader=lambda p=path: read_depth(p)))
        if len(stereo) < MIN_VIEWS:
            stereo = []
    metres = float(getattr(model, "metres_per_unit", 1.0) or 1.0)
    kind = str(getattr(holder, "kind", "indoor"))
    companion = None
    if views and stereo:  # COLMAP depth next to the priors
        companion = DepthSource(stereo, model.transform, metres, kind=kind,
                                status={"available": True, "source": SOURCE_STEREO, "views": len(stereo)})
        status["companion"] = SOURCE_STEREO
        status["companion_views"] = len(stereo)
    elif not views and use_stereo:
        prior_reason = str(status.get("reason") or "")
        if stereo:
            views = stereo
            status = {"available": True, "source": SOURCE_STEREO, "prior": prior_reason or "not used"}
        else:
            status = unavailable((prior_reason + "; " if prior_reason else "") + "no COLMAP depth maps of the photos")
    if not views:
        return None, status if not status.get("available") else unavailable("no depth maps")
    status["views"] = len(views)
    source = DepthSource(views, model.transform, metres, kind=kind, status=status, companion=companion)
    return source, status


def source_for(project: Any, level_id: Any, kind: str = "indoor", settings: Any = None
               ) -> tuple[DepthSource | None, dict[str, Any]]:
    """A registered source, else the one of the running review's realism state (cached per state); never builds a
    realism state.  ``settings``: ``review_depth`` (off -> unavailable), ``review_depth_max_fit_error``,
    ``review_depth_stereo``."""
    if settings is not None and not bool(getattr(settings, "review_depth", True)):
        return None, unavailable("off (setting review_depth)")
    with _LOCK:
        registered = _REGISTERED.get(_key(project, level_id))
    if registered is not None:
        return registered
    try:
        from samcloud.assistant.review_visual import holder_of

        holder = holder_of(project, str(level_id or ""), kind)
    except Exception:  # noqa: BLE001 - no realism state
        holder = None
    if holder is None:
        return None, unavailable("no measured photos (photo realism not available)")
    cache = (*_key(project, level_id), id(holder))
    with _LOCK:
        if cache in _BUILT:
            return _BUILT[cache]
    try:
        built = source_from_holder(
            holder, project,
            max_fit_error=float(getattr(settings, "review_depth_max_fit_error", MAX_FIT_ERROR) or MAX_FIT_ERROR),
            use_stereo=bool(getattr(settings, "review_depth_stereo", True)))
    except Exception as error:  # noqa: BLE001 - no depth source: image check only
        built = (None, unavailable(f"depth maps not readable ({type(error).__name__})"))
    with _LOCK:
        _BUILT[cache] = built
    return built


def status_text(status: dict[str, Any]) -> str:
    """``depth: <source> (<views> views)`` or ``depth: unavailable (<reason>)``."""
    if status.get("available"):
        companion = f" + {status['companion']} ({status.get('companion_views', '?')} views)" if status.get("companion") else ""
        return f"depth: {status.get('source')} ({status.get('views', '?')} views){companion}"
    return f"depth: unavailable ({status.get('reason') or 'unknown'})"


# -------------------------------------------------------------------------------------------------------- judge
class DepthJudge:
    """The depth measurement of model elements for the photo phase, the score guard and the system check of photo
    edits.  Measurements are cached per surface (a digest of the element's triangles)."""

    def __init__(self, source: DepthSource | None, status: dict[str, Any] | None = None, settings: Any = None) -> None:
        self.source = source
        self.status = dict(status or (source.status if source is not None else unavailable("no depth source")))
        self.min_gain = _setting(settings, "review_depth_min_gain", MIN_GAIN)
        self.max_drop = _setting(settings, "review_depth_max_drop", MAX_DROP)
        self.min_views = max(1, int(_setting(settings, "review_depth_min_views", MIN_VIEWS)))
        self.calls = 0
        self.supported: set[str] = set()  # elements whose edit the depth maps confirmed (report)
        self.agreement: dict[str, int] = {}  # Measurements per depth-prior / COLMAP agreement
        self._cache: dict[tuple[str, str], dict[str, Any]] = {}

    @property
    def available(self) -> bool:
        return self.source is not None and bool(self.status.get("available"))

    def measure(self, model: Any, element_id: str) -> dict[str, Any] | None:
        if not self.available or model is None:
            return None
        triangles, expect = element_triangles(model, str(element_id))
        if not len(triangles):
            return {"ok": False, "reason": f"{element_id} has no surface in the model", "views_used": 0}
        import hashlib

        key = (hashlib.sha1(np.round(np.asarray(triangles, dtype=np.float64), 6).tobytes()).hexdigest(), expect)
        if key in self._cache:  # the same surface (also in another model object) is measured once
            return self._cache[key]
        self.calls += 1
        row = self.source.measure_triangles(triangles, expect=expect)
        if row.get("agreement"):
            self.agreement[str(row["agreement"])] = self.agreement.get(str(row["agreement"]), 0) + 1
        if len(self._cache) > 512:
            self._cache.clear()
        self._cache[key] = row
        return row

    def compare(self, before_model: Any, after_model: Any, element_id: str) -> dict[str, Any]:
        """The depth verdict of one element between two models (``unmeasured`` without depth maps)."""
        if not self.available:
            return {"verdict": "unmeasured", "why": status_text(self.status), "before": None, "after": None, "views": 0}
        before = self.measure(before_model, element_id) if before_model is not None else None
        if before is not None and not before.get("views_used") and "has no surface" in str(before.get("reason") or ""):
            before = None  # the element did not exist before
        after = self.measure(after_model, element_id)
        if (before is not None and after is not None and not after.get("views_used")
                and "has no surface" in str(after.get("reason") or "")):
            out = compare_deleted(before, min_views=self.min_views)  # A deletion is judged by the maps before it
            if out["verdict"] == "better":
                self.supported.add(str(element_id))
            return out
        before, after = same_source(before, after)
        out = compare(before, after, min_gain=self.min_gain, max_drop=self.max_drop, min_views=self.min_views)
        if after is not None and after.get("agreement"):  # Which depth sources back the verdict
            out["agreement"] = after["agreement"]
            out["sources"] = after.get("sources")
        if out["verdict"] == "better":
            self.supported.add(str(element_id))
        return out

    def summary(self) -> dict[str, Any]:
        """The ``depth_evidence`` block of the review report (without ``edits_supported``, see the guard)."""
        out = {"available": self.available, "views_used": int(self.status.get("views") or 0) if self.available else 0,
               "measurements": self.calls}
        if self.available:
            out["source"] = self.status.get("source")
            if self.status.get("fit_error") is not None:
                out["fit_error"] = self.status.get("fit_error")
            if self.status.get("companion"):
                out["companion_source"] = self.status.get("companion")
            if self.agreement:
                out["agreement"] = dict(self.agreement)
        else:
            out["reason"] = str(self.status.get("reason") or "unknown")
        return out


def _setting(settings: Any, name: str, default: float) -> float:
    try:
        value = float(getattr(settings, name, default))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def judge_for(project: Any, level_id: Any, kind: str = "indoor", settings: Any = None) -> DepthJudge:
    source, status = source_for(project, level_id, kind, settings)
    return DepthJudge(source, status, settings)


__all__ = [
    "DepthJudge", "DepthSource", "DepthView", "box_triangles", "clear", "compare", "compare_deleted", "element_triangles",
    "judge_for",
    "plan_box_triangles", "prior_status", "same_source", "with_companion", "refine_box", "refined_evidence", "register_source", "sample_triangles",
    "source_for", "source_from_holder", "status_text", "unavailable",
]
