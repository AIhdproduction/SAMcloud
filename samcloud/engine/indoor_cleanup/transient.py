# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photo evidence for the transient rule of ``instance_repair``: is an instance a person (e.g. the 360 camera operator)?

Per furniture / appliance instance the best source photos are chosen (instance centre in the picture, close, the instance
not hidden behind other points of the cloud, different camera positions); the SAM person masks of those photos are the
privacy masks of :mod:`samcloud.assistant.visual.privacy_masks` (built on demand, cached, GPU gated there).  The share
of the instance's visible sample points that land on person pixels is the evidence::

    {instance_id: {"share": 0.83, "views": 3}}

Without a camera model, images or masks the result is empty and the rule is skipped.  Read only, except the mask cache.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import numpy as np

LOGGER = logging.getLogger(__name__)

MAX_VIEWS = 4
MAX_DISTANCE_M = 6.0
MIN_VIEW_SPACING_M = 0.6
SAMPLE_POINTS = 400
MIN_VISIBLE_POINTS = 20
OCCLUSION_TOL_M = 0.08
ZBUFFER_SCALE = 0.25


def _views_for(model: Any, sample: np.ndarray, occluders: np.ndarray, max_views: int) -> list[tuple[Any, np.ndarray]]:
    """Up to ``max_views`` (view, visible-mask of ``sample``) pairs, best first."""
    from samcloud.tools.class_audit.cameras import project_np, zbuffer

    centre = sample.mean(axis=0)
    distances = np.linalg.norm(model.centres - centre, axis=1)
    order = np.argsort(distances)
    ranked: list[tuple[float, Any, np.ndarray]] = []
    for index in order[:400]:
        if distances[index] > MAX_DISTANCE_M:
            break
        view = model.views[int(index)]
        u, v, z = project_np(view, sample)
        inside = (z > 0.05) & (u >= 0) & (u < view.width) & (v >= 0) & (v < view.height)
        if inside.sum() < max(MIN_VISIBLE_POINTS, 0.5 * len(sample)):
            continue
        ou, ov, oz = project_np(view, occluders)
        front = (oz > 0.05) & (oz < float(distances[index]) + 1.0)
        depth, _ = zbuffer(ou[front], ov[front], oz[front], view.width, view.height, scale=ZBUFFER_SCALE, splat=2)
        cu = np.clip((u * ZBUFFER_SCALE).astype(np.int64), 0, depth.shape[1] - 1)
        cv = np.clip((v * ZBUFFER_SCALE).astype(np.int64), 0, depth.shape[0] - 1)
        visible = inside & (z <= depth[cv, cu] + OCCLUSION_TOL_M)
        if visible.sum() < MIN_VISIBLE_POINTS:
            continue
        ranked.append((float(visible.mean()) / (1.0 + 0.2 * float(distances[index])), view, visible))
    ranked.sort(key=lambda item: -item[0])
    chosen: list[tuple[Any, np.ndarray]] = []
    for _, view, visible in ranked:
        if all(np.linalg.norm(np.asarray(view.center) - np.asarray(other.center)) >= MIN_VIEW_SPACING_M for other, _ in chosen):
            chosen.append((view, visible))
        if len(chosen) >= max_views:
            break
    return chosen


def person_shares(project: Path | str, xyz: np.ndarray, instance_id: np.ndarray, instances: list[dict], *,
                  classes: tuple[str, ...] = ("furniture", "appliances"), max_views: int = MAX_VIEWS,
                  ensure_masks: Callable[..., dict] | None = None, min_gpu_gb: float | None = None,
                  log: Callable[[str], None] | None = None) -> dict[int, dict[str, Any]]:
    """Person share per instance (see module doc); ``xyz`` in the classified cloud's file frame (metres)."""
    log = log or (lambda message: None)
    try:
        from samcloud.assistant import photos
        from samcloud.assistant.visual import privacy_masks
        from samcloud.tools.class_audit.cameras import project_np
    except Exception as error:  # noqa: BLE001 - optional evidence
        log(f"Instance repair: person check unavailable ({type(error).__name__})")
        return {}
    project = Path(project)
    model = photos._model(project)
    if model is None:
        log("Instance repair: person check skipped (no camera model / images)")
        return {}
    xyz = np.asarray(xyz, dtype=np.float64)
    rng = np.random.default_rng(0)
    step = max(1, len(xyz) // 300_000)
    occluder_index = np.arange(0, len(xyz), step)
    plans: list[tuple[int, np.ndarray, list[tuple[Any, np.ndarray]]]] = []
    for inst in instances:
        if inst.get("class_name") not in classes:
            continue
        key = int(inst["id"])
        idx = np.flatnonzero(instance_id == key)
        if len(idx) < MIN_VISIBLE_POINTS:
            continue
        pick = idx if len(idx) <= SAMPLE_POINTS else rng.choice(idx, SAMPLE_POINTS, replace=False)
        sample = photos._world_to_camera(model, project, xyz[pick], "cloud")
        others = occluder_index[instance_id[occluder_index] != key]
        occluders = photos._world_to_camera(model, project, xyz[others], "cloud")
        views = _views_for(model, sample, occluders, max_views)
        if views:
            plans.append((key, sample, views))
    if not plans:
        return {}
    names = sorted({view.name for _, _, views in plans for view, _ in views})
    ensure = ensure_masks or privacy_masks.ensure_privacy_masks
    status = ensure(project, names, min_gpu_gb=min_gpu_gb)
    log(f"Instance repair: person masks for {len(names)} photos ({status.get('status')}, built {status.get('built', 0)})")
    out: dict[int, dict[str, Any]] = {}
    for key, sample, views in plans:
        shares = []
        for view, visible in views:
            path = privacy_masks.image_path(project, view.name)
            mask = None if path is None else privacy_masks.mask_for_image(project, path)
            if mask is None:
                continue
            u, v, _ = project_np(view, sample[visible])
            mh, mw = mask.shape[:2]
            mu = np.clip((u * mw / view.width).astype(np.int64), 0, mw - 1)
            mv = np.clip((v * mh / view.height).astype(np.int64), 0, mh - 1)
            shares.append(float(np.mean(mask[mv, mu] == privacy_masks.MASK_PERSON)))
        if shares:
            out[key] = {"share": float(np.median(shares)), "views": len(shares), "per_view": [round(s, 3) for s in shares]}
    return out
