# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Photo / SAM evidence for building corners: sharp corner or real arc, seen in the photos.

For a corner chain the outline cleaning hesitates about (:func:`samcloud.buildings.outline_clean.decide_corner`), the
SAM label rasters of the oriented photos decide what the points cannot: the *wedge point* between the sharp corner and
the arc (inside the building when the corner is sharp, outside when it is round) is projected into every view that sees
the corner, at three heights between the ground and the eave.  A view votes only when a reference point safely inside the
building (both models agree) shows a building label there (the corner is not occluded, the view has labels); it then votes
*sharp* when the wedge point carries a building label and *arc* when it does not.  At least ``MIN_VIEWS`` consistent views
are needed for a decision.  Only label rasters and cameras are read (``samcloud.assistant.photo_evidence.PhotoSource``),
never photo pixels; no GPU, no new masks.  Without a source the cleaning falls back to the points (reported).
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

MIN_VIEWS = 2
BUILDING_LABELS: tuple[int, ...] = (6, 104)  # building / facade and window labels of the outdoor label rasters
MAX_VIEWS = 8


def _label_at(view: Any, world: np.ndarray) -> np.ndarray:
    """Label of every world point in ``view`` (-1 outside the image / behind the camera / without label map)."""
    u, v, z = view.project(np.asarray(world, dtype=float))
    out = np.full(len(u), -1, dtype=int)
    ok = np.isfinite(u) & np.isfinite(v) & (z > 0)
    col, row = np.floor(u[ok]).astype(int), np.floor(v[ok]).astype(int)
    inside = (col >= 0) & (col < view.width) & (row >= 0) & (row < view.height)
    index = np.flatnonzero(ok)[inside]
    out[index] = np.asarray(view.labels)[row[inside], col[inside]]
    return out


def corner_votes(source: Any, corner: np.ndarray, centre: np.ndarray, radius: float, z_low: float, z_high: float,
                 labels: Iterable[int] = BUILDING_LABELS) -> dict:
    """``{"views", "sharp", "arc"}``: per-view votes for one corner (plan metres -> ``source.to_camera``)."""
    corner, centre = np.asarray(corner, dtype=float)[:2], np.asarray(centre, dtype=float)[:2]
    towards = corner - centre
    distance = float(np.linalg.norm(towards))
    votes = {"views": 0, "sharp": 0, "arc": 0}
    if source is None or distance < 1e-6 or radius <= 0 or distance <= radius:
        return votes
    unit = towards / distance
    arc_mid = centre + unit * radius
    wedge = (corner + arc_mid) / 2.0                       # inside only when the corner is sharp
    reference = centre + unit * max(radius - 0.4, 0.0)    # inside in both models
    heights = np.linspace(z_low + 0.3 * (z_high - z_low), z_low + 0.8 * (z_high - z_low), 3)
    wedge_pts = np.column_stack((np.tile(wedge, (3, 1)), heights))
    ref_pts = np.column_stack((np.tile(reference, (3, 1)), heights))
    codes = np.asarray(list(labels))
    box = np.vstack((wedge_pts, ref_pts))
    to_camera: Callable[[np.ndarray], np.ndarray] = source.to_camera
    for view in source.candidate_views(box, limit=MAX_VIEWS):
        ref = _label_at(view, to_camera(ref_pts))
        if not np.isin(ref, codes).sum() >= 2:
            continue  # occluded, unlabelled or outside the image: no vote
        wedge_labels = _label_at(view, to_camera(wedge_pts))
        seen = wedge_labels >= 0
        if seen.sum() < 2:
            continue
        building = np.isin(wedge_labels[seen], codes).mean()
        votes["views"] += 1
        if building >= 0.67:
            votes["sharp"] += 1
        elif building <= 0.33:
            votes["arc"] += 1
    return votes


def photo_decider(source: Any, z_low: float, z_high: float, labels: Iterable[int] = BUILDING_LABELS
                  ) -> Callable[[np.ndarray, dict], dict] | None:
    """The ``photo_fn`` of :func:`samcloud.buildings.outline_clean.clean_outline`: ``fn(corner, circle) -> votes`` (None without
    a source)."""
    if source is None:
        return None

    def decide(corner: np.ndarray, circle: dict) -> dict:
        return corner_votes(source, corner, np.asarray(circle["centre"], float), float(circle["radius"]), z_low, z_high, labels)

    return decide


def photo_verdict(votes: dict | None) -> str:
    """``arc`` / ``sharp`` when at least ``MIN_VIEWS`` views agree (a majority), ``none`` otherwise."""
    if not votes:
        return "none"
    if votes.get("arc", 0) >= MIN_VIEWS and votes["arc"] > votes.get("sharp", 0):
        return "arc"
    if votes.get("sharp", 0) >= MIN_VIEWS and votes["sharp"] > votes.get("arc", 0):
        return "sharp"
    return "none"


__all__ = ["BUILDING_LABELS", "MIN_VIEWS", "corner_votes", "photo_decider", "photo_verdict"]
