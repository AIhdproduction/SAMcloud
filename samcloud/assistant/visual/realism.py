# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Realism of the CAD model measured against the photos (P1c): depth agreement, direction-matched edge alignment with
multi-view consensus, silhouette IoU against the SAM labels, seen-empty, per-element scores, hotspots and an
incremental :class:`RealismState` that re-measures only the views an edit can change.

Everything here is local and read only on the project inputs.  The measurements run on the ORIGINAL (unblurred)
working rasters of :mod:`samcloud.assistant.visual.visual_cache`; only :func:`render_contact_sheets` produces images
meant for a model and every one of them passes :func:`samcloud.assistant.visual.privacy_masks.privacy_image`
(fail-closed: a missing mask drops the tile, never the blur).

Units: the model geometry and the depth maps live in the camera ("world") frame of the dense COLMAP model; the
``metres_per_unit`` factor converts them to metres (1.0 for metric reconstructions).

Public API (see ``__all__``): :class:`RealismSettings`, :class:`RealismState` (``full()``, ``rescore(changed_ids)``,
``update_geometry(geometry)``, ``result``), :class:`RealismResult` (``to_dict()``, ``check_scores()``),
:func:`build_state` (project loader), :func:`state_for` (cached per project/scope), :func:`write_mismatch`,
:func:`render_contact_sheets`, :func:`geometry_digest`, :func:`main` (CLI).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from samcloud.core.images import read_stored

LOGGER = logging.getLogger(__name__)

REALISM_VERSION = "1"
NEAR = 1e-3
CODE_SHIFT = 16  # pixel code = slot << 16 | local face index (one element has < 65536 faces)
CODE_MASK = (1 << CODE_SHIFT) - 1
MISMATCH_DIRECTORY = ("reports", "ai_realism")

# ------------------------------------------------------------------------------------------------------ class tables
# Indoor SAM label rasters: 0 = no class / suppressed (curtain, mirror), 1..19 = 1-based classes.json[indoor].
INDOOR_LABEL_GROUPS: dict[int, str] = {
    2: "wall", 9: "wall", 3: "ceiling", 16: "ceiling", 4: "floor", 5: "opening", 6: "opening",
    17: "furniture", 18: "furniture", 19: "furniture",
}
INDOOR_FOREGROUND: frozenset[int] = frozenset({1})  # loose items, clothes, boxes ...
# Outdoor: 1-based classes.json[outdoor].
OUTDOOR_LABEL_GROUPS: dict[int, str] = {
    1: "terrain", 5: "terrain", 2: "paving", 3: "paving", 4: "paving", 22: "paving", 7: "building", 17: "window",
    12: "fence", 13: "site_wall", 8: "vehicle",
}
OUTDOOR_FOREGROUND: frozenset[int] = frozenset({6, 8, 9, 10, 11, 14, 15, 23})  # trees, vehicles, poles, material
SILHOUETTE_GROUPS = {
    "indoor": ("wall", "floor", "ceiling", "opening", "furniture"),
    "outdoor": ("building", "window", "fence", "site_wall", "vehicle"),
}
# groups whose faces are holes / coplanar panels: no depth agreement, the priority pass draws them over their host
OPENING_GROUPS = frozenset({"opening", "window"})
SOLID_FOREGROUND_GROUPS = frozenset({"furniture", "vehicle"})


def face_group(kind: str, face_kind: str, element_type: str) -> str:
    """Silhouette / class group of one model face."""
    face_kind = str(face_kind or "").lower()
    element_type = str(element_type or "").lower()
    if str(kind).lower() == "outdoor":
        if face_kind == "opening" or element_type == "opening":
            return "window"
        if face_kind in ("wall", "roof") or element_type == "building":
            return "building"
        if face_kind in ("fence", "site_wall", "vehicle"):
            return face_kind
        return element_type or face_kind or "other"
    if face_kind.startswith("wall"):
        return "wall"
    if face_kind in ("floor", "ceiling", "opening"):
        return face_kind
    if face_kind.startswith("furniture") or element_type in ("furniture", "kitchen"):
        return "furniture"
    return face_kind or element_type or "other"


def label_tables(kind: str) -> tuple[dict[int, str], frozenset[int]]:
    if str(kind).lower() == "outdoor":
        return OUTDOOR_LABEL_GROUPS, OUTDOOR_FOREGROUND
    return INDOOR_LABEL_GROUPS, INDOOR_FOREGROUND


# ---------------------------------------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class RealismSettings:
    depth_abs_tol_m: float = 0.05
    depth_rel_tol: float = 0.02
    depth_window_m: float = 0.60  # |measured - model| beyond this is another surface (not used for offsets)
    occlusion_abs_m: float = 0.20  # an edge sample behind the measured surface by more than this is hidden
    occlusion_rel: float = 0.06
    opening_tol_m: float = 0.45  # an opening face this far behind its host surface still wins the pixel
    edge_search_px: int = 20
    render_step: int = 2  # model buffers / depth / labels at 1/step of the working raster (edges stay full size)
    edge_angle_deg: float = 15.0
    edge_good_m: float = 0.05
    edge_step_px: float = 4.0
    edge_max_samples: int = 48
    min_offset_m: float = 0.04  # smaller offsets are "on the photo"
    huber_depth_m: float = 0.05
    huber_edge_px: float = 2.0
    max_rows: int = 120  # constraint rows kept per element and view
    pixel_stride: int = 1
    seen_empty_share: float = 0.5  # share of an element's measured pixels in front of the measured surface
    seen_empty_views: int = 2
    min_pixels: int = 12  # an element needs this many measured pixels in a view to count for it
    weight_depth: float = 0.5
    weight_edge: float = 0.3
    weight_silhouette: float = 0.2
    hotspots: int = 40


DEFAULT_SETTINGS = RealismSettings()


# ------------------------------------------------------------------------------------------------------- view input
@dataclass
class ViewRaster:
    """Compact per-view working raster (all arrays share ``(height, width)``)."""

    edge_mask: np.ndarray  # bool
    orientation: np.ndarray  # float32 radians mod pi (gradient direction = edge normal)
    depth: np.ndarray  # float32, 0 = invalid, camera units
    labels: np.ndarray  # int16, -1 = no label map, 0 = no class
    has_labels: bool
    sharpness: float | None = None
    source_key: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return self.edge_mask.shape  # type: ignore[return-value]

    @classmethod
    def from_working(cls, raster: Any) -> "ViewRaster":
        labels = np.asarray(raster.labels).astype(np.int16, copy=False)
        sharpness = None
        if getattr(raster, "gray", None) is not None:
            import cv2

            # The working raster is already downsampled. Measure before privacy masking.
            sharpness = float(cv2.Laplacian(raster.gray, cv2.CV_64F).var())
        return cls(
            edge_mask=np.asarray(raster.edge_mask, dtype=bool),
            orientation=np.asarray(raster.edge_orientation, dtype=np.float32),
            depth=np.asarray(raster.depth, dtype=np.float32),
            labels=labels,
            has_labels=bool(np.any(labels >= 0)),
            sharpness=sharpness, source_key=str(getattr(raster, "key", "")),
        )


def _camera_of(view: Any) -> Any:
    return getattr(view, "camera", view)


@dataclass
class _Cam:
    name: str
    R: np.ndarray
    t: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    center: np.ndarray
    view: Any

    @classmethod
    def of(cls, view: Any) -> "_Cam":
        camera = _camera_of(view)
        R = np.asarray(camera.rotation, dtype=np.float64).reshape(3, 3)
        t = np.asarray(camera.translation, dtype=np.float64).reshape(3)
        return cls(
            name=str(getattr(view, "name", getattr(camera, "name", ""))), R=R, t=t, fx=float(camera.fx),
            fy=float(camera.fy), cx=float(camera.cx), cy=float(camera.cy), width=int(camera.width),
            height=int(camera.height), center=-R.T @ t, view=view,
        )


# ---------------------------------------------------------------------------------------------------------- results
@dataclass
class _ViewStats:
    """Measurements of one element in one view (sums, so element totals are plain sums over views)."""

    px: int = 0
    dn: int = 0  # measured depth pixels (after foreground masking)
    da: int = 0  # agreeing
    df: int = 0  # model in front of the measured surface (not explained by a furniture hull)
    di: int = 0  # measured surface inside a furniture / vehicle hull (plausible simplified shape)
    dt: int = 0  # the ray passed the whole element (seen empty)
    db: int = 0  # model behind the measured surface (missing / too deep)
    d_rows: np.ndarray | None = None  # (k, 3) visible-side unit normals (metres)
    d_b: np.ndarray | None = None  # (k,) signed normal offsets, + = model in front (metres)
    d_med: float = 0.0
    es: int = 0  # visible edge samples
    em: int = 0  # with a direction-matched photo edge in reach
    eg: int = 0  # matched within the good tolerance
    e_rows: np.ndarray | None = None  # (k, 3) px per metre
    e_b: np.ndarray | None = None  # (k,) -offset px
    e_med_m: float = 0.0  # median |offset| of the matched samples (metres)
    e_px_m: float = 0.0  # median size of one working pixel at the samples (metres)
    sl: int = 0  # labelled pixels (valid label, not foreground)
    sm: int = 0  # labelled pixels of the element's own group
    bbox: tuple[int, int, int, int] | None = None  # raster px (x0, y0, x1, y1) of faces and edge samples
    front_bbox: tuple[int, int, int, int] | None = None

    @property
    def empty(self) -> bool:
        return self.px == 0 and self.es == 0


@dataclass
class OffsetEstimate:
    vector_m: list[float]
    magnitude_m: float
    consensus: bool
    agree_views: int
    informative_views: int
    confidence: float
    per_view: dict[str, list[float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"vector_m": [round(v, 3) for v in self.vector_m], "magnitude_m": round(self.magnitude_m, 3),
                "consensus": bool(self.consensus), "agree_views": int(self.agree_views),
                "informative_views": int(self.informative_views), "confidence": round(self.confidence, 3)}


@dataclass
class ElementResult:
    id: str
    type: str
    group: str
    views: int
    pixels: int
    depth_score: float | None
    front_share: float | None
    behind_share: float | None
    edge_score: float | None
    silhouette: float | None
    score: float | None
    depth_offset: OffsetEstimate | None
    edge_offset: OffsetEstimate | None
    seen_empty: bool
    seen_empty_views: int
    hotspots: list[dict[str, Any]] = field(default_factory=list)
    empty_share: float | None = None  # share of measured pixels whose ray passed the whole element

    def to_dict(self) -> dict[str, Any]:
        def r(value: float | None) -> float | None:
            return None if value is None else round(float(value), 4)

        return {
            "type": self.type, "group": self.group, "views": self.views, "pixels": self.pixels,
            "scores": {"depth": r(self.depth_score), "edges": r(self.edge_score), "silhouette": r(self.silhouette),
                       "total": r(self.score)},
            "front_share": r(self.front_share), "behind_share": r(self.behind_share), "empty_share": r(self.empty_share),
            "depth_offset": None if self.depth_offset is None else self.depth_offset.to_dict(),
            "edge_offset": None if self.edge_offset is None else self.edge_offset.to_dict(),
            "seen_empty": bool(self.seen_empty), "seen_empty_views": int(self.seen_empty_views),
            "hotspots": self.hotspots[:3],
        }


@dataclass
class RealismResult:
    kind: str
    views: int
    labelled_views: int
    elements: dict[str, ElementResult]
    silhouette_iou: dict[str, float]
    depth_score: float | None
    edge_score: float | None
    silhouette_score: float | None
    seen_empty: list[str]
    hotspots: list[dict[str, Any]]
    seconds: float
    geometry_digest: str = ""
    metres_per_unit: float = 1.0
    notes: list[str] = field(default_factory=list)
    sharp_views_digest: str = ""

    @property
    def score(self) -> float | None:
        """0..100 photo realism (weighted mean of the available measures)."""
        parts = [(self.depth_score, DEFAULT_SETTINGS.weight_depth), (self.edge_score, DEFAULT_SETTINGS.weight_edge),
                 (self.silhouette_score, DEFAULT_SETTINGS.weight_silhouette)]
        parts = [(value, weight) for value, weight in parts if value is not None]
        if not parts:
            return None
        return 100.0 * sum(value * weight for value, weight in parts) / sum(weight for _v, weight in parts)

    def check_scores(self) -> dict[str, float | None]:
        return {"depth": self.depth_score, "edges": self.edge_score, "silhouette": self.silhouette_score}

    def worst_elements(self, limit: int = 10) -> list[ElementResult]:
        rows = [item for item in self.elements.values() if item.score is not None]
        return sorted(rows, key=lambda item: (item.score, item.id))[:limit]

    def to_dict(self, *, scope: str = "") -> dict[str, Any]:
        def r(value: float | None) -> float | None:
            return None if value is None else round(float(value), 4)

        return {
            "version": REALISM_VERSION, "kind": self.kind, "scope": scope,
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "geometry_digest": self.geometry_digest, "metres_per_unit": round(self.metres_per_unit, 6),
            "views": self.views, "labelled_views": self.labelled_views,
            "sharp_views_digest": self.sharp_views_digest,
            "summary": {"realism_photo": r(self.score), "depth": r(self.depth_score), "edges": r(self.edge_score),
                        "silhouette": r(self.silhouette_score),
                        "silhouette_iou": {key: r(value) for key, value in self.silhouette_iou.items()},
                        "seen_empty": list(self.seen_empty)},
            "elements": {key: value.to_dict() for key, value in sorted(self.elements.items())},
            "hotspots": self.hotspots, "seconds": round(self.seconds, 3), "notes": list(self.notes),
        }


# ------------------------------------------------------------------------------------------------------- geometry
def geometry_digest(geometry: Any) -> str:
    digest = hashlib.sha1(REALISM_VERSION.encode())
    for name in ("faces", "edges"):
        array = np.ascontiguousarray(np.asarray(getattr(geometry, name, np.zeros(0)), dtype=np.float64))
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(np.round(array, 6).tobytes())
    for name in ("face_element_id", "face_kind", "edge_element_id", "edge_kind"):
        digest.update(json.dumps([str(v) for v in getattr(geometry, name, []) or []]).encode())
    return digest.hexdigest()


def _element_digests(geometry: Any) -> dict[str, str]:
    """Per element id a digest of its faces and edges (an edit changes the digest of the elements it touched)."""
    faces = np.asarray(getattr(geometry, "faces", np.zeros((0, 3, 3))), dtype=np.float64).reshape(-1, 3, 3)
    edges = np.asarray(getattr(geometry, "edges", np.zeros((0, 2, 3))), dtype=np.float64).reshape(-1, 2, 3)
    face_ids = [str(v) for v in getattr(geometry, "face_element_id", []) or []]
    edge_ids = [str(v) for v in getattr(geometry, "edge_element_id", []) or []]
    face_kinds = [str(v) for v in getattr(geometry, "face_kind", []) or []]
    by_face: dict[str, list[int]] = {}
    for index, element_id in enumerate(face_ids):
        by_face.setdefault(element_id, []).append(index)
    by_edge: dict[str, list[int]] = {}
    for index, element_id in enumerate(edge_ids):
        by_edge.setdefault(element_id, []).append(index)
    out: dict[str, str] = {}
    for element_id in set(by_face) | set(by_edge):
        digest = hashlib.sha1()
        fi = by_face.get(element_id, [])
        ei = by_edge.get(element_id, [])
        digest.update(np.round(faces[fi], 6).tobytes() if fi else b"-")
        digest.update(np.round(edges[ei], 6).tobytes() if ei else b"-")
        digest.update(",".join(face_kinds[i] for i in fi).encode())
        out[element_id] = digest.hexdigest()
    return out


class _Model:
    """Geometry re-ordered by element slot: faces / edges of one element are contiguous (``offsets``)."""

    def __init__(self, geometry: Any, kind: str, slots: dict[str, int]) -> None:
        faces = np.asarray(getattr(geometry, "faces", np.zeros((0, 3, 3))), dtype=np.float64).reshape(-1, 3, 3)
        edges = np.asarray(getattr(geometry, "edges", np.zeros((0, 2, 3))), dtype=np.float64).reshape(-1, 2, 3)
        face_ids = [str(v) for v in getattr(geometry, "face_element_id", []) or []]
        face_types = [str(v) for v in getattr(geometry, "face_element_type", []) or []]
        face_kinds = [str(v) for v in getattr(geometry, "face_kind", []) or []]
        edge_ids = [str(v) for v in getattr(geometry, "edge_element_id", []) or []]
        edge_types = [str(v) for v in getattr(geometry, "edge_element_type", []) or []]
        for element_id in list(dict.fromkeys(face_ids + edge_ids)):
            if element_id not in slots:
                slots[element_id] = len(slots)
        self.slots = slots
        self.slot_ids: dict[int, str] = {slot: element_id for element_id, slot in slots.items()}
        n_slots = max(slots.values(), default=-1) + 1
        face_slot = np.asarray([slots[i] for i in face_ids], dtype=np.int64)
        edge_slot = np.asarray([slots[i] for i in edge_ids], dtype=np.int64)
        face_order = np.argsort(face_slot, kind="stable")
        edge_order = np.argsort(edge_slot, kind="stable")
        self.faces = faces[face_order] if len(faces) else faces
        self.face_slot = face_slot[face_order] if len(face_slot) else face_slot
        self.edges = edges[edge_order] if len(edges) else edges
        self.edge_slot = edge_slot[edge_order] if len(edge_slot) else edge_slot
        self.face_offsets = np.zeros(n_slots + 1, dtype=np.int64)
        np.add.at(self.face_offsets, self.face_slot + 1, 1)
        self.face_offsets = np.cumsum(self.face_offsets)
        self.edge_offsets = np.zeros(n_slots + 1, dtype=np.int64)
        np.add.at(self.edge_offsets, self.edge_slot + 1, 1)
        self.edge_offsets = np.cumsum(self.edge_offsets)
        groups = [face_group(kind, face_kinds[i], face_types[i]) for i in face_order]
        self.face_group = np.asarray(groups, dtype=object)
        self.group_names = sorted(set(groups))
        self.face_group_index = np.asarray([self.group_names.index(g) for g in groups], dtype=np.int64)
        self.face_opening = np.asarray([g in OPENING_GROUPS for g in groups], dtype=bool)
        # single surfaces (floor, ceiling) have no depth extent: no far-face pass for them
        self.face_volumetric = np.asarray([g not in OPENING_GROUPS and g not in ("floor", "ceiling") for g in groups],
                                          dtype=bool)
        # per slot: type and dominant group
        self.slot_type: dict[int, str] = {}
        self.slot_group: dict[int, str] = {}
        for index in face_order:
            slot = slots[face_ids[index]]
            self.slot_type.setdefault(slot, face_types[index])
        for position, slot in enumerate(self.face_slot.tolist()):
            self.slot_group.setdefault(slot, groups[position])
        for index in edge_order:
            slot = slots[edge_ids[index]]
            self.slot_type.setdefault(slot, edge_types[index])
            self.slot_group.setdefault(slot, face_group(kind, "", edge_types[index]))
        if len(self.faces):
            normal = np.cross(self.faces[:, 1] - self.faces[:, 0], self.faces[:, 2] - self.faces[:, 0])
            length = np.linalg.norm(normal, axis=1)
            self.face_normal = normal / np.where(length > 1e-15, length, 1.0)[:, None]
        else:
            self.face_normal = np.zeros((0, 3))
        self.digests = _element_digests(geometry)
        self.n_slots = n_slots

    def faces_of(self, slot: int) -> slice:
        if slot + 1 >= len(self.face_offsets):
            return slice(0, 0)
        return slice(int(self.face_offsets[slot]), int(self.face_offsets[slot + 1]))

    def edges_of(self, slot: int) -> slice:
        if slot + 1 >= len(self.edge_offsets):
            return slice(0, 0)
        return slice(int(self.edge_offsets[slot]), int(self.edge_offsets[slot + 1]))

    def points_of(self, slot: int) -> np.ndarray:
        faces = self.faces[self.faces_of(slot)].reshape(-1, 3)
        edges = self.edges[self.edges_of(slot)].reshape(-1, 3)
        return np.vstack([faces, edges]) if len(faces) or len(edges) else np.zeros((0, 3))


# -------------------------------------------------------------------------------------------------------- rendering
def _clip_near(polygon: np.ndarray) -> np.ndarray | None:
    out: list[np.ndarray] = []
    for index in range(len(polygon)):
        current, previous = polygon[index], polygon[index - 1]
        current_in, previous_in = current[2] >= NEAR, previous[2] >= NEAR
        if current_in != previous_in:
            denominator = current[2] - previous[2]
            if abs(denominator) > 1e-15:
                t = (NEAR - previous[2]) / denominator
                out.append(previous + t * (current - previous))
        if current_in:
            out.append(current)
    return np.asarray(out) if len(out) >= 3 else None


def _raster_triangle(tri: np.ndarray, code: int, zbuf: np.ndarray, cbuf: np.ndarray,
                     region: tuple[int, int, int, int]) -> None:
    """Perspective-correct (1/z) rasterisation of one raster-space ``(x, y, z)`` triangle inside ``region``."""
    x, y, z = tri[:, 0], tri[:, 1], tri[:, 2]
    rx0, ry0, rx1, ry1 = region
    min_x = max(rx0, int(math.floor(float(x.min()))))
    max_x = min(rx1 - 1, int(math.ceil(float(x.max()))))
    min_y = max(ry0, int(math.floor(float(y.min()))))
    max_y = min(ry1 - 1, int(math.ceil(float(y.max()))))
    if max_x < min_x or max_y < min_y:
        return
    denominator = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
    if abs(denominator) <= 1e-12:
        return
    px = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
    py = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5
    w0 = ((y[1] - y[2]) * (px - x[2]) + (x[2] - x[1]) * (py - y[2])) / denominator
    w1 = ((y[2] - y[0]) * (px - x[2]) + (x[0] - x[2]) * (py - y[2])) / denominator
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
    if not inside.any():
        return
    inverse = w0 / z[0] + w1 / z[1] + w2 / z[2]
    depth = 1.0 / np.where(inverse > 0, inverse, 1e-12)
    existing = zbuf[min_y:max_y + 1, min_x:max_x + 1]
    update = inside & (depth < existing)
    if not update.any():
        return
    existing[update] = depth[update]
    cbuf[min_y:max_y + 1, min_x:max_x + 1][update] = code


def _project_faces(model: _Model, cam: _Cam, sx: float, sy: float, index: np.ndarray | None = None
                   ) -> tuple[tuple[np.ndarray, np.ndarray], list[tuple[int, np.ndarray]]]:
    """(indices of the faces fully in front of the camera with their raster triangles, clipped faces as polygons)."""
    faces = model.faces if index is None else model.faces[index]
    ids = np.arange(len(model.faces)) if index is None else np.asarray(index)
    if len(faces) == 0:
        return (np.zeros((0,), dtype=np.int64), np.zeros((0, 3, 3))), []
    camera = faces.reshape(-1, 3) @ cam.R.T + cam.t
    camera = camera.reshape(-1, 3, 3)
    z = camera[:, :, 2]
    front = np.all(z >= NEAR, axis=1)
    partial = (~front) & np.any(z >= NEAR, axis=1)
    clipped: list[tuple[int, np.ndarray]] = []
    for position in np.flatnonzero(partial):
        polygon = _clip_near(camera[position])
        if polygon is not None:
            raster = np.column_stack([(cam.fx * polygon[:, 0] / polygon[:, 2] + cam.cx) * sx,
                                      (cam.fy * polygon[:, 1] / polygon[:, 2] + cam.cy) * sy, polygon[:, 2]])
            clipped.append((int(ids[position]), raster))
    good = camera[front]
    raster = np.empty_like(good)
    raster[:, :, 0] = (cam.fx * good[:, :, 0] / good[:, :, 2] + cam.cx) * sx
    raster[:, :, 1] = (cam.fy * good[:, :, 1] / good[:, :, 2] + cam.cy) * sy
    raster[:, :, 2] = good[:, :, 2]
    return (ids[front], raster), clipped


CHUNK_PIXELS = 1_500_000


def _candidates(tris: np.ndarray, region: tuple[int, int, int, int], width: int):
    """Vectorised scanline rasterisation (perspective-correct depth): yields ``(linear pixel, depth, triangle index)``
    chunks of exactly the pixel centres inside the raster-space triangles ``tris`` (T, 3, 3), limited to ``region``."""
    if len(tris) == 0:
        return
    rx0, ry0, rx1, ry1 = region
    X, Y, Z = tris[:, :, 0], tris[:, :, 1], tris[:, :, 2]
    y0 = np.maximum(ry0, np.ceil(Y.min(axis=1) - 0.5).astype(np.int64))
    y1 = np.minimum(ry1 - 1, np.floor(Y.max(axis=1) - 0.5).astype(np.int64))
    den = (Y[:, 1] - Y[:, 2]) * (X[:, 0] - X[:, 2]) + (X[:, 2] - X[:, 1]) * (Y[:, 0] - Y[:, 2])
    ok = (y1 >= y0) & (np.abs(den) > 1e-12) & np.all(Z > 0, axis=1) & (X.max(axis=1) >= rx0) & (X.min(axis=1) <= rx1)
    index = np.flatnonzero(ok)
    if len(index) == 0:
        return
    safe = np.where(ok, den, 1.0)
    A0 = (Y[:, 1] - Y[:, 2]) / safe
    B0 = (X[:, 2] - X[:, 1]) / safe
    A1 = (Y[:, 2] - Y[:, 0]) / safe
    B1 = (X[:, 0] - X[:, 2]) / safe
    iz = 1.0 / np.where(Z > 0, Z, 1.0)
    rows = (y1 - y0 + 1)[index]
    t_rows = np.repeat(index, rows)
    row_y = y0[t_rows] + (np.arange(int(rows.sum()), dtype=np.int64) - np.repeat(np.cumsum(rows) - rows, rows))
    yc = row_y + 0.5
    lo = np.full(len(t_rows), np.inf)
    hi = np.full(len(t_rows), -np.inf)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        xa, ya, xb, yb = X[t_rows, a], Y[t_rows, a], X[t_rows, b], Y[t_rows, b]
        dy = yb - ya
        valid = (np.abs(dy) > 1e-12) & (yc >= np.minimum(ya, yb)) & (yc <= np.maximum(ya, yb))
        x = xa + (yc - ya) * (xb - xa) / np.where(valid, dy, 1.0)
        lo = np.where(valid, np.minimum(lo, x), lo)
        hi = np.where(valid, np.maximum(hi, x), hi)
    finite = np.isfinite(lo) & np.isfinite(hi)
    x0 = np.where(finite, np.ceil(np.clip(lo, rx0 - 1, rx1 + 1) - 0.5), 1).astype(np.int64)
    x1 = np.where(finite, np.floor(np.clip(hi, rx0 - 1, rx1 + 1) - 0.5), 0).astype(np.int64)
    x0 = np.maximum(x0, rx0)
    x1 = np.minimum(x1, rx1 - 1)
    span = np.maximum(x1 - x0 + 1, 0)
    keep = span > 0
    t_rows, row_y, x0, span = t_rows[keep], row_y[keep], x0[keep], span[keep]
    if len(span) == 0:
        return
    bounds = np.cumsum(span)
    start = 0
    while start < len(span):
        limit = (bounds[start - 1] if start else 0) + CHUNK_PIXELS
        stop = max(start + 1, int(np.searchsorted(bounds, limit, side="right")))
        counts = span[start:stop]
        t = np.repeat(t_rows[start:stop], counts)
        px = np.repeat(x0[start:stop], counts) + (np.arange(int(counts.sum()), dtype=np.int64)
                                                   - np.repeat(np.cumsum(counts) - counts, counts))
        py = np.repeat(row_y[start:stop], counts)
        start = stop
        dx = px + 0.5 - X[t, 2]
        dy = py + 0.5 - Y[t, 2]
        w0 = A0[t] * dx + B0[t] * dy
        w1 = A1[t] * dx + B1[t] * dy
        inverse = iz[t, 2] + w0 * (iz[t, 0] - iz[t, 2]) + w1 * (iz[t, 1] - iz[t, 2])
        depth = 1.0 / np.maximum(inverse, 1e-12)
        yield py * width + px, depth, t


def _resolve_near(lin: np.ndarray, depth: np.ndarray, codes: np.ndarray, zbuf: np.ndarray, cbuf: np.ndarray) -> None:
    flat_z = zbuf.reshape(-1)
    flat_c = cbuf.reshape(-1)
    depth = depth.astype(np.float32)
    better = depth < flat_z[lin]
    if not better.any():
        return
    lin, depth, codes = lin[better], depth[better], codes[better]
    np.minimum.at(flat_z, lin, depth)
    win = depth == flat_z[lin]
    flat_c[lin[win]] = codes[win]


def _triangles(model: _Model, cam: _Cam, sx: float, sy: float, region: tuple[int, int, int, int],
               index: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(raster triangles (T, 3, 3), face index per triangle) of the faces in front of the camera overlapping region."""
    (front_ids, front_raster), clipped = _project_faces(model, cam, sx, sy, index)
    rx0, ry0, rx1, ry1 = region
    if len(front_ids):
        xs, ys = front_raster[:, :, 0], front_raster[:, :, 1]
        keep = (xs.max(axis=1) >= rx0) & (xs.min(axis=1) <= rx1) & (ys.max(axis=1) >= ry0) & (ys.min(axis=1) <= ry1)
        front_ids, front_raster = front_ids[keep], front_raster[keep]
    tris = [front_raster]
    ids = [front_ids]
    for face_id, polygon in clipped:
        fan = np.asarray([[polygon[0], polygon[corner], polygon[corner + 1]] for corner in range(1, len(polygon) - 1)])
        tris.append(fan)
        ids.append(np.full(len(fan), face_id, dtype=np.int64))
    tris = [item for item in tris if len(item)]
    ids = [item for item in ids if len(item)]
    if not tris:
        return np.zeros((0, 3, 3)), np.zeros(0, dtype=np.int64)
    return np.concatenate(tris), np.concatenate(ids)


def _codes(model: _Model, faces: np.ndarray) -> np.ndarray:
    slots = model.face_slot[faces]
    return ((slots << CODE_SHIFT) | (faces - model.face_offsets[slots])).astype(np.int32)


def _render(model: _Model, cam: _Cam, shape: tuple[int, int], sx: float, sy: float, opening_tol: float,
            zbuf: np.ndarray, cbuf: np.ndarray, region: tuple[int, int, int, int],
            index: np.ndarray | None = None, thick: np.ndarray | None = None) -> None:
    """Draw the faces (all, or ``index``) into ``zbuf`` / ``cbuf`` inside ``region``; opening faces in a second pass
    win the pixel when they lie at most ``opening_tol`` (camera units) behind the solid surface.  ``thick`` receives
    the depth extent (far face - near face) of the winning element at each pixel (0 for single surfaces)."""
    height, width = shape
    tris, faces = _triangles(model, cam, sx, sy, region, index)
    if len(tris) == 0:
        return
    opening = model.face_opening[faces]
    solid_tris, solid_faces = tris[~opening], faces[~opening]
    solid_codes = _codes(model, solid_faces)
    solid_volumetric = model.face_volumetric[solid_faces]
    keep: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    stored = 0
    for lin, depth, t in _candidates(solid_tris, region, width):
        _resolve_near(lin, depth, solid_codes[t], zbuf, cbuf)
        if thick is not None and stored < 4 * CHUNK_PIXELS:
            volume = solid_volumetric[t]
            keep.append((lin[volume], depth[volume], t[volume]))
            stored += int(volume.sum())
    if thick is not None:
        x0, y0, x1, y1 = region
        far = np.zeros_like(zbuf)
        flat_far = far.reshape(-1)
        flat_c = cbuf.reshape(-1)
        source = keep if stored < 4 * CHUNK_PIXELS else _candidates(solid_tris, region, width)
        tri_slot = model.face_slot[solid_faces]
        volumetric = model.face_volumetric[solid_faces]
        for lin, depth, t in source:
            own = volumetric[t] & ((flat_c[lin] >> CODE_SHIFT) == tri_slot[t])
            if not own.any():
                continue
            np.maximum.at(flat_far, lin[own], depth[own].astype(np.float32))
        sub_far = far[y0:y1, x0:x1]
        sub_z = zbuf[y0:y1, x0:x1]
        extent = np.where(np.isfinite(sub_z) & (sub_far > sub_z), sub_far - sub_z, 0.0)
        thick[y0:y1, x0:x1] = extent.astype(thick.dtype)
    if opening.any():
        x0, y0, x1, y1 = region
        oz = np.full((height, width), np.inf, dtype=np.float32)
        oc = np.full((height, width), -1, dtype=np.int32)
        open_tris, open_faces = tris[opening], faces[opening]
        open_codes = _codes(model, open_faces)
        for lin, depth, t in _candidates(open_tris, region, width):
            _resolve_near(lin, depth, open_codes[t], oz, oc)
        sub_oz, sub_oc = oz[y0:y1, x0:x1], oc[y0:y1, x0:x1]
        sub_z, sub_c = zbuf[y0:y1, x0:x1], cbuf[y0:y1, x0:x1]
        win = (sub_oc >= 0) & (sub_oz <= sub_z + opening_tol)
        sub_c[win] = sub_oc[win]
        sub_z[win] = np.minimum(sub_z[win], sub_oz[win])
        if thick is not None:
            thick[y0:y1, x0:x1][win] = 0


def _code(model: _Model, face_index: int) -> int:
    slot = int(model.face_slot[face_index])
    local = int(face_index - model.face_offsets[slot])
    return (slot << CODE_SHIFT) | local


def _decode(model: _Model, codes: np.ndarray) -> np.ndarray:
    """Face indices of the current model for pixel codes (``-1`` for an empty pixel or a stale code)."""
    codes = np.asarray(codes, dtype=np.int64)
    slots = codes >> CODE_SHIFT
    local = codes & CODE_MASK
    valid = (codes >= 0) & (slots < model.n_slots)
    out = np.full(codes.shape, -1, dtype=np.int64)
    if valid.any():
        start = model.face_offsets[slots[valid]]
        stop = model.face_offsets[slots[valid] + 1]
        index = start + local[valid]
        ok = index < stop
        values = np.full(index.shape, -1, dtype=np.int64)
        values[ok] = index[ok]
        out[valid] = values
    return out


# ----------------------------------------------------------------------------------------------------------- solving
def _solve(A: np.ndarray, b: np.ndarray, huber: float, iterations: int = 6) -> np.ndarray:
    """Robust (Huber IRLS) least squares with a small ridge (minimum-norm in unobserved directions)."""
    if len(A) == 0:
        return np.zeros(3)
    weights = np.ones(len(A))
    delta = np.zeros(3)
    for _ in range(iterations):
        Aw = A * weights[:, None]
        normal = A.T @ Aw
        ridge = 1e-3 * float(np.trace(normal)) / 3.0 + 1e-12
        delta = np.linalg.solve(normal + ridge * np.eye(3), Aw.T @ b)
        residual = np.abs(A @ delta - b)
        weights = np.where(residual <= huber, 1.0, huber / np.maximum(residual, 1e-12))
    return delta


def _consensus(per_view: dict[str, tuple[np.ndarray, np.ndarray]], huber: float, min_offset_m: float,
               to_metres: Callable[[np.ndarray, np.ndarray], float] | None = None) -> OffsetEstimate | None:
    """Global offset (each view weighted equally) plus the views that agree with it in direction and size."""
    usable = {name: (A, b) for name, (A, b) in per_view.items() if A is not None and len(A) >= 3}
    if not usable:
        return None
    rows, values = [], []
    for A, b in usable.values():
        weight = 1.0 / math.sqrt(len(A))
        rows.append(A * weight)
        values.append(b * weight)
    global_delta = _solve(np.vstack(rows), np.concatenate(values), huber)
    magnitude = float(np.linalg.norm(global_delta))
    direction = global_delta / magnitude if magnitude > 1e-12 else np.zeros(3)
    agree = informative = 0
    per: dict[str, list[float]] = {}
    for name, (A, b) in usable.items():
        unit = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
        if magnitude > 1e-12 and float(np.mean((unit @ direction) ** 2)) < 0.15:
            continue  # this view cannot see the offset direction
        informative += 1
        delta = _solve(A, b, huber, iterations=3)
        per[name] = [float(v) for v in delta]
        along = float(delta @ direction) if magnitude > 1e-12 else 0.0
        if magnitude >= min_offset_m and along >= max(0.5 * magnitude, 0.5 * min_offset_m):
            agree += 1
    need = 2 if informative <= 3 else 3
    consensus = magnitude >= min_offset_m and agree >= need and agree >= 0.5 * informative
    confidence = 0.0 if informative == 0 else (agree / informative) * min(1.0, agree / 3.0)
    return OffsetEstimate([float(v) for v in global_delta], magnitude, bool(consensus), agree, informative,
                          float(confidence), per)


# -------------------------------------------------------------------------------------------------------- view state
@dataclass
class _View:
    cam: _Cam
    raster: ViewRaster
    sx: float  # working raster px per original px
    sy: float
    bdepth: np.ndarray = field(default_factory=lambda: np.zeros((1, 1), np.float32))  # buffer-size measured depth
    blabels: np.ndarray = field(default_factory=lambda: np.full((1, 1), -1, np.int16))
    bsx: float = 1.0  # buffer px per original px
    bsy: float = 1.0
    zbuf: np.ndarray | None = None
    cbuf: np.ndarray | None = None
    thick: np.ndarray | None = None
    stats: dict[int, _ViewStats] = field(default_factory=dict)
    group_counts: dict[str, list[int]] = field(default_factory=dict)  # group -> [intersection, union]

    @property
    def name(self) -> str:
        return self.cam.name

    @property
    def bshape(self) -> tuple[int, int]:
        return self.bdepth.shape  # type: ignore[return-value]


def _subsample(index: np.ndarray, limit: int) -> np.ndarray:
    if len(index) <= limit:
        return index
    return index[np.linspace(0, len(index) - 1, limit).astype(np.int64)]


def _bbox(xs: np.ndarray, ys: np.ndarray) -> tuple[int, int, int, int] | None:
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _union_box(a: tuple[int, int, int, int] | None, b: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


class RealismState:
    """Per-view rasters, model buffers and per-element results; :meth:`rescore` re-measures only affected views."""

    def __init__(self, geometry: Any, views: Iterable[Any], *, kind: str, metres_per_unit: float = 1.0,
                 raster_provider: Callable[[Any], Any] | None = None, settings: RealismSettings | None = None,
                 keep_buffers: bool = True, rasters: dict[str, Any] | None = None) -> None:
        self.kind = "outdoor" if str(kind).lower() == "outdoor" else "indoor"
        self.settings = settings or DEFAULT_SETTINGS
        self.mpu = float(metres_per_unit) if metres_per_unit and metres_per_unit > 0 else 1.0
        self.keep_buffers = bool(keep_buffers)
        self.label_groups, self.foreground = label_tables(self.kind)
        self._slots: dict[str, int] = {}
        self.model = _Model(geometry, self.kind, self._slots)
        self.geometry = geometry
        self.digest = geometry_digest(geometry)
        self.views: list[_View] = []
        self.notes: list[str] = []
        self.last_touched: list[str] = []
        self.last_seconds = 0.0
        self.result: RealismResult | None = None
        self._dirty: set[int] = set()
        self._element_cache: dict[int, ElementResult] = {}
        provider = raster_provider
        sharpness = []
        for view in views:
            name = str(getattr(view, "name", ""))
            raw = rasters.get(name) if rasters is not None else None
            if raw is None and provider is not None:
                try:
                    raw = provider(view)
                except Exception as error:  # noqa: BLE001 - one unreadable view only loses that view
                    LOGGER.info("realism: raster of %s unavailable (%s)", name, error)
                    raw = None
            if raw is None:
                continue
            raster = raw if isinstance(raw, ViewRaster) else ViewRaster.from_working(raw)
            sharpness.append({"file": name, "flight": str(Path(name).parent), "sharpness": raster.sharpness,
                              "key": raster.source_key})
            cam = _Cam.of(view)
            height, width = raster.shape
            step = max(1, int(self.settings.render_step))
            bdepth = np.ascontiguousarray(raster.depth[::step, ::step])
            blabels = np.ascontiguousarray(raster.labels[::step, ::step])
            # keep only what the measures read: full-size edges / orientation, buffer-size depth / labels
            raster = ViewRaster(edge_mask=raster.edge_mask, orientation=raster.orientation.astype(np.float16),
                                depth=bdepth, labels=blabels, has_labels=raster.has_labels)
            self.views.append(_View(cam, raster, width / float(cam.width), height / float(cam.height), bdepth, blabels,
                                    bdepth.shape[1] / float(cam.width), bdepth.shape[0] / float(cam.height)))
        self.sharp_views_digest = ""
        if sharpness:
            from samcloud.drone.dataset_report import find_blurry

            blurred = {row["file"] for row in find_blurry(sharpness)}
            if blurred:
                self.views = [view for view in self.views if view.name not in blurred]
                self.notes.append(f"Excluded {len(blurred)} blurry photos from realism measurements.")
            usable = [row for row in sharpness if row["file"] not in blurred]
            if usable and all(row["sharpness"] is not None and math.isfinite(row["sharpness"]) for row in usable):
                sources = sorted((row["file"], row["key"]) for row in usable)
                self.sharp_views_digest = hashlib.sha256(json.dumps(sources).encode()).hexdigest()
        self.view_by_name = {view.name: view for view in self.views}

    # ---------------------------------------------------------------------------------------------------- helpers
    def _tol_units(self, metres: float) -> float:
        return metres / self.mpu

    def _labels_group_index(self, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(group index per pixel into model.group_names or -1, foreground mask)."""
        lut = np.full(256, -1, dtype=np.int64)
        for code, group in self.label_groups.items():
            if group in self.model.group_names:
                lut[code] = self.model.group_names.index(group)
        values = labels.astype(np.int64)
        index = np.where(values >= 0, lut[np.clip(values, 0, 255)], -1)
        foreground = np.isin(values, list(self.foreground)) if self.foreground else np.zeros(values.shape, bool)
        return index, foreground

    # ------------------------------------------------------------------------------------------------- measuring
    def _render_view(self, view: _View) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        height, width = view.bshape
        zbuf = np.full((height, width), np.inf, dtype=np.float32)
        cbuf = np.full((height, width), -1, dtype=np.int32)
        thick = np.zeros((height, width), dtype=np.float32)
        _render(self.model, view.cam, (height, width), view.bsx, view.bsy, self._tol_units(self.settings.opening_tol_m),
                zbuf, cbuf, (0, 0, width, height), thick=thick)
        return zbuf, cbuf, thick

    def _pixel_stats(self, view: _View, zbuf: np.ndarray, cbuf: np.ndarray, thick: np.ndarray,
                     slots: set[int] | None) -> dict[int, _ViewStats]:
        """Depth agreement + silhouette of the elements (``None`` = all) visible in one view."""
        settings = self.settings
        model = self.model
        codes = cbuf
        mask = codes >= 0
        if slots is not None:
            slot_map = codes >> CODE_SHIFT
            wanted = np.zeros(model.n_slots + 1, dtype=bool)
            for slot in slots:
                if slot < model.n_slots:
                    wanted[slot] = True
            mask &= wanted[np.clip(slot_map, 0, model.n_slots)]
        ys, xs = np.nonzero(mask)
        out: dict[int, _ViewStats] = {}
        if len(ys) == 0:
            return out
        if settings.pixel_stride > 1:
            keep = ((ys + xs) % settings.pixel_stride) == 0
            ys, xs = ys[keep], xs[keep]
        face = _decode(model, codes[ys, xs])
        ok = face >= 0
        ys, xs, face = ys[ok], xs[ok], face[ok]
        if len(face) == 0:
            return out
        slot = model.face_slot[face]
        z = zbuf[ys, xs].astype(np.float64)
        extent_m = thick[ys, xs].astype(np.float64) * self.mpu
        d = view.bdepth[ys, xs].astype(np.float64)
        labels = view.blabels[ys, xs]
        label_group, foreground = self._labels_group_index(labels)
        own_group = model.face_group_index[face]
        opening = model.face_opening[face]
        cam = view.cam
        u = (xs + 0.5) / view.bsx
        v = (ys + 0.5) / view.bsy
        ray = np.column_stack([(u - cam.cx) / cam.fx, (v - cam.cy) / cam.fy, np.ones(len(u))])
        n_world = model.face_normal[face]
        n_cam = n_world @ cam.R.T
        dot = np.einsum("ij,ij->i", n_cam, ray)
        visible_normal = n_world * np.where(dot < 0, 1.0, -1.0)[:, None]
        cos = np.abs(dot)
        diff_m = (d - z) * self.mpu
        d_m = d * self.mpu
        tol = settings.depth_abs_tol_m + settings.depth_rel_tol * d_m
        has_depth = (d > 0) & ~opening
        foreground_hit = foreground & ~np.isin(own_group, [model.group_names.index(g) for g in SOLID_FOREGROUND_GROUPS
                                                           if g in model.group_names])
        occluder = (diff_m < -tol) & (label_group >= 0) & (label_group != own_group) & ~opening
        measured = has_depth & ~foreground_hit & ~occluder
        agree = measured & (np.abs(diff_m) <= tol)
        hull_groups = [model.group_names.index(g) for g in SOLID_FOREGROUND_GROUPS if g in model.group_names]
        hull = np.isin(own_group, hull_groups)
        beyond = measured & (diff_m > tol)
        through = beyond & (diff_m > extent_m + tol)  # the ray passed the whole element: seen empty
        inside = beyond & ~through & hull  # a furniture hull around a smaller real object
        front = beyond & ~inside
        behind = measured & (diff_m < -tol)
        offset = diff_m * cos  # + = model surface in front of the measured surface (along its visible normal)
        window = measured & (np.abs(diff_m) <= settings.depth_window_m)
        labelled = (labels >= 1) & ~foreground
        same = labelled & (label_group == own_group)
        order = np.argsort(slot, kind="stable")
        slot_sorted = slot[order]
        starts = np.flatnonzero(np.r_[True, slot_sorted[1:] != slot_sorted[:-1]])
        ends = np.r_[starts[1:], len(slot_sorted)]
        for start, end in zip(starts, ends):
            index = order[start:end]
            s = int(slot_sorted[start])
            stats = _ViewStats()
            stats.px = int(len(index))
            stats.dn = int(measured[index].sum())
            stats.da = int(agree[index].sum())
            stats.df = int(front[index].sum())
            stats.di = int(inside[index].sum())
            stats.dt = int(through[index].sum())
            stats.db = int(behind[index].sum())
            rows = index[window[index]]
            if len(rows):
                rows = _subsample(rows, settings.max_rows)
                stats.d_rows = visible_normal[rows].astype(np.float32)
                stats.d_b = offset[rows].astype(np.float32)
                stats.d_med = float(np.median(offset[rows]))
            stats.sl = int(labelled[index].sum()) if view.raster.has_labels else 0
            stats.sm = int(same[index].sum()) if view.raster.has_labels else 0
            stats.bbox = _bbox(xs[index], ys[index])
            front_index = index[through[index]]
            stats.front_bbox = _bbox(xs[front_index], ys[front_index])
            out[s] = stats
        return out

    def _edge_stats(self, view: _View, zbuf: np.ndarray, slots: set[int] | None) -> dict[int, _ViewStats]:
        """Direction-matched edge alignment of the model edges of the elements (``None`` = all) in one view."""
        settings = self.settings
        model = self.model
        if slots is None:
            index = np.arange(len(model.edges))
        else:
            parts = [np.arange(model.edges_of(s).start, model.edges_of(s).stop) for s in sorted(slots)
                     if s < model.n_slots]
            index = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        out: dict[int, _ViewStats] = {}
        if len(index) == 0:
            return out
        cam = view.cam
        height, width = view.raster.shape
        edges = model.edges[index]
        a = edges[:, 0] @ cam.R.T + cam.t
        b = edges[:, 1] @ cam.R.T + cam.t
        in_a, in_b = a[:, 2] >= NEAR, b[:, 2] >= NEAR
        keep = in_a | in_b
        a, b, index = a[keep], b[keep], index[keep]
        if len(index) == 0:
            return out
        # clip to the near plane
        for target, inside, other in ((a, in_a[keep], b), (b, in_b[keep], a)):
            outside = ~inside
            if outside.any():
                t = (NEAR - other[outside, 2]) / (target[outside, 2] - other[outside, 2])
                target[outside] = other[outside] + t[:, None] * (target[outside] - other[outside])
        fx_w, fy_w = cam.fx * view.sx, cam.fy * view.sy
        cx_w, cy_w = cam.cx * view.sx, cam.cy * view.sy
        ua, va = fx_w * a[:, 0] / a[:, 2] + cx_w, fy_w * a[:, 1] / a[:, 2] + cy_w
        ub, vb = fx_w * b[:, 0] / b[:, 2] + cx_w, fy_w * b[:, 1] / b[:, 2] + cy_w
        length = np.hypot(ub - ua, vb - va)
        on_screen = ~((np.maximum(ua, ub) < 0) | (np.minimum(ua, ub) > width) | (np.maximum(va, vb) < 0)
                      | (np.minimum(va, vb) > height))
        a, b, index, length = a[on_screen], b[on_screen], index[on_screen], length[on_screen]
        if len(index) == 0:
            return out
        counts = np.clip(np.ceil(length / settings.edge_step_px).astype(np.int64), 2, settings.edge_max_samples)
        owner = np.repeat(np.arange(len(index)), counts)
        first = np.repeat(np.cumsum(counts) - counts, counts)
        position = np.arange(len(owner)) - first
        t = (position + 0.5) / np.repeat(counts, counts)
        D = b - a
        P = a[owner] + t[:, None] * D[owner]
        X, Y, Z = P[:, 0], P[:, 1], P[:, 2]
        good_z = Z >= NEAR
        u = fx_w * X / np.where(good_z, Z, 1.0) + cx_w
        v = fy_w * Y / np.where(good_z, Z, 1.0) + cy_w
        inside = good_z & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        owner, P, u, v, X, Y, Z = owner[inside], P[inside], u[inside], v[inside], X[inside], Y[inside], Z[inside]
        if len(owner) == 0:
            return out
        Dw = D[owner]
        du = fx_w * (Dw[:, 0] * Z - X * Dw[:, 2]) / (Z * Z)
        dv = fy_w * (Dw[:, 1] * Z - Y * Dw[:, 2]) / (Z * Z)
        norm = np.hypot(du, dv)
        valid = norm > 1e-9
        owner, u, v, X, Y, Z, du, dv, norm = (arr[valid] for arr in (owner, u, v, X, Y, Z, du, dv, norm))
        if len(owner) == 0:
            return out
        tu, tv = du / norm, dv / norm
        nu, nv = -tv, tu
        bh, bw = zbuf.shape
        ibu = np.clip((u * bw / width).astype(np.int64), 0, bw - 1)
        ibv = np.clip((v * bh / height).astype(np.int64), 0, bh - 1)
        z_m = Z * self.mpu
        # model self-occlusion (buffer) and scene occlusion (measured depth)
        visible = Z <= zbuf[ibv, ibu] + (0.05 + 0.01 * z_m) / self.mpu
        measured = view.bdepth[ibv, ibu].astype(np.float64)
        scene_hidden = (measured > 0) & (measured < Z - (settings.occlusion_abs_m + settings.occlusion_rel * z_m) / self.mpu)
        visible &= ~scene_hidden
        R = settings.edge_search_px
        offsets = np.arange(-R, R + 1, dtype=np.float64)
        order = np.argsort(np.abs(offsets), kind="stable")
        offsets = offsets[order]
        su = np.floor(u[:, None] + offsets[None, :] * nu[:, None]).astype(np.int64)
        sv = np.floor(v[:, None] + offsets[None, :] * nv[:, None]).astype(np.int64)
        in_img = (su >= 0) & (su < width) & (sv >= 0) & (sv < height)
        su_c, sv_c = np.clip(su, 0, width - 1), np.clip(sv, 0, height - 1)
        is_edge = view.raster.edge_mask[sv_c, su_c] & in_img
        normal_angle = np.mod(np.arctan2(nv, nu), np.pi)
        diff = np.abs(np.mod(view.raster.orientation[sv_c, su_c] - normal_angle[:, None] + np.pi / 2.0, np.pi) - np.pi / 2.0)
        match = is_edge & (diff <= math.radians(settings.edge_angle_deg))
        any_match = match.any(axis=1)
        first_hit = np.argmax(match, axis=1)
        k = offsets[first_hit]
        # ambiguous: -|k| and +|k| both match at the nearest distance (sorted order: 0, -1, 1, -2, 2, ...)
        mirror = np.clip(first_hit + 1, 0, len(offsets) - 1)
        ambiguous = any_match & (k < 0) & match[np.arange(len(k)), mirror] & (offsets[mirror] == -k)
        matched = visible & any_match & ~ambiguous
        px_metres = Z * self.mpu / (0.5 * (fx_w + fy_w))
        good = matched & (np.abs(k) * px_metres <= np.maximum(settings.edge_good_m, 1.5 * px_metres))
        # constraint rows: nrm . (J delta) = -k ; J in raster px per world unit, converted to px per metre
        Ru, Rv, Rz = cam.R[0], cam.R[1], cam.R[2]
        Ju = fx_w * (Ru[None, :] / Z[:, None] - (X / (Z * Z))[:, None] * Rz[None, :])
        Jv = fy_w * (Rv[None, :] / Z[:, None] - (Y / (Z * Z))[:, None] * Rz[None, :])
        A = (nu[:, None] * Ju + nv[:, None] * Jv) / self.mpu
        rhs = -k
        sample_slot = model.edge_slot[index[owner]]
        order = np.argsort(sample_slot, kind="stable")
        slot_sorted = sample_slot[order]
        starts = np.flatnonzero(np.r_[True, slot_sorted[1:] != slot_sorted[:-1]])
        ends = np.r_[starts[1:], len(slot_sorted)]
        for start, end in zip(starts, ends):
            rows = order[start:end]
            s = int(slot_sorted[start])
            stats = _ViewStats()
            vis = rows[visible[rows]]
            stats.es = int(len(vis))
            stats.em = int(matched[rows].sum())
            stats.eg = int(good[rows].sum())
            m_rows = rows[matched[rows]]
            if len(m_rows):
                m_rows = _subsample(m_rows, settings.max_rows)
                stats.e_rows = A[m_rows].astype(np.float32)
                stats.e_b = rhs[m_rows].astype(np.float32)
                stats.e_med_m = float(np.median(np.abs(k[m_rows]) * px_metres[m_rows]))
                stats.e_px_m = float(np.median(px_metres[m_rows]))
            if len(vis):
                stats.bbox = _bbox(ibu[vis], ibv[vis])
            out[s] = stats
        return out

    def _group_counts(self, view: _View, cbuf: np.ndarray, region: tuple[int, int, int, int] | None = None) -> dict[str, list[int]]:
        if not view.raster.has_labels:
            return {}
        if region is None:
            region = (0, 0, cbuf.shape[1], cbuf.shape[0])
        x0, y0, x1, y1 = region
        codes = cbuf[y0:y1, x0:x1]
        labels = view.blabels[y0:y1, x0:x1]
        label_group, foreground = self._labels_group_index(labels)
        valid = (labels >= 1) & ~foreground
        face = _decode(self.model, codes)
        model_group = np.where(face >= 0, self.model.face_group_index[np.clip(face, 0, None)], -1)
        out: dict[str, list[int]] = {}
        for group in SILHOUETTE_GROUPS[self.kind]:
            if group not in self.model.group_names:
                continue
            gi = self.model.group_names.index(group)
            m = (model_group == gi) & valid
            g = (label_group == gi) & valid
            out[group] = [int((m & g).sum()), int((m | g).sum())]
        return out

    def _measure_view(self, view: _View, slots: set[int] | None = None) -> None:
        zbuf, cbuf, thick = self._render_view(view)
        pixel = self._pixel_stats(view, zbuf, cbuf, thick, slots)
        edge = self._edge_stats(view, zbuf, slots)
        merged: dict[int, _ViewStats] = {}
        for slot in set(pixel) | set(edge):
            stats = pixel.get(slot) or _ViewStats()
            e = edge.get(slot)
            if e is not None:
                stats.es, stats.em, stats.eg = e.es, e.em, e.eg
                stats.e_rows, stats.e_b, stats.e_med_m, stats.e_px_m = e.e_rows, e.e_b, e.e_med_m, e.e_px_m
                stats.bbox = _union_box(stats.bbox, e.bbox)
            merged[slot] = stats
        if slots is None:
            view.stats = {slot: stats for slot, stats in merged.items() if not stats.empty}
            view.group_counts = self._group_counts(view, cbuf)
        else:
            for slot in slots:
                view.stats.pop(slot, None)
            view.stats.update({slot: stats for slot, stats in merged.items() if not stats.empty})
        if self.keep_buffers:
            view.zbuf, view.cbuf, view.thick = zbuf, cbuf, thick
        else:
            view.zbuf = view.cbuf = view.thick = None

    # ---------------------------------------------------------------------------------------------------- public
    def full(self) -> RealismResult:
        """Measure every view from scratch."""
        started = time.perf_counter()
        self._element_cache.clear()
        for view in self.views:
            self._measure_view(view)
        self.last_touched = [view.name for view in self.views]
        self.result = self._aggregate(time.perf_counter() - started)
        return self.result

    def visibility(self) -> dict[str, list[str]]:
        """Element id -> names of the views it appears in (faces or edge samples)."""
        out: dict[str, list[str]] = {}
        for view in self.views:
            for slot in view.stats:
                out.setdefault(self.model.slot_ids.get(slot, str(slot)), []).append(view.name)
        return out

    def update_geometry(self, geometry: Any) -> set[str]:
        """Re-measure after an edit given only the new geometry (the changed elements are found by digest)."""
        new_digests = _element_digests(geometry)
        old_digests = self.model.digests
        changed = {key for key in set(new_digests) | set(old_digests) if new_digests.get(key) != old_digests.get(key)}
        self.rescore(changed, geometry=geometry)
        return changed

    def rescore(self, changed_ids: Iterable[str], geometry: Any | None = None) -> RealismResult:
        """Re-measure the views that can see the changed elements (old or new position); ``geometry`` is the edited
        model (``None``: the geometry is unchanged, e.g. a forced re-measure of these elements)."""
        started = time.perf_counter()
        changed = {str(item) for item in changed_ids}
        if self.result is None:
            if geometry is not None:
                self._replace_model(geometry)
            return self.full()
        if not self.keep_buffers:
            if geometry is not None:
                self._replace_model(geometry)
            return self.full()
        old_model = self.model
        old_slots = {self._slots[item] for item in changed if item in self._slots}
        # old footprint of the changed elements per view (pixels + edge samples)
        old_boxes: dict[str, tuple[int, int, int, int] | None] = {}
        for view in self.views:
            box = None
            for slot in old_slots:
                stats = view.stats.get(slot)
                if stats is not None:
                    box = _union_box(box, stats.bbox)
            old_boxes[view.name] = box
        if geometry is not None:
            self._replace_model(geometry)
        model = self.model
        new_slots = {self._slots[item] for item in changed if item in self._slots}
        slots = old_slots | new_slots
        self._dirty |= slots
        points = [model.points_of(slot) for slot in new_slots]
        points = [p for p in points if len(p)]
        cloud = np.vstack(points) if points else np.zeros((0, 3))
        touched: list[str] = []
        faceless = all(old_model.faces_of(s).stop == old_model.faces_of(s).start
                       and model.faces_of(s).stop == model.faces_of(s).start for s in slots)
        if faceless:
            # only CAD edges changed (pavement / terrain boundaries): the model buffers stay, only those edges are
            # measured again where they were or are now on screen
            for view in self.views:
                if old_boxes.get(view.name) is None and self._project_box(view, cloud) is None:
                    continue
                touched.append(view.name)
                assert view.zbuf is not None
                edge = self._edge_stats(view, view.zbuf, slots)
                for slot in slots:
                    view.stats.pop(slot, None)
                view.stats.update({slot: stats for slot, stats in edge.items() if not stats.empty})
            self.last_touched = touched
            self.result = self._aggregate(time.perf_counter() - started)
            self.last_seconds = time.perf_counter() - started
            return self.result
        for view in self.views:
            box = old_boxes.get(view.name)
            new_box = self._project_box(view, cloud)
            if box is None and new_box is not None and not self._may_show(view, new_slots, new_box):
                new_box = None  # the new position is hidden behind other model faces in this view
            region = _union_box(box, new_box)
            if region is None:
                continue
            height, width = view.bshape
            pad = int(math.ceil(self.settings.edge_search_px / max(1, self.settings.render_step))) + 2
            region = (max(0, region[0] - pad), max(0, region[1] - pad), min(width, region[2] + pad),
                      min(height, region[3] + pad))
            if region[0] >= region[2] or region[1] >= region[3]:
                continue
            touched.append(view.name)
            self._remeasure_region(view, region, slots, old_model)
        self.last_touched = touched
        self.result = self._aggregate(time.perf_counter() - started)
        self.last_seconds = time.perf_counter() - started
        return self.result

    def _project_box(self, view: _View, points: np.ndarray) -> tuple[int, int, int, int] | None:
        if len(points) == 0:
            return None
        cam = view.cam
        camera = points @ cam.R.T + cam.t
        front = camera[:, 2] >= NEAR
        if not front.any():
            return None
        height, width = view.bshape
        if not front.all():
            # partly behind the camera: be conservative and take the whole frame
            return 0, 0, width, height
        u = (cam.fx * camera[:, 0] / camera[:, 2] + cam.cx) * view.bsx
        v = (cam.fy * camera[:, 1] / camera[:, 2] + cam.cy) * view.bsy
        x0, x1 = int(math.floor(u.min())), int(math.ceil(u.max())) + 1
        y0, y1 = int(math.floor(v.min())), int(math.ceil(v.max())) + 1
        if x1 < 0 or y1 < 0 or x0 > width or y0 > height:
            return None
        return max(0, x0), max(0, y0), min(width, x1), min(height, y1)

    def _may_show(self, view: _View, slots: set[int], box: tuple[int, int, int, int]) -> bool:
        """Whether the (new) faces of ``slots`` can be visible in a view: drawn alone against the current buffer.
        Elements without faces (edges only) are conservatively visible."""
        if view.zbuf is None:
            return True
        model = self.model
        parts = [np.arange(model.faces_of(s).start, model.faces_of(s).stop) for s in slots if s < model.n_slots]
        faces = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        if len(faces) == 0:
            return any(model.edges_of(s).stop > model.edges_of(s).start for s in slots if s < model.n_slots)
        height, width = view.bshape
        x0, y0, x1, y1 = box
        region = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
        tris, _ids = _triangles(model, view.cam, view.bsx, view.bsy, region, faces)
        tolerance = self._tol_units(0.05)
        flat = view.zbuf.reshape(-1)
        for lin, depth, _t in _candidates(tris, region, width):
            if np.any(depth <= flat[lin] + tolerance):
                return True
        return False

    def _replace_model(self, geometry: Any) -> None:
        self.model = _Model(geometry, self.kind, self._slots)
        self.geometry = geometry
        self.digest = geometry_digest(geometry)

    def _remeasure_region(self, view: _View, region: tuple[int, int, int, int], changed_slots: set[int],
                          old_model: _Model) -> None:
        model = self.model
        x0, y0, x1, y1 = region
        cbuf_old = view.cbuf
        assert cbuf_old is not None and view.zbuf is not None
        before_codes = cbuf_old[y0:y1, x0:x1].copy()
        before_z = view.zbuf[y0:y1, x0:x1].copy()
        # silhouette counts: remove the region's old contribution
        if view.raster.has_labels:
            old = self._group_counts_with(view, cbuf_old, region, old_model)
            for group, (inter, union) in old.items():
                counts = view.group_counts.setdefault(group, [0, 0])
                counts[0] -= inter
                counts[1] -= union
        # faces of the changed elements in the old model: their codes are stale now -> re-render the region
        zbuf, cbuf, thick = view.zbuf, view.cbuf, view.thick
        assert thick is not None
        zbuf[y0:y1, x0:x1] = np.inf
        cbuf[y0:y1, x0:x1] = -1
        thick[y0:y1, x0:x1] = 0
        _render(model, view.cam, view.bshape, view.bsx, view.bsy, self._tol_units(self.settings.opening_tol_m),
                zbuf, cbuf, region, thick=thick)
        after_codes = cbuf[y0:y1, x0:x1]
        after_z = zbuf[y0:y1, x0:x1]
        both_empty = np.isinf(before_z) & np.isinf(after_z)
        with np.errstate(invalid="ignore"):
            moved_depth = np.abs(np.where(both_empty, 0.0, after_z - before_z)) > 1e-6
        diff = (after_codes != before_codes) | moved_depth
        present: set[int] = set()
        if diff.any():
            changed_codes = np.concatenate([before_codes[diff], after_codes[diff]])
            present = set(np.unique(changed_codes[changed_codes >= 0] >> CODE_SHIFT).tolist())
            dy, dx = np.nonzero(diff)
            dx0, dy0, dx1, dy1 = x0 + int(dx.min()), y0 + int(dy.min()), x0 + int(dx.max()) + 1, y0 + int(dy.max()) + 1
        else:
            dx0 = dy0 = dx1 = dy1 = -1
        if view.raster.has_labels:
            new = self._group_counts(view, cbuf, region)
            for group, (inter, union) in new.items():
                counts = view.group_counts.setdefault(group, [0, 0])
                counts[0] += inter
                counts[1] += union
        # elements whose edge samples fall where the model buffer changed (their visibility may have changed)
        if dx1 > 0:
            for slot, stats in list(view.stats.items()):
                box = stats.bbox
                if box is not None and not (box[2] <= dx0 or box[0] >= dx1 or box[3] <= dy0 or box[1] >= dy1):
                    present.add(slot)
        slots = (present | changed_slots)
        self._dirty |= slots
        pixel = self._pixel_stats(view, zbuf, cbuf, thick, slots)
        edge = self._edge_stats(view, zbuf, slots)
        for slot in slots:
            view.stats.pop(slot, None)
        for slot in set(pixel) | set(edge):
            stats = pixel.get(slot) or _ViewStats()
            e = edge.get(slot)
            if e is not None:
                stats.es, stats.em, stats.eg = e.es, e.em, e.eg
                stats.e_rows, stats.e_b, stats.e_med_m, stats.e_px_m = e.e_rows, e.e_b, e.e_med_m, e.e_px_m
                stats.bbox = _union_box(stats.bbox, e.bbox)
            if not stats.empty:
                view.stats[slot] = stats

    def _group_counts_with(self, view: _View, cbuf: np.ndarray, region: tuple[int, int, int, int],
                           model: _Model) -> dict[str, list[int]]:
        current = self.model
        try:
            self.model = model
            return self._group_counts(view, cbuf, region)
        finally:
            self.model = current

    # ------------------------------------------------------------------------------------------------- aggregate
    def _aggregate(self, seconds: float) -> RealismResult:
        settings = self.settings
        model = self.model
        per_slot: dict[int, list[tuple[str, _ViewStats]]] = {}
        for view in self.views:
            for slot, stats in view.stats.items():
                if slot in model.slot_ids and (model.faces_of(slot).stop > model.faces_of(slot).start
                                               or model.edges_of(slot).stop > model.edges_of(slot).start):
                    per_slot.setdefault(slot, []).append((view.name, stats))
        for slot in list(self._element_cache):
            if slot not in per_slot:
                del self._element_cache[slot]
        for slot, rows in per_slot.items():
            if slot in self._element_cache and slot not in self._dirty:
                continue
            self._element_cache[slot] = self._element_result(slot, rows)
        self._dirty = set()
        elements: dict[str, ElementResult] = {}
        hotspots: list[dict[str, Any]] = []
        for slot, result in self._element_cache.items():
            elements[result.id] = result
            hotspots.extend(result.hotspots)
        hotspots.sort(key=lambda item: (-float(item.get("severity", 0.0)), str(item.get("element_id")), str(item.get("view"))))
        per_element: dict[str, int] = {}
        distinct: list[dict[str, Any]] = []
        for item in hotspots:  # the global list names many elements: at most two photos per element
            count = per_element.get(str(item.get("element_id")), 0)
            if count < 2:
                distinct.append(item)
                per_element[str(item.get("element_id"))] = count + 1
        hotspots = distinct
        depth_score = _weighted([(r.depth_score, r.pixels) for r in elements.values()])
        edge_score = _weighted([(r.edge_score, r.pixels or 1) for r in elements.values()])
        totals: dict[str, list[int]] = {}
        labelled = 0
        for view in self.views:
            if view.raster.has_labels:
                labelled += 1
            for group, (inter, union) in view.group_counts.items():
                pair = totals.setdefault(group, [0, 0])
                pair[0] += inter
                pair[1] += union
        iou = {group: inter / union for group, (inter, union) in totals.items() if union >= settings.min_pixels}
        silhouette_score = None if not iou else float(np.mean(list(iou.values())))
        seen_empty = sorted(key for key, value in elements.items() if value.seen_empty)
        return RealismResult(
            kind=self.kind, views=len(self.views), labelled_views=labelled, elements=elements, silhouette_iou=iou,
            depth_score=depth_score, edge_score=edge_score, silhouette_score=silhouette_score, seen_empty=seen_empty,
            hotspots=hotspots[: settings.hotspots], seconds=seconds, geometry_digest=self.digest,
            metres_per_unit=self.mpu, notes=list(self.notes), sharp_views_digest=self.sharp_views_digest,
        )

    def _element_result(self, slot: int, rows: list[tuple[str, _ViewStats]]) -> ElementResult:
        settings = self.settings
        model = self.model
        element_id = model.slot_ids[slot]
        px = sum(s.px for _n, s in rows)
        dn = sum(s.dn for _n, s in rows)
        da = sum(s.da for _n, s in rows)
        df = sum(s.df for _n, s in rows)
        di = sum(s.di for _n, s in rows)
        dt = sum(s.dt for _n, s in rows)
        db = sum(s.db for _n, s in rows)
        es = sum(s.es for _n, s in rows)
        eg = sum(s.eg for _n, s in rows)
        sl = sum(s.sl for _n, s in rows)
        sm = sum(s.sm for _n, s in rows)
        depth_score = None if dn < settings.min_pixels else (da + 0.75 * di) / max(da + di + df + 0.5 * db, 1e-9)
        empty_share = None if dn < settings.min_pixels else dt / dn
        front_share = None if dn < settings.min_pixels else df / dn
        behind_share = None if dn < settings.min_pixels else db / dn
        edge_score = None if es < 4 else eg / es
        silhouette = None if sl < settings.min_pixels else sm / sl
        parts = [(depth_score, settings.weight_depth), (edge_score, settings.weight_edge),
                 (silhouette, settings.weight_silhouette)]
        parts = [(value, weight) for value, weight in parts if value is not None]
        score = None if not parts else sum(v * w for v, w in parts) / sum(w for _v, w in parts)
        depth_offset = _consensus({name: (s.d_rows.astype(np.float64), s.d_b.astype(np.float64))
                                   for name, s in rows if s.d_rows is not None and s.d_b is not None},
                                  settings.huber_depth_m, settings.min_offset_m)
        # an edge offset below ~1.5 working pixels at the element's distance is not resolvable
        pixel_metres = [s.e_px_m for _n, s in rows if s.e_rows is not None and s.e_px_m > 0]
        edge_floor = max(settings.min_offset_m, 1.5 * float(np.median(pixel_metres))) if pixel_metres else settings.min_offset_m
        edge_offset = _consensus({name: (s.e_rows.astype(np.float64), s.e_b.astype(np.float64))
                                  for name, s in rows if s.e_rows is not None and s.e_b is not None},
                                 settings.huber_edge_px, edge_floor)
        empty_views = [name for name, s in rows if s.dn >= settings.min_pixels
                       and s.dt / max(s.dn, 1) >= settings.seen_empty_share * 0.8]
        seen_empty = (empty_share is not None and empty_share >= settings.seen_empty_share
                      and len(empty_views) >= settings.seen_empty_views)
        result = ElementResult(
            id=element_id, type=model.slot_type.get(slot, ""), group=model.slot_group.get(slot, ""),
            views=len(rows), pixels=int(px), depth_score=depth_score, front_share=front_share,
            behind_share=behind_share, edge_score=edge_score, silhouette=silhouette, score=score,
            depth_offset=depth_offset, edge_offset=edge_offset, seen_empty=bool(seen_empty),
            seen_empty_views=len(empty_views), empty_share=empty_share,
        )
        result.hotspots = self._hotspots(result, rows)
        return result

    def _hotspots(self, element: ElementResult, rows: list[tuple[str, _ViewStats]]) -> list[dict[str, Any]]:
        settings = self.settings
        out: list[dict[str, Any]] = []
        label = f"{element.type or 'element'} {element.id}"
        weight = math.log1p(max(element.pixels, 1))
        for name, stats in rows:
            view = self.view_by_name.get(name)
            if view is None:
                continue
            scale = (1.0 / view.bsx, 1.0 / view.bsy)

            def box(raster_box: tuple[int, int, int, int] | None) -> list[int] | None:
                if raster_box is None:
                    return None
                return [int(raster_box[0] * scale[0]), int(raster_box[1] * scale[1]), int(raster_box[2] * scale[0]),
                        int(raster_box[3] * scale[1])]

            if stats.dn >= settings.min_pixels:
                empty = stats.dt / stats.dn
                front = stats.df / stats.dn
                behind = stats.db / stats.dn
                if empty >= 0.3:
                    offset = element.depth_offset
                    consensus = bool(offset and offset.consensus)
                    out.append({
                        "element_id": element.id, "type": element.type, "view": name, "measure": "seen_empty",
                        "bbox": box(stats.front_bbox or stats.bbox), "share": round(empty, 3),
                        "offset_m": round(float(stats.d_med), 3), "confidence": round(min(1.0, stats.dn / 200.0) * empty, 3),
                        "severity": round(empty * weight * (1.5 if element.seen_empty else 1.0), 3),
                        "text": f"photo {name}: {label} stands where the camera sees free space (the camera sees "
                                f"through {empty * 100:.0f} % of its measured pixels)"
                                + (" - consistent over several views" if element.seen_empty or consensus else ""),
                    })
                elif abs(stats.d_med) >= settings.min_offset_m and (front + behind) >= 0.3:
                    sign = "in front of" if stats.d_med > 0 else "behind"
                    consensus = bool(element.depth_offset and element.depth_offset.consensus)
                    out.append({
                        "element_id": element.id, "type": element.type, "view": name, "measure": "depth",
                        "bbox": box(stats.bbox), "offset_m": round(float(stats.d_med), 3),
                        "confidence": round((element.depth_offset.confidence if element.depth_offset else 0.0), 3),
                        "severity": round((front + behind) * weight * (1.5 if consensus else 0.7), 3),
                        "text": f"photo {name}: {label} face {abs(stats.d_med) * 100:.0f} cm {sign} the measured surface"
                                + (" (several views agree)" if consensus else ""),
                    })
            if stats.es >= 8:
                share = stats.eg / stats.es
                if share < 0.5 and stats.e_med_m >= settings.min_offset_m:
                    offset = element.edge_offset
                    consensus = bool(offset and offset.consensus)
                    out.append({
                        "element_id": element.id, "type": element.type, "view": name, "measure": "edges",
                        "bbox": box(stats.bbox), "offset_m": round(float(stats.e_med_m), 3),
                        "matched_share": round(stats.em / stats.es, 3), "confidence": round(offset.confidence if offset else 0.0, 3),
                        "severity": round((1.0 - share) * weight * (1.2 if consensus else 0.6), 3),
                        "text": f"photo {name}: {label} edge {stats.e_med_m * 100:.0f} cm off the photo edge"
                                + (" (several views agree)" if consensus else ""),
                    })
                elif stats.em / stats.es < 0.25:
                    out.append({
                        "element_id": element.id, "type": element.type, "view": name, "measure": "edges",
                        "bbox": box(stats.bbox), "offset_m": None, "matched_share": round(stats.em / stats.es, 3),
                        "confidence": round(min(1.0, stats.es / 40.0), 3),
                        "severity": round((1.0 - stats.em / stats.es) * weight * 0.5, 3),
                        "text": f"photo {name}: {label} has no matching photo edge ({stats.em}/{stats.es} samples)",
                    })
            if stats.sl >= settings.min_pixels and stats.sm / stats.sl < 0.4:
                share = stats.sm / stats.sl
                out.append({
                    "element_id": element.id, "type": element.type, "view": name, "measure": "silhouette",
                    "bbox": box(stats.bbox), "share": round(share, 3), "offset_m": None,
                    "confidence": round(min(1.0, stats.sl / 200.0), 3),
                    "severity": round((1.0 - share) * weight * 0.6, 3),
                    "text": f"photo {name}: only {share * 100:.0f} % of {label} is labelled {element.group} in the photo",
                })
        out.sort(key=lambda item: -float(item["severity"]))
        return out[:6]


def _weighted(rows: list[tuple[float | None, float]]) -> float | None:
    rows = [(value, math.sqrt(max(weight, 1.0))) for value, weight in rows if value is not None]
    if not rows:
        return None
    return float(sum(v * w for v, w in rows) / sum(w for _v, w in rows))


# --------------------------------------------------------------------------------------------------- project loading
def metres_per_unit(transform: Callable[[np.ndarray], np.ndarray], native_metres_per_unit: float,
                    sample: np.ndarray | None = None) -> float:
    """Metres per camera-frame unit of a native -> camera transform (native ``native_metres_per_unit``)."""
    origin = np.zeros((1, 3)) if sample is None or len(sample) == 0 else np.asarray(sample, float).reshape(-1, 3)[:1]
    lengths = []
    for axis in np.eye(3):
        points = np.vstack([origin, origin + axis])
        mapped = np.asarray(transform(points), dtype=np.float64)
        lengths.append(float(np.linalg.norm(mapped[1] - mapped[0])))
    length = float(np.mean(lengths))
    if not math.isfinite(length) or length <= 1e-12:
        return 1.0
    return float(native_metres_per_unit) / length


def default_cache_root(project: Path | str) -> Path:
    """Raster cache outside the project (the measurement stays read-only on the project folder)."""
    import tempfile

    try:
        resolved = str(Path(project).resolve())
    except OSError:
        resolved = str(project)
    digest = hashlib.sha1(resolved.lower().encode("utf-8")).hexdigest()[:10]
    return Path(tempfile.gettempdir()) / "samcloud_realism_cache" / f"{Path(project).name}_{digest}"


class ProjectRasters:
    """Working rasters of a project: the project's own cache is read when it is valid, a missing entry is built into
    ``cache_root`` (default :func:`default_cache_root`, outside the project)."""

    def __init__(self, project: Path | str, cache_root: Path | str | None = None, work_px: int = 480) -> None:
        self.project = Path(project)
        self.cache_root = Path(cache_root) if cache_root is not None else default_cache_root(project)
        self.work_px = int(work_px)

    def __call__(self, view: Any) -> ViewRaster | None:
        from samcloud.assistant.visual import visual_cache

        image_path = getattr(view, "image_path", None)
        if image_path is None or not Path(image_path).is_file():
            return None
        if self.cache_root != self.project:
            key = visual_cache._cache_key(view, Path(image_path), getattr(view, "depth_path", None),
                                          getattr(view, "label_path", None), self.work_px)
            name = str(getattr(view, "name", "") or Path(image_path).name)
            cached = visual_cache.working_raster_dir(self.project) / f"{visual_cache._safe_name(name)}_{key[:16]}.npz"
            raster = visual_cache._load_cached_size(cached, key, name)
            if raster is not None:
                return ViewRaster.from_working(raster)
        raster = visual_cache.load_working_raster(self.cache_root, view, work_px=self.work_px)
        return None if raster is None else ViewRaster.from_working(raster)


@dataclass
class ProjectModel:
    geometry: Any
    transform: Callable[[np.ndarray], np.ndarray]
    native: Any  # plan or scene
    metres_per_unit: float


def load_project_model(project: Path | str, kind: str, scope: str | None, *, native: Any = None,
                       transform: Callable[[np.ndarray], np.ndarray] | None = None) -> ProjectModel:
    """The camera-frame geometry of a plan (indoor) / scene (outdoor); ``transform`` reuses a known camera mapping."""
    from samcloud.assistant.visual import model_geometry as mg

    kind = "outdoor" if str(kind).lower() == "outdoor" else "indoor"
    if kind == "indoor":
        plan = native if native is not None else mg.load_plan(project, scope)
        if plan is None:
            raise FileNotFoundError("no indoor plan")
        if isinstance(plan, dict):
            from samcloud.bim.plan_model import BuildingPlan

            plan = BuildingPlan.from_dict(plan)
        geometry = mg.geometry_from_plan(plan)
        if transform is None:
            transform = mg.to_camera_world(project, "indoor", scope=scope, plan=plan)
        upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
        sample = geometry.faces.reshape(-1, 3)[:1] if geometry.face_count else None
        mpu = metres_per_unit(transform, 1.0 / upm, sample)
        native = plan
    else:
        scene = native if native is not None else mg.load_scene(project, scope or "site")
        if scene is None:
            raise FileNotFoundError("no outdoor scene")
        geometry = mg.geometry_from_scene(scene)
        if transform is None:
            transform = mg.to_camera_world(project, "outdoor", scope=scope or "site", scene=scene)
        sample = geometry.faces.reshape(-1, 3)[:1] if geometry.face_count else None
        mpu = metres_per_unit(transform, 1.0, sample)
        native = scene
    return ProjectModel(mg.apply_transform(geometry, transform), transform, native, mpu)


NO_DEPTH_TARGET_VIEWS = 80  # views measured without depth maps (CPU time; spread by the farthest-point selection)


def build_state(project: Path | str, kind: str, scope: str | None = None, *, cache_root: Path | str | None = None,
                target_views: int | None = None, keep_buffers: bool = True, native: Any = None,
                settings: RealismSettings | None = None, measure: bool = True,
                allow_depthless: bool = False) -> "ProjectRealism":
    """Load model, views and rasters of a project and (``measure``) run the full measurement.

    ``allow_depthless``: a project without depth maps is measured on photo edges and silhouettes only (the photo
    comparison, ``samcloud.assistant.photo_compare``); off = no views, as before (review guards, scorecard)."""
    from samcloud.assistant.visual import views as views_module

    kind = "outdoor" if str(kind).lower() == "outdoor" else "indoor"
    loaded = load_project_model(project, kind, scope, native=native)
    all_views = views_module.load_views(project, kind)
    selectable = [view for view in all_views if view.image_path is not None and view.depth_path is not None]
    depthless = not selectable and allow_depthless
    if depthless:  # no depth maps kept (e.g. a 360 site capture): the edges and silhouettes of the photos still measure
        selectable = [view for view in all_views if view.image_path is not None]
        target_views = target_views or NO_DEPTH_TARGET_VIEWS
    selected = views_module.select_views(selectable, kind, target=target_views, geometry=loaded.geometry)
    state = RealismState(loaded.geometry, selected, kind=kind, metres_per_unit=loaded.metres_per_unit,
                         raster_provider=ProjectRasters(project, cache_root), settings=settings,
                         keep_buffers=keep_buffers)
    if depthless and selected:
        state.notes.append("no depth maps: measured on photo edges and silhouettes only (no depth agreement, no occlusion by "
                           "unmodelled objects)")
    if len(state.views) < len(selected):
        state.notes.append(f"{len(selected) - len(state.views)} of {len(selected)} selected views had no raster")
    holder = ProjectRealism(Path(project), kind, str(scope or ("site" if kind == "outdoor" else "")), loaded, state,
                            depth=not depthless)
    if measure:
        state.full()
    return holder


@dataclass
class ProjectRealism:
    project: Path
    kind: str
    scope: str
    model: ProjectModel
    state: RealismState
    depth: bool = True  # False = measured without depth maps (edges + silhouettes only)

    def update(self, native: Any) -> RealismResult:
        """Re-measure for an edited plan / scene (same camera mapping, only the changed elements' views)."""
        loaded = load_project_model(self.project, self.kind, self.scope, native=native, transform=self.model.transform)
        self.model = ProjectModel(loaded.geometry, self.model.transform, loaded.native, self.model.metres_per_unit)
        if self.state.result is None:
            self.state._replace_model(loaded.geometry)
            return self.state.full()
        self.state.update_geometry(loaded.geometry)
        assert self.state.result is not None
        return self.state.result


_STATES: dict[tuple[str, str, str], ProjectRealism] = {}


def _state_key(project: Path | str, kind: str, scope: str) -> tuple[str, str, str]:
    try:
        resolved = str(Path(project).resolve())
    except OSError:
        resolved = str(project)
    return resolved.lower(), str(kind).lower(), str(scope or "")


def register_state(holder: ProjectRealism) -> None:
    _STATES.clear()  # one project at a time keeps the memory bounded
    _STATES[_state_key(holder.project, holder.kind, holder.scope)] = holder


def state_for(project: Path | str, kind: str, scope: str, *, create: bool = False,
              cache_root: Path | str | None = None, allow_depthless: bool = False) -> ProjectRealism | None:
    """The in-memory realism state of a project / scope (``create``: build and measure it when missing)."""
    key = _state_key(project, kind, scope)
    holder = _STATES.get(key)
    if holder is None and create:
        holder = build_state(project, kind, scope, cache_root=cache_root, allow_depthless=allow_depthless)
        register_state(holder)
    return holder


def clear_states() -> None:
    _STATES.clear()


def realism_for(project: Path | str | None, scope: str, kind: str, native: Any = None, *,
                compute: bool | None = None) -> RealismResult | None:
    """The photo realism of a plan / scene for the scorecard: the in-memory state (updated incrementally for an edited
    ``native``), else the stored ``visual_mismatch.json`` when it measured exactly this geometry, else (``compute``)
    a full measurement.  ``None`` when nothing is available (the photo checks are skipped)."""
    if project is None:
        return None
    holder = state_for(project, kind, scope)
    if holder is not None:
        if native is None:
            return holder.state.result
        return holder.update(native)
    if compute:
        try:
            holder = build_state(project, kind, scope, native=native)
        except Exception as error:  # noqa: BLE001 - no photo realism for this project
            LOGGER.info("realism: not measurable (%s: %s)", type(error).__name__, error)
            return None
        register_state(holder)
        return holder.state.result
    return stored_result(project, kind, scope, native)


def mismatch_path(project: Path | str, scope: str) -> Path:
    safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in str(scope or "level")) or "level"
    return Path(project).joinpath(*MISMATCH_DIRECTORY) / safe / "visual_mismatch.json"


def stored_result(project: Path | str, kind: str, scope: str, native: Any = None) -> RealismResult | None:
    path = mismatch_path(project, scope)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("version") != REALISM_VERSION or data.get("kind") != kind:
        return None
    if native is not None:
        try:
            from samcloud.assistant.visual import model_geometry as mg

            geometry = mg.geometry_from_plan(native) if kind == "indoor" else mg.geometry_from_scene(native)
            if data.get("native_digest") != geometry_digest(geometry):
                return None
        except Exception:  # noqa: BLE001 - cannot compare: do not trust the file
            return None
    return result_from_dict(data)


def result_from_dict(data: dict[str, Any]) -> RealismResult:
    summary = data.get("summary") or {}
    elements: dict[str, ElementResult] = {}
    for key, row in (data.get("elements") or {}).items():
        scores = row.get("scores") or {}

        def offset(value: Any) -> OffsetEstimate | None:
            if not isinstance(value, dict):
                return None
            return OffsetEstimate(list(value.get("vector_m") or [0, 0, 0]), float(value.get("magnitude_m") or 0.0),
                                  bool(value.get("consensus")), int(value.get("agree_views") or 0),
                                  int(value.get("informative_views") or 0), float(value.get("confidence") or 0.0))

        elements[str(key)] = ElementResult(
            id=str(key), type=str(row.get("type") or ""), group=str(row.get("group") or ""),
            views=int(row.get("views") or 0), pixels=int(row.get("pixels") or 0), depth_score=scores.get("depth"),
            front_share=row.get("front_share"), behind_share=row.get("behind_share"), edge_score=scores.get("edges"),
            silhouette=scores.get("silhouette"), score=scores.get("total"), depth_offset=offset(row.get("depth_offset")),
            edge_offset=offset(row.get("edge_offset")), seen_empty=bool(row.get("seen_empty")),
            seen_empty_views=int(row.get("seen_empty_views") or 0), hotspots=list(row.get("hotspots") or []),
            empty_share=row.get("empty_share"),
        )
    return RealismResult(
        kind=str(data.get("kind") or ""), views=int(data.get("views") or 0),
        labelled_views=int(data.get("labelled_views") or 0), elements=elements,
        silhouette_iou=dict(summary.get("silhouette_iou") or {}), depth_score=summary.get("depth"),
        edge_score=summary.get("edges"), silhouette_score=summary.get("silhouette"),
        seen_empty=list(summary.get("seen_empty") or []), hotspots=list(data.get("hotspots") or []),
        seconds=float(data.get("seconds") or 0.0), geometry_digest=str(data.get("geometry_digest") or ""),
        metres_per_unit=float(data.get("metres_per_unit") or 1.0), notes=list(data.get("notes") or []),
        sharp_views_digest=str(data.get("sharp_views_digest") or ""),
    )


def write_mismatch(holder: ProjectRealism, out: Path | str | None = None) -> Path:
    """Write ``visual_mismatch.json`` (default ``<project>/reports/ai_realism/<scope>/``)."""
    result = holder.state.result
    if result is None:
        raise ValueError("measure first")
    path = Path(out) if out is not None else mismatch_path(holder.project, holder.scope)
    if path.suffix.lower() != ".json":
        path = path / "visual_mismatch.json"
    payload = result.to_dict(scope=holder.scope)
    payload["depth"] = bool(getattr(holder, "depth", True))
    try:
        from samcloud.assistant.visual import model_geometry as mg

        native = mg.geometry_from_plan(holder.model.native) if holder.kind == "indoor" else mg.geometry_from_scene(holder.model.native)
        payload["native_digest"] = geometry_digest(native)
    except Exception:  # noqa: BLE001 - without a digest the file is never reused for a model
        payload["native_digest"] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    temporary.replace(path)
    return path


# ------------------------------------------------------------------------------------------------- contact sheets
def render_contact_sheets(project: Path | str, holder: ProjectRealism, out_dir: Path | str, *, sheets: int = 3,
                          per_sheet: int = 4, tile_px: int = 640,
                          privacy: Callable[[Path | str, Path | str, np.ndarray], np.ndarray | None] | None = None,
                          element_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Contact sheets of the worst hotspots (``per_sheet`` overlays per image, worst first).  Every tile passes the
    privacy choke point BEFORE anything is drawn; a tile without a valid mask is left out (fail-closed).  Not wired
    into any prompt here."""
    import cv2

    from samcloud.assistant.visual.debug_overlay import draw_projection
    from samcloud.assistant.visual.views import project_geometry

    if privacy is None:
        from samcloud.assistant.visual.privacy_masks import privacy_image as privacy
    result = holder.state.result
    if result is None:
        raise ValueError("measure first")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chosen: list[dict[str, Any]] = []
    seen_views: set[str] = set()
    wanted = None if element_ids is None else {str(item) for item in element_ids}
    pool = result.hotspots if wanted is None else sorted(
        (spot for element_id in wanted if element_id in result.elements for spot in result.elements[element_id].hotspots),
        key=lambda spot: -float(spot.get("severity", 0.0)))
    for item in pool:
        if item.get("view") in seen_views:
            continue
        seen_views.add(str(item.get("view")))
        chosen.append(item)
        if len(chosen) >= sheets * per_sheet:
            break
    views = {view.name: view.cam.view for view in holder.state.views}
    tiles: list[tuple[np.ndarray, dict[str, Any]]] = []
    withheld: list[str] = []
    for item in chosen:
        view = views.get(str(item.get("view")))
        image_path = getattr(view, "image_path", None)
        if view is None or image_path is None:
            withheld.append(str(item.get("view")))
            continue
        bgr = read_stored(image_path)
        if bgr is None:
            withheld.append(str(item.get("view")))
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        safe = privacy(project, image_path, rgb)
        if safe is None:
            withheld.append(str(item.get("view")))
            continue
        projected = project_geometry(holder.state.geometry, view, depth=getattr(view, "depth_path", None))
        drawn = draw_projection(np.asarray(safe), projected, privacy=False)
        if drawn is None:
            withheld.append(str(item.get("view")))
            continue
        canvas = cv2.cvtColor(drawn, cv2.COLOR_RGB2BGR)
        box = item.get("bbox")
        if box:
            sx = canvas.shape[1] / float(projected.width or canvas.shape[1])
            sy = canvas.shape[0] / float(projected.height or canvas.shape[0])
            cv2.rectangle(canvas, (int(box[0] * sx), int(box[1] * sy)), (int(box[2] * sx), int(box[3] * sy)),
                          (0, 0, 255), max(2, canvas.shape[1] // 400))
        scale = tile_px / float(max(canvas.shape[:2]))
        canvas = cv2.resize(canvas, (max(1, int(canvas.shape[1] * scale)), max(1, int(canvas.shape[0] * scale))),
                            interpolation=cv2.INTER_AREA)
        text = str(item.get("text") or "")[:110]
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(canvas, text, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append((canvas, item))
    written: list[str] = []
    for start in range(0, len(tiles), per_sheet):
        group = tiles[start:start + per_sheet]
        height = max(tile.shape[0] for tile, _item in group)
        width = max(tile.shape[1] for tile, _item in group)
        columns = 2
        rows = int(math.ceil(len(group) / columns))
        sheet = np.zeros((rows * height, columns * width, 3), dtype=np.uint8)
        for position, (tile, _item) in enumerate(group):
            r, c = divmod(position, columns)
            sheet[r * height:r * height + tile.shape[0], c * width:c * width + tile.shape[1]] = tile
        path = out / f"contact_sheet_{start // per_sheet + 1:02d}.png"
        if cv2.imwrite(str(path), sheet):
            written.append(str(path))
    return {"sheets": written, "tiles": len(tiles), "withheld": withheld}


# ------------------------------------------------------------------------------------------------------------- CLI
def _default_scope(project: Path, kind: str) -> str:
    if kind == "outdoor":
        return "site"
    for path in sorted(project.glob("products/dxf/*/ortho/plan_model.json")):
        return path.parent.parent.name
    return "level_1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m samcloud.assistant.visual.realism",
                                     description="Measure the photo realism of a project's CAD model (read-only).")
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--kind", choices=("indoor", "outdoor"), default=None)
    parser.add_argument("--scope", default=None)
    parser.add_argument("--out", type=Path, default=None, help="output folder (visual_mismatch.json, timings)")
    parser.add_argument("--cache-root", type=Path, default=None,
                        help="where missing working rasters are cached (default: outside the project in the temp dir)")
    parser.add_argument("--views", type=int, default=None)
    parser.add_argument("--incremental", type=int, default=3, help="time an incremental rescore of N sample elements")
    parser.add_argument("--sheets", action="store_true", help="also render privacy-safe contact sheets")
    args = parser.parse_args(argv)
    project = Path(args.project)
    kind = args.kind or ("indoor" if any(project.glob("products/dxf/*/ortho/plan_model.json")) else "outdoor")
    scope = args.scope or _default_scope(project, kind)
    cache_root = args.cache_root or default_cache_root(project)
    started = time.perf_counter()
    holder = build_state(project, kind, scope, cache_root=cache_root, target_views=args.views, measure=False,
                         allow_depthless=True)
    loaded = time.perf_counter() - started
    result = holder.state.full()
    full_seconds = time.perf_counter() - started
    out = args.out or mismatch_path(project, scope).parent
    path = write_mismatch(holder, out)
    timings: dict[str, Any] = {"load_s": round(loaded, 2), "measure_s": round(result.seconds, 2),
                               "full_s": round(full_seconds, 2), "views": result.views, "incremental": []}
    rng_ids = [item.id for item in sorted(result.elements.values(), key=lambda e: (-e.views, e.id))
               if item.type not in ("room",)][: max(0, int(args.incremental))]
    for element_id in rng_ids:
        t0 = time.perf_counter()
        holder.state.rescore([element_id])
        timings["incremental"].append({"element": element_id, "seconds": round(time.perf_counter() - t0, 3),
                                       "views_touched": len(holder.state.last_touched)})
    (Path(out) / "realism_timings.json").write_text(json.dumps(timings, indent=1), encoding="utf-8")
    if args.sheets:
        sheet_info = render_contact_sheets(project, holder, Path(out) / "contact_sheets")
        timings["sheets"] = sheet_info
    print(json.dumps({"mismatch": str(path), "realism_photo": result.score, "depth": result.depth_score,
                      "edges": result.edge_score, "silhouette": result.silhouette_score,
                      "seen_empty": result.seen_empty[:20], "timings": timings}, indent=1, default=str))
    return 0


__all__ = [
    "DEFAULT_SETTINGS", "ElementResult", "OffsetEstimate", "ProjectRasters", "ProjectRealism", "REALISM_VERSION",
    "RealismResult", "RealismSettings", "RealismState", "ViewRaster", "build_state", "clear_states", "face_group",
    "geometry_digest", "label_tables", "load_project_model", "main", "metres_per_unit", "mismatch_path",
    "realism_for", "register_state", "render_contact_sheets", "result_from_dict", "state_for", "stored_result",
    "write_mismatch",
]

if __name__ == "__main__":
    raise SystemExit(main())
