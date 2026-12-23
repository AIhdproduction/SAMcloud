# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Windows and doors from rectified original facade photos (``openings.photo``).

For every LoD2 facade surface of a building the best registered photos (front-facing, sharp enough, not occluded in
the COLMAP depth map) are rectified onto the facade plane: a (u, z) raster of ``pixel_m`` on the wall, each cell
coloured from the photo pixel its 3D point projects to.  SAM3 (:class:`samcloud.engine.sam_labeler.SemanticLabeler`,
prompts "window", "door", "garage door") labels every rectified image; the labels of all views are fused per facade
cell (share of the views that see the cell).  Connected window / door regions become opening rectangles in the
facade frame, which :func:`merge_photo_candidates` combines with the point-grid detector
(:func:`samcloud.buildings.openings.facade_grid_candidates`):

* a photo opening containing grid openings takes the photo extent (silhouette) and keeps the grid splits only where
  they were measured (wall-point piers, adjacent mullion pieces): a continuous band stays one ribbon;
* a photo opening without grid support needs point evidence (window-class points or a hole in the wall points),
  so no window lands on a blank, well-measured facade;
* a grid opening on a facade part the photos saw clearly without any window label is dropped (``veto``).

The rectified images are local measurement inputs only: they are never written to disk or sent to a model here.
The SAM model is loaded once per run (:class:`FacadePhotoDetector`) and the GPU memory is released afterwards;
detections are cached per facade (geometry, views and settings hash) below ``processing_cache/facade_photos``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.core.images import read_stored

LOGGER = logging.getLogger(__name__)

PHOTO_VERSION = "1"
CLASS_NAMES = ("window", "door", "garage door")
KIND_OF_CLASS = {1: "window", 2: "door", 3: "door"}

DEFAULT_PHOTO: dict[str, Any] = {
    "enabled": False,
    "prompts": {"window": ["window"], "door": ["door"], "garage door": ["garage door"]},
    "conf": 0.4,                 # SAM3 mask confidence
    "pixel_m": 0.04,             # rectified facade cell (coarser for long facades, see max_image_px)
    "max_image_px": 1400,        # longest side of a rectified image
    "min_facade_m": 2.0,         # shorter facade surfaces are not photographed
    "min_facade_height_m": 1.5,  # ... nor lower ones (fascia, parapet faces)
    "max_views": 4,              # best photos per facade
    "max_view_angle_deg": 65.0,  # angle between the facade normal and the direction to the camera
    "min_visible_share": 0.5,    # share of the facade (0.5 m probe grid) a photo must see unoccluded and inside the image
    "min_pixels_per_m": 25.0,    # photo resolution on the facade (pixels per metre along the wall)
    "occlusion_m": 0.4,          # a depth-map surface this much in front of the facade occludes it
    "min_vote_share": 0.5,       # a cell is window / door when this share of the photos seeing it say so
    "min_photo_views": 2,        # photos that must label an opening (a photo-only opening needs this many)
    "max_area_m2": 25.0,         # photo-confirmed openings may be this large (shop fronts, garage / hall doors) ...
    "max_aspect": 12.0,          # ... and this elongated (continuous window bands without a measured mullion)
    "min_width_m": 0.4,          # smaller labelled regions are noise
    "min_height_m": 0.4,
    "min_fill": 0.5,             # labelled share of the region's bounding rectangle
    "evidence_window_points": 3, # a photo-only opening needs this many window/door-class points inside ...
    "evidence_hole_ratio": 0.6,  # ... or wall-point density inside below this share of the density around it (a hole)
    "blank_min_density": 100.0,  # ... or an unmeasured wall part (fewer wall points per m2 inside): only a measured blank wall rejects
    "veto": True,                # drop grid openings on facade parts the photos saw clearly without any window label
    "veto_seen_share": 0.8,      # ... seen by >= min_photo_views photos on this share of the rectangle
    "veto_max_vote_share": 0.05, # ... with at most this labelled share
    "align_columns": True,       # left / right edges of openings on one facade closer than align_tolerance_m are aligned
    "min_gpu_gb": 6.0,           # free GPU memory needed to load SAM3 (else: point-grid openings only)
}


def photo_settings(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """``openings.photo`` completed with defaults."""
    result = {key: (dict(item) if isinstance(item, dict) else item) for key, item in DEFAULT_PHOTO.items()}
    for key, item in (value or {}).items():
        if key not in result:
            continue
        default = DEFAULT_PHOTO[key]
        if isinstance(default, bool):
            result[key] = bool(item)
        elif isinstance(default, int):
            result[key] = int(item)
        elif isinstance(default, float):
            result[key] = float(item)
        elif isinstance(default, dict):
            result[key] = {str(k): list(v) if isinstance(v, (list, tuple)) else [str(v)] for k, v in dict(item).items()}
        else:
            result[key] = item
    return result


# ------------------------------------------------------------------------------------------------------ facade frames
def facade_grid(surface, pixel_m: float, max_px: int) -> dict[str, Any] | None:
    """Rectification grid of one facade surface: cell size, (u, z) cell centres and the inside mask (rows top-down)."""
    import shapely

    length, z_min, z_max = float(surface.length), float(surface.z_min), float(surface.z_max)
    if length <= 0 or z_max <= z_min:
        return None
    cell = max(float(pixel_m), max(length, z_max - z_min) / float(max_px))
    width, height = int(math.ceil(length / cell)), int(math.ceil((z_max - z_min) / cell))
    if width < 4 or height < 4:
        return None
    u = (np.arange(width) + 0.5) * cell
    z = z_max - (np.arange(height) + 0.5) * cell
    uu, zz = np.meshgrid(u, z)
    inside = shapely.contains_xy(surface.polygon, uu.ravel(), zz.ravel()).reshape(height, width)
    return {"cell": cell, "u": uu, "z": zz, "inside": inside, "z_max": z_max, "width": width, "height": height}


def facade_world(surface, u: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Local 3D points of facade coordinates (u along the wall, z height)."""
    origin = np.asarray(surface.origin_xy, dtype=float)
    direction = np.asarray(surface.direction_xy, dtype=float)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    xy = origin[None, :] + np.asarray(u, dtype=float).reshape(-1, 1) * direction[None, :]
    return np.column_stack((xy, np.asarray(z, dtype=float).reshape(-1)))


# ----------------------------------------------------------------------------------------------------- regions -> rects
def label_regions(labels: np.ndarray, grid: Mapping[str, Any], settings: Mapping[str, Any], views: np.ndarray | None = None) -> list[dict]:
    """Opening rectangles (facade frame) of a fused class raster (0 none, 1 window, 2 door, 3 garage door; rows top-down)."""
    import scipy.ndimage as ndi

    cell = float(grid["cell"])
    z_top = float(grid["z_max"])
    result: list[dict] = []
    for kind, classes in (("window", (1,)), ("door", (2, 3))):
        mask = np.isin(labels, classes)
        if not mask.any():
            continue
        mask = ndi.binary_opening(mask, structure=np.ones((2, 2)))
        parts, count = ndi.label(mask, structure=np.ones((3, 3)))
        for index, region in enumerate(ndi.find_objects(parts), start=1):
            if region is None:
                continue
            rows, cols = region
            sub = parts[region] == index
            width = (cols.stop - cols.start) * cell
            height = (rows.stop - rows.start) * cell
            fill = float(sub.mean())
            if width < float(settings["min_width_m"]) or height < float(settings["min_height_m"]) or fill < float(settings["min_fill"]):
                continue
            garage = kind == "door" and bool((labels[region][sub] == 3).mean() > 0.5)
            item = {"kind": kind, "u0": cols.start * cell, "u1": cols.stop * cell, "z0": z_top - rows.stop * cell, "z1": z_top - rows.start * cell,
                    "fill": round(fill, 3), "garage": garage}
            if views is not None:
                item["photo_views"] = int(np.max(views[region][sub])) if sub.any() else 0
            result.append(item)
    return result


def fuse_votes(votes: np.ndarray, seen: np.ndarray, settings: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Fused class raster and the number of agreeing views per cell from per-class vote counts ((C, H, W)) and seen counts."""
    if votes.ndim != 3 or not votes.shape[0]:
        return np.zeros(seen.shape, dtype=np.uint8), np.zeros(seen.shape, dtype=np.int32)
    total = votes.sum(axis=0)
    best = np.argmax(votes, axis=0)
    share = np.where(seen > 0, total / np.maximum(seen, 1), 0.0)
    chosen = (share >= float(settings["min_vote_share"])) & (seen > 0)
    labels = np.where(chosen, best + 1, 0).astype(np.uint8)
    return labels, np.where(chosen, total, 0).astype(np.int32)


# ---------------------------------------------------------------------------------------------------- merge with grid
def _area(item: Mapping[str, float]) -> float:
    return max(0.0, item["u1"] - item["u0"]) * max(0.0, item["z1"] - item["z0"])


def _intersection(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    return max(0.0, min(a["u1"], b["u1"]) - max(a["u0"], b["u0"])) * max(0.0, min(a["z1"], b["z1"]) - max(a["z0"], b["z0"]))


def facade_point_frame(points: np.ndarray, classes: np.ndarray, surface) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(u, depth, z, opening-class?) of points in the frame of one facade surface (depth along the surface normal)."""
    from samcloud.drone.contracts import DOOR, WINDOW

    origin = np.asarray(surface.origin_xy, dtype=float)
    direction = np.asarray(surface.direction_xy, dtype=float)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    normal = np.array([-direction[1], direction[0]])
    rel = np.asarray(points, dtype=float)[:, :2] - origin
    return rel @ direction, rel @ normal, np.asarray(points, dtype=float)[:, 2], np.isin(np.asarray(classes), (WINDOW, DOOR))


def point_evidence(frame: tuple[np.ndarray, ...], rect: Mapping[str, float], ring_m: float = 0.5) -> dict[str, float]:
    """Window/door-class points inside ``rect`` and wall-point densities inside and in a ``ring_m`` band around it."""
    u, depth, z, opening = frame
    inside = (u >= rect["u0"]) & (u <= rect["u1"]) & (z >= rect["z0"]) & (z <= rect["z1"])
    around = (u >= rect["u0"] - ring_m) & (u <= rect["u1"] + ring_m) & (z >= rect["z0"] - ring_m) & (z <= rect["z1"] + ring_m) & ~inside
    wall = ~opening & (np.abs(depth) <= 0.2)
    area_in = max(_area(rect), 1e-6)
    area_around = max((rect["u1"] - rect["u0"] + 2 * ring_m) * (rect["z1"] - rect["z0"] + 2 * ring_m) - area_in, 1e-6)
    return {"window_points": int((inside & opening & (np.abs(depth) <= 0.6)).sum()),
            "wall_inside": float((inside & wall).sum()) / area_in, "wall_around": float((around & wall).sum()) / area_around}


def measured_columns(frame: tuple[np.ndarray, ...] | None, rect: Mapping[str, float], *, cell: float = 0.1, pier_min_m: float = 0.2,
                     pier_share: float = 0.6, mullion_min_m: float = 0.1, mullion_share: float = 0.8) -> list[tuple[float, float]]:
    """Wall columns measured inside an opening rectangle: (u0, u1) of every pier (>= ``pier_min_m`` wide, rows ``pier_share``
    full of wall points) or mullion (>= ``mullion_min_m``, rows ``mullion_share`` full), as in the point-grid detector."""
    if frame is None:
        return []
    u, depth, z, opening = frame
    width, height = rect["u1"] - rect["u0"], rect["z1"] - rect["z0"]
    columns, rows = int(math.floor(width / cell)), int(math.floor(height / cell))
    if columns < 3 or rows < 2:
        return []
    chosen = (u >= rect["u0"]) & (u < rect["u0"] + columns * cell) & (z >= rect["z0"]) & (z < rect["z0"] + rows * cell)
    wall = np.zeros((rows, columns), dtype=bool)
    glass = np.zeros((rows, columns), dtype=bool)
    col = ((u - rect["u0"]) / cell).astype(int)
    row = ((z - rect["z0"]) / cell).astype(int)
    pick = chosen & ~opening & (np.abs(depth) <= 0.2)
    wall[row[pick], col[pick]] = True
    pick = chosen & opening & (np.abs(depth) <= 0.6)
    glass[row[pick], col[pick]] = True
    share = (wall & ~glass).mean(axis=0)
    result: list[tuple[float, float]] = []
    start = None
    for index, value in enumerate(list(share) + [0.0]):
        if value >= pier_share and start is None:
            start = index
        elif value < pier_share and start is not None:
            run = (index - start) * cell
            strong = float(share[start:index].max()) >= mullion_share
            if 0 < start and index < columns and (run >= pier_min_m - 1e-9 or (run >= mullion_min_m - 1e-9 and strong)):
                result.append((rect["u0"] + start * cell, rect["u0"] + index * cell))
            start = None
    return result


def _split_at_measured(photo: dict, frame: tuple[np.ndarray, ...] | None, *, pier_min_m: float, min_piece_m: float = 0.4,
                       grid_settings: Mapping[str, Any] | None = None) -> list[dict]:
    """Split a photo opening at the wall columns measured inside it (piers keep their width, mullions split it);
    without a measured column it stays one continuous ribbon."""
    grid_settings = grid_settings or {}
    cuts = measured_columns(frame, photo, pier_min_m=pier_min_m, mullion_min_m=float(grid_settings.get("mullion_min_m", 0.1)),
                            mullion_share=float(grid_settings.get("mullion_share", 0.8)))
    pieces: list[dict] = []
    left = photo["u0"]
    for cut0, cut1 in cuts:
        if cut1 - cut0 < pier_min_m:  # a mullion: both pieces meet in its middle
            cut0 = cut1 = 0.5 * (cut0 + cut1)
        if cut0 - left >= min_piece_m and photo["u1"] - cut1 >= min_piece_m:
            pieces.append({**photo, "u0": left, "u1": cut0})
            left = cut1
    pieces.append({**photo, "u0": left, "u1": photo["u1"]})
    return pieces


def merge_photo_candidates(grid: list[dict], photo: list[dict], frame: tuple[np.ndarray, ...] | None, settings: Mapping[str, Any], *,
                           seen: Mapping[str, Any] | None = None, pier_min_m: float = 0.2,
                           grid_settings: Mapping[str, Any] | None = None) -> tuple[list[dict], list[tuple[str, dict]]]:
    """Grid candidates and photo rectangles of one facade -> merged candidates and (reason, candidate) rejections.

    ``seen`` (optional) holds the fused facade rasters of the photos (``cell``, ``z_max``, ``seen`` views per cell,
    ``labelled`` cells) for the veto of grid openings the photos clearly did not see as windows.
    """
    cfg = photo_settings(settings)
    merged: list[dict] = []
    rejected: list[tuple[str, dict]] = []
    used: set[int] = set()
    min_views = int(cfg["min_photo_views"])
    for item in sorted(photo, key=_area, reverse=True):
        # Overlap relative to the smaller rectangle, and a grid candidate may support several photo openings: one grid
        # band over several windows used to swallow the first photo window and reject all others on it ("only partly over a
        # grid opening"; a drone test project, building-2: 78 rejected, F1 vs. the reference IFC 0.604 -> 0.654)
        inside = [index for index, g in enumerate(grid) if _intersection(g, item) >= 0.3 * max(min(_area(g), _area(item)), 1e-9)]
        if inside:
            used.update(inside)
            members = [grid[index] for index in inside]
            for piece in _split_at_measured(item, frame, pier_min_m=pier_min_m, min_piece_m=float((grid_settings or {}).get("min_piece_m", 0.4)),
                                            grid_settings=grid_settings):
                support = [g for g in members if _intersection(g, piece) > 0.0]
                points = int(sum(g["points"] for g in support))
                door = item["kind"] == "door" or any(g["kind"] == "door" for g in support)
                merged.append({
                    "kind": "door" if door else "window", "u0": float(piece["u0"]), "u1": float(piece["u1"]), "z0": float(piece["z0"]), "z1": float(piece["z1"]),
                    "points": points, "views": int(max([g["views"] for g in support] or [0])), "photo_views": int(item.get("photo_views", 0)),
                    "median_views": float(max([g.get("median_views", 0.0) for g in support] or [0.0])), "coverage": float(item.get("fill", 1.0)),
                    # the photo rectangle is clipped to the facade polygon: a grid part reaching past the facade end no longer matters
                    "score": float(points + 10.0 * _area(piece)), "inside": True, "source": "photo+grid",
                })
            continue
        if item.get("trusted"):
            # A SAM3 rectangle of a regular facade ortho needs no point evidence and no second photo; the grid
            # candidates it touches are the same window seen by the points (no duplicate)
            touched = [index for index, g in enumerate(grid) if _intersection(g, item) > 0.0]
            used.update(touched)
            points = int(sum(grid[index]["points"] for index in touched))
            merged.append({
                "kind": item["kind"], "u0": float(item["u0"]), "u1": float(item["u1"]), "z0": float(item["z0"]), "z1": float(item["z1"]),
                "points": points, "views": int(max([grid[index]["views"] for index in touched] or [0])), "photo_views": int(item.get("photo_views", 0)),
                "median_views": 0.0, "coverage": float(item.get("fill", 1.0)), "score": float(points + 10.0 * _area(item)) + 1000.0,
                "inside": True, "source": str(item.get("source", "ortho_sam")), "trusted": True,
            })
            continue
        if any(_intersection(g, item) > 0.0 for g in grid):
            rejected.append(("photo opening only partly over a grid opening", item))
            continue
        if int(item.get("photo_views", 0)) < min_views:
            rejected.append((f"photo opening seen in {item.get('photo_views', 0)} photo(s), need {min_views}", item))
            continue
        evidence = point_evidence(frame, item) if frame is not None else {"window_points": 0, "wall_inside": 1.0, "wall_around": 1.0}
        # blank = the wall is measured inside the rectangle as densely as around it; a hole (glass gives no depth) or an
        # unmeasured facade part does not contradict the photos
        hole = evidence["wall_around"] > 0 and evidence["wall_inside"] <= float(cfg["evidence_hole_ratio"]) * evidence["wall_around"]
        unmeasured = evidence["wall_inside"] < float(cfg["blank_min_density"])
        if evidence["window_points"] < int(cfg["evidence_window_points"]) and not hole and not unmeasured:
            rejected.append(("photo opening on a measured blank wall (no window points, no hole)", {**item, **evidence}))
            continue
        for piece in _split_at_measured(item, frame, pier_min_m=pier_min_m, min_piece_m=float((grid_settings or {}).get("min_piece_m", 0.4)),
                                        grid_settings=grid_settings):
            merged.append({
                "kind": item["kind"], "u0": float(piece["u0"]), "u1": float(piece["u1"]), "z0": float(piece["z0"]), "z1": float(piece["z1"]),
                "points": int(evidence["window_points"]), "views": 0, "photo_views": int(item.get("photo_views", 0)), "median_views": 0.0,
                "coverage": float(item.get("fill", 1.0)), "score": float(evidence["window_points"] + 10.0 * _area(piece)), "inside": True, "source": "photo",
            })
    for index, g in enumerate(grid):
        if index in used:
            continue
        if cfg["veto"] and seen is not None and _photo_blank(g, seen, cfg):
            rejected.append(("photos show a blank wall here", g))
            continue
        merged.append(dict(g))
    return merged, rejected


def _photo_blank(candidate: Mapping[str, float], seen: Mapping[str, Any], cfg: Mapping[str, Any]) -> bool:
    cell, z_top = float(seen["cell"]), float(seen["z_max"])
    views, labelled = np.asarray(seen["seen"]), np.asarray(seen["labelled"])
    c0, c1 = int(max(0, math.floor(candidate["u0"] / cell))), int(min(views.shape[1], math.ceil(candidate["u1"] / cell)))
    r0, r1 = int(max(0, math.floor((z_top - candidate["z1"]) / cell))), int(min(views.shape[0], math.ceil((z_top - candidate["z0"]) / cell)))
    if c1 <= c0 or r1 <= r0:
        return False
    block = views[r0:r1, c0:c1]
    seen_share = float((block >= int(cfg["min_photo_views"])).mean())
    label_share = float((labelled[r0:r1, c0:c1] > 0).mean())
    return seen_share >= float(cfg["veto_seen_share"]) and label_share <= float(cfg["veto_max_vote_share"])


def align_columns(candidates: list[dict], tolerance: float) -> None:
    """Snap left / right edges of openings on one facade to shared values (window columns over several rows)."""
    for key in ("u0", "u1"):
        order = sorted(range(len(candidates)), key=lambda i: candidates[i][key])
        group: list[int] = []
        for index in order + [None]:
            if index is not None and (not group or candidates[index][key] - candidates[group[0]][key] <= tolerance):
                group.append(index)
                continue
            # only edges of openings in different rows (stacked) are a column
            if len(group) > 1 and len({round(candidates[i]["z0"], 1) for i in group}) == len(group):
                median = float(np.median([candidates[i][key] for i in group]))
                for i in group:
                    candidates[i][key] = median
            group = [index] if index is not None else []
    for item in candidates:
        if item["u1"] < item["u0"]:
            item["u0"], item["u1"] = item["u1"], item["u0"]


# ------------------------------------------------------------------------------------------------------ the detector
class FacadePhotoDetector:
    """Rectify facade photos and label them with SAM3; one model load per run, GPU released by :meth:`close`."""

    def __init__(self, project: Path | str, frame, config: Mapping[str, Any] | None, *, labeler_factory: Callable[[], Any] | None = None,
                 views: list | None = None, transform: Callable[[np.ndarray], np.ndarray] | None = None):
        self.project = Path(project)
        self.frame = frame
        self.settings = photo_settings(config)
        self.report: dict[str, Any] = {"facades": 0, "labelled": 0, "cached": 0, "skipped": {}, "views": 0}
        self._labeler_factory = labeler_factory
        self._labeler = None
        self._views = views
        self._transform = transform
        self._mpu: float | None = None
        self._images: OrderedDict[str, np.ndarray] = OrderedDict()
        self._depths: OrderedDict[str, np.ndarray | None] = OrderedDict()
        self._available: bool | None = None
        self._cache_dir = self.project / "processing_cache" / "facade_photos"

    # -- setup
    def _skip(self, reason: str) -> None:
        self.report["skipped"][reason] = int(self.report["skipped"].get(reason, 0)) + 1

    def _setup(self, sample_local: np.ndarray) -> bool:
        if self._available is not None:
            return self._available
        self._available = False
        try:
            if self._views is None:
                from samcloud.assistant.visual.views import load_views

                self._views = [view for view in load_views(self.project, "outdoor") if view.image_path is not None]
            self.report["views"] = len(self._views)
            if not self._views:
                self.report["reason"] = "no registered photos"
                return False
            if self._transform is None and getattr(self.frame, "epsg", 2056) is None:
                self._transform = lambda p: np.asarray(p, dtype=float) * self.frame.units_per_metre
                self.report["camera_frame"] = "local reconstruction"
            if self._transform is None:
                from samcloud.tools.class_audit.cameras import frame_transform

                cams = [view.camera if hasattr(view, "camera") else view for view in self._views]
                lv95 = self.frame.to_lv95(sample_local) if self.frame is not None else sample_local
                transform, description = frame_transform(lv95, cams, self.project, log=LOGGER.info)
                to_lv95 = self.frame.to_lv95 if self.frame is not None else (lambda p: np.asarray(p, float))
                if transform is None:
                    self._transform = lambda p: np.asarray(to_lv95(p), dtype=float)
                else:
                    self._transform = lambda p, _t=transform: np.asarray(_t(np.asarray(to_lv95(p), dtype=float)), dtype=float)
                self.report["camera_frame"] = description
            centre = np.asarray(sample_local, dtype=float).mean(axis=0)
            moved = self._transform(np.vstack((centre, centre + (1.0, 0.0, 0.0))))
            self._mpu = 1.0 / max(float(np.linalg.norm(moved[1] - moved[0])), 1e-9)  # metres per camera unit
            self._available = True
        except Exception as exc:  # noqa: BLE001 - photos are optional evidence
            self.report["reason"] = f"photo setup failed: {type(exc).__name__}: {exc}"
            LOGGER.warning("facade photos: %s", self.report["reason"])
        return self._available

    def _labeler_or_none(self):
        if self._labeler is not None:
            return self._labeler
        if self.report.get("labeler_failed"):
            return None
        try:
            if self._labeler_factory is not None:
                self._labeler = self._labeler_factory()
            else:
                from samcloud.core.gpu_memory import gpu_usable

                usable, reason = gpu_usable(float(self.settings["min_gpu_gb"]))
                if not usable:  # No CUDA / SAMCLOUD_NO_GPU / too little memory: point grid (and cached labels) only, no CPU SAM run
                    self.report["labeler_failed"] = reason
                    return None
                from samcloud.engine.sam_labeler import SemanticLabeler

                prompts = self.settings["prompts"]
                self._labeler = SemanticLabeler(list(CLASS_NAMES), prompts=[prompts.get(name, [name]) for name in CLASS_NAMES],
                                                conf=float(self.settings["conf"]))
        except Exception as exc:  # noqa: BLE001 - no SAM: the point grid stays alone
            self.report["labeler_failed"] = f"{type(exc).__name__}: {exc}"
            LOGGER.warning("facade photos: SAM3 unavailable (%s)", self.report["labeler_failed"])
            return None
        return self._labeler

    def close(self) -> None:
        """Drop the SAM model and hand its GPU memory back."""
        had = self._labeler is not None
        self._labeler = None
        self._images.clear()
        self._depths.clear()
        if had and self._labeler_factory is None:
            try:
                from samcloud.core.gpu_memory import release_cuda_memory

                self.report["gpu_release"] = {key: value for key, value in release_cuda_memory().items() if key.endswith("_gb")}
            except Exception as exc:  # noqa: BLE001
                self.report["gpu_release"] = f"failed: {exc}"

    # -- photo access
    def _image(self, view) -> np.ndarray | None:
        key = str(view.name)
        if key in self._images:
            self._images.move_to_end(key)
            return self._images[key]
        import cv2

        path = getattr(view, "image_path", None)
        image = read_stored(path) if path is not None else None
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self._images[key] = image
        while len(self._images) > 6:
            self._images.popitem(last=False)
        return image

    def _depth(self, view) -> np.ndarray | None:
        key = str(view.name)
        if key in self._depths:
            return self._depths[key]
        from samcloud.tools.class_audit.cameras import read_depth

        depth = read_depth(getattr(view, "depth_path", None))
        self._depths[key] = depth
        while len(self._depths) > 12:
            self._depths.popitem(last=False)
        return depth

    def _project(self, view, local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from samcloud.tools.class_audit.cameras import project_np

        camera = view.camera if hasattr(view, "camera") else view
        return project_np(camera, self._transform(local))

    def _visible(self, view, local: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pixel coordinates and an unoccluded-and-inside mask of local points in one photo."""
        return self._visible_camera_frame(view, self._transform(local))

    def _visible_camera_frame(self, view, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`_visible` for points already in the camera (COLMAP world) frame (``self._transform`` applied)."""
        from samcloud.tools.class_audit.cameras import project_np

        camera = view.camera if hasattr(view, "camera") else view
        u, v, z = project_np(camera, np.asarray(points, dtype=float))
        ok = (z > 1e-3) & (u >= 0) & (u < camera.width - 1) & (v >= 0) & (v < camera.height - 1)
        depth = self._depth(view)
        if depth is not None and ok.any():
            dh, dw = depth.shape[:2]
            measured = depth[np.clip((v[ok] * dh / camera.height).astype(int), 0, dh - 1), np.clip((u[ok] * dw / camera.width).astype(int), 0, dw - 1)]
            tol = float(self.settings["occlusion_m"]) / max(self._mpu or 1.0, 1e-9)
            blocked = (measured > 0) & (measured < z[ok] - np.maximum(tol, 0.03 * z[ok]))
            index = np.flatnonzero(ok)
            ok[index[blocked]] = False
        return u, v, ok

    def _rank_views(self, surface) -> list[tuple[float, Any]]:
        cfg = self.settings
        length, z_min, z_max = float(surface.length), float(surface.z_min), float(surface.z_max)
        us, zs = np.meshgrid(np.arange(0.25, max(length, 0.5), 0.5), np.arange(z_min + 0.25, max(z_max, z_min + 0.5), 0.5))
        import shapely

        keep = shapely.contains_xy(surface.polygon, us.ravel(), zs.ravel())
        if keep.sum() < 4:
            return []
        probe = facade_world(surface, us.ravel()[keep], zs.ravel()[keep])
        centre = probe.mean(axis=0)
        normal = np.r_[np.asarray(surface.normal_xy, dtype=float), 0.0]
        ends = self._transform(np.vstack((centre, centre + normal, centre + np.r_[np.asarray(surface.direction_xy, float), 0.0])))
        n_cam = ends[1] - ends[0]
        n_cam /= max(float(np.linalg.norm(n_cam)), 1e-12)
        cos_limit = math.cos(math.radians(float(cfg["max_view_angle_deg"])))
        ranked = []
        for view in self._views:
            camera = view.camera if hasattr(view, "camera") else view
            towards = np.asarray(camera.center, dtype=float) - ends[0]
            distance = float(np.linalg.norm(towards))
            if distance <= 1e-6:
                continue
            cosine = float(towards @ n_cam) / distance
            if cosine < cos_limit:
                continue
            pixels_per_m = float(camera.fx) / max(distance * (self._mpu or 1.0), 1e-6)
            if pixels_per_m < float(cfg["min_pixels_per_m"]):
                continue
            _u, _v, ok = self._visible(view, probe)
            share = float(ok.mean())
            if share < float(cfg["min_visible_share"]):
                continue
            ranked.append((share * cosine * min(pixels_per_m, 120.0), view))
        ranked.sort(key=lambda item: -item[0])
        return ranked[: int(cfg["max_views"])]

    def _rectify(self, view, surface, grid: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
        import cv2

        image = self._image(view)
        if image is None:
            return None
        camera = view.camera if hasattr(view, "camera") else view
        local = facade_world(surface, grid["u"].ravel(), grid["z"].ravel())
        u, v, ok = self._visible(view, local)
        ok &= grid["inside"].ravel()
        sx, sy = image.shape[1] / float(camera.width), image.shape[0] / float(camera.height)
        map_x = np.where(ok, u * sx, -1).astype(np.float32).reshape(grid["height"], grid["width"])
        map_y = np.where(ok, v * sy, -1).astype(np.float32).reshape(grid["height"], grid["width"])
        rectified = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
        valid = ok.reshape(grid["height"], grid["width"])
        rectified[~valid] = 128
        return rectified, valid

    # -- caching
    def _key(self, surface, views: list, with_bottom: bool = True) -> str:
        """Cache key of a facade's votes; ``with_bottom=False`` leaves the facade bottom out: the vote raster is
        anchored at the top (rows top-down), so a slightly changed terrain at the wall foot keeps the labels."""
        z = [round(float(surface.z_min), 2), round(float(surface.z_max), 2)] if with_bottom else ["top", round(float(surface.z_max), 2)]
        payload = {"v": PHOTO_VERSION, "b": int(surface.building_id), "o": np.round(np.asarray(surface.origin_xy, float), 2).tolist(),
                   "d": np.round(np.asarray(surface.direction_xy, float), 3).tolist(), "l": round(float(surface.length), 2),
                   "z": z, "views": [str(view.name) for view in views],
                   "s": {key: self.settings[key] for key in ("prompts", "conf", "pixel_m", "max_image_px", "occlusion_m", "min_vote_share")}}
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]

    def _load_cached(self, key: str) -> dict | None:
        path = self._cache_dir / f"{key}.npz"
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                return {"votes": data["votes"], "seen": data["seen"], "views": [str(item) for item in data["views"]]}
        except (OSError, ValueError, KeyError):
            return None

    def _store(self, key: str, votes: np.ndarray, seen: np.ndarray, views: list[str]) -> None:
        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self._cache_dir / f"{key}.npz", votes=votes.astype(np.uint8), seen=seen.astype(np.uint8), views=np.asarray(views))
        except OSError as exc:  # a read-only project still gets the detections of this run
            LOGGER.info("facade photos: cache not written (%s)", exc)

    # -- main entry
    def detect(self, model, surfaces: list) -> dict[int, dict[str, Any]]:
        """Per facade index: ``{"rects": [...], "seen": {...}}`` for the surfaces of one building (empty without photos)."""
        cfg = self.settings
        result: dict[int, dict[str, Any]] = {}
        usable = [s for s in surfaces if float(s.length) >= float(cfg["min_facade_m"]) and float(s.z_max - s.z_min) >= float(cfg["min_facade_height_m"])
                  and float(s.polygon.area) >= float(cfg["min_facade_m"]) * float(cfg["min_facade_height_m"])]
        if not usable:
            return result
        vertices = np.asarray(model.vertices, dtype=float)
        if not self._setup(vertices[:: max(1, len(vertices) // 200)]):
            return result
        for surface in usable:
            self.report["facades"] += 1
            grid = facade_grid(surface, float(cfg["pixel_m"]), int(cfg["max_image_px"]))
            if grid is None:
                self._skip("degenerate facade")
                continue
            try:
                ranked = self._rank_views(surface)
            except Exception as exc:  # noqa: BLE001
                self._skip(f"view ranking failed: {type(exc).__name__}")
                LOGGER.info("facade photos: view ranking failed: %s", exc)
                continue
            if not ranked:
                self._skip("no usable photo")
                continue
            views = [view for _score, view in ranked]
            key = self._key(surface, views, with_bottom=False)
            cached = self._load_cached(self._key(surface, views)) or self._load_cached(key)
            if cached is not None and cached["votes"].shape[2] == grid["width"] and cached["votes"].shape[1] != grid["height"]                     and (abs(cached["votes"].shape[1] - grid["height"]) * float(grid["cell"]) <= 1.0 or self._labeler_or_none() is None):
                # The same facade with a slightly moved bottom (terrain at the wall foot): the top rows are the same
                # cells; new bottom rows stay unseen (no vote), removed ones are dropped
                rows = min(cached["votes"].shape[1], grid["height"])
                votes = np.zeros((cached["votes"].shape[0], grid["height"], grid["width"]), dtype=np.int32)
                seen = np.zeros((grid["height"], grid["width"]), dtype=np.int32)
                votes[:, :rows], seen[:rows] = cached["votes"][:, :rows], cached["seen"][:rows]
                cached = {"votes": votes, "seen": seen}
                self.report["cached_bottom_moved"] = self.report.get("cached_bottom_moved", 0) + 1
            if cached is not None and cached["votes"].shape[1:] == grid["inside"].shape:
                votes, seen = cached["votes"].astype(np.int32), cached["seen"].astype(np.int32)
                self.report["cached"] += 1
            else:
                labeler = self._labeler_or_none()
                if labeler is None:
                    self._skip("SAM3 unavailable")
                    continue
                votes = np.zeros((len(CLASS_NAMES), grid["height"], grid["width"]), dtype=np.int32)
                seen = np.zeros((grid["height"], grid["width"]), dtype=np.int32)
                labelled_views = 0
                for view in views:
                    rectified = self._rectify(view, surface, grid)
                    if rectified is None:
                        continue
                    image, valid = rectified
                    try:
                        labels, _conf = labeler.label_image_scores(image)
                    except Exception as exc:  # noqa: BLE001 - one failing photo
                        LOGGER.info("facade photos: SAM3 failed on %s: %s", view.name, exc)
                        continue
                    labels = np.asarray(labels)
                    seen += valid
                    for index in range(len(CLASS_NAMES)):
                        votes[index] += valid & (labels == index + 1)
                    self.report["labelled"] += 1
                    labelled_views += 1
                if labelled_views == 0:
                    self._skip("SAM3 failed on all photos")
                    continue
                self._store(key, votes, seen, [str(view.name) for view in views])
            labels, agreeing = fuse_votes(votes, seen, cfg)
            rects = label_regions(labels, grid, cfg, agreeing)
            result[int(surface.facade_index)] = {"rects": rects, "seen": {"cell": grid["cell"], "z_max": grid["z_max"], "seen": seen, "labelled": labels},
                                                 "views": [str(view.name) for view in views]}
        return result


__all__ = [
    "CLASS_NAMES", "DEFAULT_PHOTO", "FacadePhotoDetector", "align_columns", "facade_grid", "facade_point_frame", "facade_world", "fuse_votes",
    "label_regions", "merge_photo_candidates", "photo_settings", "point_evidence",
]
