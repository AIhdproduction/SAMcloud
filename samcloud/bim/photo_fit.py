# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Bounded photo-fit of the indoor plan (analysis-by-synthesis), run once after ``cad_snap`` and before the plan structure.

The shared plan (wall pieces, openings, rooms, DXF layers) is rendered into the oriented photos with the realism
machinery of :mod:`samcloud.assistant.visual.realism` (:class:`RealismState`: z-buffer per view, per-element depth
rows, direction-matched edge rows, silhouette counts against the SAM labels, incremental re-measuring).  Each free
parameter gets a robust 1D fit:

* wall face: offset along the wall normal (one parameter per face of a wall run; one seen face moves the run rigidly,
  two seen faces may change the thickness),
* opening jamb: offset along the host wall (left / right jamb: along-wall shift of the opening plus width delta).

Room edges follow the wall faces they lie on (the displacement field of :mod:`samcloud.cad_snap` moves every vertex in
a moved band, so DXF layers, wall pieces, rooms and openings move identically and DXF / IFC stay consistent).

Loss of one parameter (fit views only): ``w_depth * mean_view(mean Huber(depth residual / depth_scale)) +
w_edges * mean_view(mean Huber(edge residual / edge_scale)) + w_silhouette * (1 - silhouette share) +
w_prior * (offset / soft_shift)^2``.  The step is the IRLS minimiser of the linearised depth / edge terms plus the
prior; it is applied, the views are re-measured, and the step is kept only when the measured loss drops by at least
``min_gain`` (relative).  Hard limits: ``max_shift_m`` total per pass (evidence asking for more is rejected, not
clamped), ``min_views`` independent camera stations, thickness in ``[min_thickness_m, max_thickness_m]`` (snapped to
the standard thicknesses of ``bim_scene.yaml`` when those are on), openings stay hosted and at least
``min_opening_width_m`` wide, rooms stay valid polygons.  Every ``holdout_every``-th camera station is never used for
fitting; its loss before / after is reported separately (``holdout``).  Glass / mirror pixels (SAM window class,
``sam_mirror`` masks) never give depth, and the borders of 360 cube faces give neither depth nor edges.

Window coverage guard (``opening_guard``): with an ``opening_coverage`` measure from the caller (share of window-class
evidence covered by the window openings) a fit that lowers it is not applied: it is retried without the jamb moves and
without moving the walls that host a window, and dropped completely when that still lowers it.

Default OFF (``config/photo_refine.yml``; ``SAMCLOUD_PHOTO_FIT=0/1`` overrides).  With it off nothing is computed and
nothing changes, not even the plan fingerprint.  Never fatal: the caller keeps the plan on any exception, and the
overrides are discarded wholesale when an invariant (``samcloud.bim.invariants``) newly fails.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterable

import numpy as np
from shapely.geometry import Polygon

_LOGGER = logging.getLogger(__name__)

SETTINGS_FILE = "photo_refine.yml"
ENV_SWITCH = "SAMCLOUD_PHOTO_FIT"
REPORT_NAME = "photo_fit.json"
REPORT_VERSION = 1
CUBE_FACES = frozenset({"front", "back", "left", "right", "up", "down"})

# patchable clock (tests advance it to exercise the time cap)
_now: Callable[[], float] = time.monotonic


# --------------------------------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PhotoFitSettings:
    enabled: bool = False
    max_shift_m: float = 0.10
    soft_shift_m: float = 0.03
    min_views: int = 3
    max_views: int = 300
    working_px: int = 480
    max_iterations: int = 5
    max_seconds_per_level: float = 120.0
    holdout_every: int = 5
    loss_depth: float = 1.0
    loss_edges: float = 1.0
    loss_silhouette: float = 0.5
    loss_prior: float = 0.2
    depth_scale_m: float = 0.02
    edge_scale_px: float = 2.0
    min_gain: float = 0.05
    min_shift_m: float = 0.005
    min_thickness_m: float = 0.06
    max_thickness_m: float = 0.60
    thickness_tolerance_m: float = 0.01
    standard_thickness: bool = True
    fit_openings: bool = True
    min_opening_width_m: float = 0.40
    exclude_labels: tuple[str, ...] = ("window",)
    mirror_masks: bool = True
    mask_dilate_px: int = 2
    cube_border_frac: float = 0.03
    station_merge_m: float = 0.10
    min_depth_rows: int = 8
    min_edge_rows: int = 4
    # Window coverage as a protection criterion: when the caller measures it (``opening_coverage``), a fit that lowers
    # it by more than the tolerance is not applied (first without the jamb moves and the walls that host a window,
    # then not at all).  A wall moved off its window frames or a narrowed window loses coverage.
    opening_guard: bool = True
    opening_guard_tolerance: float = 0.0

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


_CONFIRMED = frozenset({"accepted", "below_min_shift", "converged", "no_gain"})  # reasons of a face the photos measured
_LOSS_KEYS = {"depth": "loss_depth", "edges": "loss_edges", "silhouette": "loss_silhouette", "prior": "loss_prior"}


def settings_from_mapping(data: dict[str, Any] | None) -> PhotoFitSettings:
    """Settings from a ``photo_refine.yml`` mapping (unknown keys ignored, ``loss`` sub-mapping flattened)."""
    data = dict(data or {})
    values: dict[str, Any] = {}
    defaults = PhotoFitSettings()
    for key, value in (data.pop("loss", None) or {}).items():
        if key in _LOSS_KEYS:
            values[_LOSS_KEYS[key]] = float(value)
    for key, value in data.items():
        if not hasattr(defaults, key) or value is None:
            continue
        current = getattr(defaults, key)
        if isinstance(current, bool):
            values[key] = bool(value)
        elif isinstance(current, int):
            values[key] = int(value)
        elif isinstance(current, float):
            values[key] = float(value)
        elif isinstance(current, tuple):
            values[key] = tuple(str(item) for item in (value if isinstance(value, (list, tuple)) else [value]))
        else:
            values[key] = value
    return replace(defaults, **values)


def env_switch() -> bool | None:
    """``SAMCLOUD_PHOTO_FIT``: 0 / false = off, 1 / true = on, unset = config decides."""
    forced = os.environ.get(ENV_SWITCH, "").strip().lower()
    if forced in {"0", "false", "no", "off"}:
        return False
    if forced in {"1", "true", "yes", "on"}:
        return True
    return None


def load_photo_fit_settings(overrides: dict[str, Any] | None = None) -> PhotoFitSettings:
    """``config/photo_refine.yml`` (+ ``SAMCLOUD_CONFIG_OVERLAY`` section ``photo_refine``) + overrides + env switch."""
    from samcloud.core.configuration import CONFIG_DIRECTORY, apply_config_overlay, load_yaml

    path = Path(CONFIG_DIRECTORY) / SETTINGS_FILE
    data = load_yaml(path) if path.is_file() else {}
    data = apply_config_overlay(SETTINGS_FILE, data)
    if overrides:
        data = {**data, **overrides}
    settings = settings_from_mapping(data)
    forced = env_switch()
    if forced is not None:
        settings = replace(settings, enabled=forced)
    return settings


def photo_fit_fingerprint(settings: PhotoFitSettings | None = None) -> str | None:
    """Short digest of the photo-fit settings when enabled, else ``None`` (the plan fingerprint stays unchanged)."""
    chosen = settings if settings is not None else load_photo_fit_settings()
    if not chosen.enabled:
        return None
    code =hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    return f"{chosen.digest()}-{code}"


# --------------------------------------------------------------------------------------------------------------
# inputs / outputs
# --------------------------------------------------------------------------------------------------------------

@dataclass
class PlanInputs:
    """The shared plan right after cad_snap (local plan units; ``units_per_metre`` = local units per true metre)."""

    layers: dict[str, list[dict[str, Any]]]
    openings: list[Any]
    rooms: list[Polygon]
    wall_pieces: list[dict[str, Any]] | None
    wall_bodies: list[Polygon]
    extra_polygons: list[Polygon]
    units_per_metre: float
    floor_z: float
    ceiling_z: float | None
    height_factor: float = 1.0  # opening sill / head (detector metres) -> true metres


@dataclass
class PlanOverrides:
    """Per-element deltas (metres) and the updated plan objects; ``applied`` False = keep the inputs unchanged."""

    applied: bool
    walls: dict[str, dict[str, Any]] = field(default_factory=dict)
    openings: dict[str, dict[str, Any]] = field(default_factory=dict)
    layers: dict[str, list[dict[str, Any]]] | None = None
    opening_objects: list[Any] | None = None
    rooms: list[Polygon] | None = None
    wall_pieces: list[dict[str, Any]] | None = None
    wall_bodies: list[Polygon] | None = None
    extra_polygons: list[Polygon] | None = None
    report: dict[str, Any] = field(default_factory=dict)
    report_path: Path | None = None
    status: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return {"applied": bool(self.applied), "status": self.status, "walls": self.walls, "openings": self.openings}


@dataclass
class _Param:
    """One free parameter: a wall face offset (along the run normal) or a jamb offset (along the run direction)."""

    id: str  # geometry element id
    kind: str  # "wall_face" | "jamb"
    run_id: str
    index: int  # face index (wall) or opening index (jamb)
    side: int  # jamb: -1 left / +1 right; wall: 0
    plan_dir: np.ndarray  # 2D local direction of +1 parameter unit
    anchor: np.ndarray  # a local 3D point on the element (for the world direction)
    silhouette_id: str
    offset: float = 0.0  # metres, accepted so far
    world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    frozen: bool = False
    reason: str = "pending"
    views_fit: int = 0
    views_holdout: int = 0
    attempts: int = 0
    before_fit: dict[str, Any] | None = None
    before_holdout: dict[str, Any] | None = None
    after_fit: dict[str, Any] | None = None
    after_holdout: dict[str, Any] | None = None


# --------------------------------------------------------------------------------------------------------------
# helpers: classes, rasters
# --------------------------------------------------------------------------------------------------------------

def label_codes(names: Iterable[str]) -> set[int]:
    """1-based indoor SAM label codes of the class names (first term of each ``classes.json[indoor]`` entry)."""
    wanted = {str(name).strip().lower() for name in names if str(name).strip()}
    if not wanted:
        return set()
    try:
        from samcloud.core.paths import CONFIG_DIRECTORY

        classes = json.loads((Path(CONFIG_DIRECTORY) / "classes.json").read_text(encoding="utf-8")).get("indoor") or []
    except (OSError, ValueError):
        classes = []
    codes = {index + 1 for index, entry in enumerate(classes) if str(entry).split(",")[0].strip().lower() in wanted}
    if not codes and "window" in wanted:
        codes.add(6)  # indoor default class list: window is the 6th class
    return codes


def window_point_coverage(openings: Iterable[Any], points: Any, tolerance: float = 0.0) -> float:
    """Share of window-class evidence ``points`` (N x 2, plan units) within ``tolerance`` of a window opening rectangle.

    The rectangle of an opening is its width along ``axis_angle`` times its ``wall_thickness`` around ``center``.
    1.0 without evidence points (nothing to lose), 0.0 when there are points but no window.
    """
    xy = np.asarray(points, dtype=float).reshape(-1, 2) if points is not None and np.size(points) else np.zeros((0, 2))
    if not len(xy):
        return 1.0
    covered = np.zeros(len(xy), dtype=bool)
    for opening in openings:
        if str(getattr(opening, "kind", "")).upper() != "WINDOW":
            continue
        angle = float(getattr(opening, "axis_angle", 0.0) or 0.0)
        axis = np.asarray((math.cos(angle), math.sin(angle)))
        normal = np.asarray((-axis[1], axis[0]))
        relative = xy - np.asarray(opening.center, dtype=float)[:2]
        half_width = 0.5 * float(opening.width)
        half_depth = 0.5 * float(getattr(opening, "wall_thickness", 0.0) or 0.0)
        along = np.maximum(np.abs(relative @ axis) - half_width, 0.0)
        across = np.maximum(np.abs(relative @ normal) - half_depth, 0.0)
        covered |= np.hypot(along, across) <= float(tolerance) + 1e-12
    return float(np.mean(covered))


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask
    from scipy.ndimage import binary_dilation

    return binary_dilation(mask, iterations=int(radius))


def _resize_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == shape:
        return mask.astype(bool, copy=False)
    rows = (np.arange(shape[0]) * mask.shape[0] / shape[0]).astype(np.int64)
    cols = (np.arange(shape[1]) * mask.shape[1] / shape[1]).astype(np.int64)
    return mask[np.clip(rows, 0, mask.shape[0] - 1)][:, np.clip(cols, 0, mask.shape[1] - 1)].astype(bool)


def centre_depth(depth: np.ndarray, step: int, rel_tol: float = 0.03) -> np.ndarray:
    """Depth aligned with the realism model buffer: RealismState keeps ``depth[::step, ::step]`` (pixel centre
    ``step * i + 0.5``) but renders the model at the buffer pixel centre ``step * (i + 0.5)``; on an obliquely seen wall
    that half-pixel offset is a systematic ~1 cm depth bias.  Each pixel gets the mean of the ``step x step`` block
    starting at it (centred on the buffer pixel); blocks across a depth jump (spread > ``rel_tol``) or with an invalid
    pixel become invalid (0)."""
    step = int(step)
    if step <= 1:
        return depth
    height, width = depth.shape
    padded = np.zeros((height + step - 1, width + step - 1), dtype=np.float64)
    padded[:height, :width] = depth
    blocks = np.stack([padded[dy:dy + height, dx:dx + width] for dy in range(step) for dx in range(step)])
    low, high = blocks.min(axis=0), blocks.max(axis=0)
    mean = blocks.mean(axis=0)
    ok = (low > 0) & ((high - low) <= rel_tol * np.maximum(mean, 1e-12))
    return np.where(ok, mean, 0.0).astype(np.float32)


def view_face(view: Any) -> str:
    face = str(getattr(view, "face", "") or "").strip().lower()
    if face:
        return face
    name = str(getattr(view, "name", "")).replace("\\", "/")
    return name.split("/", 1)[0].lower() if "/" in name else ""


def mask_raster(raster: Any, *, exclude_codes: set[int], mirror: np.ndarray | None, cube_face: bool,
                settings: PhotoFitSettings, render_step: int = 1) -> Any:
    """Copy of a working raster without glass / mirror depth and (cube faces) without border depth / edges / labels;
    ``render_step`` > 1 centres the depth on the realism buffer pixels (:func:`centre_depth`)."""
    from samcloud.assistant.visual.realism import ViewRaster

    base = raster if isinstance(raster, ViewRaster) else ViewRaster.from_working(raster)
    depth = np.array(base.depth, dtype=np.float32, copy=True)
    labels = np.array(base.labels, copy=True)
    edges = np.array(base.edge_mask, dtype=bool, copy=True)
    shape = depth.shape
    glass = np.zeros(shape, dtype=bool)
    if base.has_labels and exclude_codes:
        glass |= np.isin(labels, list(exclude_codes))
    if mirror is not None and mirror.any():
        mirrored = _resize_mask(mirror, shape)
        glass |= mirrored
        edges &= ~_dilate(_resize_mask(mirror, edges.shape), settings.mask_dilate_px)  # reflections are no edges
    glass = _dilate(glass, settings.mask_dilate_px)
    depth[glass] = 0.0
    depth = centre_depth(depth, render_step)
    if cube_face and settings.cube_border_frac > 0:
        for array, fill in ((depth, 0.0), (labels, -1), (edges, False)):
            height, width = array.shape[:2]
            border = max(1, int(round(settings.cube_border_frac * max(height, width))))
            array[:border, :] = fill
            array[-border:, :] = fill
            array[:, :border] = fill
            array[:, -border:] = fill
    return ViewRaster(edge_mask=edges, orientation=np.asarray(base.orientation, dtype=np.float32), depth=depth,
                      labels=labels, has_labels=bool(base.has_labels))


def _mirror_reader(project: Path | None) -> Callable[[str], np.ndarray | None]:
    directory = None
    if project is not None:
        try:
            from samcloud.tools.class_audit.common import project_layout

            dense = project_layout(project).dense_dir
            directory = None if dense is None else Path(dense) / "sam_mirror"
        except Exception:  # noqa: BLE001 - no mirror masks
            directory = None

    def read(name: str) -> np.ndarray | None:
        if directory is None:
            return None
        path = directory / f"{name}.png"
        if not path.is_file():
            return None
        try:
            import cv2

            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        except Exception:  # noqa: BLE001
            return None
        return None if mask is None else mask > 0

    return read


# --------------------------------------------------------------------------------------------------------------
# geometry of the plan with parameter offsets
# --------------------------------------------------------------------------------------------------------------

def _face_index_of(line: np.ndarray, run: Any) -> int:
    s = float(np.mean((line - run.origin) @ run.normal))
    return int(np.argmin([abs(s - face) for face in run.faces]))


class _PlanModel:
    """Wall runs / jambs of the plan and a renderer of their (offset) geometry in local units."""

    def __init__(self, inputs: PlanInputs) -> None:
        from samcloud.cad_snap.indoor import _jamb_elements, _wall_runs_from_lines, _wall_runs_from_pieces

        upm = float(inputs.units_per_metre)
        self.inputs = inputs
        self.upm = upm
        self.z0 = float(inputs.floor_z)
        self.z1 = float(inputs.ceiling_z) if inputs.ceiling_z is not None and float(inputs.ceiling_z) > self.z0 else self.z0 + 2.5 * upm
        z_range = (self.z0, self.z1)
        pieces = inputs.wall_pieces
        if pieces:
            self.runs = _wall_runs_from_pieces(pieces, upm, z_range)
        else:
            self.runs = _wall_runs_from_lines(inputs.layers.get("A-WALL", []), upm, z_range)
        self.run_by_id = {run.id: run for run in self.runs}
        self.jambs, self.hosts = _jamb_elements(list(inputs.openings), self.runs, upm, inputs.floor_z, inputs.ceiling_z)
        # per run: the face lines of its pieces (line, face index)
        self.lines: dict[str, list[tuple[np.ndarray, int]]] = {}
        for run in self.runs:
            items: list[tuple[np.ndarray, int]] = []
            if pieces and run.meta.get("pieces"):
                for name in run.meta["pieces"]:
                    piece = pieces[int(str(name)[1:]) - 1]
                    for key in ("face", "face_b"):
                        line = np.asarray(piece[key], dtype=float)[:, :2]
                        items.append((line, _face_index_of(line, run)))
            else:
                t0, t1 = run.t_range
                items.append((np.vstack([run.origin + run.direction * t0, run.origin + run.direction * t1]), 0))
            self.lines[run.id] = items

    def params(self, settings: PhotoFitSettings) -> list[_Param]:
        out: list[_Param] = []
        for run in self.runs:
            mid_t = 0.5 * (run.t_range[0] + run.t_range[1])
            for index, face in enumerate(run.faces):
                anchor2 = run.origin + run.direction * mid_t + run.normal * face
                key = f"{run.id}|{index}"
                out.append(_Param(key, "wall_face", run.id, index, 0, run.normal.copy(),
                                  np.array([anchor2[0], anchor2[1], 0.5 * (self.z0 + self.z1)]), key))
        if settings.fit_openings:
            for index, (left, right, host) in sorted(self.hosts.items()):
                if host is None or left is None or right is None:
                    continue
                opening = self.inputs.openings[index]
                centre = np.asarray(opening.center, dtype=float)[:2]
                for side in (-1, 1):
                    point = centre + host.direction * side * 0.5 * float(opening.width)
                    out.append(_Param(f"jamb:O{index + 1:03d}{'L' if side < 0 else 'R'}", "jamb", host.id, index, side,
                                      host.direction.copy(), np.array([point[0], point[1], 0.5 * (self.z0 + self.z1)]),
                                      f"open:O{index + 1:03d}"))
        return out

    def _opening_z(self, opening: Any) -> tuple[float, float]:
        factor = float(self.inputs.height_factor or 1.0)
        kind = str(getattr(opening, "kind", "")).upper()
        sill = getattr(opening, "sill_m", None)
        head = getattr(opening, "head_m", None)
        sill_m = float(sill) * factor if sill is not None else (0.9 if kind == "WINDOW" else 0.0)
        head_m = float(head) * factor if head is not None else (2.1 if kind == "WINDOW" else 2.0)
        z0 = self.z0 + sill_m * self.upm
        z1 = min(self.z0 + head_m * self.upm, self.z1)
        if z1 <= z0 + 0.05 * self.upm:
            z1 = min(z0 + 1.0 * self.upm, self.z1)
        return z0, z1

    def geometry(self, offsets: dict[str, float]) -> Any:
        """``ModelGeometry`` in local units for parameter offsets (metres) keyed by parameter id."""
        from samcloud.assistant.visual.model_geometry import ModelGeometry

        faces: list[np.ndarray] = []
        f_id: list[str] = []
        f_type: list[str] = []
        f_kind: list[str] = []
        edges: list[np.ndarray] = []
        e_id: list[str] = []
        e_type: list[str] = []
        e_kind: list[str] = []

        def quad(p0, p1, z0, z1, element_id, element_type, kind) -> None:
            a = np.array([p0[0], p0[1], z0])
            b = np.array([p1[0], p1[1], z0])
            c = np.array([p1[0], p1[1], z1])
            d = np.array([p0[0], p0[1], z1])
            for tri in ((a, b, c), (a, c, d)):
                tri = np.asarray(tri)
                if float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))) > 1e-12:
                    faces.append(tri)
                    f_id.append(element_id)
                    f_type.append(element_type)
                    f_kind.append(kind)

        def edge(a, b, element_id, element_type, kind) -> None:
            a, b = np.asarray(a, float), np.asarray(b, float)
            if float(np.linalg.norm(b - a)) > 1e-9:
                edges.append(np.vstack([a, b]))
                e_id.append(element_id)
                e_type.append(element_type)
                e_kind.append(kind)

        upm = self.upm
        z0, z1 = self.z0, self.z1
        for run in self.runs:
            for line, index in self.lines[run.id]:
                key = f"{run.id}|{index}"
                shifted = line + run.normal * offsets.get(key, 0.0) * upm
                p0, p1 = shifted[0], shifted[1]
                quad(p0, p1, z0, z1, key, "wall", "wall_face_a" if index == 0 else "wall_face_b")
                edge((p0[0], p0[1], z1), (p1[0], p1[1], z1), key, "wall", "wall_top")
                edge((p0[0], p0[1], z0), (p1[0], p1[1], z0), key, "wall", "wall_bottom")
                # the vertical end edges measure the wall LENGTH (where it meets the next wall), not the face offset: own
                # element id, rendered for occlusion / realism but never a row of the face parameter
                edge((p0[0], p0[1], z0), (p0[0], p0[1], z1), f"{key}~end", "wall", "wall_vertical")
                edge((p1[0], p1[1], z0), (p1[0], p1[1], z1), f"{key}~end", "wall", "wall_vertical")
        for index, (left, right, host) in sorted(self.hosts.items()):
            if host is None:
                continue
            opening = self.inputs.openings[index]
            centre = np.asarray(opening.center, dtype=float)[:2]
            base = f"O{index + 1:03d}"
            s_left = offsets.get(f"jamb:{base}L", 0.0) * upm
            s_right = offsets.get(f"jamb:{base}R", 0.0) * upm
            half = 0.5 * float(opening.width)
            p_left = centre + host.direction * (-half + s_left)
            p_right = centre + host.direction * (half + s_right)
            oz0, oz1 = self._opening_z(opening)
            open_id = f"open:{base}"
            quad(p_left, p_right, oz0, oz1, open_id, "opening", "opening")
            edge((p_left[0], p_left[1], oz1), (p_right[0], p_right[1], oz1), open_id, "opening", "opening")
            if oz0 > z0 + 0.02 * upm:
                edge((p_left[0], p_left[1], oz0), (p_right[0], p_right[1], oz0), open_id, "opening", "opening")
            # jamb edges on both wall faces of the host (the reveal corners seen in the photos)
            low, high = min(host.faces), max(host.faces)
            s_centre = float((centre - host.origin) @ host.normal)
            for side, point, suffix in ((-1, p_left, "L"), (1, p_right, "R")):
                for face in (low, high):
                    corner = point + host.normal * (face - s_centre)
                    edge((corner[0], corner[1], oz0), (corner[0], corner[1], oz1), f"jamb:{base}{suffix}", "opening", "opening")
        for number, room in enumerate(self.inputs.rooms, start=1):
            _add_room(room, f"room:R{number:03d}", z0, z1, faces, f_id, f_type, f_kind)
        return ModelGeometry(
            faces=np.asarray(faces) if faces else np.zeros((0, 3, 3)), face_element_id=f_id, face_element_type=f_type,
            face_kind=f_kind, edges=np.asarray(edges) if edges else np.zeros((0, 2, 3)), edge_element_id=e_id,
            edge_element_type=e_type, edge_kind=e_kind,
        )


def _add_room(room: Polygon, element_id: str, z0: float, z1: float, faces: list, f_id: list, f_type: list, f_kind: list) -> None:
    from samcloud.assistant.visual.model_geometry import _triangles_of_polygon

    try:
        if room is None or room.is_empty or not room.is_valid:
            return
        triangles = _triangles_of_polygon(room)
    except Exception:  # noqa: BLE001 - a room without triangles only loses floor / ceiling evidence
        return
    for triangle in triangles:
        for z, kind in ((z0, "floor"), (z1, "ceiling")):
            tri = np.column_stack([np.asarray(triangle)[:, :2], np.full(3, z)])
            if float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))) > 1e-12:
                faces.append(tri)
                f_id.append(element_id)
                f_type.append("room")
                f_kind.append(kind)


# --------------------------------------------------------------------------------------------------------------
# rows, loss, solve
# --------------------------------------------------------------------------------------------------------------

def _huber(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    return np.where(a <= 1.0, 0.5 * a * a, a - 0.5)


@dataclass
class _ViewRows:
    view: str
    station: int
    da: np.ndarray | None  # depth rows: a (metres per metre), b (metres)
    db: np.ndarray | None
    ea: np.ndarray | None  # edge rows: a (px per metre), b (px)
    eb: np.ndarray | None
    sl: int = 0
    sm: int = 0


class _Measure:
    """Reads the per-element rows of a RealismState for a set of views and evaluates / solves the 1D loss."""

    def __init__(self, state: Any, settings: PhotoFitSettings, stations: dict[str, int]) -> None:
        self.state = state
        self.settings = settings
        self.stations = stations

    def rows(self, element_id: str, world: np.ndarray, views: set[str]) -> list[_ViewRows]:
        slot = self.state._slots.get(element_id)
        if slot is None:
            return []
        out: list[_ViewRows] = []
        settings = self.settings
        for view in self.state.views:
            if view.name not in views:
                continue
            stats = view.stats.get(slot)
            if stats is None:
                continue
            da = db = ea = eb = None
            if stats.d_rows is not None and stats.d_b is not None and len(stats.d_b) >= settings.min_depth_rows:
                a = np.asarray(stats.d_rows, dtype=np.float64) @ world
                if float(np.mean(np.abs(a))) >= 0.3:
                    da, db = a, np.asarray(stats.d_b, dtype=np.float64)
            if stats.e_rows is not None and stats.e_b is not None and len(stats.e_b) >= settings.min_edge_rows:
                a = np.asarray(stats.e_rows, dtype=np.float64) @ world
                if float(np.median(np.abs(a))) * settings.soft_shift_m >= 0.5:  # a soft move shifts the edge >= 0.5 px
                    ea, eb = a, np.asarray(stats.e_b, dtype=np.float64)
            out.append(_ViewRows(view.name, self.stations.get(view.name, -1), da, db, ea, eb))
        return out

    def silhouette(self, element_id: str, views: set[str]) -> tuple[int, int]:
        slot = self.state._slots.get(element_id)
        if slot is None:
            return 0, 0
        sl = sm = 0
        for view in self.state.views:
            if view.name in views:
                stats = view.stats.get(slot)
                if stats is not None:
                    sl += int(stats.sl)
                    sm += int(stats.sm)
        return sl, sm

    @staticmethod
    def stations_with_evidence(rows: list[_ViewRows]) -> int:
        return len({row.station for row in rows if row.da is not None or row.ea is not None})

    def data_terms(self, rows: list[_ViewRows], delta: float = 0.0) -> tuple[float | None, float | None]:
        s = self.settings
        depth = [float(np.mean(_huber((row.db + row.da * delta) / s.depth_scale_m))) for row in rows if row.da is not None]
        edge = [float(np.mean(_huber((row.eb + row.ea * delta) / s.edge_scale_px))) for row in rows if row.ea is not None]
        return (float(np.mean(depth)) if depth else None, float(np.mean(edge)) if edge else None)

    def loss(self, param: _Param, views: set[str], offset: float | None = None, *, prior: bool = True) -> dict[str, Any]:
        s = self.settings
        rows = self.rows(param.id, param.world, views)
        depth, edge = self.data_terms(rows)
        sl, sm = self.silhouette(param.silhouette_id, views)
        state_settings = self.state.settings
        silhouette = None if sl < state_settings.min_pixels else 1.0 - sm / sl
        value = param.offset if offset is None else offset
        total = 0.0
        if depth is not None:
            total += s.loss_depth * depth
        if edge is not None:
            total += s.loss_edges * edge
        if silhouette is not None:
            total += s.loss_silhouette * silhouette
        if prior:
            total += s.loss_prior * (value / max(s.soft_shift_m, 1e-6)) ** 2
        depth_res = [np.abs(row.db) for row in rows if row.db is not None]
        edge_res = [np.abs(row.eb) for row in rows if row.eb is not None]
        return {
            "loss": float(total), "depth": depth, "edges": edge, "silhouette": silhouette,
            "depth_median_m": float(np.median(np.concatenate(depth_res))) if depth_res else None,
            "edge_median_px": float(np.median(np.concatenate(edge_res))) if edge_res else None,
            "views": len(rows), "stations": self.stations_with_evidence(rows),
        }

    def solve(self, rows: list[_ViewRows], offset: float, *, prior: bool = True) -> float | None:
        """IRLS minimiser (Huber) of the linearised depth / edge terms (+ prior toward the plan) -> step in metres."""
        s = self.settings
        terms: list[tuple[np.ndarray, np.ndarray, float, float]] = []  # a, b, weight per row, scale
        depth_views = [row for row in rows if row.da is not None]
        edge_views = [row for row in rows if row.ea is not None]
        for group, weight, scale, a_key, b_key in ((depth_views, s.loss_depth, s.depth_scale_m, "da", "db"),
                                                    (edge_views, s.loss_edges, s.edge_scale_px, "ea", "eb")):
            for row in group:
                a, b = getattr(row, a_key), getattr(row, b_key)
                terms.append((a, b, weight / (len(a) * len(group)), scale))
        if not terms:
            return None
        p = s.loss_prior / max(s.soft_shift_m, 1e-6) ** 2 if prior else 0.0
        delta = 0.0
        for _ in range(25):
            num = 2.0 * p * offset
            den = 2.0 * p
            for a, b, c, scale in terms:
                r = (b + a * delta) / scale
                omega = np.where(np.abs(r) <= 1.0, 1.0, 1.0 / np.maximum(np.abs(r), 1e-12))
                num += float(np.sum(c * omega * a * b)) / scale**2
                den += float(np.sum(c * omega * a * a)) / scale**2
            if den <= 1e-12:
                return None
            new = -num / den
            if abs(new - delta) < 1e-6:
                delta = new
                break
            delta = new
        return float(delta)


# --------------------------------------------------------------------------------------------------------------
# view setup
# --------------------------------------------------------------------------------------------------------------

def _stations(views: list[Any], merge_m: float, mpu: float) -> dict[str, int]:
    """Camera station per view: cube faces of one panorama (same centre within ``merge_m``) are ONE independent view."""
    out: dict[str, int] = {}
    centres: list[np.ndarray] = []
    tolerance = merge_m / max(mpu, 1e-12)
    for view in sorted(views, key=lambda item: str(getattr(item, "name", ""))):
        camera = getattr(view, "camera", view)
        rotation = np.asarray(camera.rotation, dtype=float).reshape(3, 3)
        centre = -rotation.T @ np.asarray(camera.translation, dtype=float).reshape(3)
        for index, other in enumerate(centres):
            if float(np.linalg.norm(other - centre)) <= tolerance:
                out[str(view.name)] = index
                break
        else:
            out[str(view.name)] = len(centres)
            centres.append(centre)
    return out


def _holdout(stations: dict[str, int], every: int) -> set[str]:
    if every <= 1:
        return set()
    return {name for name, station in stations.items() if station % every == every - 1}


def _world_direction(transform: Callable[[np.ndarray], np.ndarray], anchor: np.ndarray, plan_dir: np.ndarray, upm: float) -> np.ndarray:
    step = np.array([plan_dir[0], plan_dir[1], 0.0]) * upm
    mapped = np.asarray(transform(np.vstack([anchor, anchor + step])), dtype=np.float64)
    vector = mapped[1] - mapped[0]
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else np.zeros(3)


def _default_transform(project: Path, frame: Any, views: list[Any], sample_local: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    to_file = frame.to_original if frame is not None else (lambda points: np.asarray(points, dtype=np.float64))
    from samcloud.tools.class_audit.cameras import frame_transform

    cameras = [getattr(view, "camera", view) for view in views]
    transform, description = frame_transform(np.asarray(to_file(sample_local)), cameras, project, log=_LOGGER.info)
    _LOGGER.info("photo_fit: camera frame %s", description)
    if transform is None:
        return lambda points: np.asarray(to_file(np.asarray(points, dtype=np.float64)), dtype=np.float64)
    return lambda points: np.asarray(transform(to_file(np.asarray(points, dtype=np.float64))), dtype=np.float64)


def _load_views(project: Path, settings: PhotoFitSettings, geometry: Any) -> list[Any]:
    from samcloud.assistant.visual import views as views_module

    all_views = views_module.load_views(project, "indoor")
    selectable = [view for view in all_views if view.image_path is not None and view.depth_path is not None]
    return views_module.select_views(selectable, "indoor", target=settings.max_views, geometry=geometry, include_up=False)


# --------------------------------------------------------------------------------------------------------------
# applying the parameters to the plan (cad_snap displacement field)
# --------------------------------------------------------------------------------------------------------------

def _field_settings() -> Any:
    try:
        from samcloud.cad_snap.config import load_cad_snap_settings

        return load_cad_snap_settings().field
    except Exception:  # noqa: BLE001 - defaults of the field
        from samcloud.cad_snap.config import CadSnapSettings

        return CadSnapSettings().field


def _apply_pass(current: PlanInputs, wall_moves: dict[str, tuple[float, list[int] | None]], jamb_moves: dict[str, float]) -> tuple[PlanInputs, list[str], dict[str, Any]]:
    """Move wall runs (``{run_id: (shift_m, moved_faces or None)}``) and jambs (``{jamb_id: along_m}``) with the cad_snap field.

    Returns the moved inputs, the ids whose move was rejected by the topology checks, and the cad_snap hosts.
    """
    from samcloud.cad_snap.field import DisplacementField, band_for, bands_touching, problem_area
    from samcloud.cad_snap.indoor import _apply, _blocked_openings, _polygon_ok
    from samcloud.cad_snap.match import SnapDecision

    model = _PlanModel(current)
    upm = model.upm
    elements = list(model.runs) + list(model.jambs)
    decisions: dict[str, SnapDecision] = {}
    for element in elements:
        decision = SnapDecision(element.id, element.type, False, "photo_fit_none", upm=upm)
        if element.type == "wall" and element.id in wall_moves:
            shift, moved_faces = wall_moves[element.id]
            decision.snapped, decision.reason, decision.shift = True, "photo_fit", float(shift) * upm
            decision.t_center = 0.5 * (element.t_range[0] + element.t_range[1])
            if moved_faces:
                decision.extra["moved_faces"] = list(moved_faces)
        elif element.type == "opening_jamb" and element.id in jamb_moves:
            decision.snapped, decision.reason = True, "photo_fit"
            decision.shift = -float(jamb_moves[element.id]) * upm  # the jamb element normal is minus the run direction
        decisions[element.id] = decision
    field_settings = _field_settings()
    margin = float(field_settings.band_margin_m) * upm
    rejected: list[str] = []
    outcome = None
    for _attempt in range(4):
        bands = [band_for(element, decisions[element.id], margin) for element in elements]
        displace = DisplacementField(bands, direction_cluster_deg=field_settings.direction_cluster_deg,
                                     min_pair_angle_deg=field_settings.min_pair_angle_deg,
                                     max_corner_factor=field_settings.max_corner_factor)
        if not displace.active:
            outcome = None
            break
        outcome = _apply(displace, current.layers, list(current.openings), list(current.rooms), current.wall_pieces,
                         list(current.wall_bodies), list(current.extra_polygons), model.hosts, decisions, upm)
        pairs = zip([*current.rooms, *current.wall_bodies], [*outcome.rooms, *outcome.wall_bodies], strict=True)
        bad = [problem_area(before, after, 0.10 * upm) for before, after in pairs if not _polygon_ok(before, after)]
        bad += _blocked_openings(list(current.openings), outcome.openings, current.wall_pieces, outcome.wall_pieces, upm)
        if not bad:
            break
        guilty = set().union(*(bands_touching(polygon, displace.moved) for polygon in bad)) or {band.id for band in displace.moved}
        for key in guilty:
            if decisions[key].snapped:
                decisions[key].snapped, decisions[key].reason = False, "topology_rejected"
                rejected.append(key)
        outcome = None
    else:
        rejected.extend(key for key, decision in decisions.items() if decision.snapped)
        outcome = None
    if outcome is None:
        return current, rejected, model.hosts
    moved = PlanInputs(outcome.layers, list(outcome.openings), list(outcome.rooms), outcome.wall_pieces,
                       list(outcome.wall_bodies), list(outcome.extra_polygons), current.units_per_metre, current.floor_z,
                       current.ceiling_z, current.height_factor)
    return moved, rejected, model.hosts


def _standard_thicknesses() -> dict[str, Any] | None:
    try:
        from samcloud.bim.scene_builder import load_scene_config

        config = (load_scene_config().get("walls") or {}).get("standard_thickness") or {}
    except Exception:  # noqa: BLE001 - no standard thickness mechanism
        return None
    return config if config.get("enabled", False) else None


def _nearest(value: float, values: Iterable[float], tolerance: float) -> float | None:
    values = [float(item) for item in values]
    if not values:
        return None
    best = min(values, key=lambda item: (abs(item - value), -item))
    return best if abs(best - value) <= tolerance + 1e-9 else None


# --------------------------------------------------------------------------------------------------------------
# invariants
# --------------------------------------------------------------------------------------------------------------

def default_plan_check(project: Path | str, level: Any, frame: Any, *, convert: Callable[[PlanInputs], PlanInputs] | None = None) -> Callable[[PlanInputs], list[dict[str, Any]]]:
    """``plan -> invariant violations`` (``samcloud.bim.invariants.plan_violations`` on a plan model built from the inputs)."""

    def check(inputs: PlanInputs) -> list[dict[str, Any]]:
        from samcloud.bim.invariants import plan_violations
        from samcloud.bim.plan_model import build_plan_model

        data = convert(inputs) if convert is not None else inputs
        plan = build_plan_model(
            project_name=Path(project).name, level=level, frame=frame, units_per_metre=data.units_per_metre,
            layers=data.layers, openings=list(data.openings), rooms=[(polygon, "Zimmer") for polygon in data.rooms],
            wall_pieces=data.wall_pieces, wall_bodies=list(data.wall_bodies),
        )
        return plan_violations(plan)

    return check


def _violation_keys(items: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {(str(item.get("rule")), str(item.get("opening"))) for item in items}


def _own_invariants(before: PlanInputs, after: PlanInputs, settings: PhotoFitSettings) -> list[str]:
    """Hosted openings stay hosted, rooms / bodies stay valid, changed pieces keep a valid thickness."""
    from samcloud.cad_snap.indoor import _face_gap, _host_run

    problems: list[str] = []
    old_model, new_model = _PlanModel(before), _PlanModel(after)
    upm = old_model.upm
    for index, opening in enumerate(before.openings):
        if _host_run(opening, old_model.runs, upm) is not None and _host_run(after.openings[index], new_model.runs, upm) is None:
            problems.append(f"opening O{index + 1:03d} lost its host wall")
    for number, polygon in enumerate(after.rooms, start=1):
        if polygon.is_empty or not polygon.is_valid:
            problems.append(f"room R{number:03d} is not a valid polygon")
    for number, polygon in enumerate(after.wall_bodies, start=1):
        if polygon.is_empty or not polygon.is_valid:
            problems.append(f"wall body {number} is not a valid polygon")
    if before.wall_pieces and after.wall_pieces:
        for index, (old, new) in enumerate(zip(before.wall_pieces, after.wall_pieces, strict=True)):
            old_gap, new_gap = _face_gap(old) / upm, _face_gap(new) / upm
            if abs(new_gap - old_gap) > 1e-6 and not (settings.min_thickness_m - 1e-9 <= new_gap <= settings.max_thickness_m + 1e-9):
                problems.append(f"wall piece W{index + 1:03d} thickness {new_gap:.3f} m out of bounds")
    return problems


# --------------------------------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------------------------------

def refine_plan(
    project: Path | str | None,
    inputs: PlanInputs,
    *,
    settings: PhotoFitSettings | None = None,
    frame: Any = None,
    level_id: str = "",
    views: list[Any] | None = None,
    rasters: dict[str, Any] | None = None,
    raster_provider: Callable[[Any], Any] | None = None,
    transform: Callable[[np.ndarray], np.ndarray] | None = None,
    report_dir: Path | str | None = None,
    plan_check: Callable[[PlanInputs], list[dict[str, Any]]] | None = None,
    opening_coverage: Callable[[PlanInputs], float] | None = None,
) -> PlanOverrides | None:
    """Photo-fitted overrides of the plan; ``None`` when the photo-fit is disabled (the caller keeps its objects).

    ``opening_coverage(plan)``: window coverage of a plan (e.g. :func:`window_point_coverage` of the window-class
    evidence); with ``opening_guard`` on, a fit that lowers it is retried without jamb moves and window walls, else dropped.
    """
    chosen = settings if settings is not None else load_photo_fit_settings()
    if not chosen.enabled:
        return None
    started = _now()
    deadline = started + float(chosen.max_seconds_per_level)
    project_path = None if project is None else Path(project)
    report: dict[str, Any] = {"version": REPORT_VERSION, "level": level_id, "settings": asdict(chosen), "status": "ok",
                              "timed_out": False, "elements": {}, "notes": []}

    def finish(overrides: PlanOverrides) -> PlanOverrides:
        report["status"] = overrides.status
        report["seconds"] = round(_now() - started, 3)
        report["overrides"] = overrides.to_dict()
        overrides.report = report
        if report_dir is not None:
            overrides.report_path = write_report(report, report_dir, level_id)
        _LOGGER.info("photo_fit %s: %s (%s s)", level_id or "-", overrides.status, report["seconds"])
        return overrides

    unchanged = PlanOverrides(False)
    model = _PlanModel(inputs)
    params = model.params(chosen)
    if not params:
        unchanged.status = "no_elements"
        return finish(unchanged)
    upm = model.upm
    geometry_local = model.geometry({})
    sample = geometry_local.faces.reshape(-1, 3)[:: max(1, len(geometry_local.faces) // 500)] if geometry_local.face_count else np.zeros((1, 3))

    # ---- views and camera frame
    if views is None:
        if project_path is None:
            unchanged.status = "no_views"
            return finish(unchanged)
        views = _load_views(project_path, chosen, geometry_local)
    if not views:
        unchanged.status = "no_views"
        return finish(unchanged)
    if transform is None:
        transform = _default_transform(project_path or Path("."), frame, views, sample)
    from samcloud.assistant.visual import realism as realism_module

    geometry = _to_world(geometry_local, transform)
    mpu = realism_module.metres_per_unit(transform, 1.0 / upm, sample[:1] if len(sample) else None)
    for param in params:
        param.world = _world_direction(transform, param.anchor, param.plan_dir, upm)

    # ---- rasters (glass / mirror / cube-border masked)
    exclude = label_codes(chosen.exclude_labels)
    mirror_of = _mirror_reader(project_path if chosen.mirror_masks else None)
    provider = raster_provider
    if provider is None and rasters is None and project_path is not None:
        provider = realism_module.ProjectRasters(project_path, work_px=chosen.working_px)
    prepared: dict[str, Any] = {}
    for view in views:
        if _now() > deadline:
            report["timed_out"] = True
            report["notes"].append("time cap reached while loading the photos")
            unchanged.status = "timeout"
            return finish(unchanged)
        name = str(getattr(view, "name", ""))
        raw = rasters.get(name) if rasters is not None else None
        if raw is None and provider is not None:
            try:
                raw = provider(view)
            except Exception as error:  # noqa: BLE001 - one unreadable view only loses that view
                _LOGGER.info("photo_fit: raster of %s unavailable (%s)", name, error)
                raw = None
        if raw is None:
            continue
        prepared[name] = mask_raster(raw, exclude_codes=exclude, mirror=mirror_of(name), cube_face=view_face(view) in CUBE_FACES,
                                     settings=chosen, render_step=realism_module.DEFAULT_SETTINGS.render_step)
    views = [view for view in views if str(getattr(view, "name", "")) in prepared]
    if not views:
        unchanged.status = "no_rasters"
        return finish(unchanged)
    stations = _stations(views, chosen.station_merge_m, mpu)
    holdout = _holdout(stations, chosen.holdout_every)
    fit_views = {name for name in stations if name not in holdout}
    report["views"] = {"total": len(views), "fit": len(fit_views), "holdout": len(holdout),
                       "stations": len(set(stations.values())),
                       "holdout_stations": len({stations[name] for name in holdout})}

    state = realism_module.RealismState(geometry, views, kind="indoor", metres_per_unit=mpu, rasters=prepared, keep_buffers=True)
    state.full()
    measure = _Measure(state, chosen, stations)
    if _now() > deadline:
        report["timed_out"] = True
        unchanged.status = "timeout"
        return finish(unchanged)
    for param in params:
        param.before_fit = measure.loss(param, fit_views)
        param.before_holdout = measure.loss(param, holdout, prior=False) if holdout else None
        param.after_fit, param.after_holdout = param.before_fit, param.before_holdout
        param.views_fit = int(param.before_fit["stations"])
        param.views_holdout = int(param.before_holdout["stations"]) if param.before_holdout else 0

    by_run: dict[str, list[_Param]] = {}
    for param in params:
        if param.kind == "wall_face":
            by_run.setdefault(param.run_id, []).append(param)
    accepted: dict[str, float] = {}
    iterations = 0
    timed_out = False

    def snapshot() -> None:
        for item in params:
            item.after_fit = measure.loss(item, fit_views)
            item.after_holdout = measure.loss(item, holdout, prior=False) if holdout else None

    for _iteration in range(max(0, int(chosen.max_iterations))):
        if _now() > deadline:
            timed_out = True
            break
        iterations += 1
        candidates: dict[str, float] = {}
        for param in params:
            if param.frozen:
                continue
            rows = measure.rows(param.id, param.world, fit_views)
            stations_seen = measure.stations_with_evidence(rows)
            if stations_seen < chosen.min_views:
                param.reason = "few_views"
                param.frozen = param.offset == 0.0
                continue
            data_step = measure.solve(rows, param.offset, prior=False)
            step = measure.solve(rows, param.offset, prior=True)
            if data_step is None or step is None:
                param.reason = "no_evidence"
                continue
            if abs(param.offset + data_step) > chosen.max_shift_m:
                param.reason = "exceeds_max_shift"  # rejected, not clamped
                param.frozen = True
                continue
            total = param.offset + step
            if abs(total) > chosen.max_shift_m:
                total = math.copysign(chosen.max_shift_m, total)
            if abs(total - param.offset) < chosen.min_shift_m:
                param.reason = "converged" if param.offset != 0.0 else "below_min_shift"
                continue
            candidates[param.id] = total
        _limit_thickness(candidates, by_run, model, chosen)
        _limit_openings(candidates, params, model, chosen)
        if not candidates:
            break
        before = {param.id: measure.loss(param, fit_views) for param in params if param.id in candidates}
        trial = {**accepted, **candidates}
        state.update_geometry(_to_world(model.geometry(trial), transform))
        if _now() > deadline:  # the move was not evaluated: keep the best accepted state
            timed_out = True
            state.update_geometry(_to_world(model.geometry(accepted), transform))
            break
        rejected: list[str] = []
        lookup = {param.id: param for param in params}
        for key, value in candidates.items():
            param = lookup[key]
            after = measure.loss(param, fit_views, offset=value)
            gain = before[key]["loss"] - after["loss"]
            param.attempts += 1
            if gain >= chosen.min_gain * max(before[key]["loss"], 1e-9) and gain > 1e-6:
                param.offset = value
                param.reason = "accepted"
            else:
                rejected.append(key)
                param.reason = "no_gain"
                param.frozen = param.attempts >= 2
        for key in candidates:
            if key not in rejected:
                accepted[key] = lookup[key].offset
        if rejected:
            state.update_geometry(_to_world(model.geometry(accepted), transform))
        snapshot()
        if not any(key not in rejected for key in candidates):
            break
    if not timed_out and _now() > deadline:
        timed_out = True
    report["timed_out"] = timed_out
    report["iterations"] = iterations

    # ---- decisions per run / opening
    standard = _standard_thicknesses() if chosen.standard_thickness else None
    wall_pass_a: dict[str, tuple[float, list[int] | None]] = {}
    wall_pass_b: dict[str, tuple[float, list[int] | None]] = {}
    walls_report: dict[str, dict[str, Any]] = {}
    for run_id, faces in by_run.items():
        moved = {param.index: param for param in faces if param.id in accepted and abs(param.offset) >= chosen.min_shift_m}
        if not moved:
            continue
        run = model.run_by_id[run_id]
        # faces the photos measured (moved, or confirmed in place): a confirmed face is never moved by its partner
        seen = {param.index: param for param in faces if param.index in moved
                or (param.reason in _CONFIRMED and param.views_fit >= chosen.min_views)}
        offsets = {index: (moved[index].offset if index in moved else 0.0) for index in seen}
        entry: dict[str, Any] = {"faces_m": {str(index): round(value, 4) for index, value in offsets.items()}}
        if len(seen) == 1 or len(run.faces) == 1:
            index, param = next(iter(moved.items()))
            wall_pass_a[run_id] = (param.offset, None)
            entry.update(shift_m=round(param.offset, 4), thickness_delta_m=0.0, mode="rigid")
        else:
            s0, s1 = offsets[0], offsets[1]
            old_t = abs(run.faces[1] - run.faces[0]) / upm
            direction = 1.0 if run.faces[1] >= run.faces[0] else -1.0
            new_t = abs((run.faces[1] - run.faces[0]) / upm + (s1 - s0))
            if abs(s1 - s0) <= chosen.thickness_tolerance_m:
                mean = 0.5 * (s0 + s1)
                if abs(mean) < chosen.min_shift_m:
                    continue
                wall_pass_a[run_id] = (mean, None)
                entry.update(shift_m=round(mean, 4), thickness_delta_m=0.0, mode="rigid")
            else:
                # the better supported face keeps its fitted position (tie: the face that moved less)
                reference = min((0, 1), key=lambda index: (-seen[index].views_fit, abs(offsets[index]), index))
                other = 1 - reference
                target_t: float | None = new_t
                if standard is not None:
                    kinds = {str(inputs.wall_pieces[int(str(name)[1:]) - 1].get("kind", "")) for name in run.meta.get("pieces", [])} if inputs.wall_pieces else set()
                    values = standard.get("exterior_m" if "exterior" in kinds else "interior_m") or []
                    target_t = _nearest(new_t, values, float(standard.get("tolerance_m", 0.03)))
                ref_shift = offsets[reference]
                if target_t is None or not (chosen.min_thickness_m <= target_t <= chosen.max_thickness_m):
                    if abs(ref_shift) < chosen.min_shift_m:
                        continue
                    wall_pass_a[run_id] = (ref_shift, None)
                    entry.update(shift_m=round(ref_shift, 4), thickness_delta_m=0.0, mode="rigid",
                                 thickness_rejected=f"{new_t:.3f} m not a standard / out of bounds")
                else:
                    # other face position so that the thickness becomes target_t (same side as before)
                    delta_t = target_t - old_t
                    other_shift = ref_shift + (delta_t if other == 1 else -delta_t) * direction
                    if abs(ref_shift) >= 1e-9:
                        wall_pass_a[run_id] = (ref_shift, None)
                    if abs(other_shift - ref_shift) >= 1e-9:
                        wall_pass_b[run_id] = (other_shift - ref_shift, [other])
                    if run_id not in wall_pass_a and run_id not in wall_pass_b:
                        continue
                    entry.update(shift_m=round(ref_shift, 4), thickness_delta_m=round(delta_t, 4), mode="thickness",
                                 thickness_m=[round(old_t, 4), round(target_t, 4)], fixed_face=reference)
        walls_report[run_id] = entry
    jamb_moves: dict[str, float] = {}
    openings_report: dict[str, dict[str, Any]] = {}
    for param in params:
        if param.kind == "jamb" and param.id in accepted and abs(param.offset) >= chosen.min_shift_m:
            jamb_moves[param.id] = param.offset
    for index in sorted({param.index for param in params if param.kind == "jamb"}):
        base = f"O{index + 1:03d}"
        left, right = jamb_moves.get(f"jamb:{base}L", 0.0), jamb_moves.get(f"jamb:{base}R", 0.0)
        if left or right:
            openings_report[base] = {"along_m": round(0.5 * (left + right), 4), "width_delta_m": round(right - left, 4)}

    _fill_element_report(report, params, accepted, chosen)
    report["summary"] = _summary(params, accepted, holdout)
    if not wall_pass_a and not wall_pass_b and not jamb_moves:
        unchanged.status = "timeout" if timed_out else "no_change"
        return finish(unchanged)

    # ---- apply (two passes: rigid moves + jambs, then single-face thickness moves)
    current = inputs
    rejected_ids: list[str] = []
    current, rejected, _hosts = _apply_pass(current, wall_pass_a, jamb_moves)
    rejected_ids += rejected
    if wall_pass_b:
        current, rejected, _hosts = _apply_pass(current, wall_pass_b, {})
        rejected_ids += rejected
    if rejected_ids:
        report["notes"].append(f"topology rejected: {sorted(set(rejected_ids))}")
        for key in set(rejected_ids):
            walls_report.pop(key, None)
            openings_report.pop(key.replace("jamb:", "")[:-1] if key.startswith("jamb:") else key, None)
            for element_id, row in report["elements"].items():
                if element_id == key or row.get("run") == key and row.get("kind") == "wall_face":
                    row.update(accepted=False, reason="topology_rejected", move_m=0.0)
    if current is inputs:
        unchanged.status = "topology_rejected"
        return finish(unchanged)

    # ---- window coverage guard: a fit that lowers the window coverage is not applied
    if opening_coverage is not None and chosen.opening_guard:
        current = _guard_opening_coverage(inputs, current, opening_coverage, model, wall_pass_a, wall_pass_b, walls_report,
                                          openings_report, report, chosen)
        if current is inputs:
            discarded = PlanOverrides(False, status="opening_guard")
            return finish(discarded)

    # ---- invariants: discard wholesale on any failure
    problems = _own_invariants(inputs, current, chosen)
    if plan_check is not None and not problems:
        try:
            before_violations = _violation_keys(plan_check(inputs))
        except Exception as error:  # noqa: BLE001 - the unmodified plan cannot be checked: compare nothing
            before_violations = None
            report["notes"].append(f"invariant check of the input plan failed: {type(error).__name__}: {error}")
        try:
            after_violations = _violation_keys(plan_check(current))
        except Exception as error:  # noqa: BLE001 - a plan that cannot be built is a failed invariant
            after_violations = {("plan_model", f"{type(error).__name__}: {error}")}
        if before_violations is not None or after_violations:
            new = sorted(after_violations - (before_violations or set()))
            problems += [f"{rule}: {item}" for rule, item in new]
    if problems:
        report["invariant_failures"] = problems
        discarded = PlanOverrides(False, status="invariant_failed")
        return finish(discarded)

    overrides = PlanOverrides(
        True, walls=walls_report, openings=openings_report, layers=current.layers, opening_objects=list(current.openings),
        rooms=list(current.rooms), wall_pieces=current.wall_pieces, wall_bodies=list(current.wall_bodies),
        extra_polygons=list(current.extra_polygons), status="timeout_partial" if timed_out else "ok",
    )
    return finish(overrides)


def _guard_opening_coverage(
    inputs: PlanInputs, current: PlanInputs, coverage: Callable[[PlanInputs], float], model: _PlanModel,
    wall_pass_a: dict[str, tuple[float, list[int] | None]], wall_pass_b: dict[str, tuple[float, list[int] | None]],
    walls_report: dict[str, dict[str, Any]], openings_report: dict[str, dict[str, Any]], report: dict[str, Any],
    settings: PhotoFitSettings,
) -> PlanInputs:
    """The fitted plan, the fit without jamb moves and window walls, or ``inputs`` - whichever keeps the window coverage."""
    tolerance = float(settings.opening_guard_tolerance)
    before = float(coverage(inputs))
    after = float(coverage(current))
    guard: dict[str, Any] = {"before": round(before, 5), "after": round(after, 5), "action": "kept"}
    report["opening_guard"] = guard
    if after >= before - tolerance:
        return current
    hosts = {host.id for index, (_left, _right, host) in model.hosts.items()
             if host is not None and str(getattr(inputs.openings[index], "kind", "")).upper() == "WINDOW"}
    pass_a = {key: value for key, value in wall_pass_a.items() if key not in hosts}
    pass_b = {key: value for key, value in wall_pass_b.items() if key not in hosts}
    retry = inputs
    if pass_a:
        retry, _rejected, _hosts = _apply_pass(retry, pass_a, {})
    if pass_b:
        retry, _rejected, _hosts = _apply_pass(retry, pass_b, {})
    retried = float(coverage(retry)) if retry is not inputs else before
    failed = retry is inputs or retried < before - tolerance
    dropped_walls = (set(wall_pass_a) | set(wall_pass_b)) if failed else hosts
    for key in dropped_walls:
        walls_report.pop(key, None)
    openings_report.clear()
    for row in report["elements"].values():
        if row.get("accepted") and (row.get("kind") == "jamb" or row.get("run") in dropped_walls):
            row.update(accepted=False, reason="opening_guard", move_m=0.0)
    if failed:
        guard.update(action="discarded")
        report["notes"].append(f"window coverage guard: {before:.4f} -> {after:.4f}, fit discarded")
        return inputs
    guard.update(action="without_window_moves", after=round(retried, 5), dropped_walls=sorted(hosts))
    report["notes"].append(f"window coverage guard: {before:.4f} -> {after:.4f}, kept without jamb moves and window walls ({retried:.4f})")
    return retry


def _to_world(geometry: Any, transform: Callable[[np.ndarray], np.ndarray]) -> Any:
    from samcloud.assistant.visual.model_geometry import apply_transform

    return apply_transform(geometry, transform)


def _limit_thickness(candidates: dict[str, float], by_run: dict[str, list[_Param]], model: _PlanModel, settings: PhotoFitSettings) -> None:
    """Drop face moves that would push a wall out of [min_thickness_m, max_thickness_m] (the less supported face first)."""
    for run_id, faces in by_run.items():
        if len(faces) < 2 or not any(param.id in candidates for param in faces):
            continue
        run = model.run_by_id[run_id]
        first, second = sorted(faces, key=lambda item: item.index)[:2]
        s0 = candidates.get(first.id, first.offset)
        s1 = candidates.get(second.id, second.offset)
        thickness = abs((run.faces[1] - run.faces[0]) / model.upm + (s1 - s0))
        if settings.min_thickness_m <= thickness <= settings.max_thickness_m:
            continue
        weaker = min((param for param in (first, second) if param.id in candidates), key=lambda item: item.views_fit)
        candidates.pop(weaker.id, None)
        weaker.reason = "thickness_bounds"


def _limit_openings(candidates: dict[str, float], params: list[_Param], model: _PlanModel, settings: PhotoFitSettings) -> None:
    """Jamb moves keep the opening at least ``min_opening_width_m`` wide (both jambs dropped otherwise)."""
    jambs: dict[int, dict[int, _Param]] = {}
    for param in params:
        if param.kind == "jamb":
            jambs.setdefault(param.index, {})[param.side] = param
    for index, sides in jambs.items():
        if not any(param.id in candidates for param in sides.values()):
            continue
        left = sides.get(-1)
        right = sides.get(1)
        s_left = candidates.get(left.id, left.offset) if left is not None else 0.0
        s_right = candidates.get(right.id, right.offset) if right is not None else 0.0
        width = float(model.inputs.openings[index].width) / model.upm + s_right - s_left
        if width < settings.min_opening_width_m:
            for param in sides.values():
                if param.id in candidates:
                    candidates.pop(param.id)
                    param.reason = "opening_too_narrow"


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {key: _round(item) for key, item in value.items()}
    return value


def _fill_element_report(report: dict[str, Any], params: list[_Param], accepted: dict[str, float], settings: PhotoFitSettings) -> None:
    for param in params:
        moved = param.id in accepted and abs(param.offset) >= settings.min_shift_m
        holdout = None
        if param.before_holdout is not None and param.after_holdout is not None and param.views_holdout > 0:
            holdout = {"before": _round(param.before_holdout["loss"]), "after": _round(param.after_holdout["loss"]),
                       "gain": _round(param.before_holdout["loss"] - param.after_holdout["loss"]), "stations": param.views_holdout}
        report["elements"][param.id] = {
            "kind": param.kind, "run": param.run_id, "move_m": round(param.offset if moved else 0.0, 4),
            "accepted": bool(moved), "reason": "accepted" if moved else param.reason,
            "views_fit": param.views_fit, "views_holdout": param.views_holdout,
            "before": _round(param.before_fit or {}), "after": _round((param.after_fit if moved else param.before_fit) or {}),
            "holdout": holdout,
        }


def _summary(params: list[_Param], accepted: dict[str, float], holdout: set[str]) -> dict[str, Any]:
    moved = [param for param in params if param.id in accepted and param.offset != 0.0]
    reasons: dict[str, int] = {}
    for param in params:
        key = "accepted" if param in moved else param.reason
        reasons[key] = reasons.get(key, 0) + 1
    gains = [param.before_holdout["loss"] - param.after_holdout["loss"] for param in moved
             if param.before_holdout and param.after_holdout and param.views_holdout > 0]
    return {
        "elements": len(params), "moved": len(moved), "reasons": reasons,
        "max_move_m": round(max((abs(param.offset) for param in moved), default=0.0), 4),
        "holdout": {"views": len(holdout), "elements_measured": len(gains),
                    "gain_total": round(float(sum(gains)), 5) if gains else None,
                    "gain_mean": round(float(np.mean(gains)), 5) if gains else None,
                    "improved": int(sum(gain > 0 for gain in gains)), "worse": int(sum(gain < 0 for gain in gains))},
    }


def write_report(report: dict[str, Any], report_dir: Path | str, level_id: str = "") -> Path:
    """``<report_dir>/photo_fit.json``: ``{"version", "levels": {level_id: report}}`` (other levels are kept)."""
    path = Path(report_dir) / REPORT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"version": REPORT_VERSION, "levels": {}}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and isinstance(existing.get("levels"), dict):
                data["levels"] = existing["levels"]
        except (OSError, ValueError):
            pass
    data["levels"][level_id or "level"] = report
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path
