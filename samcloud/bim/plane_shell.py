# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Room-level plane shell: one floor height, one ceiling height and the wall faces of every room (WP6).

Per room the shell solves

* one floor height and one ceiling height (a single sloped ceiling plane only when strongly supported, otherwise flat),
* the faces of every wall next to the room, and per wall a thickness from its two measured faces, snapped to the standard
  thicknesses of ``config/bim_scene.yaml`` (``walls.standard_thickness``).

Evidence, weighted: classified floor / ceiling / wall points (the structure analysis point set; furniture, window, door and
mirror classes are never used), ``wall_floor`` / ``wall_ceiling`` 3D lines (``lines3d.npz`` column ``kind``; old files
without it fall back to the class pair of the line), optional point normals.  A plane may not lie in observed free space
(depth evidence, :mod:`samcloud.bim.depth_evidence.plan_use`).

Corrections are bounded (``heights.max_change_m`` unless the evidence is high, ``walls.max_shift_m``), the thickness only
becomes a standard value, a room with inconsistent evidence is left unchanged, and the whole stage is never fatal.

Two steps in the indoor clean plan (one shared model, so DXF and IFC stay identical):

1. :func:`shell_wall_moves` - after the structure analysis, before the DXF result and ``plan_model.json`` are written: the
   wall faces / thickness are solved on the wall runs of the shared plan and applied with the cad_snap displacement field
   (as cad_snap and photo_fit do): room outlines, wall bodies, pieces, openings and symbols follow the moved faces.
2. :func:`shell_for_project` - on the finished plan model: per-room floor / ceiling; :func:`apply_plane_shell` writes them
   and the heights of the walls that reach the ceiling into the plan, plus the optional ``plane_shell`` block (metres above
   the level floor, metric plan coordinates) with the wall report of step 1.  Settings: ``config/plane_shell.yml`` (off by default), env ``SAMCLOUD_PLANE_SHELL=0/1``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from shapely.geometry import LineString, Point, Polygon

_LOGGER = logging.getLogger(__name__)

SETTINGS_FILE = "plane_shell.yml"
ENV_SWITCH = "SAMCLOUD_PLANE_SHELL"
BLOCK_VERSION = 1
SOURCE = "plane_shell"

# lines3d kinds: the ONLY place the shell maps lines3d ``kind`` codes (samcloud.lines3d.boundaries.KIND_*; the fallback
# values are the codes of the current lines3d contract, used when that module is not importable).
try:
    from samcloud.lines3d.boundaries import KIND_UNKNOWN, KIND_WALL_CEILING, KIND_WALL_FLOOR
except Exception:  # noqa: BLE001 - optional module
    KIND_UNKNOWN, KIND_WALL_FLOOR, KIND_WALL_CEILING = -1, 1, 2
# Cyclone codes (samcloud.ortho.vector.structure.common)
WALL, CEILING, FLOOR = 100, 101, 102
# The ONLY point classes that are evidence of the shell, per surface.  The structure point set (``LevelPoints`` from
# ``samcloud.ortho.vector.structure.common.load_level_points``) holds EVERY Cyclone class of the level's height range:
# furniture / kitchen / sanitary / clutter (1, 117-125, 180), doors (103), windows (104, glass and mirrors are classified
# as windows or removed by the mirror filter), stairs (105, 126), columns / beams (108, 109) ...  Every evidence read goes
# through :func:`_evidence_rows`, so nothing but these classes can move a face, a floor or a ceiling.
EVIDENCE_CLASSES: dict[str, tuple[int, ...]] = {"wall": (WALL,), "ceiling": (CEILING,), "floor": (FLOOR,)}
# wall height sources that follow the ceiling (samcloud.ortho.vector.structure.levels.WallHeight.source)
_FOLLOWS_CEILING = frozenset({"room_ceiling", "ceiling_occluded", "adjacent_ceiling", "storey", "full_height"})

FreeShare = Callable[[Polygon, float, float], float]
_MIN_SHIFT_M = 0.005  # smaller face corrections are measurement noise: the wall stays


# --------------------------------------------------------------------------------------------------------------
# settings
# --------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class PlaneShellSettings:
    enabled: bool = False
    # heights
    room_erode_m: float = 0.15
    search_m: float = 0.30
    inlier_m: float = 0.02
    min_points: int = 150
    max_change_m: float = 0.10
    high_evidence_points: int = 20000
    high_evidence_max_change_m: float = 0.25
    consistency_m: float = 0.04
    max_noise_m: float = 0.04
    min_clear_m: float = 1.80
    # slope
    slope_allowed: bool = True
    slope_min_deg: float = 2.0
    slope_min_rise_m: float = 0.10
    slope_min_gain: float = 0.25
    slope_min_points: int = 800
    # lines
    lines_enabled: bool = True
    line_weight_per_m: float = 300.0
    line_max_tilt: float = 0.05
    line_boundary_m: float = 0.40
    line_angle_deg: float = 5.0
    line_min_length_m: float = 0.30
    line_min_views: int = 3
    # walls
    walls_enabled: bool = True
    wall_band_m: float = 0.12
    wall_inlier_m: float = 0.02
    wall_min_points: int = 120
    wall_min_coverage: float = 0.30
    wall_max_shift_m: float = 0.10
    wall_end_margin_m: float = 0.10
    wall_z_margin_m: float = 0.10
    standard_thickness: bool = True
    thickness_tolerance_m: float | None = None
    # free space / normals
    free_max_share: float = 0.80
    free_band_m: float = 0.04
    normal_max_deg: float = 25.0
    min_confidence: float = 0.5

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode("utf-8")).hexdigest()[:16]


# yaml section -> {yaml key: settings field}
_SECTIONS: dict[str, dict[str, str]] = {
    "heights": {"room_erode_m": "room_erode_m", "search_m": "search_m", "inlier_m": "inlier_m", "min_points": "min_points",
                "max_change_m": "max_change_m", "high_evidence_points": "high_evidence_points",
                "high_evidence_max_change_m": "high_evidence_max_change_m", "consistency_m": "consistency_m",
                "max_noise_m": "max_noise_m", "min_clear_m": "min_clear_m"},
    "slope": {"allowed": "slope_allowed", "min_deg": "slope_min_deg", "min_rise_m": "slope_min_rise_m", "min_gain": "slope_min_gain",
              "min_points": "slope_min_points"},
    "lines": {"enabled": "lines_enabled", "weight_per_m": "line_weight_per_m", "max_tilt": "line_max_tilt",
              "boundary_m": "line_boundary_m", "angle_deg": "line_angle_deg", "min_length_m": "line_min_length_m",
              "min_views": "line_min_views"},
    "walls": {"enabled": "walls_enabled", "band_m": "wall_band_m", "inlier_m": "wall_inlier_m", "min_points": "wall_min_points",
              "min_coverage": "wall_min_coverage", "max_shift_m": "wall_max_shift_m", "end_margin_m": "wall_end_margin_m", "z_margin_m": "wall_z_margin_m",
              "standard_thickness": "standard_thickness", "thickness_tolerance_m": "thickness_tolerance_m"},
    "free_space": {"max_share": "free_max_share", "band_m": "free_band_m"},
    "normals": {"max_deg": "normal_max_deg"},
}


def settings_from_mapping(data: dict[str, Any] | None) -> PlaneShellSettings:
    """Settings from the YAML layout of ``config/plane_shell.yml`` (unknown keys ignored, missing keys default)."""
    data = data or {}
    names = {item.name: item for item in fields(PlaneShellSettings)}
    defaults = PlaneShellSettings()
    values: dict[str, Any] = {}

    def put(name: str, value: Any) -> None:
        current = getattr(defaults, name)
        if value is None:
            values[name] = None if name == "thickness_tolerance_m" else current
        elif isinstance(current, bool):
            values[name] = bool(value)
        elif isinstance(current, int) and not isinstance(current, bool):
            values[name] = int(value)
        else:
            values[name] = float(value) if not isinstance(value, bool) else value

    for key in ("enabled", "min_confidence"):
        if key in data:
            put(key, data[key])
    for section, mapping in _SECTIONS.items():
        block = data.get(section)
        if not isinstance(block, dict):
            continue
        for key, name in mapping.items():
            if key in block and name in names:
                put(name, block[key])
    return replace(defaults, **values)


def env_switch() -> bool | None:
    value = os.environ.get(ENV_SWITCH, "").strip().lower()
    if value in {"0", "false", "no", "off"}:
        return False
    if value in {"1", "true", "yes", "on"}:
        return True
    return None


def load_plane_shell_settings(overrides: dict[str, Any] | None = None) -> PlaneShellSettings:
    """``config/plane_shell.yml`` (+ ``SAMCLOUD_CONFIG_OVERLAY`` section ``plane_shell``) + overrides + env switch."""
    from samcloud.core.configuration import CONFIG_DIRECTORY, apply_config_overlay, deep_merge, load_yaml

    path = Path(CONFIG_DIRECTORY) / SETTINGS_FILE
    data = load_yaml(path) if path.is_file() else {}
    data = apply_config_overlay(SETTINGS_FILE, data)
    if overrides:
        data = deep_merge(data, overrides)
    settings = settings_from_mapping(data)
    forced = env_switch()
    if forced is not None:
        settings = replace(settings, enabled=forced)
    return settings


def plane_shell_fingerprint(project_dir: Path | str | None = None, settings: PlaneShellSettings | None = None) -> str | None:
    """Short digest of settings + code (+ the project's lines3d file) when enabled, else ``None`` (fingerprint unchanged)."""
    chosen = settings if settings is not None else load_plane_shell_settings()
    if not chosen.enabled:
        return None
    digest = hashlib.sha256()
    digest.update(chosen.digest().encode())
    digest.update(Path(__file__).read_bytes())
    if project_dir is not None and chosen.lines_enabled:
        npz = Path(project_dir) / "lines3d" / "lines3d.npz"
        if npz.is_file():
            stat = npz.stat()
            digest.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def wall_standards(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """``walls.standard_thickness`` of the scene config (``config/bim_scene.yaml``): interior / exterior lists + tolerance."""
    if config is None:
        from samcloud.bim.scene_builder import load_scene_config

        config = load_scene_config()
    section = (config.get("walls") or {}).get("standard_thickness") or {}
    return {
        "interior_m": [float(v) for v in section.get("interior_m") or []],
        "exterior_m": [float(v) for v in section.get("exterior_m") or []],
        "tolerance_m": float(section.get("tolerance_m", 0.03)),
    }


def nearest_standard(value: float, standards: list[float], tolerance: float) -> float | None:
    """The standard closest to ``value`` within ``tolerance`` (ties: the thicker one, like the scene builder); else None."""
    if not standards:
        return None
    best = min((float(s) for s in standards), key=lambda s: (abs(s - value), -s))
    return best if abs(best - value) <= tolerance + 1e-9 else None


# --------------------------------------------------------------------------------------------------------------
# junction lines
# --------------------------------------------------------------------------------------------------------------

@dataclass
class ShellLines:
    """Horizontal wall_floor / wall_ceiling lines in metres (plan x / y, z above the level floor)."""

    endpoints: np.ndarray  # (N, 2, 3)
    kind: np.ndarray  # (N,) KIND_WALL_FLOOR | KIND_WALL_CEILING
    weight: np.ndarray  # (N,) 0..1
    source: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> np.ndarray:
        return np.linalg.norm(self.endpoints[:, 1] - self.endpoints[:, 0], axis=1) if len(self.endpoints) else np.zeros(0)


def junction_lines(
    endpoints: np.ndarray, settings: PlaneShellSettings, *, kind: np.ndarray | None = None, kind_share: np.ndarray | None = None,
    class_a: np.ndarray | None = None, class_b: np.ndarray | None = None, n_views: np.ndarray | None = None,
) -> ShellLines:
    """The usable junction lines of metric line arrays.

    ``kind`` / ``kind_share`` are the lines3d boundary columns (optional: old files have none, or ``kind = -1``); without a
    known kind the class pair (LAS codes) decides: wall + floor = wall_floor, wall + ceiling = wall_ceiling (weight 0.7).
    """
    ends = np.asarray(endpoints, dtype=float).reshape(-1, 2, 3)
    count = len(ends)
    kinds = np.full(count, KIND_UNKNOWN, dtype=np.int64) if kind is None else np.asarray(kind, dtype=np.int64).reshape(-1)
    shares = np.zeros(count) if kind_share is None else np.asarray(kind_share, dtype=float).reshape(-1)
    resolved = np.where(np.isin(kinds, (KIND_WALL_FLOOR, KIND_WALL_CEILING)), kinds, KIND_UNKNOWN)
    weight = np.where(resolved != KIND_UNKNOWN, np.where(shares > 0.0, np.clip(shares, 0.0, 1.0), 1.0), 0.0)
    fallback = 0
    if class_a is not None and class_b is not None:
        a = np.asarray(class_a, dtype=np.int64).reshape(-1)
        b = np.asarray(class_b, dtype=np.int64).reshape(-1)
        def is_(values: np.ndarray, surface: str) -> np.ndarray:
            return np.isin(values, EVIDENCE_CLASSES[surface])

        pair_floor = (is_(a, "wall") & is_(b, "floor")) | (is_(a, "floor") & is_(b, "wall"))
        pair_ceiling = (is_(a, "wall") & is_(b, "ceiling")) | (is_(a, "ceiling") & is_(b, "wall"))
        unknown = (kinds == KIND_UNKNOWN)
        use_floor, use_ceiling = unknown & pair_floor, unknown & pair_ceiling
        resolved = np.where(use_floor, KIND_WALL_FLOOR, np.where(use_ceiling, KIND_WALL_CEILING, resolved))
        weight = np.where(use_floor | use_ceiling, 0.7, weight)
        fallback = int((use_floor | use_ceiling).sum())
    length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) if count else np.zeros(0)
    tilt = np.abs(ends[:, 1, 2] - ends[:, 0, 2]) / np.maximum(length, 1e-9) if count else np.zeros(0)
    keep = (resolved != KIND_UNKNOWN) & (length >= settings.line_min_length_m) & (tilt <= settings.line_max_tilt)
    if n_views is not None:
        keep &= np.asarray(n_views, dtype=np.int64).reshape(-1) >= settings.line_min_views
    return ShellLines(ends[keep], resolved[keep], weight[keep],
                      {"lines": count, "junction": int(keep.sum()), "from_kind": int((keep & (kinds != KIND_UNKNOWN)).sum()),
                       "from_classes": int(min(fallback, int(keep.sum())))})


# --------------------------------------------------------------------------------------------------------------
# robust estimates
# --------------------------------------------------------------------------------------------------------------

def _histogram_mode(values: np.ndarray, bin_m: float = 0.01) -> float:
    from samcloud.ortho.vector.structure.common import histogram_mode

    return histogram_mode(values, bin_m)


def _robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    return 0.0 if len(values) == 0 else float(1.4826 * np.median(np.abs(values - np.median(values))))


@dataclass
class _Estimate:
    value: float
    weight: float  # point-equivalents
    noise: float = 0.0
    count: int = 0


def _value_estimate(values: np.ndarray, centre: float, search: float, inlier: float) -> _Estimate | None:
    """Mode + median of the inliers of ``values`` within ``search`` of ``centre``."""
    values = np.asarray(values, dtype=float)
    near = values[np.abs(values - centre) <= search]
    if len(near) == 0:
        return None
    mode = _histogram_mode(near)
    inliers = near[np.abs(near - mode) <= 2.0 * inlier]
    if len(inliers) == 0:
        return None
    return _Estimate(float(np.median(inliers)), float(len(inliers)), _robust_sigma(inliers), int(len(inliers)))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    values, weights = np.asarray(values, float)[order], np.asarray(weights, float)[order]
    cumulative = np.cumsum(weights)
    return float(values[int(np.searchsorted(cumulative, 0.5 * cumulative[-1]))])


def _line_estimate(values: np.ndarray, weights: np.ndarray, centre: float, search: float) -> _Estimate | None:
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    near = np.abs(values - centre) <= search
    if not near.any() or weights[near].sum() <= 0.0:
        return None
    return _Estimate(_weighted_median(values[near], weights[near]), float(weights[near].sum()), _robust_sigma(values[near]), int(near.sum()))


def _combine(points: _Estimate | None, lines: _Estimate | None, consistency: float) -> tuple[_Estimate | None, str]:
    """Weighted mean of both estimates; ``inconsistent`` when they disagree by more than ``consistency``."""
    if points is None and lines is None:
        return None, "no_evidence"
    if points is None or lines is None:
        chosen = points or lines
        return chosen, "points" if lines is None else "lines"
    if abs(points.value - lines.value) > consistency:
        return None, "inconsistent"
    total = points.weight + lines.weight
    value = (points.value * points.weight + lines.value * lines.weight) / max(total, 1e-12)
    return _Estimate(float(value), float(total), max(points.noise, lines.noise), points.count + lines.count), "points+lines"


def _confidence(weight: float, minimum: float) -> float:
    return float(weight / (weight + max(minimum, 1e-9)))


# --------------------------------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------------------------------

def _room_polygon_m(room: Any, upm: float) -> Polygon | None:
    data = room.polygon if isinstance(room.polygon, dict) else {}
    exterior = data.get("exterior") or []
    if len(exterior) < 3:
        return None
    try:
        polygon = Polygon(np.asarray(exterior, float) / upm, [np.asarray(h, float) / upm for h in data.get("holes") or [] if len(h) >= 3]).buffer(0)
    except (TypeError, ValueError):
        return None
    if polygon.is_empty:
        return None
    if polygon.geom_type != "Polygon":
        polygon = max(polygon.geoms, key=lambda item: item.area)
    return polygon


def _erode(polygon: Polygon, distance: float) -> Polygon:
    shrunk = polygon.buffer(-distance)
    if shrunk.is_empty or shrunk.area < 0.25 * polygon.area:
        return polygon
    if shrunk.geom_type != "Polygon":
        shrunk = max(shrunk.geoms, key=lambda item: item.area)
    return shrunk


def _inside(polygon: Polygon, xy: np.ndarray) -> np.ndarray:
    import shapely

    if len(xy) == 0:
        return np.zeros(0, dtype=bool)
    return shapely.contains_xy(polygon, xy[:, 0], xy[:, 1])


def _evidence_rows(points: Any, surface: str) -> np.ndarray:
    """Row indices of the points of ``points`` that are evidence for ``surface`` (``EVIDENCE_CLASSES``); empty without points."""
    if points is None or not len(points.xyz):
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(np.isin(points.codes, np.asarray(EVIDENCE_CLASSES[surface], dtype=points.codes.dtype)))


def _normal_mask(normals: np.ndarray | None, rows: np.ndarray, vertical: bool, max_deg: float) -> np.ndarray:
    """Points whose normal is vertical (floor / ceiling) or horizontal (walls) within ``max_deg``; all without normals."""
    if normals is None or len(rows) == 0:
        return np.ones(len(rows), dtype=bool)
    n = np.asarray(normals, dtype=float)[rows]
    norm = np.linalg.norm(n, axis=1)
    valid = norm > 1e-9
    nz = np.abs(n[:, 2]) / np.maximum(norm, 1e-12)
    ok = nz >= math.cos(math.radians(max_deg)) if vertical else nz <= math.sin(math.radians(max_deg))
    return ok | ~valid


@dataclass
class _ShellWall:
    """A wall run in metres: centreline ``p0 -> p1``, thickness, and which run face (0 / 1) is the left one."""

    id: str
    p0: np.ndarray
    p1: np.ndarray
    thickness: float
    kind: str
    left_index: int = 1

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))

    @property
    def direction(self) -> np.ndarray:
        return (self.p1 - self.p0) / max(self.length, 1e-12)

    @property
    def normal(self) -> np.ndarray:  # left normal
        d = self.direction
        return np.array([-d[1], d[0]])


def walls_from_runs(runs: list[Any], upm: float) -> list[_ShellWall]:
    """Metric shell walls of cad_snap wall runs (``SnapElement``: faces are offsets along the run's left normal)."""
    walls: list[_ShellWall] = []
    for run in runs:
        if len(run.faces) != 2:
            continue
        f0, f1 = (float(v) for v in run.faces)
        thickness = abs(f1 - f0) / upm
        if thickness <= 0.0 or run.length / upm < 0.2:
            continue
        centre = 0.5 * (f0 + f1)
        p0 = (run.origin + run.direction * run.t_range[0] + run.normal * centre) / upm
        p1 = (run.origin + run.direction * run.t_range[1] + run.normal * centre) / upm
        kind = "exterior" if "face_classes" in (run.meta or {}) else "interior"
        walls.append(_ShellWall(str(run.id), p0, p1, thickness, kind, 1 if f1 > f0 else 0))
    return walls


def _wall_rooms(wall: _ShellWall, rooms: dict[str, Polygon]) -> dict[str, int]:
    """Rooms beside ``wall``: room id -> side (+1 left, -1 right) from probes 0.15 m beyond each face (stations every ~0.5 m)."""
    result: dict[str, int] = {}
    votes: dict[tuple[str, int], int] = {}
    count = max(3, int(math.ceil(wall.length / 0.5)))
    for fraction in (np.arange(count) + 0.5) / count:
        point = wall.p0 + (wall.p1 - wall.p0) * fraction
        for side in (1, -1):
            probe = Point(*(point + wall.normal * side * (wall.thickness / 2.0 + 0.15)))
            for room_id, polygon in rooms.items():
                if polygon.contains(probe):
                    votes[(room_id, side)] = votes.get((room_id, side), 0) + 1
    for (room_id, side), count in sorted(votes.items()):
        if count >= 2 and room_id not in result:
            result[room_id] = side
    return result


# --------------------------------------------------------------------------------------------------------------
# solver
# --------------------------------------------------------------------------------------------------------------

def _current_heights(room: Any, plan: Any, polygon: Polygon, storey_m: float) -> tuple[float, float, bool]:
    """(floor, ceiling at the room's representative point, sloped) in metres above the level floor."""
    upm = float(plan.units_per_metre or 1.0)
    floor = (float(room.floor_z) - float(plan.floor_z)) / upm if room.floor_z is not None else 0.0
    sloped = bool(room.ceiling_plane) or bool(room.ceiling_planes)
    if room.ceiling_z is not None and room.ceiling_source != "level":
        if room.ceiling_plane is not None and len(room.ceiling_plane) == 3:
            a, b, c = (float(v) for v in room.ceiling_plane)
            anchor = polygon.representative_point()
            local = a * anchor.x * upm + b * anchor.y * upm + c
            ceiling = (local - float(plan.floor_z)) / upm
        else:
            ceiling = (float(room.ceiling_z) - float(plan.floor_z)) / upm
    else:
        ceiling = storey_m
    return float(floor), float(ceiling), sloped


def _boundary_lines(lines: ShellLines | None, polygon: Polygon, kind: int, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """(z, weight-length) of the junction lines of ``kind`` along the room outline."""
    if lines is None or not len(lines.endpoints):
        return np.zeros(0), np.zeros(0)
    pick = lines.kind == kind
    if not pick.any():
        return np.zeros(0), np.zeros(0)
    ends = lines.endpoints[pick]
    mid = ends.mean(axis=1)
    boundary = polygon.exterior
    near = np.array([boundary.distance(Point(x, y)) <= reach for x, y in mid[:, :2]], dtype=bool)
    near &= _inside(polygon.buffer(reach), mid[:, :2])
    length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    return mid[near, 2], (length * lines.weight[pick])[near]


def _fit_slope(xyz: np.ndarray, flat: float, polygon: Polygon, s: PlaneShellSettings) -> tuple[tuple[float, float, float], float] | None:
    """A single sloped ceiling plane ``z = a x + b y + c`` when it is strongly supported, else None."""
    if len(xyz) < s.slope_min_points:
        return None
    a_mat = np.column_stack((xyz[:, 0], xyz[:, 1], np.ones(len(xyz))))
    use = np.ones(len(xyz), dtype=bool)
    coef = None
    for _ in range(4):
        if use.sum() < s.slope_min_points:
            return None
        coef, *_ = np.linalg.lstsq(a_mat[use], xyz[use, 2], rcond=None)
        residual = np.abs(a_mat @ coef - xyz[:, 2])
        use = residual <= max(3.0 * s.inlier_m, 0.03)
    if coef is None:
        return None
    a, b, c = (float(v) for v in coef)
    slope = math.degrees(math.atan(math.hypot(a, b)))
    plane_share = float(use.mean())
    flat_share = float((np.abs(xyz[:, 2] - flat) <= max(3.0 * s.inlier_m, 0.03)).mean())
    x0, y0, x1, y1 = polygon.bounds
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    values = corners @ np.array([a, b]) + c
    rise = float(values.max() - values.min())
    if slope < s.slope_min_deg or rise < s.slope_min_rise_m or plane_share - flat_share < s.slope_min_gain:
        return None
    return (a, b, c), plane_share


def _free_rejects(free_share: FreeShare | None, polygon: Polygon, z: float, s: PlaneShellSettings) -> bool:
    if free_share is None:
        return False
    try:
        return float(free_share(polygon, z - s.free_band_m / 2.0, z + s.free_band_m / 2.0)) > s.free_max_share
    except Exception:  # noqa: BLE001 - optional evidence
        return False


def _bounded(estimate: _Estimate, current: float, s: PlaneShellSettings, how: str) -> bool:
    """High evidence = points AND junction lines agree, with at least ``high_evidence_points`` point-equivalents."""
    high = how == "points+lines" and estimate.weight >= s.high_evidence_points
    allowed = s.high_evidence_max_change_m if high else s.max_change_m
    return abs(estimate.value - current) <= allowed + 1e-9


def _solve_room(
    room: Any, plan: Any, polygon: Polygon, points: Any, normals: np.ndarray | None, lines: ShellLines | None,
    storey_m: float, s: PlaneShellSettings, free_share: FreeShare | None,
) -> dict[str, Any]:
    floor_now, ceiling_now, sloped_now = _current_heights(room, plan, polygon, storey_m)
    eroded = _erode(polygon, s.room_erode_m)
    entry: dict[str, Any] = {"status": "unchanged", "reasons": [], "evidence": {},
                             "before": {"floor_m": round(floor_now, 4), "ceiling_m": round(ceiling_now, 4),
                                        "floor_source": room.floor_source, "ceiling_source": room.ceiling_source,
                                        "ceiling_plane": None if room.ceiling_plane is None else [float(v) for v in room.ceiling_plane]}}
    floor_pts = ceiling_xyz = np.zeros((0, 3))
    if points is not None and len(points.xyz):
        xyz = points.xyz
        for target in ("floor", "ceiling"):
            rows = _evidence_rows(points, target)
            rows = rows[_inside(eroded, xyz[rows, :2])]
            rows = rows[_normal_mask(normals, rows, True, s.normal_max_deg)]
            if target == "floor":
                floor_pts = xyz[rows]
            else:
                ceiling_xyz = xyz[rows]
    weight = s.line_weight_per_m
    # ---- floor
    floor_point = _value_estimate(floor_pts[:, 2], floor_now, s.search_m, s.inlier_m) if len(floor_pts) else None
    z_lines, w_lines = _boundary_lines(lines, polygon, KIND_WALL_FLOOR, s.line_boundary_m)
    floor_line = _line_estimate(z_lines, w_lines * weight, floor_now, s.search_m) if len(z_lines) else None
    floor, floor_how = _combine(floor_point, floor_line, s.consistency_m)
    entry["evidence"]["floor"] = {"points": 0 if floor_point is None else floor_point.count,
                                  "line_m": 0.0 if floor_line is None else round(floor_line.weight / weight, 3), "how": floor_how}
    # ---- ceiling
    two_planes = bool(room.ceiling_planes)
    ceiling: _Estimate | None = None
    plane: tuple[float, float, float] | None = None
    ceiling_how = "two_planes_kept" if two_planes else "no_evidence"
    if not two_planes:
        flat_point = None
        if len(ceiling_xyz):
            flat_point = _value_estimate(ceiling_xyz[:, 2], ceiling_now, s.search_m, s.inlier_m)
            if s.slope_allowed:
                band = ceiling_xyz[np.abs(ceiling_xyz[:, 2] - ceiling_now) <= max(s.search_m, 0.5)]
                fitted = _fit_slope(band, flat_point.value if flat_point else ceiling_now, polygon, s)
                if fitted is not None:
                    plane = fitted[0]
        if plane is not None:
            anchor = polygon.representative_point()
            value = plane[0] * anchor.x + plane[1] * anchor.y + plane[2]
            ceiling, ceiling_how = _Estimate(float(value), float(len(ceiling_xyz)), 0.0, int(len(ceiling_xyz))), "plane"
        else:
            if sloped_now:
                ceiling_how = "slope_kept"  # a measured slope is never flattened here
            else:
                z_lines, w_lines = _boundary_lines(lines, polygon, KIND_WALL_CEILING, s.line_boundary_m)
                ceiling_line = _line_estimate(z_lines, w_lines * weight, ceiling_now, s.search_m) if len(z_lines) else None
                ceiling, ceiling_how = _combine(flat_point, ceiling_line, s.consistency_m)
                entry["evidence"]["ceiling_line_m"] = 0.0 if ceiling_line is None else round(ceiling_line.weight / weight, 3)
        entry["evidence"]["ceiling_points"] = int(len(ceiling_xyz))
    entry["evidence"]["ceiling_how"] = ceiling_how
    # ---- consistency (any disagreement or noisy evidence leaves the whole room unchanged)
    for name, estimate, how in (("floor", floor, floor_how), ("ceiling", ceiling, ceiling_how)):
        if how == "inconsistent":
            entry["reasons"].append(f"{name}: points and lines disagree")
        elif estimate is not None and estimate.noise > s.max_noise_m:
            entry["reasons"].append(f"{name}: evidence spread {estimate.noise:.3f} m")
    if entry["reasons"]:
        entry["status"] = "rejected"
        return entry
    result: dict[str, Any] = {}
    confidences: list[float] = []
    for name, estimate, current, how in (("floor", floor, floor_now, floor_how), ("ceiling", ceiling, ceiling_now, ceiling_how)):
        if estimate is None:
            continue
        confidence = _confidence(estimate.weight, s.min_points)
        if estimate.weight < s.min_points or confidence < s.min_confidence:
            entry["reasons"].append(f"{name}: too little evidence ({estimate.weight:.0f})")
            continue
        if not _bounded(estimate, current, s, how):
            entry["reasons"].append(f"{name}: change {estimate.value - current:+.3f} m beyond the bound")
            continue
        if _free_rejects(free_share, eroded, estimate.value, s):
            entry["reasons"].append(f"{name}: plane lies in observed free space")
            continue
        result[name] = estimate
        confidences.append(confidence)
    new_floor = result["floor"].value if "floor" in result else floor_now
    new_ceiling = result["ceiling"].value if "ceiling" in result else ceiling_now
    if new_ceiling - new_floor < s.min_clear_m:
        entry["status"] = "rejected"
        entry["reasons"].append(f"clear height {new_ceiling - new_floor:.2f} m below {s.min_clear_m:.2f} m")
        return entry
    if not result:
        entry["status"] = "no_evidence" if floor is None and ceiling is None else "unchanged"
        return entry
    entry["status"] = "applied"
    entry["floor_m"] = round(new_floor, 4) if "floor" in result else None
    entry["ceiling_m"] = round(new_ceiling, 4) if "ceiling" in result else None
    entry["ceiling_plane"] = [round(v, 6) for v in plane] if plane is not None and "ceiling" in result else None
    entry["confidence"] = round(min(confidences), 3)
    return entry


def _face_points(
    wall: _ShellWall, side: int, xyz: np.ndarray, normals: np.ndarray | None, rows: np.ndarray, z_top: float, s: PlaneShellSettings,
) -> np.ndarray:
    """(signed offsets along the left normal, positions along the wall) of the wall points of face ``side`` of ``wall``."""
    if len(rows) == 0:
        return np.zeros(0), np.zeros(0)
    rel = xyz[rows, :2] - wall.p0
    along = rel @ wall.direction
    offset = rel @ wall.normal
    z = xyz[rows, 2]
    face = side * wall.thickness / 2.0
    keep = (along >= s.wall_end_margin_m) & (along <= wall.length - s.wall_end_margin_m)
    keep &= (z >= s.wall_z_margin_m) & (z <= z_top - s.wall_z_margin_m)
    keep &= (np.abs(offset - face) <= s.wall_band_m) & (side * offset > 0.01)
    if normals is not None:
        n = np.asarray(normals, float)[rows][:, :2]
        norm = np.linalg.norm(n, axis=1)
        parallel = np.abs(n @ wall.normal) / np.maximum(norm, 1e-12) >= math.cos(math.radians(s.normal_max_deg))
        keep &= parallel | (norm <= 1e-9)
    return offset[keep], along[keep]


def _face_lines(wall: _ShellWall, side: int, lines: ShellLines | None, s: PlaneShellSettings) -> tuple[np.ndarray, np.ndarray]:
    """(signed offsets, weight-lengths) of the junction lines along face ``side`` of ``wall``."""
    if lines is None or not len(lines.endpoints):
        return np.zeros(0), np.zeros(0)
    ends = lines.endpoints[:, :, :2]
    vec = ends[:, 1] - ends[:, 0]
    length = np.linalg.norm(vec, axis=1)
    cos = np.abs(vec @ wall.direction) / np.maximum(length, 1e-12)
    rel0, rel1 = ends[:, 0] - wall.p0, ends[:, 1] - wall.p0
    a0, a1 = rel0 @ wall.direction, rel1 @ wall.direction
    lo, hi = np.minimum(a0, a1), np.maximum(a0, a1)
    overlap = np.clip(np.minimum(hi, wall.length) - np.maximum(lo, 0.0), 0.0, None)
    offset = 0.5 * (rel0 @ wall.normal + rel1 @ wall.normal)
    face = side * wall.thickness / 2.0
    keep = (cos >= math.cos(math.radians(s.line_angle_deg))) & (overlap >= 0.5 * length)
    keep &= (np.abs(offset - face) <= s.wall_band_m) & (side * offset > 0.01)
    return offset[keep], (overlap * lines.weight)[keep]


def _solve_wall(
    wall: _ShellWall, points: Any, normals: np.ndarray | None, wall_rows: np.ndarray,
    lines: ShellLines | None, z_top: float, s: PlaneShellSettings, standards: dict[str, Any], interior: bool,
    free_share: FreeShare | None,
) -> dict[str, Any]:
    weight = s.line_weight_per_m
    faces: dict[int, _Estimate] = {}
    evidence: dict[str, Any] = {}
    reasons: list[str] = []
    for side, name in ((1, "left"), (-1, "right")):
        offsets, along = _face_points(wall, side, points.xyz, normals, wall_rows, z_top, s) if points is not None else (np.zeros(0), np.zeros(0))
        line_off, line_w = _face_lines(wall, side, lines, s)
        face_now = side * wall.thickness / 2.0
        point_est = _value_estimate(offsets, face_now, s.wall_band_m, s.wall_inlier_m) if len(offsets) >= 3 else None
        coverage = 0.0
        if point_est is not None:
            # a face is a surface along the wall: points of a crossing wall at one end are no face (station coverage)
            inliers = np.abs(offsets - point_est.value) <= 2.0 * s.wall_inlier_m
            stations = max(1, int(math.ceil((wall.length - 2.0 * s.wall_end_margin_m) / 0.25)))
            _bins, counts = np.unique(np.floor(along[inliers] / 0.25), return_counts=True)
            coverage = int((counts >= 3).sum()) / stations  # a station needs a few points, not one stray
            if point_est.count < s.wall_min_points or coverage < s.wall_min_coverage:
                point_est = None
        line_est = _line_estimate(line_off, line_w * weight, face_now, s.wall_band_m) if len(line_off) else None
        estimate, how = _combine(point_est, line_est, s.consistency_m)
        evidence[name] = {"points": 0 if point_est is None else point_est.count, "coverage": round(min(coverage, 1.0), 3),
                          "line_m": 0.0 if line_est is None else round(line_est.weight / weight, 3), "how": how}
        if how == "inconsistent":
            reasons.append(f"{name} face: points and lines disagree")
            continue
        if estimate is None or estimate.weight < s.wall_min_points:
            continue
        if abs(estimate.value - face_now) > s.wall_max_shift_m + 1e-9:
            reasons.append(f"{name} face: shift {estimate.value - face_now:+.3f} m beyond the bound")
            continue
        if free_share is not None:
            start = wall.p0 + wall.direction * s.wall_end_margin_m + wall.normal * estimate.value
            end = wall.p1 - wall.direction * s.wall_end_margin_m + wall.normal * estimate.value
            strip = LineString([tuple(start), tuple(end)]).buffer(s.free_band_m / 2.0, cap_style=2)
            try:
                if float(free_share(strip, 0.3, max(z_top - 0.3, 0.6))) > s.free_max_share:
                    reasons.append(f"{name} face lies in observed free space")
                    continue
            except Exception:  # noqa: BLE001 - optional evidence
                pass
        faces[side] = estimate
    entry: dict[str, Any] = {"plan_thickness_m": round(wall.thickness, 4), "evidence": evidence, "reasons": reasons}
    if reasons and not faces:
        entry["status"] = "rejected"
        return entry
    if not faces:
        entry["status"] = "no_evidence"
        return entry
    left = faces.get(1)
    right = faces.get(-1)
    entry["measured_left_m"] = None if left is None else round(left.value, 4)
    entry["measured_right_m"] = None if right is None else round(right.value, 4)
    thickness = wall.thickness
    standard = False
    if left is not None and right is not None:
        measured = left.value - right.value
        entry["measured_thickness_m"] = round(measured, 4)
        kind = "interior" if interior or wall.kind != "exterior" else "exterior"
        tolerance = standards.get("tolerance_m", 0.03) if s.thickness_tolerance_m is None else s.thickness_tolerance_m
        target = nearest_standard(measured, standards.get(f"{kind}_m") or [], tolerance) if s.standard_thickness else None
        if target is not None:
            thickness, standard = float(target), True
        else:
            entry["reasons"].append(f"measured thickness {measured:.3f} m not within {tolerance:.3f} m of a {kind} standard: kept")
        # the face with more evidence stays; the other follows the thickness
        if left.weight >= right.weight:
            face_left, face_right = left.value, left.value - thickness
        else:
            face_left, face_right = right.value + thickness, right.value
    elif left is not None:
        face_left, face_right = left.value, left.value - thickness
    else:
        face_right = right.value  # type: ignore[union-attr]
        face_left = face_right + thickness
    shift = 0.5 * (face_left + face_right)
    entry.update({"thickness_m": round(thickness, 4), "standard": standard, "face_left_m": round(face_left, 4),
                  "face_right_m": round(face_right, 4), "shift_m": round(shift, 4)})
    confidence = _confidence(sum(item.weight for item in faces.values()), s.wall_min_points)
    entry["confidence"] = round(confidence, 3)
    if max(abs(face_left - wall.thickness / 2.0), abs(face_right + wall.thickness / 2.0)) > s.wall_max_shift_m + 1e-9:
        entry["status"] = "rejected"
        entry["reasons"].append("resulting face beyond the shift bound")
        return entry
    changed = abs(thickness - wall.thickness) > 1e-6 or abs(shift) > _MIN_SHIFT_M
    if not changed:
        entry["status"] = "unchanged"
    elif confidence < s.min_confidence:
        entry["status"] = "measured"
        entry["reasons"].append(f"confidence {confidence:.2f} below {s.min_confidence:.2f}")
    else:
        entry["status"] = "applied"
    return entry


def solve_plane_shell(
    plan: Any, points: Any = None, lines: ShellLines | None = None, settings: PlaneShellSettings | None = None, *,
    standards: dict[str, Any] | None = None, free_share: FreeShare | None = None, normals: np.ndarray | None = None,
    walls: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The ``plane_shell`` block of one plan (metres above the level floor, metric plan coordinates).

    Rooms are solved here; ``walls`` is the wall report of :func:`shell_wall_moves` (those moves were already applied to
    the shared plan before the DXF and the plan model were written) and is linked to the rooms it borders.

    ``points`` is a :class:`samcloud.ortho.vector.structure.LevelPoints` (or None), ``lines`` metric junction lines
    (:func:`junction_lines`, or None), ``free_share(polygon_m, z0_m, z1_m)`` the seen-empty share of a metric volume (None =
    no depth evidence), ``normals`` optional per-point normals aligned with ``points.xyz``.
    """
    s = settings or load_plane_shell_settings()
    upm = float(plan.units_per_metre or 1.0)
    storey_m = (float(plan.ceiling_z) - float(plan.floor_z)) / upm if plan.ceiling_z is not None and plan.ceiling_z > plan.floor_z else 2.5
    if normals is not None and (points is None or len(normals) != len(points.xyz)):
        normals = None
    polygons = {str(room.id): polygon for room in plan.rooms if (polygon := _room_polygon_m(room, upm)) is not None}
    block: dict[str, Any] = {
        "version": BLOCK_VERSION, "settings_digest": s.digest(),
        "inputs": {"points": 0 if points is None else int(len(points.xyz)), "normals": normals is not None,
                   "lines": {} if lines is None else dict(lines.source), "free_space": free_share is not None},
        "rooms": {}, "walls": dict(walls or {}),
    }
    for room in plan.rooms:
        polygon = polygons.get(str(room.id))
        if polygon is None:
            continue
        try:
            block["rooms"][str(room.id)] = _solve_room(room, plan, polygon, points, normals, lines, storey_m, s, free_share)
        except Exception as error:  # noqa: BLE001 - one room never stops the others
            _LOGGER.warning("plane shell: room %s failed (%s), left unchanged", room.id, error)
            block["rooms"][str(room.id)] = {"status": "rejected", "reasons": [f"error: {error}"]}
    if walls:
        _link_walls(block, walls, polygons)
    block["summary"] = {
        "rooms_applied": sum(1 for item in block["rooms"].values() if item.get("status") == "applied"),
        "rooms_rejected": sum(1 for item in block["rooms"].values() if item.get("status") == "rejected"),
        "walls_applied": sum(1 for item in block["walls"].values() if item.get("status") == "applied"),
        "walls_measured": sum(1 for item in block["walls"].values() if item.get("status") in ("applied", "measured", "unchanged")),
    }
    return block


# --------------------------------------------------------------------------------------------------------------
# application
# --------------------------------------------------------------------------------------------------------------

def _room_ceiling_heights(plan: Any, polygons: dict[str, Polygon], storey_m: float) -> dict[str, float | None]:
    """Ceiling height (metres above the level floor) per room; None for sloped / two-plane ceilings."""
    upm = float(plan.units_per_metre or 1.0)
    heights: dict[str, float | None] = {}
    for room in plan.rooms:
        if room.ceiling_plane or room.ceiling_planes:
            heights[str(room.id)] = None
            continue
        if room.ceiling_z is not None and room.ceiling_source != "level":
            heights[str(room.id)] = (float(room.ceiling_z) - float(plan.floor_z)) / upm
        else:
            heights[str(room.id)] = storey_m
    return heights


_ROOM_FIELDS = ("floor_z", "floor_source", "ceiling_z", "ceiling_source", "ceiling_plane", "ceiling_planes")


def apply_plane_shell(plan: Any, block: dict[str, Any]) -> dict[str, Any]:
    """Write the shell into ``plan`` (in place): room floor / ceiling, heights of the walls that reach the ceiling, and the
    block itself (``plan.plane_shell``).  Returns a short report.  Rejected / unchanged rooms keep their values; on any error
    the plan is restored exactly and the error is raised."""
    rooms_before = [{name: copy.deepcopy(getattr(room, name)) for name in _ROOM_FIELDS} for room in plan.rooms]
    walls_before = [wall.height_m for wall in plan.walls]
    shell_before = getattr(plan, "plane_shell", None)
    try:
        return _apply_plane_shell(plan, block)
    except Exception:
        for room, values in zip(plan.rooms, rooms_before, strict=True):
            for name, value in values.items():
                setattr(room, name, value)
        for wall, height in zip(plan.walls, walls_before, strict=True):
            wall.height_m = height
        plan.plane_shell = shell_before
        raise


def _apply_plane_shell(plan: Any, block: dict[str, Any]) -> dict[str, Any]:
    upm = float(plan.units_per_metre or 1.0)
    storey_m = (float(plan.ceiling_z) - float(plan.floor_z)) / upm if plan.ceiling_z is not None and plan.ceiling_z > plan.floor_z else 2.5
    polygons = {str(room.id): polygon for room in plan.rooms if (polygon := _room_polygon_m(room, upm)) is not None}
    before = _room_ceiling_heights(plan, polygons, storey_m)
    changed_rooms: set[str] = set()
    for room in plan.rooms:
        entry = (block.get("rooms") or {}).get(str(room.id))
        if not entry or entry.get("status") != "applied":
            continue
        if entry.get("floor_m") is not None:
            room.floor_z = float(plan.floor_z) + float(entry["floor_m"]) * upm
            room.floor_source = SOURCE
        if entry.get("ceiling_m") is not None:
            room.ceiling_z = float(plan.floor_z) + float(entry["ceiling_m"]) * upm
            room.ceiling_source = SOURCE
            if entry.get("ceiling_plane"):
                a, b, c = (float(v) for v in entry["ceiling_plane"])
                # metric z = a x_m + b y_m + c  ->  local z = a x + b y + (floor_z + c * upm)
                room.ceiling_plane = [a, b, float(plan.floor_z) + c * upm]
                room.ceiling_planes = None
            changed_rooms.add(str(room.id))
    after = _room_ceiling_heights(plan, polygons, storey_m)
    raised: list[dict[str, Any]] = []
    if changed_rooms:
        for wall in plan.walls:
            line = np.asarray(wall.centreline, dtype=float)
            if len(line) < 2:
                continue
            p0, p1 = line[0, :2] / upm, line[-1, :2] / upm
            length = float(np.linalg.norm(p1 - p0))
            if length < 1e-6:
                continue
            band = LineString([tuple(p0), tuple(p1)]).buffer(max(float(wall.thickness_m), 0.05) / 2.0 + 0.2, cap_style=2)
            beside = [room_id for room_id, polygon in polygons.items() if polygon.intersection(band).area >= 0.06 * length]
            if not beside or not changed_rooms.intersection(beside) or any(after.get(room_id) is None for room_id in beside):
                continue
            old_ref = max(float(before[room_id]) for room_id in beside if before.get(room_id) is not None) if any(
                before.get(room_id) is not None for room_id in beside) else storey_m
            new_ref = max(float(after[room_id]) for room_id in beside)  # type: ignore[arg-type]
            height = wall.height_m
            follows = height is None or wall.height_source in _FOLLOWS_CEILING or float(height) >= old_ref - 0.10
            if not follows or abs((height if height is not None else storey_m) - new_ref) <= 1e-4:
                continue
            raised.append({"wall": wall.id, "from_m": None if height is None else round(float(height), 4), "to_m": round(new_ref, 4)})
            wall.height_m = round(new_ref, 4)
            entry = (block.get("walls") or {}).setdefault(str(wall.id), {"status": "no_evidence"})
            entry["height_from_m"] = None if height is None else round(float(height), 4)
            entry["height_m"] = round(new_ref, 4)
    block.setdefault("summary", {})["wall_heights_changed"] = len(raised)
    plan.plane_shell = block
    return {"rooms": sorted(changed_rooms), "wall_heights": raised}


def room_floor_elevation(room: Any, upm: float) -> float | None:
    """Absolute floor elevation (metres) of a room whose floor comes from the shell, else None."""
    if getattr(room, "floor_source", None) != SOURCE or room.floor_z is None:
        return None
    return float(room.floor_z) / upm


# --------------------------------------------------------------------------------------------------------------
# project hook (indoor clean plan)
# --------------------------------------------------------------------------------------------------------------

def project_lines(project_dir: Path | str, frame: Any, upm: float, floor_z: float, settings: PlaneShellSettings) -> ShellLines | None:
    """Metric junction lines of the project (``lines3d/lines3d.npz``), or None when absent / unusable."""
    if not settings.lines_enabled:
        return None
    path = Path(project_dir) / "lines3d" / "lines3d.npz"
    if not path.is_file():
        return None
    from samcloud.cad_snap.indoor import indoor_frame_ok
    from samcloud.cad_snap.lines import load_lines3d, with_class_codes

    raw = load_lines3d(path)
    if raw is None or not len(raw):
        return None
    ok, reason = indoor_frame_ok(raw, project_dir)
    if not ok:
        _LOGGER.info("plane shell: lines skipped (%s)", reason)
        return None
    coded, _info = with_class_codes(raw, project_dir)
    kind = kind_share = None
    try:
        with np.load(path, allow_pickle=False) as data:
            if "kind" in data.files:
                kind = np.asarray(data["kind"], dtype=np.int64)
            if "kind_share" in data.files:
                kind_share = np.asarray(data["kind_share"], dtype=float)
    except (OSError, ValueError):
        kind = kind_share = None
    if kind is not None and len(kind) != len(raw):
        kind = kind_share = None
    local = raw.transformed(frame.to_local).endpoints
    upm = float(upm or 1.0)
    metric = np.stack((local[..., 0] / upm, local[..., 1] / upm, (local[..., 2] - float(floor_z)) / upm), axis=-1)
    return junction_lines(
        metric, settings, kind=kind, kind_share=kind_share, class_a=None if coded is None else coded.class_a,
        class_b=None if coded is None else coded.class_b, n_views=raw.n_views,
    )


def depth_free_share(depth: Any, upm: float) -> FreeShare | None:
    """``free_share`` on metric volumes from a :class:`PlanDepth` (plan-local units), or None without depth evidence."""
    if depth is None:
        return None
    from shapely import affinity

    def share(polygon: Polygon, z0: float, z1: float) -> float:
        local = affinity.scale(polygon, upm, upm, origin=(0.0, 0.0))
        return float(depth.free_share(local, z0 * upm, z1 * upm))

    return share


def shell_for_project(
    project_dir: Path | str, plan: Any, points: Any, frame: Any, *, settings: PlaneShellSettings | None = None, depth: Any = None,
    walls: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Second step of the clean-plan hook: solve the room heights on the finished plan model and write the block (the wall
    moves of :func:`shell_wall_moves` are already in the shared plan).  None when disabled."""
    s = settings or load_plane_shell_settings()
    if not s.enabled:
        return None
    upm = float(plan.units_per_metre or 1.0)
    try:
        lines = project_lines(project_dir, frame, upm, float(plan.floor_z), s)
    except Exception:  # noqa: BLE001 - optional evidence
        _LOGGER.warning("plane shell: lines3d unusable, heights / walls from points only", exc_info=True)
        lines = None
    block = solve_plane_shell(plan, points, lines, s, free_share=depth_free_share(depth, upm), walls=walls)
    # WP1 per-view normals (optional): reported only; the shell uses point normals when a caller passes them
    available = any((Path(project_dir) / sub / "depth_normals").is_dir() for sub in ("processing_cache/dense", "dense"))
    block["inputs"]["per_view_normals"] = "available_not_projected" if available else "absent"
    report = apply_plane_shell(plan, block)
    return {**block["summary"], "rooms": report["rooms"]}


# --------------------------------------------------------------------------------------------------------------
# walls: solved on the shared plan (before DXF + plan model), moved with the cad_snap displacement field
# --------------------------------------------------------------------------------------------------------------

def solve_shell_walls(
    walls: list[_ShellWall], rooms: list[Polygon], points: Any, lines: ShellLines | None, settings: PlaneShellSettings, *,
    standards: dict[str, Any] | None = None, free_share: FreeShare | None = None, normals: np.ndarray | None = None,
    storey_m: float = 2.5,
) -> dict[str, dict[str, Any]]:
    """Per wall run: measured faces, standard thickness, final face offsets (metres along the left normal of the centreline)."""
    s = settings
    standards = standards if standards is not None else wall_standards()
    if normals is not None and (points is None or len(normals) != len(points.xyz)):
        normals = None
    polygons = {f"room{index}": polygon for index, polygon in enumerate(rooms) if polygon is not None and not polygon.is_empty}
    wall_rows = _evidence_rows(points, "wall")
    if len(wall_rows):
        wall_rows = wall_rows[_normal_mask(normals, wall_rows, False, s.normal_max_deg)]
    report: dict[str, dict[str, Any]] = {}
    for wall in walls:
        try:
            beside = _wall_rooms(wall, polygons)
            rows = wall_rows
            if len(rows):  # wall points near this wall only (bounding box of the band)
                lo = np.minimum(wall.p0, wall.p1) - (wall.thickness / 2.0 + s.wall_band_m)
                hi = np.maximum(wall.p0, wall.p1) + (wall.thickness / 2.0 + s.wall_band_m)
                xy = points.xyz[rows, :2]
                rows = rows[np.all((xy >= lo) & (xy <= hi), axis=1)]
            entry = _solve_wall(wall, points, normals, rows, lines, storey_m, s, standards, set(beside.values()) == {1, -1}, free_share)
            entry["sides_with_rooms"] = sorted("left" if side > 0 else "right" for side in set(beside.values()))
        except Exception as error:  # noqa: BLE001 - one wall never stops the others
            _LOGGER.warning("plane shell: wall %s failed (%s), left unchanged", wall.id, error)
            entry = {"status": "rejected", "reasons": [f"error: {error}"]}
        report[wall.id] = entry
    return report


def _face_line(wall: _ShellWall, offset: float) -> list[list[float]]:
    start, end = wall.p0 + wall.normal * offset, wall.p1 + wall.normal * offset
    return [[round(float(start[0]), 5), round(float(start[1]), 5)], [round(float(end[0]), 5), round(float(end[1]), 5)]]


def shell_wall_moves(
    inputs: Any, points: Any, lines: ShellLines | None, settings: PlaneShellSettings, *, standards: dict[str, Any] | None = None,
    free_share: FreeShare | None = None, normals: np.ndarray | None = None,
    plan_check: Callable[[Any], list[dict[str, Any]]] | None = None,
) -> tuple[Any, dict[str, dict[str, Any]]]:
    """Apply the solved wall faces / thickness to the shared plan inputs (``samcloud.bim.photo_fit.PlanInputs``).

    Same machinery as cad_snap / photo_fit: wall runs, the displacement field, the topology checks; room outlines, wall
    bodies, pieces, openings and symbols follow the moved faces.  A rigid move goes first, a thickness change (only the
    other face) second.  Runs whose move breaks the topology stay in place; a result that newly breaks an invariant (the
    photo-fit checks, plus ``plan_check``) discards all wall moves.  Returns ``(inputs, wall report)``; the inputs come
    back as the same object when nothing moved.
    """
    from shapely import affinity

    from samcloud.bim.photo_fit import PhotoFitSettings, _apply_pass, _own_invariants, _PlanModel, _violation_keys

    upm = float(inputs.units_per_metre)
    z0 = float(inputs.floor_z)
    storey_m = (float(inputs.ceiling_z) - z0) / upm if inputs.ceiling_z is not None and float(inputs.ceiling_z) > z0 else 2.5
    runs = _PlanModel(inputs).runs
    walls = walls_from_runs(runs, upm)
    rooms = [affinity.scale(polygon, 1.0 / upm, 1.0 / upm, origin=(0.0, 0.0)) for polygon in inputs.rooms]
    report = solve_shell_walls(walls, rooms, points, lines, settings, standards=standards, free_share=free_share, normals=normals,
                               storey_m=storey_m)
    for run in runs:
        if str(run.id) in report:
            report[str(run.id)]["pieces"] = list((run.meta or {}).get("pieces") or [])
    by_id = {wall.id: wall for wall in walls}
    pass_a: dict[str, tuple[float, list[int] | None]] = {}
    pass_b: dict[str, tuple[float, list[int] | None]] = {}
    for wall_id, entry in report.items():
        if entry.get("status") != "applied":
            continue
        wall = by_id[wall_id]
        delta_left = float(entry["face_left_m"]) - wall.thickness / 2.0
        delta_right = float(entry["face_right_m"]) + wall.thickness / 2.0
        if abs(delta_left - delta_right) <= 1e-6:
            pass_a[wall_id] = (delta_left, None)
            continue
        # the face with the smaller move goes first with the whole wall, then only the other face moves
        if abs(delta_left) <= abs(delta_right):
            first, other, other_index = delta_left, delta_right, 1 - wall.left_index
        else:
            first, other, other_index = delta_right, delta_left, wall.left_index
        if abs(first) > 1e-6:
            pass_a[wall_id] = (first, None)
        pass_b[wall_id] = (other - first, [other_index])
    if not pass_a and not pass_b:
        return inputs, report
    current, rejected = inputs, []
    if pass_a:
        current, rejected_a, _hosts = _apply_pass(current, pass_a, {})
        rejected += rejected_a
    pass_b = {key: value for key, value in pass_b.items() if key not in rejected}
    if pass_b:
        current, rejected_b, _hosts = _apply_pass(current, pass_b, {})
        rejected += rejected_b
    for key in set(rejected):
        if key in report:
            report[key]["status"] = "topology_rejected"
    if current is inputs:
        return inputs, report
    problems = _own_invariants(inputs, current, PhotoFitSettings())
    if plan_check is not None and not problems:
        try:
            before = _violation_keys(plan_check(inputs))
        except Exception:  # noqa: BLE001 - the input plan cannot be checked: compare nothing
            before = None
        try:
            after = _violation_keys(plan_check(current))
        except Exception as error:  # noqa: BLE001 - a plan that cannot be built is a failed invariant
            after = {("plan_model", f"{type(error).__name__}: {error}")}
        problems += [f"{rule}: {item}" for rule, item in sorted(after - (before or set()))]
    if problems:
        for entry in report.values():
            if entry.get("status") == "applied":
                entry["status"] = "invariant_rejected"
                entry.setdefault("reasons", []).append("; ".join(problems[:3]))
        return inputs, report
    for wall_id, entry in report.items():  # final face lines (metres) for the room linkage of the plan model block
        if entry.get("status") == "applied":
            wall = by_id[wall_id]
            entry["face_lines"] = {"left": _face_line(wall, float(entry["face_left_m"])),
                                   "right": _face_line(wall, float(entry["face_right_m"]))}
    return current, report


def _link_walls(block: dict[str, Any], walls: dict[str, dict[str, Any]], polygons: dict[str, Polygon], reach: float = 0.05) -> None:
    """Room entries list the moved walls whose face line lies on their outline (within ``reach``)."""
    for wall_id, entry in walls.items():
        for side, line in (entry.get("face_lines") or {}).items():
            segment = LineString(line)
            if segment.length <= 0:
                continue
            for room_id, polygon in polygons.items():
                room_entry = block["rooms"].get(room_id)
                if room_entry is None:
                    continue
                if polygon.exterior.buffer(reach).intersection(segment).length >= 0.5 * segment.length:
                    room_entry.setdefault("walls", []).append({
                        "id": wall_id, "side": side, "face_m": entry.get(f"face_{side}_m"), "thickness_m": entry.get("thickness_m"),
                        "status": entry.get("status"), "confidence": entry.get("confidence"),
                        "evidence": (entry.get("evidence") or {}).get(side),
                    })
