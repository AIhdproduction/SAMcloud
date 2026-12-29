# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Build a SAMcloud :class:`Scene` from a persisted ``BuildingPlan``.

Everything is in metres in the local plan frame (origin offset 0).  The plan frame (origin,
scale, rotation, units per metre) is kept in ``scene.derived["samcloud_frame"]`` and written to the
IFC project as property set ``SAMcloud_Frame``, so georeferencing can be added later.

Fixes for the problems seen when the old Raumlot pipeline ran its own wall extraction on the same flat:

* duplicate / stacked wall pieces are merged (collinear overlapping or touching pieces),
* wall ends are joined (L / T joins, the core cuts the footprints so ends meet exactly),
* spaces come from the plan rooms (``SpaceParams.outline``), not from the wall network,
* ceilings are per room and clipped by the wall footprints (they end at the inner wall faces),
* openings that sit in a gap between two wall pieces bridge the gap (the wall becomes one
  continuous host); openings without any host are skipped with a warning,
* an opening has both faces of its host: merging pieces never moves them, a measured step between two pieces stays, the
  door reveal belongs to the rooms and no ceiling runs into the lintel above it (``samcloud.bim.opening_flush`` is the check).
"""

from __future__ import annotations

import copy
import math
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from shapely import STRtree, difference, intersection, intersects_xy, make_valid, union_all
from shapely.errors import GEOSException
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from samcloud.bim.core.geometry.openings import fits_wall_face
from samcloud.bim.core.geometry.walls import compute_wall_geometries
from samcloud.bim.core.model import (
    CeilingElement,
    CeilingIfcClass,
    DataSource,
    DoorElement,
    DoorOperation,
    FurnitureElement,
    IndoorDetail,
    JoinEnd,
    JoinType,
    OpeningElement,
    ParamOrigin,
    ProjectSettings,
    Scene,
    Side,
    SlabElement,
    SpaceElement,
    WallElement,
    WallFunction,
    WallJoinElement,
    WindowElement,
)
from samcloud.bim.core.model.elements import (
    CeilingParams,
    DoorParams,
    OpaqueParams,
    OpeningParams,
    PropertyValue,
    SlabParams,
    SpaceParams,
    WallJoinParams,
    StairOver,
    WallParams,
    WindowParams,
)
from samcloud.bim.core.model.scene import Building, Site, Storey
from samcloud.bim.extent_guard import guard_scene_extents
from samcloud.bim.furniture import FurnitureMapping, load_furniture_mapping
from samcloud.bim.outline_guard import clean_outline, plan_bounds
from samcloud.bim.ceiling_scene import add_ceiling_objects
from samcloud.bim.plan_model import BuildingPlan, PlanFurniture, PlanOpening
from samcloud.scan_cad.walls import ASSUMED_THICKNESS, BESIDE_DOORS
from samcloud.bim.structure_scene import (
    add_structure_elements,
    room_ceiling_pieces,
    space_height_properties,
)

NAMESPACE = uuid.UUID("3f6c1c0e-8d0a-5b0e-9c55-53414d636c64")
"""Fixed namespace of the deterministic scene element ids."""

_MIN_INTERIOR_AREA_M2 = 1e-4
_MEASURED_WALL_FACES = frozenset({"face", "depth"})
_MEASURED_WALL_HEIGHTS = frozenset({"room_ceiling", "points", "ceiling_occluded"})
MEASURED_Z_SOURCES = frozenset({"instance_bbox", "points", "assistant", "user"})
"""Furniture z sources whose z_min / z_max are real heights (scan, or set on purpose by the AI assistant / the user)."""
"""Plan wall height sources measured from the wall's own points (``adjacent_ceiling`` is inferred from the rooms)."""
"""Smallest meaningful plan opening; smaller rings are clipping artefacts."""

_DEFAULTS: dict[str, Any] = {
    "storey": {"fallback_height_m": 2.5},
    "slab": {
        "thickness_m": 0.20,
        "close_gap_m": 0.02,
        "simplify_m": 0.01,
        "min_hole_area_m2": 0.5,
        "min_area_m2": 0.5,
    },
    "ceiling": {"thickness_m": 0.10, "cover_walls": False, "cover_resolution_m": 0.02},
    "walls": {
        "default_interior_thickness_m": 0.12,
        "default_exterior_thickness_m": 0.30,
        "min_length_m": 0.02,
        "dedup": {
            "max_angle_deg": 3.0,
            "offset_factor": 0.5,
            "min_overlap_share": 0.5,
            "chain_gap_m": 0.05,
            "chain_thickness_tol_m": 0.03,
        },
        "join": {"reach_m": 0.40, "min_angle_deg": 20.0},
        # closed wall shell (see _close_wall_shell): free wall ends that stop short of another wall body are extended to it,
        # slits between parallel pieces are closed
        "closure": {
            "enabled": False,
            "end_reach_m": 0.60,
            "inline_gap_m": 0.15,
            "slit_m": 0.06,
            "clip_openings_at_junctions": True,
        },
        # walls nearly as high as the ceiling beside them (>= min_share) run up to it (a measured head below the ceiling is
        # an occlusion, not a low wall)
        "full_height": {"enabled": False, "min_share": 0.75},
        # measured thicknesses snapped to standard wall thicknesses (room-side face fixed); keep_measured: the pieces of one
        # straight wall line take their common measured thickness, a standard is only noted in the report
        "standard_thickness": {
            "enabled": False,
            "keep_measured": False,
            "interior_m": [0.10, 0.12, 0.125, 0.15, 0.175, 0.20, 0.25],
            "exterior_m": [0.175, 0.20, 0.25, 0.30, 0.36, 0.40],
            "tolerance_m": 0.03,
            "room_probe_m": 0.15,
            "per_line": True,
            "line_angle_deg": 3.0,
            "line_face_m": 0.02,
            "line_gap_m": 2.5,
        },
    },
    "openings": {
        "host_angle_deg": 12.0,
        "host_offset_m": 0.12,
        "bridge_gap_m": 0.40,
        "min_width_m": 0.20,
        "lintel_reach_m": 1.0,
        "max_join_shift_m": 0.10,
        "flush_m": 0.005,
        "proven_step_m": 0.06,
        # standard door sizes (clear widths / heights, Swiss practice): a measured door within the tolerance takes the
        # nearest standard size, else it keeps its measurement and is flagged in the build report
        "standard_doors": {
            "enabled": False,
            "keep_measured": False,  # the door keeps its measured size, the standard is only its nominal size (property)
            "widths_m": [0.60, 0.70, 0.80, 0.90, 1.00, 1.10],
            "double_widths_m": [1.20, 1.40, 1.60, 1.80],
            "heights_m": [2.00, 2.10, 2.20],
            "frame_allowance_m": 0.025,
            "default_height_m": 2.00,
            "entrance_height_m": 2.10,
            "width_tolerance_m": 0.07,
            "height_tolerance_m": 0.10,
            "room_probe_m": 0.30,
        },
        # standard window sizes (nominal frame-to-frame sizes; the measured clear opening is nominal + 2 x frame allowance):
        # width / opening height / sill take the nearest standard within their tolerance, else the measurement is kept and
        # flagged in the build report
        "standard_windows": {
            "enabled": False,
            "widths_m": [0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20, 1.40, 1.60, 1.80],
            "heights_m": [0.60, 0.80, 1.00, 1.20, 1.40, 1.50, 1.60, 1.80, 2.00, 2.10, 2.20],
            "sill_heights_m": [0.00, 0.30, 0.60, 0.90, 1.00],
            "frame_allowance_m": 0.03,
            "width_tolerance_m": 0.07,
            "height_tolerance_m": 0.10,
            "sill_tolerance_m": 0.10,
        },
    },
    "qa": {"max_wall_overlap_share": 0.05, "max_ceiling_wall_overlap_m2": 0.0001},
    "furniture": {"min_area_m2": 1e-4, "simplify_m": 0.01},
    # outline sanity (samcloud.bim.outline_guard / extent_guard): spikes and far vertices are removed from the room outlines;
    # no element may reach further than extent_margin_m outside the storey's plan bounds (repaired, else dropped + warning)
    "guard": {
        "enabled": True,
        "outline_margin_m": 2.0,
        "spike_min_angle_deg": 2.0,
        "extent_margin_m": 5.0,
    },
}


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    result = {
        key: (dict(value) if isinstance(value, dict) else value)
        for key, value in base.items()
    }
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_scene_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Defaults + ``config/bim_scene.yaml`` + wall thicknesses of ``config/ortho_plan.yaml`` + overrides."""
    from samcloud.core.configuration import CONFIG_DIRECTORY, load_global_config

    config = _merge(_DEFAULTS, {})
    ortho = Path(CONFIG_DIRECTORY) / "ortho_plan.yaml"
    if ortho.is_file():
        walls = (load_global_config("ortho_plan.yaml")).get("walls") or {}
        config["walls"]["default_interior_thickness_m"] = float(
            walls.get(
                "interior_thickness_m", config["walls"]["default_interior_thickness_m"]
            )
        )
        config["walls"]["default_exterior_thickness_m"] = float(
            walls.get(
                "exterior_thickness_m", config["walls"]["default_exterior_thickness_m"]
            )
        )
    scene_yaml = Path(CONFIG_DIRECTORY) / "bim_scene.yaml"
    if scene_yaml.is_file():
        from samcloud.core.configuration import load_global_config

        config = _merge(config, load_global_config("bim_scene.yaml"))
    return _merge(config, overrides or {})


@dataclass
class SceneBuildReport:
    """What the builder did; stored in ``scene.derived["samcloud_build"]`` and in qa.json."""

    walls_in: int = 0
    walls_out: int = 0
    duplicates_merged: int = 0
    chained: int = 0
    split_crossings: int = 0
    trimmed_overlaps: int = 0
    bridged: int = 0
    envelope_bridged: int = 0
    single_line_default_thickness: int = 0
    joins_l: int = 0
    joins_t: int = 0
    openings_in: int = 0
    openings_hosted: int = 0
    openings_skipped: int = 0
    openings_extended_wall: int = 0
    openings_lintel: int = 0
    openings_axis_overridden: int = 0
    openings_shifted: int = 0
    skipped_openings: list[dict[str, Any]] = field(default_factory=list)
    spaces: int = 0
    ceilings: int = 0
    slabs: int = 0
    furniture_in: int = 0
    furniture_out: int = 0
    wall_overlaps: list[dict[str, Any]] = field(default_factory=list)
    ceiling_wall_overlap_max_m2: float = 0.0
    room_area_plan_m2: float = 0.0
    room_area_scene_m2: float = 0.0
    outlines_repaired: list[dict[str, Any]] = field(
        default_factory=list
    )  # room outlines cleaned of spikes / far vertices
    extent_guard: dict[str, Any] = field(
        default_factory=dict
    )  # samcloud.bim.extent_guard result (bounds, repaired / dropped)
    room_areas: list[dict[str, Any]] = field(
        default_factory=list
    )  # per plan room: id, name, plan_m2, ifc_m2 (0 when the room was skipped)
    closure: dict[str, Any] = field(
        default_factory=dict
    )  # _close_wall_shell: extended ends, closed slits, walls raised to the ceiling
    door_sizes: list[dict[str, Any]] = field(
        default_factory=list
    )  # standard door sizes: per door measured / standard width and height, snapped or flagged
    wall_thickness: list[dict[str, Any]] = field(
        default_factory=list
    )  # standard wall thicknesses: per wall measured / standard thickness, fixed face, snapped or flagged
    wall_gaps: dict[str, Any] = field(
        default_factory=dict
    )  # samcloud.bim.wall_closure.wall_gaps of the built scene (count, max gap, list)
    walls_capped_to_ceiling: int = 0  # walls ending inside the ceiling layer cut to the ceiling underside (no pit in the ceiling)
    ceiling_closures: int = 0  # vertical closures between two ceilings of different height
    facade_slits_closed: list[str] = field(default_factory=list)  # tags of the wall pieces added between two ends of an outer wall
    walls_under_stairs: list[str] = field(default_factory=list)  # tags of the walls that end at the underside of a flight
    walls_under_roof: list[dict[str, Any]] = field(default_factory=list)  # walls cut at the roof slopes above them (or removed where the roof lies on the floor)
    wall_gaps_closed: list[dict[str, Any]] = field(
        default_factory=list
    )  # samcloud.bim.wall_closure.close_vertical_gaps: wall bases / heads extended to the floor / flat ceiling
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _uid(plan: BuildingPlan, kind: str, key: str) -> str:
    return str(
        uuid.uuid5(NAMESPACE, f"{plan.project_name}/{plan.level_id}/{kind}/{key}")
    )


def _unit(vector: np.ndarray) -> np.ndarray:
    length = math.sqrt(float(vector @ vector))  # called millions of times on a large storey: np.linalg.norm is 5 x slower
    return vector / length if length > 0 else vector


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    """Acute angle between two directions (degrees, 0..90)."""
    value = abs(float(np.dot(_unit(a), _unit(b))))
    return math.degrees(math.acos(min(1.0, value)))


def _polygons(geometry: BaseGeometry) -> list[Polygon]:
    if isinstance(geometry, Polygon):
        return [] if geometry.is_empty else [geometry]
    if isinstance(geometry, MultiPolygon) or hasattr(geometry, "geoms"):
        result: list[Polygon] = []
        for part in geometry.geoms:
            result.extend(_polygons(part))
        return result
    return []


def _outline_is_valid(outline: Any) -> bool:
    try:
        polygon = Polygon(outline)
    except (ValueError, TypeError):
        return False
    return bool(polygon.is_valid and not polygon.is_empty)


def _valid_footprint(outline: Any) -> BaseGeometry | None:
    """A wall footprint as a valid polygonal geometry for the plan-level set operations (wall union, overlap QA, room
    and slab clipping). A self-touching or bow-tie outline (left by the join cuts of a short wall) is repaired with
    ``make_valid`` (its polygonal parts; a MultiPolygon when it falls apart); None when nothing polygonal is left."""
    try:
        polygon = Polygon(outline)
    except (ValueError, TypeError):
        return None
    if polygon.is_valid:
        return None if polygon.is_empty else polygon
    pieces = _polygons(make_valid(polygon))
    if not pieces:
        return None
    return pieces[0] if len(pieces) == 1 else unary_union(pieces)


def _safe_union(geometries: list[BaseGeometry]) -> BaseGeometry:
    """``unary_union`` that survives GEOS robustness failures of valid but nearly coincident inputs: retried on a
    1e-6 precision grid, then with every input repaired by ``buffer(0)``."""
    if not geometries:
        return Polygon()
    try:
        merged = unary_union(geometries)
        if merged.is_valid:
            return merged
    except GEOSException:
        pass
    try:
        return union_all(geometries, grid_size=1e-6)
    except GEOSException:
        return unary_union([geometry.buffer(0) for geometry in geometries])


def _safe_overlay(operation: Any, one: BaseGeometry, other: BaseGeometry) -> BaseGeometry:
    """``operation`` (``shapely.difference`` or ``intersection``) with the retry on a precision grid of :func:`_safe_union`,
    also when GEOS returns an invalid shape without an error (nested holes: the inside of a storey counted as outdoors)."""
    try:
        result = operation(one, other)
        if result.is_valid:
            return result
    except GEOSException:
        pass
    return operation(make_valid(one), make_valid(other), grid_size=1e-6)  # one of them came invalid out of the step before


def _clean_polygon(geometry: BaseGeometry) -> Polygon | None:
    """Return the largest valid polygon, discarding non-polygonal repair remnants."""
    pieces = sorted(_polygons(make_valid(geometry)), key=lambda polygon: -polygon.area)
    return pieces[0] if pieces else None


def _interior_rings(
    polygon: Polygon, *, min_area_m2: float
) -> list[list[tuple[float, float]]]:
    """Convert only valid, meaningful interior rings to parameter outlines."""
    rings: list[list[tuple[float, float]]] = []
    for ring in polygon.interiors:
        hole = Polygon(ring)
        if hole.is_valid and not hole.is_empty and hole.area >= min_area_m2:
            rings.append(_ring(hole, ccw=False))
    return rings


STAIR_BELOW_FLOOR_M = 0.35  # a stair foot this far below the floor passes through it (two risers; less is height noise)


def _floor_stairs(plan: BuildingPlan, arriving: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Stairs that pass through the level's floor: those ``arriving`` from the level below (same plan frame) and own ones
    starting below the floor.  A stair rising from the floor stands on it: the points missing under it are no opening."""
    limit = float(plan.floor_z) - STAIR_BELOW_FLOOR_M * float(plan.units_per_metre)
    through = []
    for stair in plan.stairs or []:
        try:
            if float(stair.get("from_z")) < limit:
                through.append(stair)
        except (TypeError, ValueError, AttributeError):
            continue
    return [*through, *(arriving or [])]


def _stair_voids(plan: BuildingPlan, stairs: list[dict[str, Any]]) -> BaseGeometry:
    """Footprints (metres) of ``stairs``: the only places a floor slab (:func:`_floor_stairs`) or a ceiling (the level's own
    stairs) may be open.  A broken footprint is skipped."""
    upm = float(plan.units_per_metre)
    shapes = []
    for stair in stairs:
        try:
            ring = [(float(x) / upm, float(y) / upm) for x, y in (stair.get("footprint") or [])]
            if len(ring) >= 3:
                shapes.append(make_valid(Polygon(ring)))
        except (TypeError, ValueError, AttributeError):
            continue
    return unary_union(shapes) if shapes else Polygon()


def _void_holes_only(polygon: Polygon, voids: BaseGeometry) -> Polygon:
    """``polygon`` with every interior ring filled except those over a stair (a floor or ceiling never has holes elsewhere:
    a ring from missing points, a pocket of no room or a gap between room outlines is closed)."""
    return Polygon(polygon.exterior, [ring for ring in polygon.interiors if not voids.is_empty and Polygon(ring).intersects(voids)])


def _without_holes(polygon: Polygon) -> list[Polygon]:
    """Pieces without interior rings covering ``polygon`` (a ceiling outline is a single ring): cut through each hole."""
    if not polygon.interiors:
        return [polygon]
    middle = Polygon(polygon.interiors[0]).representative_point().x
    x0, y0, x1, y1 = polygon.bounds
    below = Polygon(
        [
            (x0 - 1.0, y0 - 1.0),
            (middle, y0 - 1.0),
            (middle, y1 + 1.0),
            (x0 - 1.0, y1 + 1.0),
        ]
    )
    above = Polygon(
        [
            (middle, y0 - 1.0),
            (x1 + 1.0, y0 - 1.0),
            (x1 + 1.0, y1 + 1.0),
            (middle, y1 + 1.0),
        ]
    )
    return [
        piece
        for side in (below, above)
        for part in _polygons(polygon.intersection(side))
        for piece in _without_holes(part)
    ]


def _ring(polygon: Polygon, *, ccw: bool = True) -> list[tuple[float, float]]:
    coords = [(float(x), float(y)) for x, y in polygon.exterior.coords[:-1]]
    area2 = sum(
        coords[i][0] * coords[(i + 1) % len(coords)][1]
        - coords[(i + 1) % len(coords)][0] * coords[i][1]
        for i in range(len(coords))
    )
    if (area2 > 0) != ccw:
        coords.reverse()
    return coords


@dataclass
class _Wall:
    """Working wall in metres: a centreline segment with thickness."""

    id: str
    p0: np.ndarray
    p1: np.ndarray
    thickness: float
    kind: str
    members: list[str]
    height: float | None = None
    single_line: bool = False
    height_source: str = (
        "storey"  # plan wall height source (samcloud.ortho.vector.structure)
    )
    evidence: str = ""  # plan wall evidence (how the faces were found)
    untrimmed_m: float | None = None  # thickness before ``_trim_overlaps`` took strips off
    fixed: bool = False  # thickness set on purpose by an edit: never averaged, merged away or grown

    @property
    def length(self) -> float:
        vector = self.p1 - self.p0
        return math.sqrt(float(vector @ vector))

    @property
    def direction(self) -> np.ndarray:
        return _unit(self.p1 - self.p0)

    def along(self, point: np.ndarray) -> float:
        return float(np.dot(point - self.p0, self.direction))

    def offset(self, point: np.ndarray) -> float:
        d = self.direction
        rel = point - self.p0
        return float(d[0] * rel[1] - d[1] * rel[0])

    def set_interval(self, lo: float, hi: float) -> None:
        origin, direction = self.p0.copy(), self.direction
        self.p0 = origin + direction * lo
        self.p1 = origin + direction * hi


# --------------------------------------------------------------------------------------
# wall network
# --------------------------------------------------------------------------------------


def _plan_walls(
    plan: BuildingPlan, cfg: dict[str, Any], report: SceneBuildReport
) -> list[_Wall]:
    upm = plan.units_per_metre
    wcfg = cfg["walls"]
    walls: list[_Wall] = []
    for item in plan.walls:
        points = np.asarray(item.centreline, dtype=float) / upm
        if len(points) < 2:
            continue
        p0, p1 = points[0], points[-1]
        if float(np.linalg.norm(p1 - p0)) < wcfg["min_length_m"]:
            report.warnings.append(
                f"wall {item.id}: shorter than {wcfg['min_length_m']} m, dropped"
            )
            continue
        thickness = float(item.thickness_m)
        single = thickness <= 0.0
        if single:
            thickness = (
                wcfg["default_exterior_thickness_m"]
                if item.kind == "exterior"
                else wcfg["default_interior_thickness_m"]
            )
            report.single_line_default_thickness += 1
            report.warnings.append(
                f"wall {item.id}: single line, default thickness {thickness:.2f} m used"
            )
        walls.append(
            _Wall(
                item.id,
                p0,
                p1,
                thickness,
                item.kind,
                [item.id],
                item.height_m,
                single,
                str(getattr(item, "height_source", "storey") or "storey"),
                str(item.evidence or ""),
                fixed="thickness_m" in item.edited_sizes,
            )
        )
    scfg = wcfg.get("standard_thickness") or {}
    if scfg.get("enabled", False):
        rooms = _room_polygons_m(plan)
        measured = [wall for wall in walls if not wall.single_line and not wall.fixed]
        jambs = _door_jambs(plan)
        if scfg.get("per_line", True):
            _snap_wall_lines(measured, rooms, scfg, report, jambs)
        else:
            for wall in measured:
                _snap_wall_thickness(wall, rooms, scfg, report, jambs)
    return walls


def _room_polygons_m(plan: BuildingPlan, only: list[Any] | None = None) -> list[Polygon]:
    """Valid room polygons of the plan (or of the rooms ``only``) in metres."""
    upm = plan.units_per_metre or 1.0
    rooms: list[Polygon] = []
    for room in plan.rooms if only is None else only:
        data = room.polygon if isinstance(room.polygon, dict) else {}
        exterior = data.get("exterior") or []
        if len(exterior) < 3:
            continue
        try:
            polygon = Polygon(
                np.asarray(exterior, dtype=float) / upm,
                [np.asarray(h, dtype=float) / upm for h in data.get("holes") or [] if len(h) >= 3],
            ).buffer(0)
        except (ValueError, TypeError):
            continue
        rooms.extend(p for p in _polygons(polygon) if p.area > 0.05)
    return rooms


def _room_sides(
    p0: np.ndarray, p1: np.ndarray, half: float, probe: float, rooms: list[Polygon]
) -> tuple[bool, bool]:
    """(room on the left, room on the right) of a wall band: probes ``probe`` m beyond each face at 3 stations."""
    direction = _unit(p1 - p0)
    normal = np.array([-direction[1], direction[0]])
    votes = [0, 0]
    for fraction in (0.25, 0.5, 0.75):
        point = p0 + (p1 - p0) * fraction
        for index, sign in enumerate((1.0, -1.0)):
            probe_point = Point(*(point + normal * sign * (half + probe)))
            if any(room.contains(probe_point) for room in rooms):
                votes[index] += 1
    return votes[0] >= 2, votes[1] >= 2


def _nearest_standard(value: float, standards: list[float], tolerance: float) -> float | None:
    """The standard closest to ``value`` when it lies within ``tolerance``; None otherwise."""
    if not standards:
        return None
    best = min((float(s) for s in standards), key=lambda s: (abs(s - value), -s))
    return best if abs(best - value) <= tolerance + 1e-9 else None


def _door_jambs(plan: BuildingPlan) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """(jamb point, opening axis, host wall id) in metres of every door / passage of the plan (both jambs, as measured)."""
    upm = plan.units_per_metre or 1.0
    jambs: list[tuple[np.ndarray, np.ndarray, str]] = []
    for opening in plan.openings:
        if opening.kind not in ("door", "passage"):
            continue
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        centre = np.asarray(opening.center, dtype=float)[:2] / upm
        half = float(opening.width_m) / 2.0
        host = str(opening.host_wall_id or "")
        jambs.extend(((centre - axis * half, axis, host), (centre + axis * half, axis, host)))
    return jambs


def _jamb_sides(
    wall: _Wall,
    jambs: list[tuple[np.ndarray, np.ndarray, str]] | None,
    reach: float = 0.01,
    min_angle: float = 20.0,
    beyond: float = 0.30,
) -> tuple[bool, bool]:
    """(left face, right face) of ``wall`` that is the jamb of a door / passage in a crossing wall (its jamb lies on the
    face line within ``reach``, along the wall or up to ``beyond`` past its end - a crossing wall's axis): that face must
    not move when the thickness snaps, or the reveal gets a step.  The wall counts with the openings it hosts (a door may
    reach past the end of its measured piece)."""
    lo, hi = 0.0, wall.length
    for point, _axis, host in jambs or []:
        if host == wall.id:
            s = wall.along(point)
            lo, hi = min(lo, s), max(hi, s)
    left = right = False
    for point, axis, _host in jambs or []:
        if _angle_between(wall.direction, axis) < min_angle:
            continue
        s = wall.along(point)
        if not lo - beyond <= s <= hi + beyond:
            continue
        offset = wall.offset(point)
        left = left or abs(offset - wall.thickness / 2.0) <= reach
        right = right or abs(offset + wall.thickness / 2.0) <= reach
    return left, right


def _snap_wall_thickness(
    wall: _Wall,
    rooms: list[Polygon],
    scfg: dict[str, Any],
    report: SceneBuildReport,
    jambs: list[tuple[np.ndarray, np.ndarray, str]] | None = None,
) -> None:
    """Snap a measured wall thickness to the nearest standard thickness of its type, keeping the room-side face.

    The type follows the rooms: a wall with rooms on both sides is an interior wall (whatever its plan kind), otherwise the
    plan kind decides.  The face next to the only room is the measured one and stays; the other face moves (an exterior
    wall may grow outwards).  With rooms on both sides (or none) the centreline stays.  A thickness farther than the
    tolerance from every standard keeps its measurement and is flagged in the report.
    """
    left, right = _room_sides(
        wall.p0, wall.p1, wall.thickness / 2.0, float(scfg.get("room_probe_m", 0.15)), rooms
    )
    kind = "interior" if left and right else ("exterior" if wall.kind == "exterior" else "interior")
    standards = [float(v) for v in scfg.get(f"{kind}_m") or []]
    tolerance = float(scfg.get("tolerance_m", 0.03))
    measured = float(wall.thickness)
    target = _nearest_standard(measured, standards, tolerance)
    fixed = "left" if left and not right else ("right" if right and not left else "centre")
    if fixed == "centre":
        # no single room side: a face that is the jamb of a door in a crossing wall stays
        jamb_left, jamb_right = _jamb_sides(wall, jambs)
        if jamb_left != jamb_right:
            fixed = "left" if jamb_left else "right"
    entry = {
        "wall": wall.id,
        "type": kind,
        "measured_m": round(measured, 3),
        "standard_m": target,
        "fixed_face": fixed,
        "snapped": target is not None and abs(target - measured) > 1e-6 and not scfg.get("keep_measured", False),
    }
    if scfg.get("keep_measured", False):
        entry["built_m"] = measured
        report.wall_thickness.append(entry)
        return
    if target is None:
        entry["flag"] = f"no {kind} standard within {tolerance:.2f} m"
        report.wall_thickness.append(entry)
        return
    change = target - measured
    # keep the room-side face: the centreline moves away from it by half the change
    shift = {"left": -change / 2.0, "right": change / 2.0}.get(fixed, 0.0)
    _apply_thickness(wall, target, shift)
    entry["centre_shift_m"] = round(shift, 5)
    report.wall_thickness.append(entry)


def _apply_thickness(wall: _Wall, thickness: float, shift: float) -> None:
    """Set the thickness of ``wall`` and move its centreline ``shift`` m along its left normal."""
    if abs(thickness - wall.thickness) <= 1e-9 and abs(shift) <= 1e-12:
        return
    direction = wall.direction
    normal = np.array([-direction[1], direction[0]])
    wall.p0 = wall.p0 + normal * shift
    wall.p1 = wall.p1 + normal * shift
    wall.thickness = float(thickness)


def _same_wall_line(a: _Wall, b: _Wall, max_angle: float, face_tol: float, max_gap: float) -> bool:
    """Two measured pieces of one straight wall line: parallel, on one axis (centreline offset below half the thickness),
    at least one face in line (within ``face_tol``) and at most ``max_gap`` apart along the line (an opening or a
    junction between them)."""
    if a.length < 1e-6 or b.length < 1e-6 or _angle_between(a.direction, b.direction) > max_angle:
        return False
    centre = a.offset((b.p0 + b.p1) / 2.0)
    if abs(centre) >= 0.5 * max(a.thickness, b.thickness):
        return False
    s0, s1 = sorted((a.along(b.p0), a.along(b.p1)))
    if max(s0 - a.length, -s1, 0.0) > max_gap:
        return False
    left = abs(centre + b.thickness / 2.0 - a.thickness / 2.0)
    right = abs(centre - b.thickness / 2.0 + a.thickness / 2.0)
    return min(left, right) <= face_tol


def _snap_wall_lines(
    walls: list[_Wall],
    rooms: list[Polygon],
    scfg: dict[str, Any],
    report: SceneBuildReport,
    jambs: list[tuple[np.ndarray, np.ndarray, str]] | None = None,
) -> None:
    """Snap ONE standard thickness per straight wall line (all its pieces, split by openings or junctions).

    Pieces of a line (see :func:`_same_wall_line`) take the standard nearest to their length-weighted mean thickness and
    all keep the same face: the room side of the line (the side with a room beside its single-sided pieces, by length),
    else the face that is already more in line, else each piece its centreline.  So pieces whose faces met flush (a door
    reveal between them) still meet flush on both faces.  A piece farther than the tolerance from the line's standard,
    and a line without a standard within the tolerance, fall back to the per-piece rule of :func:`_snap_wall_thickness`
    (a piece without any standard keeps its measurement and is flagged).

    With ``keep_measured`` the line takes its length-weighted mean itself instead of a standard: measured sizes count, and
    the reveals of the openings between its pieces stay flush all the same.
    """
    if not walls:
        return
    probe = float(scfg.get("room_probe_m", 0.15))
    tolerance = float(scfg.get("tolerance_m", 0.03))
    max_angle = float(scfg.get("line_angle_deg", 3.0))
    face_tol = float(scfg.get("line_face_m", 0.02))
    max_gap = float(scfg.get("line_gap_m", 2.5))
    keep_measured = bool(scfg.get("keep_measured", False))
    sides = {id(w): _room_sides(w.p0, w.p1, w.thickness / 2.0, probe, rooms) for w in walls}
    parent = list(range(len(walls)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(walls)):
        for j in range(i + 1, len(walls)):
            if find(i) != find(j) and _same_wall_line(walls[i], walls[j], max_angle, face_tol, max_gap):
                parent[find(j)] = find(i)
    groups: dict[int, list[int]] = {}
    for index in range(len(walls)):
        groups.setdefault(find(index), []).append(index)
    line_no = 0
    for indices in sorted(groups.values(), key=lambda g: min(g)):
        members = [walls[k] for k in indices]
        if len(members) == 1:
            _snap_wall_thickness(members[0], rooms, scfg, report, jambs)
            continue
        line_no += 1
        line_id = f"L{line_no:02d}"
        ref = max(members, key=lambda w: (w.length, w.id))
        direction = ref.direction
        normal = np.array([-direction[1], direction[0]])
        rows = []  # (wall, sign, left room, right room, centre offset, kind) in the frame of ``ref``
        for w in members:
            sign = 1.0 if float(np.dot(w.direction, direction)) >= 0.0 else -1.0
            left, right = sides[id(w)]
            if sign < 0.0:
                left, right = right, left
            centre = float(np.dot((w.p0 + w.p1) / 2.0 - ref.p0, normal))
            kind = "interior" if left and right else ("exterior" if w.kind == "exterior" else "interior")
            rows.append((w, sign, left, right, centre, kind))
        while True:
            total = sum(r[0].length for r in rows)
            exterior = sum(r[0].length for r in rows if r[5] == "exterior")
            line_kind = "exterior" if exterior > total / 2.0 else "interior"
            mean = sum(r[0].length * r[0].thickness for r in rows) / max(total, 1e-12)
            standard = _nearest_standard(mean, [float(v) for v in scfg.get(f"{line_kind}_m") or []], tolerance)
            target = float(mean) if keep_measured else standard
            if target is None:
                break
            keep = [r for r in rows if abs(r[0].thickness - target) <= tolerance + 1e-9]
            if len(keep) == len(rows) or len(keep) < 2:
                break
            kept = {id(r[0]) for r in keep}
            for r in rows:
                if id(r[0]) not in kept:
                    _snap_wall_thickness(r[0], rooms, scfg, report, jambs)
            rows = keep
        if target is None or len(rows) < 2 or any(abs(r[0].thickness - target) > tolerance + 1e-9 for r in rows):
            for r in rows:
                _snap_wall_thickness(r[0], rooms, scfg, report, jambs)
            continue
        left_len = sum(r[0].length for r in rows if r[2] and not r[3])
        right_len = sum(r[0].length for r in rows if r[3] and not r[2])
        jamb_left = jamb_right = False
        for r in rows:
            on_jamb = _jamb_sides(r[0], jambs)
            if r[1] < 0.0:
                on_jamb = (on_jamb[1], on_jamb[0])
            jamb_left, jamb_right = jamb_left or on_jamb[0], jamb_right or on_jamb[1]
        if left_len > 0.0 or right_len > 0.0:
            fixed = "left" if left_len >= right_len else "right"
        elif jamb_left != jamb_right:  # a face of the line is the jamb of a door in a crossing wall
            fixed = "left" if jamb_left else "right"
        else:
            spread_left = np.ptp([r[4] + r[0].thickness / 2.0 for r in rows])
            spread_right = np.ptp([r[4] - r[0].thickness / 2.0 for r in rows])
            if abs(spread_left - spread_right) <= 1e-3:
                fixed = "centre"
            else:
                fixed = "left" if spread_left < spread_right else "right"
        measured_line = round(mean, 3)
        for w, sign, _left, _right, _centre, _kind in rows:
            measured = float(w.thickness)
            change = target - measured
            shift = {"left": -change / 2.0, "right": change / 2.0}.get(fixed, 0.0) * sign
            own_fixed = fixed if sign > 0.0 or fixed == "centre" else ("right" if fixed == "left" else "left")
            _apply_thickness(w, target, shift)
            report.wall_thickness.append(
                {
                    "wall": w.id,
                    "type": line_kind,
                    "measured_m": round(measured, 3),
                    "standard_m": standard,
                    "built_m": target,
                    "fixed_face": own_fixed,
                    "snapped": abs(change) > 1e-6 and not keep_measured,
                    "line": line_id,
                    "line_measured_m": measured_line,
                    "centre_shift_m": round(shift, 5),
                }
            )


def _merge_pair(keep: _Wall, other: _Wall) -> None:
    """Extend ``keep`` along its own line to the union of both intervals; keep its thickness."""
    d = keep.direction
    lo = min(
        0.0, float(np.dot(other.p0 - keep.p0, d)), float(np.dot(other.p1 - keep.p0, d))
    )
    hi = max(
        keep.length,
        float(np.dot(other.p0 - keep.p0, d)),
        float(np.dot(other.p1 - keep.p0, d)),
    )
    keep.set_interval(lo, hi)
    keep.members.extend(other.members)
    measured_heights = [value for value in (keep.height, other.height) if value]
    if other.height and (not keep.height or other.height > keep.height):
        keep.height_source = other.height_source
    keep.height = max(measured_heights) if measured_heights else None
    if other.kind == "exterior" and keep.kind != "exterior":
        keep.kind = "exterior"


def _overlap_len(a: _Wall, b: _Wall) -> float:
    d = a.direction
    lo = max(0.0, min(float(np.dot(b.p0 - a.p0, d)), float(np.dot(b.p1 - a.p0, d))))
    hi = min(
        a.length, max(float(np.dot(b.p0 - a.p0, d)), float(np.dot(b.p1 - a.p0, d)))
    )
    return max(0.0, hi - lo)


def _collinear(a: _Wall, b: _Wall, max_angle: float, offset_factor: float) -> bool:
    if _angle_between(a.direction, b.direction) > max_angle:
        return False
    mid = (b.p0 + b.p1) / 2.0
    return abs(a.offset(mid)) < offset_factor * max(a.thickness, b.thickness)


def _band_difference(
    keep: _Wall, other: _Wall, points: tuple[np.ndarray, ...]
) -> float:
    """Largest distance between the faces of two parallel pieces at ``points`` (on or beside their lines)."""
    half = abs(keep.thickness - other.thickness) / 2.0
    return (
        max(
            abs(keep.offset(other.p0 + other.direction * other.along(point)))
            for point in points
        )
        + half
    )


FOREIGN_THICKNESS_M = 0.05  # pieces whose thickness differs by more keep their own: no merge gives one the other's
MIN_PIER_M = 0.2  # a shorter rest of a pillar between openings is no body of its own
STEP_MIN_M = 0.3  # a wall going on this far beside the line of the other one is a step, less is an uneven end
SAME_BAND_SHARE = 0.8  # ... of the smaller band inside the other one: one piece of wall measured twice


def _foreign(a: _Wall, b: _Wall, limit: float = FOREIGN_THICKNESS_M) -> bool:
    """Whether a merge would give one of the pieces a thickness that is not its own (one set by an edit: any other)."""
    return abs(a.thickness - b.thickness) > (1e-3 if a.fixed or b.fixed else limit)


def _wall_band(wall: _Wall) -> Polygon:
    normal = np.array([-wall.direction[1], wall.direction[0]]) * wall.thickness / 2.0
    return Polygon([tuple(wall.p0 + normal), tuple(wall.p1 + normal), tuple(wall.p1 - normal), tuple(wall.p0 - normal)])


def _offset_goes_on(keep: _Wall, other: _Wall) -> bool:
    """Whether ``other`` lies on ``keep`` but goes on past its end with its faces more than ``FOREIGN_THICKNESS_M`` away: a wall
    that steps back.  Merged, that stretch would stand beside its measured faces."""
    lo, hi = sorted((keep.along(other.p0), keep.along(other.p1)))
    return (
        max(-lo, hi - keep.length) >= STEP_MIN_M
        and _overlap_len(keep, other) > 0.02
        and _band_difference(keep, other, (other.p0, other.p1)) > FOREIGN_THICKNESS_M
    )


def _thin_piece_between(wall: _Wall, lo: float, hi: float, walls: list[_Wall], skip: set[int]) -> _Wall | None:
    """The thinner wall measured on (most of) the stretch ``lo`` .. ``hi`` along ``wall``, inside its band: there the building
    is as thin as that piece, ``wall`` must not grow over it."""
    if hi - lo <= FOREIGN_THICKNESS_M:
        return None
    for other in walls:
        if other is wall or id(other) in skip or other.thickness >= wall.thickness or not _foreign(wall, other):
            continue
        if _angle_between(wall.direction, other.direction) > 12.0:
            continue
        if abs(wall.offset((other.p0 + other.p1) / 2.0)) > (wall.thickness + other.thickness) / 2.0:
            continue
        a, b = sorted((wall.along(other.p0), wall.along(other.p1)))
        if min(b, hi) - max(a, lo) >= SAME_BAND_SHARE * (hi - lo):
            return other
    return None


def _same_stub(keep: _Wall, other: _Wall, cfg: dict[str, Any]) -> bool:
    """Two measurements of one short piece: a stub about as long as thick has no reliable direction, so they can differ by
    more than ``max_angle_deg`` and still lie on top of each other."""
    if min(keep.length, other.length) > 2.0 * max(keep.thickness, other.thickness):
        return False
    if _foreign(keep, other, cfg["walls"]["dedup"]["chain_thickness_tol_m"]):
        return False
    if _angle_between(keep.direction, other.direction) > cfg["openings"]["host_angle_deg"]:
        return False
    a, b = _wall_band(keep), _wall_band(other)
    return a.intersection(b).area >= SAME_BAND_SHARE * min(a.area, b.area)


def _beside(keep: _Wall, other: _Wall, openings: list[PlanOpening], upm: float) -> list[_Wall] | None:
    """What a thicker short piece ``other`` (a pillar, a chimney) adds to the longer ``keep`` it stands in: its strips beside
    ``keep`` with the faces as measured, on the longest stretch no opening takes.  None when it reaches past an end of ``keep``
    (then both stay and the overlap is trimmed)."""
    lo, hi = sorted((keep.along(other.p0), keep.along(other.p1)))
    if lo < -MIN_TRIMMED_M or hi > keep.length + MIN_TRIMMED_M:
        return None
    free = [(lo, hi)]
    for opening in openings:
        at = np.asarray(opening.center, dtype=float)[:2] / upm
        if abs(keep.offset(at)) <= other.thickness:
            first, last = keep.along(at) - opening.width_m / 2.0, keep.along(at) + opening.width_m / 2.0
            free = [part for a, b in free for part in ((a, min(b, first)), (max(a, last), b)) if part[1] > part[0]]
    lo, hi = max(free, key=lambda part: part[1] - part[0], default=(0.0, 0.0))
    if hi - lo < MIN_PIER_M:
        return []
    centre = keep.offset((other.p0 + other.p1) / 2.0)
    normal = np.array([-keep.direction[1], keep.direction[0]])
    strips = []
    for side in (1.0, -1.0):
        depth = side * centre + (other.thickness - keep.thickness) / 2.0
        if depth < MIN_TRIMMED_M:
            continue
        shift = normal * side * (keep.thickness + depth) / 2.0
        strip = copy.copy(other)
        strip.p0, strip.p1 = keep.p0 + keep.direction * lo + shift, keep.p0 + keep.direction * hi + shift
        strip.thickness, strip.members = depth, list(other.members)
        strip.id = other.id if not strips else f"{other.id}b"
        strips.append(strip)
    return strips


NEXT_STOREY = "next_storey"  # the part of a scanned hall wall under the floor above (samcloud.scan_cad.walls.end_at_next_floor)


def _dedup(
    walls: list[_Wall],
    cfg: dict[str, Any],
    report: SceneBuildReport,
    hosts: frozenset[str] = frozenset(),
    openings: list[PlanOpening] | None = None,
    upm: float = 1.0,
) -> tuple[list[_Wall], dict[str, str]]:
    """Merge duplicate and touching collinear pieces.  Pieces that only touch never chain when that moves a face of a host (``hosts``).

    A duplicate more than :data:`FOREIGN_THICKNESS_M` thinner or thicker never passes its thickness on: one that reaches past
    the longer piece stays a wall of its own, of a thicker one inside it the part beside it stays."""
    dcfg = cfg["walls"]["dedup"]
    flush = float(cfg["openings"].get("flush_m", 0.005))
    merged_into: dict[str, str] = {}
    apart: set[tuple[str, str]] = set()
    changed = True
    while changed:
        changed = False
        order = sorted(
            range(len(walls)),
            key=lambda i: (-walls[i].length, -walls[i].thickness, walls[i].id),
        )
        for pos, i in enumerate(order):
            keep = walls[i]
            for j in order[pos + 1 :]:
                other = walls[j]
                if (keep.id, other.id) in apart or (other.id, keep.id) in apart:
                    continue
                if _same_stub(keep, other, cfg):
                    report.duplicates_merged += 1
                    keep.members.extend(other.members)
                    merged_into[other.id] = keep.id
                    walls = [w for w in walls if w is not other]
                    changed = True
                    break
                if not _collinear(
                    keep, other, dcfg["max_angle_deg"], dcfg["offset_factor"]
                ) or _offset_goes_on(keep, other):
                    continue
                shorter = min(keep.length, other.length)
                overlap = _overlap_len(keep, other)
                d = keep.direction
                lo = min(
                    float(np.dot(other.p0 - keep.p0, d)),
                    float(np.dot(other.p1 - keep.p0, d)),
                )
                hi = max(
                    float(np.dot(other.p0 - keep.p0, d)),
                    float(np.dot(other.p1 - keep.p0, d)),
                )
                gap = max(lo - keep.length, 0.0 - hi, 0.0)
                if overlap > dcfg["min_overlap_share"] * shorter:
                    if _foreign(keep, other):
                        past = max(-lo, hi - keep.length)
                        strips = _beside(keep, other, openings or [], upm) if other.thickness > keep.thickness else []
                        if strips is None or (other.thickness < keep.thickness and past > FOREIGN_THICKNESS_M):
                            apart.add((keep.id, other.id))
                            continue
                        if strips:
                            apart.update((keep.id, strip.id) for strip in strips)
                            walls = [w for w in walls if w is not other] + strips
                            changed = True
                            break
                    report.duplicates_merged += 1
                elif (
                    gap <= dcfg["chain_gap_m"]
                    and (keep.height_source == NEXT_STOREY) == (other.height_source == NEXT_STOREY)
                    and not _foreign(keep, other, dcfg["chain_thickness_tol_m"])
                ):
                    if (
                        hosts.intersection([*keep.members, *other.members])
                        and _band_difference(keep, other, (other.p0, other.p1)) > flush
                    ):
                        continue
                    report.chained += 1
                else:
                    continue
                _merge_pair(keep, other)
                merged_into[other.id] = keep.id
                walls = [w for w in walls if w is not other]
                changed = True
                break
            if changed:
                break
    # resolve chains of merges
    for key in list(merged_into):
        target = merged_into[key]
        while target in merged_into:
            target = merged_into[target]
        merged_into[key] = target
    return walls, merged_into


def _opening_spans_gap(
    first: _Wall,
    start: float,
    end: float,
    openings: list[PlanOpening],
    upm: float,
    cfg: dict[str, Any],
) -> bool:
    """Whether an opening occupies a proposed collinear exterior-wall bridge."""
    axis_tolerance = float(cfg["openings"]["host_angle_deg"])
    for opening in openings:
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        if _angle_between(first.direction, axis) > axis_tolerance:
            continue
        centre = np.asarray(opening.center, dtype=float) / upm
        reach = max(first.thickness, float(opening.wall_thickness_m)) / 2.0 + float(
            cfg["openings"]["host_offset_m"]
        )
        if abs(first.offset(centre)) > reach:
            continue
        half = float(opening.width_m) / 2.0
        lo = first.along(centre - axis * half)
        hi = first.along(centre + axis * half)
        # A jamb may coincide with the bridge endpoint.  Only an opening that reaches
        # materially into the bridge blocks it; a touching span is exactly the case to close.
        if max(min(lo, hi), start) + 0.005 < min(max(lo, hi), end):
            return True
    return False


def _bridged_gap(
    first: _Wall,
    second: _Wall,
    walls: list[_Wall],
    openings: list[PlanOpening],
    upm: float,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, _Wall] | None:
    """(middle of the gap, longest wall that ends in it) of two collinear pieces a T-junction separates, seen from ``first``."""
    dcfg = cfg["walls"]["dedup"]
    if not _collinear(first, second, dcfg["max_angle_deg"], dcfg["offset_factor"]):
        return None
    projected = sorted((first.along(second.p0), first.along(second.p1)))
    if projected[0] >= first.length:
        start, end = first.length, projected[0]
    elif projected[1] <= 0.0:
        start, end = projected[1], 0.0
    else:
        return None
    # The existing join reach bounds this repair.  It is deliberately not a broad
    # facade completion: an interior endpoint must also land inside the short gap.
    if not 0.005 < end - start <= 2.0 * float(cfg["walls"]["join"]["reach_m"]):
        return None
    if _opening_spans_gap(first, start, end, openings, upm, cfg):
        return None
    ending = [
        wall
        for wall in walls
        if wall is not first
        and wall is not second
        and _angle_between(first.direction, wall.direction) >= cfg["walls"]["join"]["min_angle_deg"]
        and any(
            abs(first.offset(point)) <= (first.thickness + wall.thickness) / 2.0 + 0.01
            and start - first.thickness <= first.along(point) <= end + first.thickness
            for point in (wall.p0, wall.p1)
        )
    ]
    if not ending:
        return None
    return first.p0 + first.direction * (start + end) / 2.0, max(ending, key=lambda wall: (wall.length, *wall.p0, *wall.p1))


def _bridge_exterior_t_gaps(
    walls: list[_Wall],
    openings: list[PlanOpening],
    upm: float,
    cfg: dict[str, Any],
    report: SceneBuildReport,
    merged_into: dict[str, str],
    thicker_m: float = math.inf,
) -> list[_Wall]:
    """Join exterior fragments separated only by an interior T-junction.

    The IFC join kernel cuts only wall ends.  If a noisy extraction stops two collinear exterior
    runs on either side of a partition, an L join between the partition and one fragment leaves a
    full-height slot in the envelope.  The source wall bodies already prove that this is one wall;
    merge the exterior pieces before joins are made.  A real opening is always kept separate.

    Of several pieces side by side at one gap the one whose outer face is flush carries the facade on, among equally flush
    ones the longest.  Wall ids decide nothing.  A piece more than ``thicker_m`` thicker than the one it would become keeps its body.
    """
    flush = float(cfg["openings"].get("flush_m", 0.005))
    while True:
        exterior = [wall for wall in walls if wall.kind == "exterior"]
        found: list[tuple[float, _Wall, _Wall]] = []
        for index, first in enumerate(exterior):
            for second in exterior[index + 1 :]:
                keep, other = sorted(
                    (first, second), key=lambda wall: (wall.length, wall.thickness, *wall.p0, *wall.p1), reverse=True
                )
                views = [_bridged_gap(*pair, walls, openings, upm, cfg) for pair in ((keep, other), (other, keep))]
                if views == [None, None] or other.thickness - keep.thickness > thicker_m:
                    continue
                point, partition = views[0] or views[1]
                # the partition comes from inside, the outer face is the one away from it
                outward = -1.0 if keep.offset((partition.p0 + partition.p1) / 2.0) > 0.0 else 1.0
                facing = keep.offset(other.p0 + other.direction * other.along(point))
                step = abs(outward * facing + (other.thickness - keep.thickness) / 2.0)
                if None in views and step > cfg["walls"]["dedup"]["chain_thickness_tol_m"]:
                    continue  # the partition reaches only one of them, and they are not one face
                found.append((step, keep, other))
        if not found:
            return walls
        smallest = min(step for step, _, _ in found)
        _, keep, other = max(
            (item for item in found if item[0] <= smallest + flush),
            key=lambda item: (item[1].length + item[2].length, -item[0], *item[1].p0, *item[2].p0),
        )
        report.envelope_bridged += 1
        if _foreign(keep, other):  # only the gap is closed, each keeps its thickness
            lo, hi = sorted((keep.along(other.p0), keep.along(other.p1)))
            keep.set_interval(min(0.0, hi) if hi <= 0.0 else 0.0, max(keep.length, lo))
            continue
        _merge_pair(keep, other)
        merged_into[other.id] = keep.id
        walls.remove(other)


MIN_TRIMMED_M = 0.03  # a thinner rest of a wall is no wall: the piece is cut along its axis or removed instead


def _strip_inside(keep: _Wall, victim: _Wall, lo: float, hi: float) -> tuple[float, np.ndarray]:
    """Width of the strip of ``victim`` inside the parallel ``keep`` between ``lo`` and ``hi`` along the victim, and the unit
    normal that leads out of ``keep``."""
    offsets = [keep.offset(victim.p0 + victim.direction * at) for at in (lo, hi)]
    side = 1.0 if sum(offsets) >= 0.0 else -1.0
    d = keep.direction
    return (keep.thickness + victim.thickness) / 2.0 - min(side * value for value in offsets), side * np.array([-d[1], d[0]])


def _trim_overlaps(
    walls: list[_Wall],
    cfg: dict[str, Any],
    report: SceneBuildReport,
    protected: set[int] | None = None,
) -> list[_Wall]:
    """Shorten parallel pieces whose end regions overlap laterally touching bands.

    Pieces that are not collinear enough to be merged (different thickness or a small lateral
    jog) but overlap along the axis would stack their bodies.  The thinner (else shorter) piece is
    cut back to where the other starts.  A piece lying in the middle of another is left alone.
    A piece that would lose most of its length although the other covers less than half of its thickness is a wall of its
    own (a jog of a facade, a neighbour measured a little too thick): it only loses the strip inside the other.
    """
    max_angle = cfg["walls"]["dedup"]["max_angle_deg"]
    changed = True
    while changed:
        changed = False
        for ia, a in enumerate(walls):
            for b in walls[ia + 1 :]:
                if _angle_between(a.direction, b.direction) > max_angle:
                    continue
                if (
                    abs(a.offset((b.p0 + b.p1) / 2.0))
                    >= (a.thickness + b.thickness) / 2.0
                ):
                    continue
                keep, victim = (
                    (a, b)
                    if (a.thickness, a.length) >= (b.thickness, b.length)
                    else (b, a)
                )
                if protected and id(victim) in protected:
                    if id(keep) in protected:
                        continue  # both host openings: leave the overlap to the QA report
                    keep, victim = victim, keep
                d = victim.direction
                k0 = float(np.dot(keep.p0 - victim.p0, d))
                k1 = float(np.dot(keep.p1 - victim.p0, d))
                lo, hi = min(k0, k1), max(k0, k1)
                overlap = min(victim.length, hi) - max(0.0, lo)
                if overlap <= 0.005:
                    continue
                covers_start, covers_end = lo <= 0.0, hi >= victim.length
                if overlap > victim.length / 2.0 and (covers_start or covers_end):
                    strip, outward = _strip_inside(keep, victim, max(0.0, lo), min(victim.length, hi))
                    if strip <= 0.001:
                        continue  # they only touch
                    left, whole = victim.thickness - strip, victim.untrimmed_m or victim.thickness
                    if left > whole / 2.0 and left >= MIN_TRIMMED_M:
                        victim.p0, victim.p1 = victim.p0 + outward * strip / 2.0, victim.p1 + outward * strip / 2.0
                        victim.thickness, victim.untrimmed_m = left, whole
                        report.trimmed_overlaps += 1
                        changed = True
                        break
                if covers_start and covers_end:
                    walls.remove(victim)
                elif covers_start:
                    victim.set_interval(hi, victim.length)
                elif covers_end:
                    victim.set_interval(0.0, lo)
                else:
                    continue
                if victim in walls and victim.length < 0.05:
                    walls.remove(victim)
                report.trimmed_overlaps += 1
                changed = True
                break
            if changed:
                break
    return walls


def _split_crossings(
    walls: list[_Wall], cfg: dict[str, Any], report: SceneBuildReport
) -> list[_Wall]:
    """Split walls that cross another wall (X crossing) into two walls that end at the crossing.

    The core joins only wall ends (L / T); an X crossing becomes two T joins.  The thinner wall
    (the shorter one when equal) is the one that is split.
    """
    min_angle = cfg["walls"]["join"]["min_angle_deg"]
    changed = True
    while changed:
        changed = False
        for ia, a in enumerate(walls):
            for b in walls[ia + 1 :]:
                if _angle_between(a.direction, b.direction) < min_angle:
                    continue
                da, db = a.direction, b.direction
                denominator = da[0] * db[1] - da[1] * db[0]
                if abs(denominator) < 1e-9:
                    continue
                rel = b.p0 - a.p0
                t = (rel[0] * db[1] - rel[1] * db[0]) / denominator
                point = a.p0 + da * t
                sa, sb = a.along(point), b.along(point)
                margin_a, margin_b = b.thickness / 2.0 + 0.05, a.thickness / 2.0 + 0.05
                if not (
                    margin_a < sa < a.length - margin_a
                    and margin_b < sb < b.length - margin_b
                ):
                    continue
                victim = a if (a.thickness, a.length) < (b.thickness, b.length) else b
                walls.remove(victim)
                for suffix, (q0, q1) in (
                    ("a", (victim.p0, point)),
                    ("b", (point, victim.p1)),
                ):
                    walls.append(
                        _Wall(
                            f"{victim.id}{suffix}",
                            q0.copy(),
                            q1.copy(),
                            victim.thickness,
                            victim.kind,
                            [*victim.members],
                            victim.height,
                            victim.single_line,
                            evidence=victim.evidence,
                            untrimmed_m=victim.untrimmed_m,
                        )
                    )
                report.split_crossings += 1
                changed = True
                break
            if changed:
                break
    return walls


def _extension_blocked(
    host: _Wall,
    lo: float,
    hi: float,
    walls: list[_Wall],
    ignore: set[int],
    tolerance: float = 0.005,
) -> bool:
    """True when growing ``host`` to ``[lo, hi]`` (along its line) would cross another wall.

    Reaching the axis of a wall within ``tolerance`` (the flush tolerance, metres) is a corner, no crossing.
    """
    d = host.direction
    parts = []
    if lo < -tolerance:
        parts.append((lo + tolerance, 0.0))
    if hi > host.length + tolerance:
        parts.append((host.length, hi - tolerance))
    for a, b in parts:
        segment = LineString([host.p0 + d * a, host.p0 + d * b])
        for other in walls:
            if other is host or id(other) in ignore:
                continue
            if segment.crosses(LineString([other.p0, other.p1])):
                return True
    return False


def _lintel_host(
    opening: PlanOpening,
    centre: np.ndarray,
    axis: np.ndarray,
    reference: _Wall | None,
    walls: list[_Wall],
    plan: BuildingPlan,
    cfg: dict[str, Any],
    report: SceneBuildReport,
) -> tuple[_Wall, PlanOpening] | None:
    """Create a short dedicated host wall exactly over the opening width.

    Used when hosting would need a wall that crosses another wall, when no wall is near the opening, or
    when the existing pieces are too short.  The segment follows the direction of ``reference`` (the wall
    the opening sits on) or the opening axis, has the wall thickness and ends at the faces of walls it
    would otherwise cross; the opening shrinks to the free span in that case.  A free span inside
    ``reference`` needs no wall of its own: the opening is cut into ``reference``.
    """
    ocfg = cfg["openings"]
    min_angle = cfg["walls"]["join"]["min_angle_deg"]
    if reference is not None:
        d = reference.direction
        thickness = float(reference.thickness)
        c = reference.p0 + d * reference.along(centre)
        kind = reference.kind
    else:
        reach = float(ocfg.get("lintel_reach_m", 1.0))
        if not any(
            LineString([w.p0, w.p1]).distance(Point(centre)) <= reach for w in walls
        ):
            return None  # nothing near enough to belong to a building: genuinely without host
        d = _unit(axis)
        thickness = (
            float(opening.wall_thickness_m)
            if opening.wall_thickness_m and opening.wall_thickness_m > 0
            else cfg["walls"]["default_interior_thickness_m"]
        )
        c = centre
        kind = "interior"
    half = opening.width_m / 2.0
    lo, hi = -half, half
    segment = LineString([c + d * lo, c + d * hi])
    normal = np.array([-d[1], d[0]])
    lintel_body = LineString([c + d * lo, c + d * hi]).buffer(
        thickness / 2.0, cap_style=2
    )
    trims: list[
        tuple[_Wall, str, float]
    ] = []  # (wall, end to move, new position along the wall)
    for other in walls:
        if other is reference or _angle_between(other.direction, d) < min_angle:
            continue
        body = LineString([other.p0, other.p1]).buffer(
            other.thickness / 2.0, cap_style=2
        )
        piece = segment.intersection(body)
        if piece.is_empty or piece.length <= 1e-6:
            continue
        # a wall that merely ends inside the opening span (stub / T) is cut back to the lintel face
        inside_start = lintel_body.contains(Point(other.p0))
        inside_end = lintel_body.contains(Point(other.p1))
        if inside_start != inside_end:
            end = "start" if inside_start else "end"
            far = other.p1 if inside_start else other.p0
            side = 1.0 if float(np.dot(far - c, normal)) >= 0.0 else -1.0
            od = other.direction
            denominator = float(np.dot(od, normal))
            if abs(denominator) > 1e-6:
                target = (
                    float(
                        np.dot(c + normal * side * thickness / 2.0 - other.p0, normal)
                    )
                    / denominator
                )
                if (
                    0.05 < target < other.length
                    and abs(target - (0.0 if inside_start else other.length))
                    < thickness * 4.0
                ):
                    trims.append((other, end, target))
                    continue
        ts = [
            float(np.dot(np.array(pt) - c, d))
            for geom in getattr(piece, "geoms", [piece])
            for pt in geom.coords
        ]
        a0, b0 = min(ts), max(ts)
        if a0 <= lo + 1e-6 and b0 >= hi - 1e-6:
            return None
        if a0 <= lo + 1e-6:
            lo = max(lo, b0)
        elif b0 >= hi - 1e-6:
            hi = min(hi, a0)
        elif a0 - lo >= hi - b0:
            hi = a0
        else:
            lo = b0
        segment = LineString([c + d * lo, c + d * hi])
    if hi - lo < ocfg["min_width_m"]:
        return None
    for other, end, target in trims:
        if end == "start":
            other.set_interval(target, other.length)
        else:
            other.set_interval(0.0, target)
        report.warnings.append(
            f"opening {opening.id}: wall {other.id} cut back to the lintel face"
        )
    # The lintel reaches as high as the wall it sits in (measured wall heights; None = storey height).
    neighbours = (
        [reference]
        if reference is not None
        else [
            w
            for w in walls
            if LineString([w.p0, w.p1]).distance(Point(c)) <= thickness + 0.30
        ]
    )
    measured = [(w.height, w.height_source) for w in neighbours if w.height]
    lintel_height, lintel_source = max(measured) if measured else (None, "storey")
    start = reference.along(c) if reference is not None else 0.0
    inside = reference is not None and start + lo >= -0.02 and start + hi <= reference.length + 0.02
    wall = reference if inside else _Wall(
        f"L_{opening.id}",
        c + d * lo,
        c + d * hi,
        thickness,
        kind,
        [],
        lintel_height,
        False,
        lintel_source,
    )
    new_opening = opening
    if hi - lo < opening.width_m - 0.005:
        mid = c + d * ((lo + hi) / 2.0)
        new_opening = replace(
            opening,
            width_m=float(hi - lo),
            center=[
                float(mid[0] * plan.units_per_metre),
                float(mid[1] * plan.units_per_metre),
            ],
        )
        report.warnings.append(
            f"opening {opening.id}: lintel host clipped at crossing walls, width {opening.width_m:.2f} -> {hi - lo:.2f} m"
        )
    if inside:  # shortened to the wall it sits in: a second wall there would leave the first one uncut in front of the opening
        return wall, new_opening
    report.openings_lintel += 1
    why = (
        "axis inconsistent"
        if reference is not None
        and _angle_between(reference.direction, axis) > ocfg["host_angle_deg"]
        else "hosting would cross another wall"
    )
    report.warnings.append(
        f"opening {opening.id}: dedicated lintel wall {wall.id} created ({why})"
    )
    return wall, new_opening


def _line_reference(
    opening: PlanOpening,
    centre: np.ndarray,
    axis: np.ndarray,
    walls: list[_Wall],
    cfg: dict[str, Any],
) -> _Wall | None:
    """The nearest piece on the line of an opening that lies in a gap (or beyond a wall end): the lintel continues its band."""
    ocfg = cfg["openings"]
    best: tuple[float, _Wall] | None = None
    for wall in walls:
        if (
            _angle_between(wall.direction, axis) > ocfg["host_angle_deg"]
            or abs(wall.offset(centre)) > wall.thickness / 2.0 + ocfg["host_offset_m"]
        ):
            continue
        along = wall.along(centre)
        gap = max(
            along - opening.width_m / 2.0 - wall.length,
            -along - opening.width_m / 2.0,
            0.0,
        )
        if gap <= ocfg["lintel_reach_m"] and (best is None or gap < best[0]):
            best = (gap, wall)
    return None if best is None else best[1]


def _resolve_openings(
    plan: BuildingPlan,
    walls: list[_Wall],
    merged_into: dict[str, str],
    cfg: dict[str, Any],
    report: SceneBuildReport,
) -> dict[str, tuple[_Wall, PlanOpening]]:
    """Assign every opening a host wall; bridge gaps / extend the wall so the opening fits."""
    ocfg = cfg["openings"]
    upm = plan.units_per_metre
    hosted: dict[str, tuple[_Wall, PlanOpening]] = {}
    by_id = {w.id: w for w in walls}
    removed: dict[str, str] = {}

    def live(wall_id: str | None) -> _Wall | None:
        while wall_id is not None and wall_id in removed:
            wall_id = removed[wall_id]
        if wall_id is None:
            return None
        wall_id = merged_into.get(wall_id, wall_id)
        while wall_id in removed:
            wall_id = removed[wall_id]
        return by_id.get(wall_id)

    def candidates_for(
        opening: PlanOpening, centre: np.ndarray, axis: np.ndarray, aligned: bool
    ) -> list[tuple[float, _Wall]]:
        found: list[tuple[float, _Wall]] = []
        for wall in walls:
            angle = _angle_between(wall.direction, axis)
            if aligned and angle > ocfg["host_angle_deg"]:
                continue
            offset = abs(wall.offset(centre))
            if offset > wall.thickness / 2.0 + ocfg["host_offset_m"]:
                continue
            u = wall.along(centre)
            lo, hi = u - opening.width_m / 2.0, u + opening.width_m / 2.0
            # distance of the opening span to the wall interval (0 when overlapping)
            gap = max(lo - wall.length, 0.0 - hi, 0.0)
            if (
                gap > ocfg["bridge_gap_m"] + 1e-9
                and live(opening.host_wall_id) is not wall
            ):
                continue
            overlap = max(0.0, min(hi, wall.length) - max(lo, 0.0))
            score = (
                (live(opening.host_wall_id) is wall) * 0.5
                + overlap / opening.width_m
                - offset
                - (0.0 if aligned else angle / 90.0)
            )
            found.append((score, wall))
        found.sort(key=lambda item: -item[0])
        return found

    def try_host(
        opening: PlanOpening, centre: np.ndarray, candidates: list[tuple[float, _Wall]]
    ) -> _Wall | None:
        host = candidates[0][1]
        u = host.along(centre)
        lo, hi = u - opening.width_m / 2.0, u + opening.width_m / 2.0
        if lo < -0.02 or hi > host.length + 0.02:
            # bridge collinear neighbours that touch the opening span, then extend if still short
            for _, other in candidates[1:]:
                if other is host or not _collinear(
                    host, other, ocfg["host_angle_deg"], 1.0
                ):
                    continue
                # Two pieces on either side of an opening are one wall only when their axes really coincide.  A thin partition
                # next to a thick exterior piece (offset 0.1-0.2 m) is a different wall: merging them skews the merged axis and
                # the solid then cuts into the neighbouring room.
                if abs(host.offset((other.p0 + other.p1) / 2.0)) > 0.5 * min(
                    host.thickness, other.thickness
                ):
                    continue
                d = host.direction
                a, b = sorted(
                    (
                        float(np.dot(other.p0 - host.p0, d)),
                        float(np.dot(other.p1 - host.p0, d)),
                    )
                )
                if b < lo - ocfg["bridge_gap_m"] or a > hi + ocfg["bridge_gap_m"]:
                    continue
                # Two pieces with both faces measured and a clear step are a real reveal: the opening takes the host's faces.
                if (
                    host.evidence in _MEASURED_WALL_FACES
                    and other.evidence in _MEASURED_WALL_FACES
                ):
                    if (
                        _band_difference(host, other, (centre,))
                        >= ocfg["proven_step_m"]
                    ):
                        continue
                if _foreign(host, other):
                    continue  # another wall: the host only grows over the opening (below)
                beside = (b, lo) if b < lo else (hi, a) if a > hi else (0.0, 0.0)  # between the opening and the neighbour
                if _thin_piece_between(host, *beside, walls, {id(other)}) is not None:
                    continue
                if _extension_blocked(
                    host, min(0.0, a), max(host.length, b), walls, {id(other)}
                ):
                    continue
                _merge_pair(host, other)
                removed[other.id] = host.id
                walls.remove(other)
                report.bridged += 1
            u = host.along(centre)
            lo, hi = u - opening.width_m / 2.0, u + opening.width_m / 2.0
            if lo < -0.02 or hi > host.length + 0.02:
                if _extension_blocked(
                    host, min(0.0, lo), max(host.length, hi), walls, set()
                ):
                    return None
                host.set_interval(min(0.0, lo), max(host.length, hi))
                report.openings_extended_wall += 1
        return host

    for opening in sorted(plan.openings, key=lambda o: o.id):
        report.openings_in += 1
        if opening.width_m < ocfg["min_width_m"]:
            report.openings_skipped += 1
            report.skipped_openings.append(
                {
                    "id": opening.id,
                    "kind": opening.kind,
                    "reason": f"width {opening.width_m:.2f} m below minimum {ocfg['min_width_m']} m",
                }
            )
            report.warnings.append(
                f"opening {opening.id}: width {opening.width_m:.2f} m too small, skipped"
            )
            continue
        centre = np.asarray(opening.center, dtype=float) / upm
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        candidates = candidates_for(opening, centre, axis, True)
        reference: _Wall | None = None
        if not candidates:
            # the axis disagrees with the wall the opening sits on: trust the wall direction
            candidates = candidates_for(opening, centre, axis, False)
            if candidates:
                reference = candidates[0][1]
                report.openings_axis_overridden += 1
                report.warnings.append(
                    f"opening {opening.id}: axis disagrees with wall {reference.id} "
                    f"({_angle_between(reference.direction, axis):.0f} deg), wall direction used"
                )
        host = try_host(opening, centre, candidates) if candidates else None
        if host is None:
            reference = reference or (
                candidates[0][1]
                if candidates
                else _line_reference(opening, centre, axis, walls, cfg)
            )
            made = _lintel_host(
                opening, centre, axis, reference, walls, plan, cfg, report
            )
            if made is None:
                report.openings_skipped += 1
                report.skipped_openings.append(
                    {
                        "id": opening.id,
                        "kind": opening.kind,
                        "reason": "no host wall within reach",
                    }
                )
                report.warnings.append(
                    f"opening {opening.id}: no host wall within reach, skipped"
                )
                continue
            host, opening = made
            if all(host is not wall for wall in walls):
                walls.append(host)
        hosted[opening.id] = (host, opening)
    # a later bridge may have merged the host of an earlier opening into another wall
    for key, (wall, opening) in list(hosted.items()):
        hosted[key] = (live(wall.id) or wall, opening)
    return hosted


def _clear_join_cut(
    opening: PlanOpening,
    position: float,
    width: float,
    geometry: Any,
    cfg: dict[str, Any],
    report: SceneBuildReport,
) -> tuple[float, float]:
    """Move (<= ``max_join_shift_m``) or narrow an opening that reaches into the join-cut end of its host wall."""
    tolerance = 0.005
    lo, hi = position - width / 2.0, position + width / 2.0
    left, right = geometry.s_start - lo, hi - geometry.s_end
    if left <= tolerance and right <= tolerance:
        return position, width
    # Keep a hosted window at its plan station if the entire reveal fits on
    # one face. At a skew join the axis alone can be shorter than that face.
    if (opening.kind == "window" and opening.host_wall_id and lo >= 0
            and hi <= geometry.untrimmed_length and fits_wall_face(geometry, lo, hi)):
        return position, width
    limit = float(cfg["openings"].get("max_join_shift_m", 0.10))
    available = float(geometry.s_end - geometry.s_start)
    if "center" in opening.edited_sizes:
        limit = 0.0  # placed on purpose: it stays there
    if left > tolerance and right > tolerance:
        if "width_m" not in opening.edited_sizes and available >= cfg["openings"]["min_width_m"]:
            report.openings_shifted += 1
            report.warnings.append(
                f"opening {opening.id}: narrowed {width:.2f} -> {available:.2f} m to clear the wall joins"
            )
            return (geometry.s_start + geometry.s_end) / 2.0, available
    else:
        shift = left if left > tolerance else -right
        if abs(shift) <= limit:
            report.openings_shifted += 1
            report.warnings.append(
                f"opening {opening.id}: shifted {shift:+.3f} m along its wall to clear a join cut"
            )
            return position + shift, width
    report.warnings.append(
        f"opening {opening.id}: lies in the join-cut region of its host wall (needs {max(left, right):.2f} m), kept in place"
    )
    return position, width


def _inside_third_wall(
    point: np.ndarray, a: _Wall, b: _Wall, walls: list[_Wall]
) -> bool:
    """True when the L-join corner ``point`` lies inside the body of a wall other than ``a`` / ``b``.

    Such a join would extend both ends through the third wall and stack their bodies on it (the end is
    better joined to that wall as a T instead).
    """
    for other in walls:
        if other is a or other is b:
            continue
        s = other.along(point)
        if (
            0.0 <= s <= other.length
            and abs(other.offset(point)) < other.thickness / 2.0 - 0.01
        ):
            return True
    return False


MIN_BODY_SHARE = 2.0 / 3.0  # of the body of a wall that no other wall covers: mitres that leave less are none


def _build_joins(
    walls: list[_Wall], cfg: dict[str, Any]
) -> list[tuple[str, str, str, str, str]]:
    """The joins of the walls (:func:`_choose_joins`).  A mitre can run through the whole body of a piece about as long as
    thick and leave a triangle of it: there the other wall ends at the face of the piece instead (T)."""
    paths: dict[frozenset[str], str] = {}
    for _round in range(8):
        joins = _choose_joins(walls, cfg, paths)
        mitred = {wall_id for kind, a, _, b, _ in joins if kind == "L" for wall_id in (a, b)}
        by_id = {wall.id: wall for wall in walls}
        # only a short piece can lose that much to its corners
        short = [wall_id for wall_id in sorted(mitred) if by_id[wall_id].length <= 3.0 * max(
            max(by_id[a].thickness, by_id[b].thickness) for kind, a, _, b, _ in joins if kind == "L" and wall_id in (a, b))]
        if not short:
            break
        bodies = _preview_footprints(walls, joins)
        changed = False
        for wall_id in short:
            band = _wall_band(by_id[wall_id])
            others = [other for other in (_wall_band(wall) for wall in walls if wall.id != wall_id and wall.length > 1e-6) if other.intersects(band)]
            free = band.difference(_safe_union(others)) if others else band
            if free.area < 0.2 * band.area or free.area < 0.02:
                continue  # it lies in other walls
            if wall_id in bodies and bodies[wall_id].intersection(free).area >= MIN_BODY_SHARE * free.area:
                continue
            for kind, a, _, b, _ in joins:
                if kind == "L" and wall_id in (a, b) and frozenset((a, b)) not in paths:
                    paths[frozenset((a, b))] = wall_id
                    changed = True
        if not changed:
            break
    return joins


def _choose_joins(
    walls: list[_Wall], cfg: dict[str, Any], paths: dict[frozenset[str], str]
) -> list[tuple[str, str, str, str, str]]:
    """Return ``(type, wall_a, end_a, wall_b, end_b)`` tuples (T: b is the path wall, end_b ``path``).  For a pair in ``paths``
    the named wall is always the path, never mitred: both cut at each other's face would leave the corner open."""
    jcfg = cfg["walls"]["join"]
    reach = jcfg["reach_m"]
    candidates: list[tuple[int, float, str, _Wall, str, _Wall, str]] = []
    for ia, a in enumerate(walls):
        for b in walls[ia + 1 :]:
            if _angle_between(a.direction, b.direction) < jcfg["min_angle_deg"]:
                continue
            da, db = a.direction, b.direction
            denominator = da[0] * db[1] - da[1] * db[0]
            if abs(denominator) < 1e-9:
                continue
            rel = b.p0 - a.p0
            t = (rel[0] * db[1] - rel[1] * db[0]) / denominator
            point = a.p0 + da * t
            sa, sb = a.along(point), b.along(point)
            info = []
            for wall, s, other in ((a, sa, b), (b, sb, a)):
                inside = 0.0 <= s <= wall.length
                start_dist, end_dist = abs(s), abs(s - wall.length)
                end = "start" if start_dist <= end_dist else "end"
                dist = min(start_dist, end_dist)
                end_zone = other.thickness / 2.0 + 0.03
                touching = (dist <= reach) if not inside else (dist <= end_zone)
                info.append((touching, end, dist, inside))
            (ta, ea, dista, _), (tb, eb, distb, _) = info
            corner_blocked = (ta or tb) and _inside_third_wall(point, a, b, walls)
            path = paths.get(frozenset((a.id, b.id)))
            if ta and tb and not corner_blocked and path is None:
                # of two corners at one wall end the one nothing sticks out of comes first: an end beyond the corner counts twice
                beyond = sum(dist for _, _, dist, inside in info if inside)
                candidates.append((0, dista + distb + beyond, "L", a, ea, b, eb))
            # A T-join whose end must be EXTENDED to a corner inside a third wall would run through that wall: the decision
            # follows the geometry, not the reach threshold (a lintel end touching the next wall piece was T-joined through it
            # to the wall behind at 0.398 m and left alone at 0.402 m reach).  An end already reaching into the path wall is kept.
            if (
                ta
                and path != a.id
                and 0.0 <= sb <= b.length
                and not (corner_blocked and dista > b.thickness / 2.0)
            ):
                candidates.append((1, dista, "T", a, ea, b, "path"))
            if (
                tb
                and path != b.id
                and 0.0 <= sa <= a.length
                and not (corner_blocked and distb > a.thickness / 2.0)
            ):
                candidates.append((1, distb, "T", b, eb, a, "path"))
    candidates.sort(key=lambda item: (item[0], item[1], item[3].id, item[5].id))
    used: set[tuple[str, str]] = set()
    joins: list[tuple[str, str, str, str, str]] = []
    for _, _, kind, a, end_a, b, end_b in candidates:
        keys = [(a.id, end_a)] + ([(b.id, end_b)] if kind == "L" else [])
        if any(key in used for key in keys):
            continue
        used.update(keys)
        joins.append((kind, a.id, end_a, b.id, end_b))
    return joins


def _preview_footprints(
    walls: list[_Wall], joins: list[tuple[str, str, str, str, str]]
) -> dict[str, Polygon]:
    """Plan footprints (after the join cuts) of the working walls, as the export will build them."""
    elements = [
        WallElement(
            id=wall.id,
            name=wall.id,
            storey_id="preview",
            params=WallParams(
                start=(float(wall.p0[0]), float(wall.p0[1])),
                end=(float(wall.p1[0]), float(wall.p1[1])),
                thickness=float(wall.thickness),
                height=float(wall.height or 2.5),
            ),
        )
        for wall in walls
        if wall.length > 1e-6
    ]
    known = {element.id for element in elements}
    join_elements = [
        WallJoinElement(
            id=f"preview/{index}",
            name=f"{a}-{b}",
            storey_id="preview",
            params=WallJoinParams(
                wall_a=a,
                wall_b=b,
                join_type=JoinType(kind),
                end_a=JoinEnd(end_a),
                end_b=JoinEnd(end_b),
            ),
        )
        for index, (kind, a, end_a, b, end_b) in enumerate(joins)
        if a in known and b in known and a != b
    ]
    # the core function itself (not this module's name for it): the preview is no export pass
    from samcloud.bim.core.geometry import walls as core_walls

    geometries, _ = core_walls.compute_wall_geometries(elements, join_elements, {"preview": 0.0})
    footprints: dict[str, Polygon] = {}
    for key, geometry in geometries.items():
        footprint = _valid_footprint(geometry.footprint)
        if footprint is not None:
            polygons = _polygons(footprint)
            if polygons:
                footprints[key] = max(polygons, key=lambda p: p.area)
    return footprints


def _close_slits(
    walls: list[_Wall], slit_m: float, max_angle: float, report: SceneBuildReport
) -> list[dict[str, Any]]:
    """Close narrow slits between parallel, overlapping wall pieces (two layers of one wall with a crack between them).

    The shorter piece (the thinner one when equal) grows across the slit up to the other piece's face; its far face stays.
    Pieces that already touch or overlap, or that overlap along their axes by less than half of the shorter one, stay.
    """
    closed: list[dict[str, Any]] = []
    for ia, a in enumerate(walls):
        for b in walls[ia + 1 :]:
            if _angle_between(a.direction, b.direction) > max_angle:
                continue
            shorter = min(a.length, b.length)
            if shorter <= 0 or _overlap_len(a, b) < 0.5 * shorter:
                continue
            grow, other = (a, b) if (a.length, a.thickness) <= (b.length, b.thickness) else (b, a)
            if grow.fixed:
                if other.fixed:
                    continue
                grow, other = other, grow
            # lateral distance of the other piece's axis from the grown one (at the middle of their common stretch)
            mid = (grow.p0 + grow.p1) / 2.0
            foot = other.p0 + other.direction * other.along(mid)
            offset = grow.offset(foot)
            gap = abs(offset) - (grow.thickness + other.thickness) / 2.0
            if gap <= 1e-4 or gap > slit_m:
                continue
            direction = grow.direction
            normal = np.array([-direction[1], direction[0]]) * (1.0 if offset > 0 else -1.0)
            grow.p0 = grow.p0 + normal * gap / 2.0
            grow.p1 = grow.p1 + normal * gap / 2.0
            grow.thickness = float(grow.thickness + gap)
            closed.append({"wall": grow.id, "against": other.id, "slit_m": round(gap, 3)})
            report.warnings.append(
                f"wall {grow.id}: {gap:.3f} m slit to wall {other.id} closed (grown to its face)"
            )
    return closed


def _extend_free_ends(
    walls: list[_Wall],
    plan: BuildingPlan,
    cfg: dict[str, Any],
    report: SceneBuildReport,
) -> list[dict[str, Any]]:
    """Extend wall ends that stop short of another wall body (no join, a crack before the next wall) up to its face.

    A free end (no L / T join at it, its end face not touching another body) is cast along its axis; the first wall body
    (the footprint after the join cuts) hit within ``end_reach_m`` is the wall it should meet.  The gap is closed when it
    is narrower than the narrowest doorway (``end_reach_m`` = 0.6 m: a wider gap is a passage), no plan opening lies in
    it, the extension crosses no other wall and - for a wall running in line with the hit body - the gap is at most
    ``inline_gap_m`` (a wider in-line gap is a doorway the plan left open).  The joins are rebuilt afterwards, so a closed
    corner becomes a proper L / T join where the geometry allows.
    """
    ccfg = cfg["walls"].get("closure") or {}
    reach = float(ccfg.get("end_reach_m", 0.60))
    inline = float(ccfg.get("inline_gap_m", 0.15))
    min_angle = float(cfg["walls"]["join"]["min_angle_deg"])
    upm = plan.units_per_metre or 1.0
    spans: list[Polygon] = []
    for opening in plan.openings:
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        normal = np.array([-axis[1], axis[0]])
        centre = np.asarray(opening.center, dtype=float) / upm
        half_w = float(opening.width_m) / 2.0
        half_t = max(float(opening.wall_thickness_m), 0.1) / 2.0 + 0.05
        spans.append(
            Polygon(
                [
                    tuple(centre + axis * u + normal * v)
                    for u, v in ((-half_w, -half_t), (half_w, -half_t), (half_w, half_t), (-half_w, half_t))
                ]
            )
        )
    extended: list[dict[str, Any]] = []
    for _round in range(3):
        joins = _build_joins(walls, cfg)
        footprints = _preview_footprints(walls, joins)
        grown = {key: footprint.buffer(2e-3, join_style=2) for key, footprint in footprints.items()}
        ended = {(a, end_a) for _, a, end_a, _, _ in joins} | {
            (b, end_b) for kind, _, _, b, end_b in joins if kind == "L"
        }
        changed = False
        for wall in list(walls):
            for end in ("start", "end"):
                if (wall.id, end) in ended or wall.length < 1e-6:
                    continue
                point = wall.p0 if end == "start" else wall.p1
                outward = -wall.direction if end == "start" else wall.direction
                normal = np.array([-outward[1], outward[0]])
                half = wall.thickness / 2.0
                cap = LineString([tuple(point + normal * half), tuple(point - normal * half)])
                others = [(o, footprints[o.id]) for o in walls if o is not wall and o.id in footprints]
                covered = sum(
                    cap.intersection(grown[o.id]).length for o, _ in others
                )
                if covered >= 0.5 * cap.length:
                    continue  # the end face already meets another body
                ray = LineString([tuple(point), tuple(point + outward * reach)])
                best: tuple[float, _Wall] | None = None
                for other, footprint in others:
                    hit = ray.intersection(footprint)
                    if hit.is_empty:
                        continue
                    coords = [c for g in getattr(hit, "geoms", [hit]) for c in g.coords]
                    distance = min(float(np.dot(np.asarray(c[:2]) - point, outward)) for c in coords)
                    if _angle_between(wall.direction, other.direction) < min_angle and distance > inline:
                        continue  # an in-line gap wider than a crack: a doorway the plan left open
                    if best is None or distance < best[0]:
                        best = (distance, other)
                if best is None or best[0] <= 2e-3 or best[0] >= reach:
                    continue
                distance, other = best
                tip = point + outward * distance
                band = LineString([tuple(point), tuple(tip)]).buffer(half, cap_style=2)
                # an opening reaching more than 3 cm into the gap sits in it: a doorway, not a crack (a door ending at the
                # wall end only touches the gap)
                if any(span.intersection(band).area > 0.03 * wall.thickness for span in spans):
                    continue
                if end == "start":
                    lo, hi = -distance, wall.length
                else:
                    lo, hi = 0.0, wall.length + distance
                if _extension_blocked(wall, lo, hi, walls, {id(other)}):
                    continue
                gap = (lo, 0.0) if end == "start" else (hi - distance, hi)
                if _thin_piece_between(wall, *gap, walls, {id(other)}) is not None:
                    continue  # closed already, by a thinner piece
                wall.set_interval(lo, hi)
                if wall.id in footprints:  # the end facing this one must see that the gap is closed, else both cross it
                    footprints[wall.id] = footprints[wall.id].union(band)
                    grown[wall.id] = footprints[wall.id].buffer(2e-3, join_style=2)
                extended.append(
                    {"wall": wall.id, "end": end, "to": other.id, "gap_m": round(distance, 3)}
                )
                report.warnings.append(
                    f"wall {wall.id}: {end} extended {distance:.3f} m to meet wall {other.id}"
                )
                changed = True
        if not changed:
            break
    return extended


def _raise_to_ceiling(
    walls: list[_Wall], plan: BuildingPlan, storey_height: float, cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    """Walls almost as high as the ceiling beside them run up to it.

    A wall head measured below the ceiling (points end under an occluded or unscanned head) leaves a slot between the
    wall and the ceiling.  A wall of at least ``min_share`` of the highest ceiling of the rooms beside it (else the storey
    height) is raised to that ceiling; lower walls are deliberately low walls (parapets, counter walls) and stay.
    """
    fcfg = cfg["walls"].get("full_height") or {}
    share = float(fcfg.get("min_share", 0.75))
    upm = plan.units_per_metre or 1.0
    floor = float(plan.floor_z) / upm
    rooms: list[tuple[Polygon, float]] = []
    for room in plan.rooms:
        if getattr(room, "ceiling_plane", None) or getattr(room, "ceiling_planes", None) or any(step.get("plane") for step in getattr(room, "ceiling_steps", None) or []):
            continue  # a sloped ceiling has no single height over a wall: such walls keep theirs
        polygons = _room_polygons_m(plan, [room])
        ceiling = room.ceiling_z if room.ceiling_z is not None else plan.ceiling_z
        if ceiling is None:
            continue
        height = float(ceiling) / upm - floor
        rooms.extend((polygon, height) for polygon in polygons)
    raised: list[dict[str, Any]] = []
    for wall in walls:
        if not wall.height or wall.height_source == NEXT_STOREY:
            continue
        band = LineString([tuple(wall.p0), tuple(wall.p1)]).buffer(wall.thickness / 2.0 + 0.2, cap_style=2)
        # a room beside the wall runs along it (a room touching only a wall end does not count)
        along = 0.3 * wall.length * 0.2
        beside = [height for polygon, height in rooms if polygon.intersection(band).area >= along]
        target = max(beside) if beside else storey_height
        if target <= 0 or not (share * target <= wall.height < target - 0.005):
            continue
        raised.append(
            {"wall": wall.id, "from_m": round(float(wall.height), 3), "to_m": round(float(target), 3)}
        )
        wall.height = float(target)
        wall.height_source = "full_height"
    return raised


def _clip_at_junctions(
    opening: PlanOpening,
    wall: _Wall,
    position: float,
    width: float,
    walls: list[_Wall],
    cfg: dict[str, Any],
    report: SceneBuildReport,
) -> tuple[float, float]:
    """Shrink an opening whose span contains the end of a wall abutting its host (a T-junction inside the void).

    Such a wall would stand free in the doorway and leave an open strip beside it.  The opening keeps the larger side of
    the junction (up to the abutting wall's face); the smaller side becomes wall again.  Nothing changes when the larger
    side is narrower than the minimum opening width, or when an edit set the width or the place (reported instead).
    """
    if opening.kind not in ("door", "passage"):
        return position, width  # a partition may meet a window at a mullion
    min_angle = float(cfg["walls"]["join"]["min_angle_deg"])
    lo, hi = position - width / 2.0, position + width / 2.0
    for other in walls:
        if other is wall or other.length < 1e-6:
            continue
        angle = _angle_between(wall.direction, other.direction)
        if angle < min_angle:
            continue
        half = other.thickness / 2.0 / max(math.sin(math.radians(angle)), 0.3)
        for end in (other.p0, other.p1):
            if abs(wall.offset(end)) > (wall.thickness + other.thickness) / 2.0 + 0.02:
                continue
            s = wall.along(end)
            if not (lo + 0.02 < s - half and s + half < hi - 0.02):
                continue
            if {"width_m", "center"} & set(opening.edited_sizes):  # set on purpose by an edit: built like that, and said
                report.closure.setdefault("openings_kept", []).append({"opening": opening.id, "wall": other.id, "width_m": round(hi - lo, 3)})
                report.warnings.append(
                    f"opening {opening.id}: wall {other.id} ends inside it, the size set by the edit ({hi - lo:.2f} m) is kept"
                )
                continue
            left, right = s - half - lo, hi - (s + half)
            new_lo, new_hi = (lo, s - half) if left >= right else (s + half, hi)
            minimum = float(cfg["openings"]["min_width_m"])
            if opening.kind in ("door", "passage"):
                minimum = max(minimum, 0.5)
            if new_hi - new_lo < minimum:
                continue
            report.closure.setdefault("openings_clipped", []).append(
                {
                    "opening": opening.id,
                    "wall": other.id,
                    "from_m": round(hi - lo, 3),
                    "to_m": round(new_hi - new_lo, 3),
                }
            )
            report.warnings.append(
                f"opening {opening.id}: wall {other.id} ends inside it, narrowed {hi - lo:.2f} -> {new_hi - new_lo:.2f} m"
            )
            lo, hi = new_lo, new_hi
    return (lo + hi) / 2.0, hi - lo


def _standard_door(
    opening: PlanOpening,
    wall: _Wall,
    centre_m: np.ndarray,
    width: float,
    rooms: list[Polygon],
    dcfg: dict[str, Any],
    report: SceneBuildReport,
) -> tuple[float, float | None, bool]:
    """Standard size of a door: ``(opening width, head or None, double door)``.

    ``widths_m`` / ``double_widths_m`` are nominal door sizes (the door leaf / Normtuer size).  The measured width is the
    clear opening in the wall (reveal to reveal), which is the nominal size plus a frame of ``frame_allowance_m`` on
    each side: the measured opening takes the nominal size whose opening (nominal + 2 x frame allowance) is nearest,
    within ``width_tolerance_m``, and the modelled opening is that nominal opening.  A measured head takes the nearest
    standard height within ``height_tolerance_m``.  A head that was not measured (default) becomes ``entrance_height_m``
    for an entrance door (a room on one side only) and ``default_height_m`` otherwise.  A measurement farther than the
    tolerance from every standard is kept and flagged.

    With ``keep_measured`` a measured width and head stay as they are; the nominal size is only reported.
    """
    singles = [float(v) for v in dcfg.get("widths_m") or []]
    doubles = [float(v) for v in dcfg.get("double_widths_m") or []]
    w_tol = float(dcfg.get("width_tolerance_m", 0.07))
    h_tol = float(dcfg.get("height_tolerance_m", 0.10))
    frame = max(0.0, float(dcfg.get("frame_allowance_m", 0.0)))
    # rounded to 0.1 mm: a width exactly halfway between two nominal openings goes to the larger door, not to float noise
    nominal = _nearest_standard(round(width - 2.0 * frame, 4), singles + doubles, w_tol)
    target_w = None if nominal is None else round(nominal + 2.0 * frame, 6)
    double = nominal is not None and nominal in doubles and nominal not in singles
    keep_measured = bool(dcfg.get("keep_measured", False))
    if keep_measured:  # the standard only names the door
        target_w = width
    if "width_m" in opening.edited_sizes:  # set on purpose by an edit
        nominal = nominal if target_w is not None and abs(target_w - width) < 1e-6 else None
        target_w = width
    # entrance door: a room on one side of the door only (probed beside the door on the host's axis)
    entrance = False
    if rooms:
        direction = wall.direction
        normal = np.array([-direction[1], direction[0]])
        centre = wall.p0 + direction * wall.along(centre_m)
        reach = wall.thickness / 2.0 + float(dcfg.get("room_probe_m", 0.30))
        sides = [
            any(room.contains(Point(*(centre + normal * sign * reach))) for room in rooms)
            for sign in (1.0, -1.0)
        ]
        entrance = sides[0] != sides[1]
    measured_head = float(opening.head_m)
    head_measured = str(opening.height_source or "default") != "default"
    if "head_m" in opening.edited_sizes:
        target_h = measured_head
    elif head_measured and keep_measured:
        target_h = measured_head
    elif head_measured:
        target_h = _nearest_standard(measured_head, [float(v) for v in dcfg.get("heights_m") or []], h_tol)
    else:
        target_h = float(dcfg.get("entrance_height_m" if entrance else "default_height_m", 2.0))
    entry = {
        "opening": opening.id,
        "host": wall.id,
        "entrance": entrance,
        "measured_width_m": round(width, 3),
        "standard_width_m": nominal,
        "opening_width_m": round(width if target_w is None else target_w, 3),
        "leaf_width_m": round((width if target_w is None else target_w) - 2.0 * frame, 3),
        "frame_allowance_m": frame,
        "measured_head_m": round(measured_head, 3),
        "head_measured": head_measured,
        "standard_head_m": target_h,
        "double": double,
    }
    flags = []
    if target_w is None:
        flags.append(f"width {width:.2f} m: no standard opening within {w_tol:.2f} m")
    if target_h is None:
        flags.append(f"head {measured_head:.2f} m: no standard within {h_tol:.2f} m")
    if flags:
        entry["flag"] = "; ".join(flags)
        report.warnings.append(f"opening {opening.id}: " + "; ".join(flags) + ", measurement kept")
    report.door_sizes.append(entry)
    return (width if target_w is None else target_w), target_h, double


def _standard_window(
    opening: PlanOpening,
    wall: _Wall,
    rooms: list[Polygon],
    wcfg: dict[str, Any],
    report: list[dict[str, Any]],
) -> tuple[float, float | None, float | None]:
    """Standard size of a window: ``(opening width, sill or None, head or None)``.

    ``widths_m`` / ``heights_m`` are nominal window sizes (frame to frame); the measured opening is the clear opening in the
    wall and lies ``frame_allowance_m`` beyond the nominal size on each side.  The measured width takes the nominal size
    whose opening (nominal + 2 x frame allowance) is nearest, within ``width_tolerance_m``.  The measured opening height
    (head - sill) likewise takes the nearest ``heights_m`` within ``height_tolerance_m``, and the measured sill takes the
    nearest ``sill_heights_m`` within ``sill_tolerance_m``.  A measurement farther than its tolerance from every standard is
    kept and flagged in ``report`` (one entry per window, never raised).  Feeding an already-snapped opening back through
    this function yields the same values.
    """
    del rooms  # windows do not need the room sides (no entrance rule): kept for the door-like signature
    widths = [float(v) for v in wcfg.get("widths_m") or []]
    heights = [float(v) for v in wcfg.get("heights_m") or []]
    sills = [float(v) for v in wcfg.get("sill_heights_m") or []]
    w_tol = float(wcfg.get("width_tolerance_m", 0.07))
    h_tol = float(wcfg.get("height_tolerance_m", 0.10))
    sill_tol = float(wcfg.get("sill_tolerance_m", 0.10))
    frame = max(0.0, float(wcfg.get("frame_allowance_m", 0.0)))

    measured_width = float(opening.width_m)
    # rounded to 0.1 mm, as for doors: a width exactly halfway between two nominal openings goes to the larger one
    edited = opening.edited_sizes  # set on purpose by an edit: kept as they are
    nominal_w = None if "width_m" in edited else _nearest_standard(round(measured_width - 2.0 * frame, 4), widths, w_tol)
    target_w = measured_width if nominal_w is None else round(nominal_w + 2.0 * frame, 6)

    sill0 = max(0.0, float(opening.sill_m))
    measured_height = float(opening.head_m) - sill0
    nominal_h = _nearest_standard(round(measured_height - 2.0 * frame, 4), heights, h_tol)
    target_h = measured_height if nominal_h is None else round(nominal_h + 2.0 * frame, 6)

    sill_standard = None if "sill_m" in edited else _nearest_standard(sill0, sills, sill_tol)
    sill_target = sill0 if sill_standard is None else sill_standard
    sill_moved = abs(sill_target - sill0) > 1e-9

    head_target: float | None
    if "head_m" in edited:
        nominal_h, target_h, head_target = None, float(opening.head_m) - sill_target, float(opening.head_m)
    elif nominal_h is not None or sill_moved:
        head_target = sill_target + target_h
    else:
        head_target = None  # keep the measured head (sill and height unchanged)

    entry = {
        "opening": opening.id,
        "host": wall.id,
        "measured_width_m": round(measured_width, 3),
        "standard_width_m": nominal_w,
        "opening_width_m": round(target_w, 3),
        "frame_allowance_m": frame,
        "measured_height_m": round(measured_height, 3),
        "standard_height_m": nominal_h,
        "opening_height_m": round(target_h, 3),
        "measured_sill_m": round(sill0, 3),
        "standard_sill_m": sill_standard,
        "sill_height_m": round(sill_target, 3),
        "head_m": round(float(opening.head_m) if head_target is None else head_target, 3),
    }
    flags = []
    if nominal_w is None and "width_m" not in edited:
        flags.append(f"width {measured_width:.2f} m: no standard opening within {w_tol:.2f} m")
    if nominal_h is None and "head_m" not in edited:
        flags.append(f"height {measured_height:.2f} m: no standard within {h_tol:.2f} m")
    if sill_standard is None and "sill_m" not in edited:
        flags.append(f"sill {sill0:.2f} m: no standard within {sill_tol:.2f} m")
    if flags:
        entry["flag"] = "; ".join(flags)
    report.append(entry)
    return target_w, sill_target, head_target


def door_hand(
    hinge_side: str | None, swing_side: int | None
) -> tuple[DoorOperation, Side]:
    """IFC4 single-swing operation and hinge side of a door from its measured hinge and swing.

    ``hinge_side`` is ``left`` when the hinge is at the ``-axis`` end of the opening and ``swing_side`` is +1 when the leaf
    swings to the ``+normal`` side (plan model).  IFC4 names the hand as seen from the side the door opens towards: that
    observer faces the wall, his left is the ``swing_side * axis`` direction, so the hinge (``left`` = the ``-axis`` end) is
    on his left exactly when ``hinge_side == "left"`` and ``swing_side == -1``, or ``hinge_side == "right"`` and
    ``swing_side == +1``.  Without a measured swing the hinge side is taken as given (its observer is unknown); without a
    hinge the default is a right-hinged door.
    """
    if hinge_side in ("left", "right") and swing_side in (1, -1):
        hinge_on_left = (hinge_side == "left") == (swing_side < 0)
    else:
        hinge_on_left = hinge_side == "left"
    return (
        (DoorOperation.SINGLE_SWING_LEFT, Side.LEFT)
        if hinge_on_left
        else (DoorOperation.SINGLE_SWING_RIGHT, Side.RIGHT)
    )


# --------------------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------------------


def build_scene(
    plan: BuildingPlan,
    instances: dict[int, dict[str, Any]] | None = None,
    config: dict[str, Any] | None = None,
    arriving_stairs: list[dict[str, Any]] | None = None,
) -> Scene:
    """Build the IFC scene of one level.  The build report is in ``scene.derived["samcloud_build"]``.

    ``arriving_stairs`` are the plan stairs of the level below that end at this floor (same plan frame,
    :func:`samcloud.bim.building_export.stairs_arriving_at`): the floor slab stays open over them too.

    ``instances`` optionally maps an instance id to extra data (``confidence``, ``label``) that fills
    gaps of the plan's furniture items.  ``config`` overrides entries of :func:`load_scene_config`.
    """
    cfg = load_scene_config(config)
    mapping = load_furniture_mapping()
    report = SceneBuildReport()
    wall_caps: dict[str, float] = {}  # walls cut to the ceiling underside (_cap_walls_in_the_ceiling_layer): wall height
    upm = plan.units_per_metre or 1.0

    # --- storey -------------------------------------------------------------------
    elevation = float(plan.floor_z) / upm
    if plan.ceiling_z is not None and plan.ceiling_z > plan.floor_z:
        height = (float(plan.ceiling_z) - float(plan.floor_z)) / upm
    else:
        height = float(cfg["storey"]["fallback_height_m"])
        report.warnings.append(f"storey height unknown, {height} m used")
    scene = Scene(
        settings=ProjectSettings(
            data_source=DataSource.PHOTOGRAMMETRY,
            indoor_detail=IndoorDetail.STRUCTURE_AND_FURNITURE,
            ceiling_ifc_class=CeilingIfcClass.COVERING,
        )
    )
    site = Site(id=_uid(plan, "site", "0"), name=plan.project_name)
    building = Building(
        id=_uid(plan, "building", "0"), name=plan.project_name, site_id=site.id
    )
    storey = Storey(
        id=_uid(plan, "storey", plan.level_id),
        name=plan.level_name or plan.level_id,
        elevation=elevation,
        height=height,
        building_id=building.id,
    )
    scene.sites[site.id] = site
    scene.buildings[building.id] = building
    scene.storeys[storey.id] = storey

    # --- walls --------------------------------------------------------------------
    walls = _plan_walls(plan, cfg, report)
    report.walls_in = len(walls)
    walls, merged_into = _dedup(
        walls,
        cfg,
        report,
        frozenset(o.host_wall_id for o in plan.openings if o.host_wall_id),
        plan.openings,
        upm,
    )
    walls = _trim_overlaps(walls, cfg, report)
    walls = _split_crossings(walls, cfg, report)
    merged_into = {k: v for k, v in merged_into.items()}
    hosted = _resolve_openings(plan, walls, merged_into, cfg, report)
    walls = _bridge_exterior_t_gaps(walls, plan.openings, upm, cfg, report, merged_into, 0.25 if plan.from_scan else math.inf)
    live_walls = {wall.id: wall for wall in walls}
    for key, (wall, opening) in list(hosted.items()):
        target = wall.id
        while target in merged_into:
            target = merged_into[target]
        hosted[key] = (live_walls.get(target, wall), opening)
    walls = _trim_overlaps(walls, cfg, report, {id(w) for w, _ in hosted.values()})
    ccfg = cfg["walls"].get("closure") or {}
    if ccfg.get("enabled", False):
        # a closed shell: slits between parallel layers closed, wall ends that stop short of the next wall extended to it
        report.closure["slits_closed"] = _close_slits(
            walls, float(ccfg.get("slit_m", 0.06)), float(cfg["walls"]["dedup"]["max_angle_deg"]), report
        )
        report.closure["ends_extended"] = _extend_free_ends(walls, plan, cfg, report)
    if (cfg["walls"].get("full_height") or {}).get("enabled", False):
        report.closure["raised_to_ceiling"] = _raise_to_ceiling(walls, plan, height, cfg)
    joins = _build_joins(walls, cfg)
    scanned = plan.from_scan  # photo plans keep their marks
    assumed = ASSUMED_THICKNESS | (BESIDE_DOORS if scanned else frozenset())

    wall_ids: dict[str, str] = {}
    for wall in sorted(walls, key=lambda w: w.id):
        wall_id = _uid(plan, "wall", wall.id)
        wall_ids[wall.id] = wall_id
        if wall.height_source == NEXT_STOREY:
            wall_caps[wall_id] = float(wall.height or height)
        function = (
            WallFunction.EXTERIOR if wall.kind == "exterior" else WallFunction.INTERIOR
        )
        notes = []
        if len(wall.members) > 1:
            notes.append("merged plan pieces: " + ", ".join(wall.members))
        if wall.single_line:
            notes.append("single line piece: default thickness")
        scene.add(
            WallElement(
                id=wall_id,
                name=wall.id,
                tag=wall.id,
                storey_id=storey.id,
                building_id=building.id,
                params=WallParams(
                    start=(float(wall.p0[0]), float(wall.p0[1])),
                    end=(float(wall.p1[0]), float(wall.p1[1])),
                    thickness=float(wall.thickness),
                    height=float(wall.height or height),
                    function=function,
                ),
                param_origin={
                    "start": ParamOrigin.FITTED,
                    "end": ParamOrigin.FITTED,
                    "thickness": ParamOrigin.ASSUMED
                    if wall.single_line or wall.evidence in assumed
                    else ParamOrigin.MEASURED,
                    "height": ParamOrigin.MEASURED
                    if wall.height and wall.height_source in _MEASURED_WALL_HEIGHTS
                    else ParamOrigin.ASSUMED,
                },
                notes=notes,
            )
        )
    report.walls_out = len(walls)
    for kind, a_id, end_a, b_id, end_b in joins:
        scene.add(
            WallJoinElement(
                id=_uid(plan, "join", f"{a_id}/{end_a}/{b_id}/{end_b}"),
                name=f"{a_id}-{b_id}",
                storey_id=storey.id,
                params=WallJoinParams(
                    wall_a=wall_ids[a_id],
                    wall_b=wall_ids[b_id],
                    join_type=JoinType(kind),
                    end_a=JoinEnd(end_a),
                    end_b=JoinEnd(end_b),
                ),
            )
        )
        if kind == "L":
            report.joins_l += 1
        else:
            report.joins_t += 1

    unjoined: set[str] = set()
    square: set[str] = set()
    for _attempt in range(6):
        wall_elements = [
            e for e in scene.elements.values() if isinstance(e, WallElement)
        ]
        join_elements = [
            e for e in scene.elements.values() if isinstance(e, WallJoinElement)
        ]
        geometries, _ = compute_wall_geometries(
            wall_elements, join_elements, {storey.id: elevation}
        )
        # stubs that vanish in their join cuts cannot be exported: drop them (with their joins) and rebuild
        degenerate = {
            key
            for key, g in geometries.items()
            if any("no positive extent" in issue for issue in g.issues)
        }
        # join cuts that cross each other inside a short (oblique) wall leave a bow-tie footprint: rebuild that wall with square
        # ends where it only meets the side of another wall (its corners stay closed), then without any of its joins; still
        # invalid without joins -> dropped like a degenerate stub
        crossed = {
            key
            for key, g in geometries.items()
            if key not in degenerate and not _outline_is_valid(g.footprint)
        }
        retry = crossed - unjoined
        degenerate |= crossed & unjoined
        if not degenerate and not retry:
            break
        for key in sorted(retry):
            own = [
                k
                for k, e in scene.elements.items()
                if isinstance(e, WallJoinElement)
                and key in (e.params.wall_a, e.params.wall_b)
            ]
            ends = [
                k
                for k in own
                if scene.elements[k].params.join_type == JoinType.T
                and scene.elements[k].params.wall_a == key
            ]
            first = key not in square and 0 < len(ends) < len(own)
            square.add(key)
            report.warnings.append(
                f"wall {scene.elements[key].name}: join cuts cross each other, "
                + ("square end at the wall it meets" if first else "joins dropped")
            )
            for join_key in ends if first else own:
                if scene.elements[join_key].params.join_type == JoinType.L:
                    report.joins_l -= 1
                else:
                    report.joins_t -= 1
                del scene.elements[join_key]
            if not first:
                unjoined.add(key)
        if not degenerate:
            continue
        for key in sorted(degenerate):
            report.warnings.append(
                f"wall {scene.elements[key].name}: shorter than its join cuts, dropped"
            )
            del scene.elements[key]
            report.walls_out -= 1
        for key in [
            k
            for k, e in scene.elements.items()
            if isinstance(e, WallJoinElement)
            and (e.params.wall_a in degenerate or e.params.wall_b in degenerate)
        ]:
            del scene.elements[key]
    wall_ids = {name: key for name, key in wall_ids.items() if key in scene.elements}
    geometries = {key: g for key, g in geometries.items() if key in scene.elements}
    footprints: dict[str, BaseGeometry] = {}
    for key, g in geometries.items():
        for issue in g.issues:
            report.warnings.append(f"wall {scene.elements[key].name}: {issue}")
        footprint = _valid_footprint(g.footprint)
        if footprint is None:
            report.warnings.append(
                f"wall {scene.elements[key].name}: footprint not polygonal, left out of the wall union"
            )
            continue
        if not isinstance(footprint, Polygon) or not Polygon(g.footprint).is_valid:
            report.warnings.append(
                f"wall {scene.elements[key].name}: invalid footprint repaired for the wall union"
            )
        footprints[key] = footprint
    wall_union = _safe_union(list(footprints.values()))

    # wall overlap QA (after joins)
    limit = cfg["qa"]["max_wall_overlap_share"]
    names = {key: scene.elements[key].name for key in footprints}
    keys = sorted(footprints)
    for i, ka in enumerate(keys):
        for kb in keys[i + 1 :]:
            fa, fb = footprints[ka], footprints[kb]
            if not fa.intersects(fb):
                continue
            area = fa.intersection(fb).area
            share = area / max(min(fa.area, fb.area), 1e-12)
            if share > limit:
                report.wall_overlaps.append(
                    {
                        "a": names[ka],
                        "b": names[kb],
                        "area_m2": round(area, 5),
                        "share_of_smaller": round(share, 4),
                    }
                )

    # --- openings -----------------------------------------------------------------
    reveals: dict[
        str, Polygon
    ] = {}  # door / passage: the stretch of its host between both faces
    lintels: list[Polygon] = []  # ... those with wall above them up to the top
    door_cfg = cfg["openings"].get("standard_doors") or {}
    door_rooms = _room_polygons_m(plan) if door_cfg.get("enabled", False) else []
    # standard doors: the frame allowance is the IFC door's lining, so its leaf is the nominal door size
    frame_allowance = float(door_cfg.get("frame_allowance_m", 0.0)) if door_cfg.get("enabled", False) else 0.0
    door_lining = frame_allowance if frame_allowance > 0.0 else None
    # standard windows: like doors, the wall opening equals the snapped window (nominal + 2 x frame allowance per side)
    window_cfg = cfg["openings"].get("standard_windows") or {}
    window_sizes: list[dict[str, Any]] = []
    for opening_id in sorted(hosted):
        wall, opening = hosted[opening_id]
        centre = np.asarray(opening.center, dtype=float) / upm
        wall_height = float(wall.height or height)
        position = wall.along(centre)
        width = float(opening.width_m)
        standard_head: float | None = None
        standard_sill: float | None = None
        double_door = False
        nominal_width: float | None = None
        if opening.kind == "door" and door_cfg.get("enabled", False):
            width, standard_head, double_door = _standard_door(
                opening, wall, centre, width, door_rooms, door_cfg, report
            )
            nominal_width = report.door_sizes[-1].get("standard_width_m")
        if opening.kind == "window" and window_cfg.get("enabled", False):
            width, standard_sill, standard_head = _standard_window(
                opening, wall, [], window_cfg, window_sizes
            )
        if wall.id not in wall_ids:
            report.openings_skipped += 1
            report.skipped_openings.append(
                {
                    "id": opening.id,
                    "kind": opening.kind,
                    "reason": f"host wall {wall.id} vanished in its join cuts",
                }
            )
            report.warnings.append(
                f"opening {opening.id}: host wall {wall.id} vanished in its join cuts, skipped"
            )
            continue
        trimmed = geometries.get(wall_ids[wall.id])
        if trimmed is not None:
            position, width = _clear_join_cut(
                opening, position, width, trimmed, cfg, report
            )
        if ccfg.get("enabled", False) and ccfg.get("clip_openings_at_junctions", True):
            position, width = _clip_at_junctions(
                opening, wall, position, width, walls, cfg, report
            )
        if opening.kind == "window":
            sill = max(0.0, float(opening.sill_m)) if standard_sill is None else float(standard_sill)
        else:
            sill = 0.0
        # A passage is open up to the ceiling (measured: no point up to the ceiling): no lintel is built above it.  A door keeps its measured
        # (or default) head; the lintel above it exists where the points showed a head strip / wall above the opening.
        top = (
            wall_height
            if opening.kind == "passage"
            else min(
                float(opening.head_m if standard_head is None else standard_head),
                wall_height,
            )
        )
        op_height = top - sill
        if op_height < 0.1:
            report.warnings.append(
                f"opening {opening.id}: head {opening.head_m} m below sill, skipped"
            )
            report.openings_skipped += 1
            continue
        scene_open_id = _uid(plan, "opening", opening.id)
        host_id = wall_ids[wall.id]
        props: dict[str, PropertyValue] = {
            "PlanOpeningId": PropertyValue(value=opening.id, value_type="text"),
            "HeightSource": PropertyValue(
                value=str(opening.height_source), value_type="text"
            ),
            "Evidence": PropertyValue(value=str(opening.evidence), value_type="text"),
        }
        if opening.kind == "window":
            props["MullionCount"] = PropertyValue(
                value=float(opening.mullion_count), value_type="number"
            )
        if opening.confidence is not None:
            props["MeasuredConfidence"] = PropertyValue(
                value=float(opening.confidence), value_type="number"
            )
        if opening.kind in ("door", "window"):
            props["Glazed"] = PropertyValue(
                value=bool(opening.glazed), value_type="boolean"
            )
        label = {"door": "Door", "window": "Window"}.get(opening.kind, "Passage")
        scene.add(
            OpeningElement(
                id=scene_open_id,
                name=f"{label} opening {opening.id}",
                tag=opening.id,
                storey_id=storey.id,
                building_id=building.id,
                params=OpeningParams(
                    host_wall_id=host_id,
                    position_along_axis=max(position, width / 2.0),
                    width=width,
                    height=float(op_height),
                    sill_height=float(sill),
                ),
                param_origin=_opening_origins(opening),
            )
        )
        if opening.kind == "door":
            operation, side = door_hand(opening.hinge_side, opening.swing_side)
            if double_door:
                operation = DoorOperation.DOUBLE_SWING
            door_props = dict(props)
            if opening.hinge_side:
                door_props["HingeSide"] = PropertyValue(
                    value=str(opening.hinge_side), value_type="text"
                )
            if opening.swing_side in (1, -1):
                door_props["SwingNormalSide"] = PropertyValue(
                    value="+normal" if opening.swing_side > 0 else "-normal",
                    value_type="text",
                )
            if nominal_width is not None:
                door_props["NominalWidth"] = PropertyValue(
                    value=float(nominal_width), value_type="number"
                )
            if opening.leaf_angle_deg is not None:
                door_props["LeafOpeningAngleDeg"] = PropertyValue(
                    value=float(opening.leaf_angle_deg), value_type="number"
                )
            scene.add(
                DoorElement(
                    id=_uid(plan, "door", opening.id),
                    name=f"Door {opening.id}",
                    tag=opening.id,
                    storey_id=storey.id,
                    building_id=building.id,
                    params=DoorParams(
                        opening_id=scene_open_id,
                        operation=operation,
                        swing_side=side,
                        glazed=bool(opening.glazed),
                        lining_thickness=door_lining,
                    ),
                    param_origin={
                        "operation": ParamOrigin.MEASURED
                        if opening.hinge_side
                        else ParamOrigin.ASSUMED,
                        "swing_side": ParamOrigin.MEASURED
                        if opening.swing_side
                        else ParamOrigin.ASSUMED,
                    },
                    properties=door_props,
                )
            )
        elif opening.kind == "window":
            scene.add(
                WindowElement(
                    id=_uid(plan, "window", opening.id),
                    name=f"Window {opening.id}",
                    tag=opening.id,
                    storey_id=storey.id,
                    building_id=building.id,
                    params=WindowParams(
                        opening_id=scene_open_id,
                        mullion_positions=_mullion_positions(opening, wall, width),
                    ),
                    param_origin={"operation": ParamOrigin.ASSUMED},
                    properties=props,
                )
            )
        report.openings_hosted += 1
        if opening.kind in ("door", "passage") and trimmed is not None:
            placed = max(position, width / 2.0)
            first, last = placed - width / 2.0, placed + width / 2.0
            right, left = (
                trimmed.offset_right - 1e-6,
                trimmed.offset_left + 1e-6,
            )  # (1 micrometre: no hairlines along the faces)
            reveals[opening.id] = Polygon(
                [
                    trimmed.point(first, right),
                    trimmed.point(last, right),
                    trimmed.point(last, left),
                    trimmed.point(first, left),
                ]
            )
            if top < wall_height - 1e-3:
                lintels.append(reveals[opening.id])

    # --- spaces + ceilings --------------------------------------------------------
    room_polygons: list[
        tuple[str, Polygon, Polygon]
    ] = []  # (space id, clipped, original)
    # A doorway is no wall at floor level: the plan rooms include their half of each door reveal, so the spaces are clipped by
    # the walls with the door / passage voids taken out (each room ends at the door line; a room reached across a doorway stays one polygon).
    doorways = []
    for opening in plan.openings:
        if opening.kind not in ("door", "passage"):
            continue
        if opening.id in reveals:
            doorways.append(reveals[opening.id])
            continue
        axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
        normal = np.array([-axis[1], axis[0]])
        centre = np.asarray(opening.center, dtype=float) / upm
        half_w, half_t = (
            float(opening.width_m) / 2.0,
            max(float(opening.wall_thickness_m), 0.05) / 2.0,
        )
        doorways.append(
            Polygon(
                [
                    tuple(centre + axis * a + normal * b)
                    for a, b in (
                        (-half_w, -half_t),
                        (half_w, -half_t),
                        (half_w, half_t),
                        (-half_w, half_t),
                    )
                ]
            )
        )
    room_wall_union = (
        wall_union.difference(unary_union(doorways))
        if doorways and not wall_union.is_empty
        else wall_union
    )
    lintel_union = unary_union(lintels) if lintels else Polygon()
    # walls that reach the ceiling (a half-height wall or a pillar hole keeps the ceiling above it)
    reach_top = height - float(cfg["ceiling"]["thickness_m"])
    tall_walls = _safe_union(
        [footprints[key] for key in footprints if geometries[key].height >= reach_top]
    )
    cover_walls = bool(cfg["ceiling"].get("cover_walls", False))
    pending_ceilings: list[tuple[Any, str, str, Polygon]] = []
    ceiling_pieces: list[tuple[Polygon, tuple[float, float, float]]] = []
    guard_cfg = cfg.get("guard") or {}
    guard_on = bool(guard_cfg.get("enabled", True))
    bounds_m = plan_bounds(plan, metres=True) if guard_on else None
    for room in sorted(plan.rooms, key=lambda r: r.id):
        exterior = np.asarray(room.polygon["exterior"], dtype=float) / upm
        holes = [
            np.asarray(h, dtype=float) / upm for h in room.polygon.get("holes", [])
        ]
        plan_area_m2 = float(room.area_m2)
        original = (
            _guarded_room_polygon(room, exterior, holes, bounds_m, guard_cfg, report)
            if guard_on
            else _clean_polygon(Polygon(exterior, holes))
        )
        if (
            original is not None
            and guard_on
            and report.outlines_repaired
            and report.outlines_repaired[-1]["room"] == room.id
        ):
            plan_area_m2 = float(
                original.area
            )  # the plan area counted the spike: compare the IFC space with the repaired outline
        if original is None:
            report.warnings.append(
                f"room {room.id} {room.name!r}: empty polygon, skipped"
            )
            report.room_areas.append(
                {
                    "id": room.id,
                    "name": room.name,
                    "plan_m2": plan_area_m2,
                    "ifc_m2": 0.0,
                }
            )
            continue
        clipped_all = (
            _polygons(original.difference(room_wall_union))
            if not room_wall_union.is_empty
            else [original]
        )
        clipped_all = sorted(
            [
                cleaned
                for piece in clipped_all
                if (cleaned := _clean_polygon(piece)) is not None
                and cleaned.area >= 0.05
            ],
            key=lambda p: -p.area,
        )
        if not clipped_all:
            report.warnings.append(
                f"room {room.id} {room.name!r}: nothing left after wall clipping, skipped"
            )
            report.room_areas.append(
                {
                    "id": room.id,
                    "name": room.name,
                    "plan_m2": plan_area_m2,
                    "ifc_m2": 0.0,
                }
            )
            continue
        # The wall footprints can cut a plan room into several pieces: every piece of at least rooms.min_part_m2 becomes a space of its own
        # (same name, tag "R003.1"), so no measured floor is silently dropped; slivers below that are lost (and reported).
        kept_pieces = [clipped_all[0]] + [
            piece for piece in clipped_all[1:] if piece.area >= float((cfg.get("rooms") or {}).get("min_part_m2", 0.5))
        ]
        lost = original.area - sum(p.area for p in kept_pieces)
        if len(clipped_all) > 1:
            report.warnings.append(
                f"room {room.id} {room.name!r}: wall clipping split it into {len(clipped_all)} pieces; {len(kept_pieces)} kept as spaces"
            )
        report.room_areas.append(
            {"id": room.id, "name": room.name, "plan_m2": plan_area_m2, "ifc_m2": 0.0}
        )
        for piece_index, piece in enumerate(kept_pieces):
            clipped = (
                _clean_polygon(piece.simplify(1e-4, preserve_topology=True)) or piece
            )
            piece_key = room.id if piece_index == 0 else f"{room.id}.{piece_index}"
            space_id = _uid(plan, "space", piece_key)
            space = SpaceElement(
                id=space_id,
                name=room.name,
                tag=piece_key,
                storey_id=storey.id,
                building_id=building.id,
                params=SpaceParams(
                    name=room.name,
                    outline=_ring(clipped),
                    holes=_interior_rings(clipped, min_area_m2=_MIN_INTERIOR_AREA_M2),
                ),
                param_origin={
                    "name": ParamOrigin.MEASURED,
                    "outline": ParamOrigin.FITTED,
                },
                properties={
                    "PlanArea": PropertyValue(value=plan_area_m2, value_type="number"),
                    "PlanRoomId": PropertyValue(value=room.id, value_type="text"),
                    **(
                        {
                            "NameEN": PropertyValue(
                                value=str(room.name_en), value_type="text"
                            )
                        }
                        if getattr(room, "name_en", None)
                        else {}
                    ),
                    **space_height_properties(room, upm, elevation),
                },
            )
            scene.add(space)
            room_polygons.append((space_id, clipped, original))
            report.spaces += 1
            report.room_area_plan_m2 += plan_area_m2 if piece_index == 0 else 0.0
            report.room_area_scene_m2 += float(clipped.area)
            report.room_areas[-1]["ifc_m2"] += float(clipped.area)
            if lost > 0.02 * max(original.area, 1e-9):
                report.warnings.append(
                    f"room {room.id} {room.name!r}: {lost:.2f} m2 lost to wall clipping"
                )

            if cover_walls:
                # The ceilings close over the wall tops (see below): the room shell only marks the room's share of the storey ceiling.
                pending_ceilings.append(
                    (
                        room,
                        piece_key,
                        space_id,
                        Polygon(clipped.exterior, clipped.interiors),
                    )
                )
                continue
            # A hole with a full-height wall in it is an island of walls (or a room inside this one): no ceiling of this room there.
            ceiling_shell = Polygon(
                clipped.exterior,
                [
                    hole
                    for hole in clipped.interiors
                    if Polygon(hole).intersection(tall_walls).area > 1e-4
                ],
            )
            # The floor runs through a door reveal, the ceiling ends at the wall above the door.
            shells = [ceiling_shell]
            if ceiling_shell.interiors:
                shells = _without_holes(ceiling_shell)
            if not lintel_union.is_empty and ceiling_shell.intersects(lintel_union):
                # Room outline and lintel share their edges: opened by 0.1 mm, so no hairline spike of either is left in the outline.
                trimmed_shell = (
                    ceiling_shell.difference(lintel_union)
                    .buffer(-1e-4, join_style=2)
                    .buffer(1e-4, join_style=2)
                    .simplify(1e-5, preserve_topology=True)
                )
                shells = [
                    piece
                    for part in _polygons(make_valid(trimmed_shell))
                    for piece in _without_holes(part)
                    if piece.area >= 0.05
                ]
            _add_room_ceilings(
                scene,
                plan,
                storey,
                building,
                room,
                piece_key,
                space_id,
                shells,
                upm,
                elevation + height,
                cfg,
            )
            report.ceilings += 1
            overlap = (
                unary_union(shells).intersection(room_wall_union).area
                if shells and not room_wall_union.is_empty
                else 0.0
            )
            report.ceiling_wall_overlap_max_m2 = max(
                report.ceiling_wall_overlap_max_m2, float(overlap)
            )

    roof_feet: list[Polygon] = []
    if cover_walls and pending_ceilings:
        # One closed ceiling per storey, split per room: every room ceiling reaches over the walls beside it (to the middle of an
        # interior wall, over an exterior wall), so the ceilings meet each other and sit flush on the wall tops (the walls end at the
        # ceiling underside).  The storey footprint is the floor slab outline (rooms + wall bodies, small gaps closed).
        gap = max(
            float(cfg["slab"]["close_gap_m"]),
            float(cfg["ceiling"].get("cover_close_m", 0.15)),
        )
        feet, roof_knees = _roof_feet(pending_ceilings, footprints, upm, elevation)
        roof_feet = feet + [outline for outline, _plane in roof_knees]
        storey_outline = _safe_union(
            [original for _, _, original in room_polygons] + list(footprints.values()) + roof_feet
        )
        storey_outline = storey_outline.buffer(
            gap, join_style=2, mitre_limit=5.0
        ).buffer(-gap, join_style=2, mitre_limit=5.0)
        # pockets enclosed by rooms and walls that belong to no room (a stub corner, the space behind a removed leaf, a room the plan
        # missed) are ceiling too: the ceiling has no holes except over a stair
        voids = _stair_voids(plan, plan.stairs or [])
        storey_outline = unary_union([_void_holes_only(part, voids) for part in _polygons(make_valid(storey_outline))])
        grown = _cover_walls_with_ceilings(
            [shell for *_, shell in pending_ceilings],
            storey_outline,
            float(cfg["ceiling"].get("cover_resolution_m", 0.02)),
        )
        report.walls_under_roof = _end_walls_at_the_roof(scene, pending_ceilings, grown, footprints, upm, elevation, height)
        under_roof = {item["key"] for item in report.walls_under_roof}
        tops = _cap_walls_in_the_ceiling_layer(
            scene, pending_ceilings, grown, {key: footprint for key, footprint in footprints.items() if key not in under_roof}, geometries,
            upm, elevation, height, float(cfg["ceiling"]["thickness_m"]), report, wall_caps
        )
        wall_tops = [(footprints[key], tops[key]) for key in footprints if key in tops]
        ceiling_keys: list[str] = []  # the element of every piece
        for (room, piece_key, space_id, shell), cover in zip(
            pending_ceilings, grown, strict=True
        ):
            # a wall reaching above this room's ceiling (the neighbour's ceiling is higher) is not covered by it: the ceiling ends at its face
            first = room_ceiling_pieces(room, upm, elevation + height, shell)
            # the underside over each wall footprint (a sloped / gable ceiling is lower at its eaves than at its middle)
            piercing = [
                footprint
                for footprint, top in wall_tops
                if footprint.intersects(cover)
                and top
                > _ceiling_underside_over(first, footprint.intersection(cover)) + 0.005
            ]
            if piercing:
                cover = make_valid(
                    unary_union([shell, cover.difference(unary_union(piercing))])
                )
            if scanned:  # no hairline in the outline: the body would touch itself there
                cover = make_valid(cover.buffer(-1e-3, join_style=2).buffer(1e-3, join_style=2))
            shells = [
                piece
                for part in _polygons(make_valid(cover))
                for piece in _without_holes(part)
                if piece.area >= 0.05
            ]
            if not shells:
                continue
            known = set(scene.elements)
            elevations = _add_room_ceilings(
                scene,
                plan,
                storey,
                building,
                room,
                piece_key,
                space_id,
                shells,
                upm,
                elevation + height,
                cfg,
            )
            report.ceilings += 1
            ceiling_keys += [key for key in scene.elements if key not in known]
            ceiling_pieces += [
                (outline, (0.0, 0.0, z) if normal is None else (-normal[0], -normal[1], offset))
                for part in shells
                for outline, z, normal, offset, _measured in room_ceiling_pieces(room, upm, elevation + height, part)
            ]
            # a ceiling may lie over a wall top, never inside a wall: count the plan overlap with walls that reach above its underside
            for piece, bottom in elevations:
                for footprint, top in wall_tops:
                    if top > bottom + 0.005 and piece.intersects(footprint):
                        report.ceiling_wall_overlap_max_m2 = max(
                            report.ceiling_wall_overlap_max_m2,
                            float(piece.intersection(footprint).area),
                        )
        if scanned:  # a photo plan knows its ceilings room by room, not where they meet
            report.ceiling_closures = _close_ceiling_steps(
                scene, plan, storey, building, ceiling_pieces, ceiling_keys, wall_tops, [footprints[key] for key in under_roof if key in scene.elements], float(cfg["ceiling"]["thickness_m"]),
                roof_knees, elevation,
            )

    # --- floor slabs --------------------------------------------------------------
    slab_cfg = cfg["slab"]
    if room_polygons:
        gap = float(slab_cfg["close_gap_m"])
        union = _safe_union(
            [original for _, _, original in room_polygons] + list(footprints.values()) + roof_feet
        )
        union = union.buffer(gap, join_style=2, mitre_limit=5.0).buffer(
            -gap, join_style=2, mitre_limit=5.0
        )
        room_union = unary_union([clipped for _, clipped, _ in room_polygons])
        index = 0
        for component in sorted(
            _polygons(union), key=lambda p: (p.bounds[0], p.bounds[1])
        ):
            if component.area < slab_cfg["min_area_m2"] or not component.intersects(
                room_union
            ):
                continue
            simple = (
                _clean_polygon(
                    component.simplify(
                        float(slab_cfg["simplify_m"]), preserve_topology=True
                    )
                )
                or component
            )
            # the floor has no holes except where a stair comes up through it (gaps between room outlines, unscanned pockets are floor)
            holes = _interior_rings(
                _void_holes_only(simple, _stair_voids(plan, _floor_stairs(plan, arriving_stairs))), min_area_m2=float(slab_cfg["min_hole_area_m2"])
            )
            # pockets over any stair of the level: the building export finds the stair shaft by them, also where this floor is closed
            shaft = _stair_voids(plan, [*(plan.stairs or []), *(arriving_stairs or [])])
            scene.derived.setdefault("samcloud_stair_pockets", []).extend(
                _interior_rings(_void_holes_only(simple, shaft), min_area_m2=float(slab_cfg["min_hole_area_m2"])))
            index += 1
            scene.add(
                SlabElement(
                    id=_uid(plan, "slab", str(index)),
                    name=f"Floor slab {index}",
                    tag=f"S{index:02d}",
                    storey_id=storey.id,
                    building_id=building.id,
                    params=SlabParams(
                        outline=_ring(simple),
                        thickness=float(slab_cfg["thickness_m"]),
                        top_elevation=elevation,
                        openings=holes,
                    ),
                    param_origin={
                        "outline": ParamOrigin.FITTED,
                        "thickness": ParamOrigin.ASSUMED,
                        "top_elevation": ParamOrigin.MEASURED,
                    },
                )
            )
            report.slabs += 1
    else:
        report.warnings.append("no rooms: no floor slab built")

    # --- furniture ----------------------------------------------------------------
    _add_furniture(
        plan,
        scene,
        storey,
        building.id,
        room_polygons,
        mapping,
        cfg,
        report,
        instances or {},
        elevation,
        height,
    )
    if scanned:
        _furniture_ends_at_the_ceiling(scene, ceiling_pieces)
    # --- objects on the ceiling -----------------------------------------------------
    scene.derived["samcloud_ceiling_objects"] = add_ceiling_objects(
        plan,
        scene,
        storey,
        building.id,
        lambda key: _uid(plan, "ceiling-object", key),
        room_polygons,
        mapping,
        report.warnings,
    )
    # --- measured structure: columns, beams, stairs ---------------------------------
    structure_counts = add_structure_elements(
        plan,
        scene,
        storey,
        building.id,
        lambda kind, key: _uid(plan, kind, key),
        elevation,
        height,
        report.warnings,
    )
    scene.derived["samcloud_structure"] = structure_counts
    report.walls_under_stairs = _end_walls_below_stairs(scene, plan, footprints)
    if scanned:
        report.facade_slits_closed = _close_facade_slits(scene, footprints, _room_polygons_m(plan), [Polygon(np.asarray(column["footprint"], dtype=float) / upm) for column in plan.columns if len(column.get("footprint") or []) >= 3], lambda key: _uid(plan, "wall", key))
        report.wall_overlaps = _cut_wall_overlaps(scene, footprints, report.wall_overlaps)

    scene.derived["samcloud_frame"] = {
        "UnitsPerMetre": float(plan.units_per_metre),
        "ScaleFactor": float(plan.frame.get("scale_factor", 1.0)),
        "Origin": plan.frame.get("origin"),
        "Rotation": plan.frame.get("rotation"),
        "LevelId": plan.level_id,
        "LevelName": plan.level_name,
        "ProjectName": plan.project_name,
        "Georeferenced": "no",
    }
    if guard_on and bounds_m is not None:
        # export safety net: nothing may reach far outside the storey (repaired from its outline, else dropped with a warning)
        guard = guard_scene_extents(
            scene, bounds_m, margin_m=float(guard_cfg.get("extent_margin_m", 5.0))
        )
        report.extent_guard = guard
        report.warnings.extend(guard["warnings"])
    try:  # after the extent guard (it may drop walls), before the closure check (it reports what stays open)
        from samcloud.bim.wall_closure import close_vertical_gaps, wall_gaps

        if (cfg["walls"].get("closure") or {}).get("enabled", False):  # the closed shell includes floor and ceiling
            report.wall_gaps_closed = close_vertical_gaps(scene)
            report.wall_gaps_closed = _keep_wall_caps(scene, wall_caps, report.wall_gaps_closed)
        report.wall_gaps = wall_gaps(scene)
    except Exception as error:  # noqa: BLE001 - the closure report never breaks the export
        report.warnings.append(f"wall closure check failed: {type(error).__name__}: {error}")
    scene.derived["samcloud_build"] = asdict(report)
    if window_cfg.get("enabled", False):
        scene.derived["samcloud_build"]["window_sizes"] = window_sizes
    # German and English names of every element (Raumlot_User NameDE / NameEN) for the viewers' language switch
    from samcloud.bim.ifc_names import add_bilingual_names

    add_bilingual_names(scene, plan)
    return scene


def _guarded_room_polygon(
    room: Any,
    exterior: np.ndarray,
    holes: list[np.ndarray],
    bounds_m: Any,
    guard_cfg: dict[str, Any],
    report: SceneBuildReport,
) -> Polygon | None:
    """The room outline (metres) without vertices far outside the plan bounds and without needle spikes, validated.

    A corner computed from two nearly parallel lines (e.g. an edit that moved a wall) can leave a vertex kilometres away; it
    would turn the space, its ceiling and the floor slab into a needle.  A repair is logged in ``report.outlines_repaired``
    and, when it changed the outline noticeably (a far vertex, or the perimeter shrank by a third), as a warning."""
    try:
        raw = Polygon(exterior, holes) if len(exterior) >= 3 else Polygon()
    except (TypeError, ValueError):
        return None
    cleaned, fixes = clean_outline(
        raw,
        bounds_m,
        margin=float(guard_cfg.get("outline_margin_m", 2.0)),
        min_angle_deg=float(guard_cfg.get("spike_min_angle_deg", 2.0)),
    )
    original = _clean_polygon(cleaned) if cleaned is not None else None
    if original is None:
        # nothing usable left after the cleaning (e.g. a room far away from every wall): keep the old repair; the extent guard
        # at the end of the build still catches an element that reaches far outside the storey
        return _clean_polygon(raw) if not raw.is_empty else None
    if fixes:
        report.outlines_repaired.append(
            {
                "room": room.id,
                "name": room.name,
                "fixes": fixes,
                "plan_m2_before": round(float(room.area_m2), 3),
                "plan_m2_after": round(float(original.area), 3),
                "perimeter_before_m": round(float(raw.length), 3),
                "perimeter_after_m": round(float(original.length), 3),
            }
        )
        if any("outside" in fix for fix in fixes) or raw.length > 1.5 * original.length:
            report.warnings.append(
                f"room {room.id} {room.name!r}: outline repaired ({'; '.join(fixes)}), perimeter {raw.length:.1f} -> {original.length:.1f} m"
            )
    return original


def _add_room_ceilings(
    scene: Scene,
    plan: BuildingPlan,
    storey: Storey,
    building: Building,
    room: Any,
    piece_key: str,
    space_id: str,
    shells: list[Polygon],
    upm: float,
    default_elevation: float,
    cfg: dict[str, Any],
) -> list[tuple[Polygon, float]]:
    """Add the ceiling pieces of one room shell list; returns (outline, underside elevation) of every piece added."""
    added: list[tuple[Polygon, float]] = []
    # Measured per-room ceiling (flat, sloped plane, or two planes split at the ridge / valley), else the storey ceiling.
    for ceiling_index, (
        ceiling_piece,
        ceiling_elevation,
        plane_normal,
        plane_offset,
        ceiling_measured,
    ) in enumerate(
        piece_of
        for shell in shells
        for piece_of in room_ceiling_pieces(room, upm, default_elevation, shell)
    ):
        ceiling_key = (
            piece_key if ceiling_index == 0 else f"{piece_key}/c{ceiling_index + 1}"
        )
        scene.add(
            CeilingElement(
                id=_uid(plan, "ceiling", ceiling_key),
                name=(f"Ceiling {room.name}" if room.name else f"Ceiling {room.id}")
                + ("" if ceiling_index == 0 else f" {ceiling_index + 1}"),
                tag=ceiling_key,
                storey_id=storey.id,
                building_id=building.id,
                space_ids=[space_id],
                evidence={"steps": True} if room.ceiling_steps else {},
                params=CeilingParams(
                    outline=_ring(ceiling_piece),
                    elevation=ceiling_elevation,
                    plane_normal=plane_normal,
                    plane_offset=plane_offset,
                    thickness=float(cfg["ceiling"]["thickness_m"]),
                    trim_to_walls=False,
                ),
                param_origin={
                    "outline": ParamOrigin.FITTED,
                    "elevation": ParamOrigin.MEASURED
                    if ceiling_measured
                    else ParamOrigin.ASSUMED,
                    "thickness": ParamOrigin.ASSUMED,
                },
            )
        )
        added.append((ceiling_piece, float(ceiling_elevation)))
    return added


def _ceiling_underside_over(
    pieces: list[tuple[Any, ...]], region: BaseGeometry
) -> float:
    """Lowest ceiling underside over ``region`` of a room's ceiling pieces (``room_ceiling_pieces``): flat pieces at their elevation,
    a plane evaluated at the region's vertices (z = (offset - nx x - ny y) / nz)."""
    points = (
        [
            coordinate
            for part in _polygons(make_valid(region))
            for coordinate in part.exterior.coords
        ]
        if not region.is_empty
        else []
    )
    values: list[float] = []
    for _outline, elevation, normal, offset, _measured in pieces:
        if (
            normal is None
            or offset is None
            or not points
            or abs(float(normal[2])) < 1e-9
        ):
            values.append(float(elevation))
            continue
        nx, ny, nz = (float(value) for value in normal)
        values.extend((float(offset) - nx * x - ny * y) / nz for x, y, *_ in points)
    return min(values) if values else math.inf


def _cap_walls_in_the_ceiling_layer(
    scene: Scene, pending: list[tuple[Any, ...]], grown: list[BaseGeometry], footprints: dict[str, BaseGeometry], geometries: dict[str, Any],
    upm: float, elevation: float, height: float, thickness: float, report: SceneBuildReport, caps: dict[str, float],
) -> dict[str, float]:
    """Wall tops (absolute z) for the ceiling cover; a wall whose top ends inside the ceiling layer above it is cut to the ceiling underside.

    A wall reaching a few centimetres above a room's measured ceiling (the storey height is a little above it) would pierce
    that ceiling: the ceiling would end at its faces and leave a pit over the wall top, open from above (a hole in the
    ceiling).  Such a wall ends at the lowest ceiling underside over it instead; a wall reaching above the ceiling layer
    (a higher neighbouring ceiling, a gable) and a wall with an opening up to its top keep their height.
    """
    from samcloud.bim.structure_scene import room_ceiling_pieces

    tops = {key: elevation + float(geometries[key].height) for key in footprints if key in geometries}
    pieces = [room_ceiling_pieces(room, upm, elevation + height, shell) for room, _key, _space, shell in pending]
    heads: dict[str, float] = {}
    for element in scene.elements.values():
        if isinstance(element, OpeningElement):
            head = float(element.params.sill_height) + float(element.params.height)
            heads[element.params.host_wall_id] = max(heads.get(element.params.host_wall_id, 0.0), head)
    for key, top in list(tops.items()):
        undersides = [_ceiling_underside_over(first, footprints[key].intersection(cover)) for first, cover in zip(pieces, grown) if footprints[key].intersects(cover)]
        if not undersides:
            continue
        lowest = min(undersides)  # intentional: between two ceilings the wall ends under the lower one; the higher stays at most one ceiling thickness above it
        wall = scene.elements[key]
        new_height = lowest - elevation - float(getattr(wall.params, "base_offset", 0.0) or 0.0)
        if not lowest + 0.005 < top <= lowest + thickness or new_height <= heads.get(key, 0.0) + 1e-3:
            continue
        scene.elements[key] = wall.model_copy(update={"params": wall.params.model_copy(update={"height": new_height})})
        tops[key] = lowest
        caps[key] = new_height
        report.walls_capped_to_ceiling += 1
    return tops


ROOF_FOOT_M = 0.35  # a slope this low at the edge of the room goes on to the floor
ROOF_KNEE_M = 1.5  # up to here the edge of the room is a knee (foil, boards, the back of a built-in); higher is an unseen wall
CLOSURE_M = 0.10  # thickness of the vertical closure between two ceilings and of a knee
MIN_CLOSURE_M = 0.15  # a shorter one is a post in the picture and closes nothing


def _roof_feet(pending: list[tuple[Any, ...]], footprints: dict[str, BaseGeometry], upm: float, elevation: float) -> tuple[list[Polygon], list[tuple[Polygon, tuple[float, float, float]]]]:
    """How a room under the roof is closed along the lower edge of a slope where no wall stands: ``(feet, knees)``.  A foot is the
    strip up to the line where the slope meets the floor (the room ends where it was seen, roof and floor go on until they meet),
    a knee the vertical closure (outline, roof plane) where the roof is still higher at the edge of the room."""
    solid = unary_union([footprint.buffer(0.02, join_style=2) for footprint in footprints.values()])
    rooms = unary_union([shell for *_, shell in pending])
    feet, knees = [], []
    for room, _key, _space, shell in pending:
        for step in room.ceiling_steps or []:
            if not step.get("plane"):
                continue
            a, b = float(step["plane"][0]), float(step["plane"][1])
            c = float(step["plane"][2]) / upm - elevation
            slope = math.hypot(a, b)
            down = np.array([-a, -b]) / slope
            cover = Polygon(np.asarray(step["outline"], dtype=float) / upm).buffer(0.01)
            ring = list(Polygon(_ring(shell)).exterior.coords)
            for p, q in zip(ring, ring[1:]):
                edge = np.subtract(q, p)
                size = float(np.hypot(*edge))
                if size < 1e-6 or float(np.array([edge[1], -edge[0]]) @ down) / size < 0.7:
                    continue
                free = LineString([p, q]).intersection(cover).difference(solid)
                for part in getattr(free, "geoms", [free]):
                    if part.geom_type != "LineString" or part.length < 0.3:
                        continue
                    ends = np.asarray(part.coords)[[0, -1]]
                    lift = ends @ np.array([a, b]) + c
                    if lift.min() < 0.03 or lift.max() > ROOF_KNEE_M:
                        continue
                    knee = lift.max() > ROOF_FOOT_M
                    reach = np.full(2, CLOSURE_M) if knee else lift / slope
                    strip = Polygon([*ends, *(ends + down * reach[:, None])[::-1]]).buffer(0).difference(rooms)
                    strips = [item for item in _polygons(strip.difference(solid) if knee else strip) if item.area > 1e-3]
                    if knee:
                        knees += [(item, (a, b, c + elevation)) for item in strips]
                    else:
                        feet += strips
    return feet, knees


def _close_ceiling_steps(
    scene: Scene, plan: BuildingPlan, storey: Storey, building: Building, pieces: list[tuple[Polygon, tuple[float, float, float]]], keys: list[str],
    wall_tops: list[tuple[BaseGeometry, float]], under_roof: list[BaseGeometry], thickness: float,
    knees: list[tuple[Polygon, tuple[float, float, float]]], floor_z: float,
) -> int:
    """Close the storey between ceilings of different height (a lowered part, the end of a higher roof): the edge of the lower ceiling
    (``keys``: the elements of ``pieces``) reaches up to the higher one, except where a wall already stands between them; and the ``knees``
    of the roof (outline, plane of the roof above) down to the floor."""
    from samcloud.bim.core.geometry.roof import closures
    from samcloud.bim.core.model.elements import StairOver

    if not pieces:
        return 0
    x0, y0 = min(p.bounds[0] for p, _ in pieces), min(p.bounds[1] for p, _ in pieces)
    count, upstands = 0, defaultdict(list)
    flat = (0.0, 0.0, floor_z)
    for outline, index, high in [*closures(pieces, CLOSURE_M), *((outline, -1, plane) for outline, plane in knees)]:
        low = flat if index < 0 else pieces[index][1]
        middle = outline.representative_point()
        top = high[0] * middle.x + high[1] * middle.y + high[2]
        closed = [footprint for footprint, wall_top in wall_tops if wall_top >= top - 0.02 and footprint.intersects(outline)]
        closed += [footprint for footprint in under_roof if footprint.intersects(outline)]
        rest = outline.difference(unary_union(closed)) if closed else outline
        for part in _polygons(make_valid(rest)):
            part = _clean_polygon(part.buffer(-1e-3, join_style=2).buffer(1e-3, join_style=2)) or Polygon()
            if part.is_empty or part.area < 0.005 or part.interiors:
                parts = [whole for whole in _without_holes(part) if whole.area >= 0.005] if not part.is_empty else []
            else:
                parts = [part]
            for whole in parts:
                ring = _ring(whole)
                lift = max((high[0] - low[0]) * x + (high[1] - low[1]) * y + high[2] - low[2] for x, y in ring)
                x_side, y_side = whole.bounds[2] - whole.bounds[0], whole.bounds[3] - whole.bounds[1]
                if lift < 0.02 or index >= 0 and max(x_side, y_side) < MIN_CLOSURE_M:
                    continue
                if index >= 0:
                    if whole.buffer(2e-3).intersection(pieces[index][0].exterior).length > 0.05:  # beside a wall it hangs on nothing
                        upstands[keys[index]].append(StairOver(outline=ring, plane=high))
                    continue
                count += 1
                centre = whole.centroid
                scene.add(CeilingElement(
                    id=_uid(plan, "ceiling-closure", f"{round(centre.x - x0, 2)}/{round(centre.y - y0, 2)}/{count}"), name=f"Ceiling step {count}", tag=f"CS{count:02d}",
                    storey_id=storey.id, building_id=building.id, evidence={"steps": True, "closure": True},
                    params=CeilingParams(
                        outline=ring, elevation=low[0] * centre.x + low[1] * centre.y + low[2],
                        thickness=max(lift, thickness), trim_to_walls=False, rises_to=high,
                    ),
                    param_origin={"outline": ParamOrigin.FITTED, "elevation": ParamOrigin.MEASURED, "thickness": ParamOrigin.MEASURED},
                ))
    for key, strips in upstands.items():
        ceiling = scene.elements[key]
        scene.elements[key] = ceiling.model_copy(update={"params": ceiling.params.model_copy(update={"upstands": strips})})
    return count + len(upstands)


FACADE_SLIT_M = 0.40  # narrower than any door, too narrow for a window without a frame in the points
FACADE_GAP_M = 0.70  # between two walls in one line: a pier stood there; a door is wider and planned as one


def _in_one_line(one: BaseGeometry, two: BaseGeometry) -> bool:
    """Two wall bodies that go on in one line."""
    def width(body: BaseGeometry) -> float:
        corners = list(body.minimum_rotated_rectangle.exterior.coords)
        return min(math.dist(corners[0], corners[1]), math.dist(corners[1], corners[2]))

    return width(_safe_union([one, two])) <= max(width(one), width(two)) + 0.10


def _close_facade_slits(scene: Scene, footprints: dict[str, BaseGeometry], rooms: list[Polygon], columns: list[Polygon], uid: Any) -> list[str]:
    """Fill the slits (up to FACADE_SLIT_M, in line FACADE_GAP_M) through which a room opens outdoors between two walls or a wall and a
    column: a tall unit or a pier hid the wall there or its two sides were measured apart.  Slits between rooms stay, a door may be planned there."""
    from samcloud.bim.wall_closure import _polygons as polygons_of

    if not rooms or not footprints:
        return []
    bodies = [*footprints.values(), *(shape.buffer(0) for shape in columns)]
    solid, tree, bridges = _safe_union(bodies), STRtree(bodies), []
    for index, body in enumerate(bodies):
        for other in tree.query(body, predicate="dwithin", distance=FACADE_GAP_M):
            gap = body.distance(bodies[other]) if other > index else 0.0
            if gap > 1e-3 and (gap <= FACADE_SLIT_M or _in_one_line(body, bodies[other])):  # what lies between the two ends
                ends = [one.intersection(two.buffer(gap + 0.03)) for one, two in ((body, bodies[other]), (bodies[other], body))]
                bridges += polygons_of(_safe_overlay(difference, _safe_union(ends).convex_hull, solid))
    if not bridges:
        return []
    closed = _safe_union([solid, *bridges])
    inside = _safe_union([*rooms, closed])
    frame = inside.envelope.buffer(2.0, join_style=2)
    outdoors = max(polygons_of(_safe_overlay(difference, frame, inside.buffer(0.02))), key=lambda part: part.area)  # courts and shafts are none
    floor = _safe_union(list(rooms))  # up to the walls, also where its outline keeps away from them
    floor = _safe_union([floor, *(part for part in polygons_of(_safe_overlay(difference, floor.buffer(0.3), closed)) if _safe_overlay(intersection, part, floor).area > 1e-3)])
    outdoors = _safe_overlay(difference, outdoors, floor)
    added: list[str] = []
    for piece in polygons_of(_safe_union(bridges).buffer(-2e-3).buffer(2e-3)):
        near = piece.buffer(0.05)
        # past the strip the grown floor takes outside where another slit is open, never through a wall
        open_to = [part for part in polygons_of(_safe_overlay(difference, piece.buffer(0.15), solid)) if part.intersects(piece)]
        if piece.area < 0.004 or sum(_safe_overlay(intersection, part, outdoors).area for part in open_to) < 1e-4 or _safe_overlay(intersection, near, floor).area < 1e-4:
            continue
        beside = max(footprints, key=lambda key: near.intersection(footprints[key]).area)
        wall = scene.elements.get(beside)
        if wall is None or near.intersection(footprints[beside]).is_empty:
            continue
        corners = list(piece.minimum_rotated_rectangle.exterior.coords)[:4]
        sides = [math.dist(corners[0], corners[1]), math.dist(corners[1], corners[2])]
        if min(sides) < 0.01:
            continue
        ends = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in ((corners[0], corners[3]), (corners[1], corners[2]))]
        if sides[0] < sides[1]:
            ends, sides = [((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in ((corners[0], corners[1]), (corners[2], corners[3]))], sides[::-1]
        tag = f"{wall.name}-{len(added) + 1}s"
        key = uid(tag)
        others = [_ring(part) for part in _polygons(piece.minimum_rotated_rectangle.intersection(solid)) if part.area > 1e-6]
        scene.add(wall.model_copy(update={"id": key, "name": tag, "tag": tag, "params": wall.params.model_copy(update={"start": ends[0], "end": ends[1], "thickness": sides[1], "cut_out": others})}))
        footprints[key] = piece
        added.append(tag)
    return added


SAME_TOP_M = 0.05  # two measured wall heights this close are one height


def _cut_wall_overlaps(scene: Scene, footprints: dict[str, BaseGeometry], overlaps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give the region two walls share to one of them, the higher and then the larger; returns the overlaps that stay (a wall that ends
    at a roof or under a stair has no one height to compare).  A wall inside another one is removed unless it hosts an opening."""
    hosts = {element.params.host_wall_id for element in scene.elements.values() if isinstance(element, OpeningElement)}
    left, keys = [], sorted(key for key in footprints if key in scene.elements)
    by_name = {scene.elements[key].name: key for key in keys}
    for item in overlaps:
        pair = [by_name.get(item["a"]), by_name.get(item["b"])]
        if None in pair or any(scene.elements[key].params.follows_ceiling or scene.elements[key].params.stairs_over for key in pair):
            left.append(item)
            continue
        tops = [scene.elements[key].params.height + scene.elements[key].params.base_offset for key in pair]
        level = abs(tops[0] - tops[1]) <= SAME_TOP_M
        cut, keep = (key for _, key in sorted(zip([footprints[key].area for key in pair] if level else tops, pair)))
        wall = scene.elements[cut]
        if wall.params.base_offset < scene.elements[keep].params.base_offset - 0.01:
            left.append(item)
            continue
        regions = [part for part in _polygons(footprints[cut].intersection(footprints[keep])) if part.area > 1e-6]
        rest = footprints[cut].difference(footprints[keep])
        if rest.area < 0.05 * footprints[cut].area:
            if cut in hosts:
                left.append(item)
                continue
            for other, element in list(scene.elements.items()):
                if other == cut or cut in (getattr(element.params, "wall_a", None), getattr(element.params, "wall_b", None)):
                    del scene.elements[other]
            by_name.pop(wall.name)
            continue
        scene.elements[cut] = wall.model_copy(update={"params": wall.params.model_copy(update={"cut_out": [*wall.params.cut_out, *(_ring(part) for part in regions)]})})
        footprints[cut] = rest
    return left


def _end_walls_below_stairs(scene: Scene, plan: BuildingPlan, footprints: dict[str, BaseGeometry]) -> list[str]:
    """Let the walls in a flight end at its underside (``stair["walls_end_below"]``, set where the scan shows no wall above it)."""
    upm, changed = float(plan.units_per_metre), []
    over = [(Polygon([(x / upm, y / upm) for x, y in ring]).buffer(0), (item["plane"][0], item["plane"][1], item["plane"][2] / upm))
            for stair in plan.stairs or [] for found in [stair.get("walls_end_below") or []] for item in (found if isinstance(found, list) else [found]) for ring in item.get("outlines", [])]
    for key, footprint in footprints.items():
        wall = scene.elements.get(key)
        regions = [(region, plane) for region, plane in over if region.intersection(footprint).area > 1e-4]
        if wall is None or not regions:
            continue
        scene.elements[key] = wall.model_copy(update={"params": wall.params.model_copy(update={"stairs_over": [
            StairOver(outline=[(float(x), float(y)) for x, y in region.exterior.coords[:-1]], plane=plane) for region, plane in regions]})})
        changed.append(wall.tag)
    return changed


LOW_UNDER_ROOF = 0.6  # a wall lower than this share of the roof over it stays a low wall
WALL_BESIDE_ROOM_M = 0.5  # reaches over the thickness of a front
NO_ROOM_M = 2.0  # a wall this far from every room has no known ceiling: the front of rooms nobody scanned


def _end_walls_at_the_roof(
    scene: Scene, pending: list[tuple[Any, ...]], grown: list[BaseGeometry], footprints: dict[str, BaseGeometry], upm: float, elevation: float, height: float,
) -> list[dict[str, Any]]:
    """Let every wall under a roof slope end at the ceiling pieces above it (``WallParams.follows_ceiling``); a wall that stands where
    the roof lies on the floor is removed.  Only storeys with a ceiling measured slope by slope (``PlanRoom.ceiling_steps`` planes):
    in other storeys a wall may reach above a suspended ceiling.  A wall without a room beside it keeps its height: the ceiling
    spread over it belongs to a room elsewhere.  A flat ceiling, the landing in a stairwell for one, ends no wall that stands beside
    its rooms with less than half of itself."""
    from samcloud.bim.core.geometry.roof import top_faces, top_z, volume
    from samcloud.bim.structure_scene import room_ceiling_pieces

    if not any(step.get("plane") for room, *_ in pending for step in room.ceiling_steps or []):
        return []
    pieces = [(outline, (0.0, 0.0, z) if normal is None else (-normal[0], -normal[1], offset))
              for (room, *_), cover in zip(pending, grown) for part in _polygons(make_valid(cover))
              for outline, z, normal, offset, _measured in room_ceiling_pieces(room, upm, elevation + height, part)]
    rooms, changed = unary_union([shell for *_, shell in pending]), []
    beside = rooms.buffer(WALL_BESIDE_ROOM_M)
    for key, footprint in footprints.items():
        if footprint.distance(rooms) > NO_ROOM_M:
            continue
        wall = scene.elements.get(key)
        over = [plane for outline, plane in pieces if outline.intersection(footprint).area > 1e-4]
        base = elevation + float(wall.params.base_offset) if wall is not None else 0.0
        sloped = any(abs(plane[0]) + abs(plane[1]) > 1e-6 for plane in over)
        if wall is None or not over or not sloped and max(plane[2] for plane in over) > base + float(wall.params.height) - 0.005:
            continue  # below flat ceilings only a wall that would stand out of the roof
        if not sloped and footprint.intersection(beside).area < 0.5 * footprint.area:
            continue
        faces = [face for part in _polygons(footprint) for face in top_faces(part, pieces, base)]
        area = sum(face.outline.area for face in faces)
        if not faces or area < 0.1 * footprint.area:
            openings = {k for k, e in scene.elements.items() if isinstance(e, OpeningElement) and e.params.host_wall_id == key}
            for other, element in list(scene.elements.items()):
                if other in openings or other == key or getattr(element.params, "opening_id", None) in openings or key in (getattr(element.params, "wall_a", None), getattr(element.params, "wall_b", None)):
                    del scene.elements[other]
            changed.append({"key": key, "wall": wall.tag, "removed": True})
            continue
        if float(wall.params.height) < LOW_UNDER_ROOF * volume(faces, base) / area:
            continue
        scene.elements[key] = wall.model_copy(update={"params": wall.params.model_copy(update={"height": top_z(faces) - base, "follows_ceiling": True})})
        changed.append({"key": key, "wall": wall.tag, "removed": False})
    return changed


def _keep_wall_caps(scene: Scene, caps: dict[str, float], closed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Undo the head closure of walls cut to the ceiling underside (``caps``: wall key -> height) and drop those closures from
    ``closed``: a wall cut to the lower of two ceilings stays there (raised to the higher one it would stand inside the lower
    ceiling).  Base closures are kept."""
    capped_names = set()
    for key, height in caps.items():
        wall = scene.elements.get(key)
        if wall is None:
            continue
        capped_names.add(wall.name)
        if float(wall.params.height) > height:
            wall.params.height = height
    kept = []
    for gap in closed:
        if gap.get("kind") != "base" and capped_names & set(gap.get("walls", [])):
            continue
        kept.append(gap)
    return kept


def _cover_walls_with_ceilings(
    shells: list[Polygon],
    footprint: BaseGeometry,
    resolution: float = 0.02,
) -> list[BaseGeometry]:
    """Extend every room ceiling shell over the wall tops next to it, so the ceilings of a storey close over the walls.

    ``shells`` are the room ceiling outlines (inner wall faces), ``footprint`` the closed storey footprint (rooms + wall bodies).
    The rest of the footprint (wall tops, slivers between rooms and walls) goes to the nearest shell (a 2 cm raster decides; the
    shells themselves stay exact), so neighbouring room ceilings meet at the middle of the wall between them and an exterior wall
    is covered by the room inside it.  The result has one geometry per shell, without overlaps.
    """
    import cv2
    from scipy import ndimage

    if not shells or footprint.is_empty:
        return list(shells)
    rest = footprint.difference(unary_union(shells))
    if rest.is_empty or rest.area < 1e-6:
        return list(shells)
    x0, y0, x1, y1 = footprint.bounds
    width, height = (
        int(math.ceil((x1 - x0) / resolution)) + 3,
        int(math.ceil((y1 - y0) / resolution)) + 3,
    )
    if width * height > 40_000_000:
        resolution = math.sqrt((x1 - x0) * (y1 - y0) / 40_000_000) + 1e-6
        width, height = (
            int(math.ceil((x1 - x0) / resolution)) + 3,
            int(math.ceil((y1 - y0) / resolution)) + 3,
        )
    labels = np.zeros((height, width), dtype=np.int32)

    def pixels(ring: Any) -> np.ndarray:
        coords = np.asarray(ring.coords, dtype=float)
        return (
            np.stack(
                (
                    (coords[:, 0] - x0) / resolution + 1.0,
                    (y1 - coords[:, 1]) / resolution + 1.0,
                ),
                axis=1,
            )
            .round()
            .astype(np.int32)
        )

    for index, shell in enumerate(shells, start=1):
        for part in _polygons(shell):
            cv2.fillPoly(labels, [pixels(part.exterior)], int(index))
            for hole in part.interiors:
                cv2.fillPoly(labels, [pixels(hole)], 0)
    if not labels.any():
        return list(shells)
    _, (rows, cols) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    nearest = labels[rows, cols]
    cells: list[BaseGeometry] = []
    for index in range(1, len(shells) + 1):
        mask = (nearest == index).astype(np.uint8)
        contours, hierarchy = cv2.findContours(
            mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        pieces = []
        if hierarchy is not None:
            for number, contour in enumerate(contours):
                if hierarchy[0][number][3] != -1 or len(contour) < 3:
                    continue
                outer = [
                    (
                        x0 + (float(px) - 1.0 + 0.5) * resolution,
                        y1 - (float(py) - 1.0 + 0.5) * resolution,
                    )
                    for px, py in contour[:, 0, :]
                ]
                holes = []
                child = hierarchy[0][number][2]
                while child != -1:
                    if len(contours[child]) >= 3:
                        holes.append(
                            [
                                (
                                    x0 + (float(px) - 1.0 + 0.5) * resolution,
                                    y1 - (float(py) - 1.0 + 0.5) * resolution,
                                )
                                for px, py in contours[child][:, 0, :]
                            ]
                        )
                    child = hierarchy[0][child][0]
                polygon = make_valid(Polygon(outer, holes))
                if not polygon.is_empty:
                    pieces.append(polygon.buffer(resolution * 0.75, join_style=2))
        cells.append(unary_union(pieces) if pieces else Polygon())
    result: list[BaseGeometry] = []
    taken: BaseGeometry = Polygon()
    for shell, cell in zip(shells, cells, strict=True):
        grown = (
            unary_union([shell, cell.intersection(rest)])
            if not cell.is_empty
            else shell
        )
        grown = make_valid(grown.difference(taken)) if not taken.is_empty else grown
        result.append(grown)
        taken = unary_union([taken, grown])
    # slivers of the footprint the raster missed go to the ceiling they share the longest edge with
    leftover = footprint.difference(taken)
    for piece in _polygons(leftover):
        if piece.area < 1e-6:
            continue
        shared = [
            (float(piece.boundary.intersection(geometry.buffer(1e-6)).length), index)
            for index, geometry in enumerate(result)
            if not geometry.is_empty
        ]
        if not shared:
            continue
        length, index = max(shared)
        if length <= 0.0:
            continue
        result[index] = unary_union([result[index], piece])
    return [
        make_valid(geometry.buffer(1e-5, join_style=2).buffer(-1e-5, join_style=2))
        for geometry in result
    ]


def _add_furniture(
    plan: BuildingPlan,
    scene: Scene,
    storey: Storey,
    building_id: str,
    room_polygons: list[tuple[str, Polygon, Polygon]],
    mapping: FurnitureMapping,
    cfg: dict[str, Any],
    report: SceneBuildReport,
    instances: dict[int, dict[str, Any]],
    elevation: float,
    height: float,
) -> None:
    upm = plan.units_per_metre
    fcfg = cfg["furniture"]
    counters: dict[str, int] = {}
    for item in sorted(plan.furniture, key=lambda f: f.id):
        report.furniture_in += 1
        polygon = _furniture_polygon(item.footprint, upm, float(fcfg["simplify_m"]))
        if polygon is None or polygon.area < fcfg["min_area_m2"]:
            report.warnings.append(
                f"furniture {item.id} {item.label!r}: unusable footprint, skipped"
            )
            continue
        extra_info = (
            instances.get(item.instance_id, {}) if item.instance_id is not None else {}
        )
        confidence = (
            item.confidence
            if item.confidence is not None
            else extra_info.get("confidence")
        )
        klass, object_type = mapping.resolve(
            label=item.label,
            semantic_label=item.semantic_label,
            catalogue_kind=item.catalogue_kind,
            layer=item.layer,
        )
        # heights relative to the storey (m)
        # measured heights: scan (instance bbox / points) or set on purpose by the assistant / the user (z_source "assistant" / "user")
        if (
            item.z_source in MEASURED_Z_SOURCES
            and item.z_min is not None
            and item.z_max is not None
        ):
            z0 = float(item.z_min) / upm - elevation
            z1 = float(item.z_max) / upm - elevation
        elif item.default_z_m:
            z0, z1 = float(item.default_z_m[0]), float(item.default_z_m[1])
        else:
            z0 = 0.0
            z1 = float(item.default_height_m or mapping.fallback_height_m)
        # Depth evidence of furniture voxels at floor level inside the footprint says the object stands on the floor (a shelf unit beside a wall).
        if item.mounting:  # decided by the evidence of the scan, not by the name
            hanging = item.mounting != "standing"
        else:
            hanging = (
                _is_wall_mounted_furniture(item)
                and _furniture_near_wall(polygon, plan, upm)
                and item.floor_contact is not True
            )
        elevated_component = (item.catalogue_kind or "").lower() in {
            "worktop",
            "kitchen_sink",
            "cooktop",
        }
        # Scan bboxes often start at the visible tabletop, mattress or fridge
        # front.  Everything that can stand therefore starts on the floor; only
        # verified wall-mounted objects retain a measured suspended height.
        if not hanging and not elevated_component:
            z0 = 0.0
        z1 = min(z1, height)
        shape = _furniture_shape(item, upm, elevation + height)
        if shape.get("solids"):
            z0 = min(s["z_bottom"] for s in shape["solids"]) - elevation
            z1 = max(s["z_top"] for s in shape["solids"]) - elevation
        if z1 - z0 < (0.01 if shape else 0.02):
            report.warnings.append(
                f"furniture {item.id} {item.label!r}: height {z1 - z0:.3f} m, skipped"
            )
            continue
        centroid = polygon.centroid
        space_id = None
        for sid, clipped, original in room_polygons:
            if original.contains(centroid) or clipped.contains(centroid):
                space_id = sid
                break
        if space_id is None and room_polygons:
            nearest = min(room_polygons, key=lambda r: r[2].distance(centroid))
            if nearest[2].distance(centroid) <= 0.3:
                space_id = nearest[0]
        label = (item.label or klass.key).strip()
        counters[label] = counters.get(label, 0) + 1
        solid_parts = _furniture_parts(
            item,
            upm,
            elevation,
            polygon,
            z0,
            z1,
            hanging or elevated_component,
            float(fcfg["min_area_m2"]),
            float(fcfg["simplify_m"]),
        )
        scene.add(
            FurnitureElement(
                id=_uid(plan, "furniture", item.id),
                name=f"{label} {counters[label]:02d}",
                tag=item.id,
                ifc_class=klass.ifc_class,
                predefined_type=klass.predefined_type,
                storey_id=storey.id,
                building_id=building_id,
                space_ids=[space_id] if space_id else [],
                params=OpaqueParams(
                    footprint=[[float(x), float(y)] for x, y in _ring(polygon)],
                    z_bottom=elevation + z0,
                    z_top=elevation + z1,
                    parts=solid_parts,
                    mounting="resting"
                    if item.mounting == "resting"
                    else "hanging"
                    if hanging
                    else "grounded",
                    object_type=object_type,
                    colour=list(klass.colour),
                    label=item.label,
                    semantic_label=item.semantic_label,
                    instance_id=item.instance_id,
                    confidence=confidence,
                    z_source=item.z_source,
                    layer=item.layer,
                    catalogue_kind=item.catalogue_kind,
                    class_key=klass.key,
                    facing_deg=item.facing_deg,
                    back_wall_id=item.back_wall_id,
                    shape_source=item.shape_source,
                    **shape,
                    **({"label_en": item.label_en} if item.label_en else {}),
                    # AI-assistant items without point-cloud evidence (samcloud.assistant): only then the key exists at all
                    **(
                        {"evidence": "manual"}
                        if (item.fit or {}).get("evidence") == "manual"
                        else {}
                    ),
                ),
            )
        )
        report.furniture_out += 1


_WALL_MOUNTED_FURNITURE = frozenset(
    {
        "upper_cabinet",
        "wall cabinet",
        "washbasin",
        "lavabo",
        "wall shelf",
        "shelf",
        "hood",
        "wall tv",
        "tv",
        "television",
        "mirror cabinet",
    }
)


def _is_wall_mounted_furniture(item: PlanFurniture) -> bool:
    """Whether the semantic kind is allowed to retain a suspended z origin."""
    names = (item.catalogue_kind or "", item.semantic_label or "", item.label or "")
    return item.layer == "A-OBEN" or any(
        str(name).strip().lower() in _WALL_MOUNTED_FURNITURE for name in names
    )


def _furniture_near_wall(
    polygon: Polygon, plan: BuildingPlan, upm: float, maximum_m: float = 0.30
) -> bool:
    """Require a wall face within a small metric distance for hanging furniture."""
    if not plan.walls:
        return False
    limit = maximum_m
    for wall in plan.walls:
        for points in (wall.face_a, wall.face_b, wall.centreline):
            if not points or len(points) < 2:
                continue
            line = LineString(np.asarray(points, dtype=float) / upm)
            if line.length and polygon.distance(line) <= limit:
                return True
    return False


def _furniture_shape(item: PlanFurniture, upm: float, z_limit: float) -> dict[str, Any]:
    """Reconstructed 3D shape (samcloud.bim.furniture_recon) in scene metres: {"solids": [...]} or {"mesh": {...}}; {} for footprint bodies.

    Solids: {"type", "role", "part_source", "outline" (ring), "z_bottom", "z_top", "center"/"radius" for cylinders}; z absolute, capped at
    the storey top ``z_limit``.  Mesh: {"vertices", "faces"} (absolute metres)."""
    if (
        item.shape_source == "mesh"
        and item.mesh
        and item.mesh.get("vertices")
        and item.mesh.get("faces")
    ):
        vertices = np.asarray(item.mesh["vertices"], dtype=float) / upm
        vertices[:, 2] = np.minimum(vertices[:, 2], z_limit)
        return {
            "mesh": {
                "vertices": vertices.tolist(),
                "faces": [[int(v) for v in face] for face in item.mesh["faces"]],
            }
        }
    if item.shape_source != "parametric" or not item.solids:
        return {}
    from samcloud.bim.furniture_recon.geometry import scene_solid

    solids = []
    for raw in item.solids:
        if len(raw.get("outline") or []) < 3:
            continue
        solid = scene_solid(raw, upm)
        solid["z_top"] = min(solid["z_top"], z_limit)
        if solid["z_top"] - solid["z_bottom"] >= 0.001:
            solids.append(solid)
    return {"solids": solids} if solids else {}


def _furniture_ends_at_the_ceiling(scene: Scene, ceilings: list[tuple[Polygon, tuple[float, float, float]]]) -> int:
    """Cut every furniture body at the ceiling (outline, plane) above it: a cupboard measured up to the storey top would stand out of a
    roof slope.  Returns how many were cut."""
    from samcloud.bim.core.geometry.roof import TopFace, _above, _parts, prism_mesh, top_faces

    def cut(outline: Polygon, bottom: float, top: float) -> list[TopFace] | None:
        """Top faces of the body below the ceiling; None where it does not reach it."""
        faces = top_faces(outline, ceilings, bottom)
        if not faces and all(piece.distance(outline) > 0.5 for piece, _ in ceilings):
            return None
        if faces and all(min(face.z(x, y) for x, y in face.outline.exterior.coords) >= top - 0.01 for face in faces) and sum(face.outline.area for face in faces) > 0.99 * outline.area:
            return None
        found = []
        for face in faces:
            free = _above(face.outline, face.plane, top)  # the ceiling is higher than the body here
            found += [TopFace(part, (0.0, 0.0, top)) for part in free]
            found += [TopFace(part, face.plane) for part in _parts(face.outline.difference(unary_union(free)) if free else face.outline)]
        return found

    count = 0
    for key, element in list(scene.elements.items()):
        if not ceilings or not isinstance(element, FurnitureElement):
            continue
        params = element.params
        if getattr(params, "mesh", None):
            vertices = np.asarray(params.mesh["vertices"], dtype=float)
            top = vertices[:, 2].copy()
            for piece, (a, b, c) in ceilings:
                over = intersects_xy(piece.buffer(0.05), vertices[:, 0], vertices[:, 1])
                top[over] = np.minimum(top[over], a * vertices[over, 0] + b * vertices[over, 1] + c)
            if (vertices[:, 2] - top).max() <= 0.01:
                continue
            vertices[:, 2] = np.maximum(top, float(params.z_bottom) if top.max() > float(params.z_bottom) else top.min())
            mesh = {"vertices": vertices.tolist(), "faces": params.mesh["faces"]}
        else:
            from samcloud.bim.furniture_recon.geometry import read_solid, solid_mesh

            solids = params.solids or []
            bodies = [(solid["outline"], solid["z_bottom"], solid["z_top"]) for solid in solids]
            bodies = bodies or [(part["footprint"], part["z_bottom"], part["z_top"]) for part in params.parts or [{"footprint": params.footprint, "z_bottom": params.z_bottom, "z_top": params.z_top}]]
            outlines = [Polygon(ring, solids[i].get("holes") if solids else None).buffer(0)
                        for i, (ring, _, _) in enumerate(bodies)]
            cuts = [cut(outline, float(low), float(high)) if isinstance(outline, Polygon) and outline.area > 0 else None for outline, (_, low, high) in zip(outlines, bodies)]
            if all(faces is None for faces in cuts):
                continue
            if not any(cuts) and not any(plane[0] or plane[1] for piece, plane in ceilings if any(piece.intersects(outline) for outline in outlines)):
                continue  # not a roof: something stored above a suspended ceiling
            mesh = {"vertices": [], "faces": []}
            for i, (outline, (_, low, high), faces) in enumerate(zip(outlines, bodies, cuts)):
                if solids and solids[i]["type"] in ("cone", "dome", "ellipsoid", "taper"):
                    shell = solid_mesh(read_solid(solids[i]))
                    vertices = shell.vertices
                    if faces is not None:
                        for piece, (a, b, c) in ceilings:
                            over = intersects_xy(piece.buffer(0.05), vertices[:, 0], vertices[:, 1])
                            limit = a * vertices[over, 0] + b * vertices[over, 1] + c
                            vertices[over, 2] = np.clip(vertices[over, 2], low, np.maximum(low, limit))
                    start = len(mesh["vertices"])
                    mesh["vertices"].extend(vertices.tolist())
                    mesh["faces"].extend((shell.faces + start).tolist())
                    continue
                faces = [TopFace(part, (0.0, 0.0, float(high))) for part in _polygons(outline)] if faces is None else faces
                corners, triangles = prism_mesh(faces, float(low)) if faces else ([], [])
                start = len(mesh["vertices"])
                mesh["vertices"] += [list(corner) for corner in corners]
                mesh["faces"] += [[start + index for index in triangle] for triangle in triangles]
        count += 1
        z = [vertex[2] for vertex in mesh["vertices"]] or [0.0]
        if max(z) - min(z) < 0.02:
            del scene.elements[key]  # it would lie above the roof
            continue
        scene.elements[key] = element.model_copy(update={"params": params.model_copy(update={"mesh": mesh, "solids": None, "z_bottom": min(z), "z_top": max(z)})})
    return count


def _furniture_parts(
    item: PlanFurniture,
    upm: float,
    elevation: float,
    fallback: Polygon,
    z0: float,
    z1: float,
    hanging: bool,
    min_area: float,
    simplify: float,
) -> list[dict[str, Any]]:
    """Convert optional local-plan stepped parts to scene metres, with safe fallback."""
    output: list[dict[str, Any]] = []
    for raw in item.parts:
        if not isinstance(raw, dict):
            continue
        polygon = _furniture_polygon(raw.get("footprint") or [], upm, simplify)
        if polygon is None or polygon.area < min_area:
            continue
        low = (
            float(
                raw.get(
                    "z_min", item.z_min if item.z_min is not None else elevation * upm
                )
            )
            / upm
            - elevation
        )
        high = (
            float(raw.get("z_max", item.z_max if item.z_max is not None else z1 * upm))
            / upm
            - elevation
        )
        if not hanging:
            low = 0.0
        high = min(high, z1)
        if high - low < 0.02:
            continue
        output.append(
            {
                "footprint": [[float(x), float(y)] for x, y in _ring(polygon)],
                "z_bottom": elevation + low,
                "z_top": elevation + high,
            }
        )
    if output:
        return output
    return [
        {
            "footprint": [[float(x), float(y)] for x, y in _ring(fallback)],
            "z_bottom": elevation + z0,
            "z_top": elevation + z1,
        }
    ]


def _mullion_positions(
    opening: PlanOpening, wall: "_Wall", width: float
) -> list[float]:
    """Mullion centres in metres from the left edge along the host wall direction (the opening frame's x axis).

    ``PlanOpening.mullion_u`` is measured along the opening axis (``axis_angle``); when the wall runs the other
    way the positions are mirrored.
    """
    positions = [
        float(value) for value in opening.mullion_u if 0.0 < float(value) < width
    ]
    if not positions:
        # Older plan models only know the count: spread the bars evenly.
        return [
            width * (index + 1) / (opening.mullion_count + 1)
            for index in range(max(int(opening.mullion_count), 0))
        ]
    axis = np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])
    if float(np.dot(wall.direction, axis)) < 0.0:
        positions = [width - value for value in positions]
    return sorted(positions)


def _opening_origins(opening: PlanOpening) -> dict[str, ParamOrigin]:
    measured_height = opening.height_source != "default"
    height_origin = ParamOrigin.MEASURED if measured_height else ParamOrigin.ASSUMED
    return {
        "host_wall_id": ParamOrigin.FITTED,
        "position_along_axis": ParamOrigin.MEASURED,
        "width": ParamOrigin.MEASURED,
        "height": height_origin,
        "sill_height": height_origin,
    }


def _furniture_polygon(
    points: list[list[float]], upm: float, simplify: float
) -> Polygon | None:
    if not points or len(points) < 3:
        return None
    polygon = Polygon(np.asarray(points, dtype=float) / upm)
    if not polygon.is_valid:
        pieces = sorted(_polygons(make_valid(polygon)), key=lambda p: -p.area)
        polygon = pieces[0] if pieces else polygon
    if polygon.is_empty:
        return None
    if simplify > 0:
        simple = polygon.simplify(simplify, preserve_topology=True)
        if (
            isinstance(simple, Polygon)
            and not simple.is_empty
            and simple.is_valid
            and len(simple.exterior.coords) > 3
            # a body as thin as the tolerance (a screen) would lose a corner and with it half its area
            and abs(simple.area - polygon.area) <= 0.05 * polygon.area
        ):
            polygon = simple
    if not polygon.is_valid or polygon.is_empty or len(polygon.exterior.coords) < 4:
        rect = polygon.minimum_rotated_rectangle
        if not isinstance(rect, Polygon) or rect.is_empty:
            return None
        polygon = rect
    return Polygon(polygon.exterior)
