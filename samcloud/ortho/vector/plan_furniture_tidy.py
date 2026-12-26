# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor plan furniture tidy (after the 3D reconstruction): one board per bar, kitchen units out of the walls, desks under monitors.

All rules are generic and measured, nothing project-specific:

* **Bar = one board.**  A raised bar top (``bar_top``) and the worktop of the run below it at the same level (within
  ``same_level_m``) are one board: the worktop is merged into the bar top (one element, its outline the union).  The base
  cabinets below such a board keep the front height of the other base runs of the kitchen (median of their measured tops, else
  ``front_default_m``); the board rests on a measured support from that height to its underside.  A bar is a board on fronts,
  not a cabinet block up to the board.
* **Kitchen units never stand in a wall.**  Base cabinets, worktops, bar tops, sinks and hobs that reach into a wall body by less
  than ``max_wall_share`` of their area are cut at the wall face (a deeper overlap is left alone: another stage misplaced it).
* **Monitors stand on a desk.**  A monitor / screen standing (not wall mounted) at table height without any furniture carrying
  it gets the desk that the scan instances show below it (labels desk / table, top within ``desk_top_tolerance_m`` of the
  monitor bottom, within ``desk_reach_m`` of the monitors).  Without such an instance nothing is invented.

Coordinates are local plan units (``upm`` per metre), heights local units like ``PlanFurniture.z_min``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from pathlib import Path
from typing import Any

import numpy as np
from shapely import intersects_xy
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union


_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FurnitureTidySettings:
    enabled: bool = True
    same_level_m: float = 0.05
    front_default_m: float = 0.90
    front_range_m: tuple[float, float] = (0.80, 0.96)
    max_wall_share: float = 0.30
    min_piece_m2: float = 0.02
    desk_labels: tuple[str, ...] = (
        "desk",
        "table",
        "computer desk",
        "office desk",
        "writing desk",
        "work table",
    )
    monitor_words: tuple[str, ...] = (
        "monitor",
        "bildschirm",
        "screen",
        "computer monitor",
        "display",
    )
    monitor_bottom_m: tuple[float, float] = (0.55, 1.20)
    desk_top_tolerance_m: float = 0.12
    desk_reach_m: float = 0.60
    desk_board_m: float = 0.03
    # A desk built under monitors replaces the desks already standing there (same scan instance or most of the smaller
    # footprint shared) instead of being drawn twice.  Off until validated (2026-12-02).
    desk_merge_existing: bool = False
    desk_merge_overlap: float = 0.5
    # A free-standing furniture item (A-FURN) whose 3D reconstruction found fewer than this many scan points is dropped: nothing
    # was measured there.  Items the tidy rules or the screen finder added are not judged.  Off until validated (2026-12-02).
    drop_unsupported: bool = False
    unsupported_min_points: int = 30
    # A kitchen appliance (refrigerator, oven, dishwasher, ...) farther than ``appliance_kitchen_reach_m`` from every kitchen unit
    # is no appliance: with point support it becomes a generic cabinet, without it is dropped.  Off until validated (2026-12-02).
    lone_appliances: bool = False
    appliance_kitchen_reach_m: float = 1.0
    appliance_words: tuple[str, ...] = (
        "refrigerator",
        "fridge",
        "kühlschrank",
        "oven",
        "backofen",
        "dishwasher",
        "geschirrspüler",
        "microwave",
        "mikrowelle",
    )
    # Experimental kitchen corrections.  They stay off until validated on the pipeline corpus.
    kitchen_front_depth_enabled: bool = False
    kitchen_front_depth_min_m: float = 0.60
    kitchen_front_depth_max_m: float = 0.66
    kitchen_front_min_points: int = 6
    kitchen_front_line_tolerance_m: float = 0.04
    kitchen_front_min_span_share: float = 0.35
    kitchen_front_angle_deg: float = 12.0
    kitchen_front_min_reduction_m: float = 0.08
    kitchen_open_bar_enabled: bool = False
    kitchen_open_bar_min_leg_points: int = 4
    kitchen_open_bar_leg_radius_m: float = 0.025
    kitchen_open_bar_slab_m: float = 0.04
    kitchen_open_bar_panel_clearance_m: float = 0.10
    # A kitchen run (base with its worktop / bar top) ends where its measured body ends: when the front face points of the
    # run continue past the drawn end (any class: an end panel is often labelled furniture, not kitchen), the run is
    # extended to the last measured station.  Off until validated (2026-12-02).
    kitchen_run_ends_enabled: bool = False
    kitchen_run_ends_max_m: float = 0.60          # never more than this per end
    kitchen_run_ends_station_m: float = 0.05      # along-run station size
    kitchen_run_ends_gap_m: float = 0.10          # a gap this long in the front ends the run
    kitchen_run_ends_face_m: float = 0.04         # a front point lies within this of the drawn long side
    kitchen_run_ends_min_points: int = 4          # points per station over the front height
    kitchen_run_ends_min_m: float = 0.05          # smaller corrections are noise
    # Furniture never stands in a wall: an item (not a kitchen unit, those are cut above) reaching into a wall body is moved
    # out along the shortest free direction by at most ``furniture_wall_max_shift_m`` (its measured size is kept); deeper
    # overlaps are left alone (another stage misplaced it) and reported.
    furniture_wall_shift: bool = True
    furniture_wall_max_shift_m: float = 0.20
    # A standing table / desk whose body is only a top (added under monitors, legs hidden) gets prior legs to the
    # floor instead of floating (flagged part_source: prior)
    table_prior_legs: bool = True


_KITCHEN_KINDS = frozenset(
    {"kitchen_base", "worktop", "bar_top", "kitchen_sink", "cooktop"}
)
_KITCHEN_DEPTH_KINDS = frozenset({"kitchen_base", "worktop"})
_KITCHEN_CONFIG_FIELDS = {
    "plan_furniture_tidy": {
        "enabled": "enabled",
        "desk_merge_existing": "desk_merge_existing",
        "desk_merge_overlap": "desk_merge_overlap",
        "drop_unsupported": "drop_unsupported",
        "unsupported_min_points": "unsupported_min_points",
        "lone_appliances": "lone_appliances",
        "appliance_kitchen_reach_m": "appliance_kitchen_reach_m",
        "furniture_wall_shift": "furniture_wall_shift",
        "furniture_wall_max_shift_m": "furniture_wall_max_shift_m",
        "table_prior_legs": "table_prior_legs",
    },
    "indoor_kitchen_front_depth": {
        "enabled": "kitchen_front_depth_enabled",
        "min_depth_m": "kitchen_front_depth_min_m",
        "max_depth_m": "kitchen_front_depth_max_m",
        "min_points": "kitchen_front_min_points",
        "line_tolerance_m": "kitchen_front_line_tolerance_m",
        "min_span_share": "kitchen_front_min_span_share",
        "angle_deg": "kitchen_front_angle_deg",
        "min_reduction_m": "kitchen_front_min_reduction_m",
    },
    "indoor_kitchen_open_bar": {
        "enabled": "kitchen_open_bar_enabled",
        "min_leg_points": "kitchen_open_bar_min_leg_points",
        "leg_radius_m": "kitchen_open_bar_leg_radius_m",
        "slab_m": "kitchen_open_bar_slab_m",
        "panel_clearance_m": "kitchen_open_bar_panel_clearance_m",
    },
    "indoor_kitchen_run_ends": {
        "enabled": "kitchen_run_ends_enabled",
        "max_m": "kitchen_run_ends_max_m",
        "station_m": "kitchen_run_ends_station_m",
        "gap_m": "kitchen_run_ends_gap_m",
        "face_m": "kitchen_run_ends_face_m",
        "min_points": "kitchen_run_ends_min_points",
        "min_m": "kitchen_run_ends_min_m",
    },
}


def _configured_settings() -> FurnitureTidySettings:
    """The optional sections of ``ortho_plan.yaml``; absent or invalid values keep safe defaults."""
    try:
        from samcloud.core import secretfile
        from samcloud.core.paths import CONFIG_DIRECTORY
        from samcloud.core.configuration import (
            CONFIG_DIRECTORY as GLOBAL_CONFIG_DIRECTORY,
            config_overlay_path,
        )
    except Exception:  # noqa: BLE001 - plan cleanup must not depend on a readable optional config
        return FurnitureTidySettings()

    # An experiment overlay must behave like the other global loaders: a missing/broken overlay
    # fails loudly instead of silently using the base file.  config_overlay_path() raises
    # FileNotFoundError for a missing overlay file and is cheap when the variable is unset.
    overlay_active = config_overlay_path() is not None

    source = CONFIG_DIRECTORY / "ortho_plan.yaml"
    config: dict[str, Any] | None = None
    # The global loader resolves its own config directory: only use it when this call's source
    # really is that file (tests may point ``CONFIG_DIRECTORY`` elsewhere).
    if source.is_file() and Path(source) == (
        Path(GLOBAL_CONFIG_DIRECTORY) / "ortho_plan.yaml"
    ):
        from samcloud.core.configuration import load_global_config

        if overlay_active:
            config = load_global_config(
                "ortho_plan.yaml"
            )  # overlay active: loud errors
        else:
            try:
                config = load_global_config("ortho_plan.yaml")
            except Exception:  # noqa: BLE001 - no overlay: keep the plain read fallback
                config = None
    if config is None:
        try:
            config = secretfile.read_yaml(source) or {}
        except Exception:  # noqa: BLE001 - plan cleanup must not depend on a readable optional config
            return FurnitureTidySettings()
    if not isinstance(config, dict):
        return FurnitureTidySettings()
    defaults = FurnitureTidySettings()
    fields: dict[str, Any] = {}
    for section, mapping in _KITCHEN_CONFIG_FIELDS.items():
        raw = config.get(section)
        if not isinstance(raw, dict):
            continue
        for key, value in raw.items():
            name = mapping.get(key)
            if name is None:
                _LOGGER.warning(
                    "unknown ortho_plan.yaml key %s.%s ignored", section, key
                )
                continue
            default = getattr(defaults, name)
            if isinstance(default, bool):
                fields[name] = (
                    value
                    if isinstance(value, bool)
                    else str(value).strip().lower() in {"1", "true", "yes", "on"}
                )
            elif isinstance(default, int) and not isinstance(default, bool):
                try:
                    fields[name] = int(value)
                except (TypeError, ValueError):
                    pass
            elif isinstance(default, float):
                try:
                    fields[name] = float(value)
                except (TypeError, ValueError):
                    pass
    return replace(FurnitureTidySettings(), **fields)


def _polygon(points: Any) -> Polygon | None:
    try:
        polygon = Polygon([(float(p[0]), float(p[1])) for p in points])
    except (TypeError, ValueError, IndexError):
        return None
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda g: g.area)
    return polygon if isinstance(polygon, Polygon) and not polygon.is_empty else None


def _ring(polygon: Polygon) -> list[list[float]]:
    return [[float(x), float(y)] for x, y in list(polygon.exterior.coords)[:-1]]


def _largest(geometry: Any) -> Polygon | None:
    if geometry is None or geometry.is_empty:
        return None
    if geometry.geom_type == "Polygon":
        return geometry
    parts = [
        g
        for g in getattr(geometry, "geoms", [])
        if g.geom_type == "Polygon" and not g.is_empty
    ]
    return max(parts, key=lambda g: g.area) if parts else None


def _set_outline(item: Any, polygon: Polygon) -> None:
    """New footprint; solids drawn on the old footprint are cut to the new one (never grown)."""
    ring = _ring(polygon.simplify(0.0))
    item.footprint = ring
    kept = []
    for solid in item.solids or []:
        outline = solid.get("outline") if isinstance(solid, dict) else None
        shape = _polygon(outline) if outline else None
        if shape is not None:
            cut = _largest(shape.intersection(polygon))
            if cut is None or cut.area <= 0.0:
                continue
            solid = {**solid, "outline": _ring(cut)}
        kept.append(solid)
    item.solids = kept


def _kind(item: Any) -> str:
    return str(item.catalogue_kind or "").lower()


def _fit_points(
    item: Any, names: tuple[str, ...], *, dimensions: int = 2
) -> np.ndarray:
    """Finite measured points retained with an item's fit metadata; malformed evidence is ignored."""
    fit = item.fit if isinstance(item.fit, dict) else {}
    for name in names:
        raw = fit.get(name)
        try:
            points = np.asarray(raw, dtype=float)
        except (TypeError, ValueError):
            continue
        if points.ndim == 2 and points.shape[1] >= dimensions:
            points = points[np.isfinite(points[:, :dimensions]).all(axis=1)]
            if len(points):
                return points
    return np.empty((0, dimensions), dtype=float)


def _minimum_rectangle_axes(
    shape: Polygon,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Long and short unit axes plus their lengths for a rectangular counter footprint."""
    rectangle = shape.minimum_rotated_rectangle
    if rectangle.geom_type != "Polygon":
        return None
    points = np.asarray(rectangle.exterior.coords, dtype=float)
    edges = points[1:] - points[:-1]
    lengths = np.linalg.norm(edges, axis=1)
    if len(lengths) < 2 or float(lengths.max()) <= 1e-9:
        return None
    index = int(np.argmax(lengths))
    long_length = float(lengths[index])
    short_length = float(lengths[(index + 1) % len(lengths)])
    if short_length <= 1e-9:
        return None
    long_axis = edges[index] / long_length
    return (
        long_axis,
        np.asarray((-long_axis[1], long_axis[0])),
        long_length,
        short_length,
    )


def attach_kitchen_point_evidence(
    items: list[Any],
    points: np.ndarray,
    floor_z: float,
    upm: float,
    settings: FurnitureTidySettings,
) -> None:
    """Attach local scan evidence to counter items for the opt-in kitchen rules.

    Front candidates are in the plausible measured-depth strip on either short side of a
    counter.  This keeps points from the top or the wall behind the counter out of the
    line fit.  Leg candidates stay under the counter top and inside its footprint.
    """
    if not len(points) or not (
        settings.kitchen_front_depth_enabled or settings.kitchen_open_bar_enabled
    ):
        return
    cloud = np.asarray(points, dtype=float)
    cloud = (
        cloud[np.isfinite(cloud[:, :3]).all(axis=1)]
        if cloud.ndim == 2 and cloud.shape[1] >= 3
        else np.empty((0, 3))
    )
    if not len(cloud):
        return
    for item in items:
        kind = _kind(item)
        shape = _polygon(item.footprint)
        if shape is None:
            continue
        fit = dict(item.fit or {})
        front_needed = settings.kitchen_front_depth_enabled or (
            settings.kitchen_open_bar_enabled and kind == "kitchen_base"
        )
        if (
            front_needed
            and kind in _KITCHEN_DEPTH_KINDS
            and not _fit_points(
                item, ("front_face_points", "front_points"), dimensions=3
            ).size
        ):
            axes = _minimum_rectangle_axes(shape)
            if axes is not None:
                long_axis, short_axis, long_length, _old_depth = axes
                centre = np.asarray(shape.centroid.coords[0])
                long_coordinate = cloud[:, :2] @ long_axis
                short_coordinate = cloud[:, :2] @ short_axis
                long_centre = float(centre @ long_axis)
                short_centre = float(centre @ short_axis)
                bottom = float(item.z_min) if item.z_min is not None else float(floor_z)
                top = (
                    float(item.z_max) if item.z_max is not None else bottom + 0.95 * upm
                )
                height_low = 0.01 if settings.kitchen_open_bar_enabled else 0.08
                height = (cloud[:, 2] >= bottom + height_low * upm) & (
                    cloud[:, 2] <= top - 0.03 * upm
                )
                along = (
                    np.abs(long_coordinate - long_centre)
                    <= long_length / 2.0 + settings.kitchen_front_line_tolerance_m * upm
                )
                if settings.kitchen_front_depth_enabled:
                    min_depth = settings.kitchen_front_depth_min_m
                    max_depth = settings.kitchen_front_depth_max_m
                candidates: list[np.ndarray] = []
                for direction in (-1.0, 1.0):
                    back = short_centre - direction * _old_depth / 2.0
                    distance = direction * (short_coordinate - back)
                    if settings.kitchen_front_depth_enabled:
                        near_front = (
                            distance
                            >= min_depth * upm
                            - settings.kitchen_front_line_tolerance_m * upm
                        )
                        near_front &= (
                            distance
                            <= max_depth * upm
                            + settings.kitchen_front_line_tolerance_m * upm
                        )
                    else:
                        near_front = (
                            np.abs(distance - _old_depth)
                            <= max(0.06, settings.kitchen_front_line_tolerance_m) * upm
                        )
                    candidate = cloud[height & along & near_front]
                    if len(candidate):
                        candidates.append(candidate)
                if candidates:
                    fit["front_face_points"] = max(candidates, key=len).tolist()
        if (
            settings.kitchen_open_bar_enabled
            and kind == "kitchen_base"
            and not _fit_points(
                item, ("leg_points", "support_points"), dimensions=3
            ).size
        ):
            bottom = float(item.z_min) if item.z_min is not None else float(floor_z)
            top = float(item.z_max) if item.z_max is not None else bottom + 1.10 * upm
            leg_area = shape.buffer(0.03 * upm)
            inside = intersects_xy(leg_area, cloud[:, 0], cloud[:, 1])
            under_top = (cloud[:, 2] >= bottom + 0.01 * upm) & (
                cloud[:, 2] <= top - 0.01 * upm
            )
            leg_points = cloud[inside & under_top]
            if len(leg_points):
                fit["leg_points"] = leg_points.tolist()
        if fit != (item.fit or {}):
            item.fit = fit


def _front_line(
    points: np.ndarray, settings: FurnitureTidySettings, upm: float
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Robust tangent, normal and coordinate of a nearly straight measured counter front."""
    if len(points) < settings.kitchen_front_min_points:
        return None
    xy = points[:, :2]
    centre = np.median(xy, axis=0)
    try:
        _unused, _singular, axes = np.linalg.svd(xy - centre, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    tangent = axes[0]
    normal = np.asarray((-tangent[1], tangent[0]))
    residual = np.abs((xy - centre) @ normal)
    if (
        float(np.percentile(residual, 90))
        > settings.kitchen_front_line_tolerance_m * upm
    ):
        return None
    return tangent, normal, float(np.median(xy @ normal))


def _is_desk(item: Any, settings: FurnitureTidySettings) -> bool:
    words = f"{item.label or ''} {item.semantic_label or ''}".lower()
    return any(
        word in words for word in ("schreibtisch", "tisch", *settings.desk_labels)
    )


def _is_monitor(item: Any, settings: FurnitureTidySettings) -> bool:
    words = f"{item.label or ''} {item.semantic_label or ''}".lower()
    return any(word in words for word in settings.monitor_words)


def merge_bar_boards(
    items: list[Any],
    floor_z: float,
    upm: float,
    settings: FurnitureTidySettings,
    report: dict[str, Any],
) -> list[Any]:
    """Worktops lying at the level of a bar top over it are merged into the bar top; the base below keeps the front height."""
    level_tol = settings.same_level_m * upm
    bases = [
        item
        for item in items
        if _kind(item) == "kitchen_base" and item.z_max is not None
    ]
    fronts = []
    removed: set[str] = set()
    for bar in [
        item for item in items if _kind(item) == "bar_top" and item.z_max is not None
    ]:
        board = _polygon(bar.footprint)
        if board is None:
            continue
        merged_any = False
        for worktop in [
            item
            for item in items
            if _kind(item) == "worktop"
            and item.z_max is not None
            and item.id not in removed
        ]:
            shape = _polygon(worktop.footprint)
            if (
                shape is None
                or abs(float(worktop.z_max) - float(bar.z_max)) > level_tol
            ):
                continue
            if shape.intersection(board).area < 0.5 * shape.area:
                continue
            board = (
                _largest(
                    unary_union([board, shape])
                    .buffer(0.005 * upm, join_style=2)
                    .buffer(-0.005 * upm, join_style=2)
                )
                or board
            )
            removed.add(worktop.id)
            merged_any = True
            report.setdefault("bar_worktops_merged", []).append(
                {"bar": bar.id, "worktop": worktop.id}
            )
        if not merged_any:
            continue
        top = next(
            (solid for solid in bar.solids or [] if solid.get("role") == "top"), None
        )
        bottom = (
            float(top["z_min"]) if top is not None else float(bar.z_max) - 0.04 * upm
        )
        bar.footprint = _ring(board)
        solids = [solid for solid in bar.solids or [] if solid.get("role") != "support"]
        if top is not None:
            solids = [
                {**solid, "outline": _ring(board)} if solid is top else solid
                for solid in solids
            ]
        # the base cabinets below the board: front height of the other base runs (they are not raised to the board)
        if not fronts:
            low, high = settings.front_range_m
            fronts = [
                (float(item.z_max) - floor_z) / upm
                for item in bases
                if low <= (float(item.z_max) - floor_z) / upm <= high
            ]
        front = float(np.median(fronts)) if fronts else settings.front_default_m
        for base in bases:
            shape = _polygon(base.footprint)
            if shape is None or shape.intersection(board).area < 0.5 * shape.area:
                continue
            if float(base.z_max) - floor_z <= (front + settings.same_level_m) * upm:
                continue
            old = (float(base.z_max) - floor_z) / upm
            base.z_max = floor_z + front * upm
            base.solids = [
                {
                    **solid,
                    "z_max": min(float(solid.get("z_max", base.z_max)), base.z_max),
                }
                for solid in base.solids or []
            ]
            base.default_height_m = round(front, 3)
            support = _largest(shape.intersection(board))
            if support is not None and bottom - base.z_max >= 0.005 * upm:
                solids.append(
                    {
                        "type": "extrusion",
                        "role": "support",
                        "part_source": "measured",
                        "outline": _ring(support),
                        "z_min": float(base.z_max),
                        "z_max": bottom,
                    }
                )
            report.setdefault("bar_bases_lowered", []).append(
                {"base": base.id, "from_m": round(old, 3), "to_m": round(front, 3)}
            )
        bar.solids = solids
        bar.z_min = (
            min(float(solid["z_min"]) for solid in solids) if solids else bar.z_min
        )
    return [item for item in items if item.id not in removed]


def cut_kitchen_at_walls(
    items: list[Any],
    wall_area: Any,
    upm: float,
    settings: FurnitureTidySettings,
    report: dict[str, Any],
) -> None:
    """Kitchen units reaching a little into a wall body end at the wall face."""
    if wall_area is None or wall_area.is_empty:
        return
    for item in items:
        if _kind(item) not in _KITCHEN_KINDS:
            continue
        shape = _polygon(item.footprint)
        if shape is None:
            continue
        inside = shape.intersection(wall_area).area
        if inside <= 1e-4 * upm * upm or inside >= settings.max_wall_share * shape.area:
            continue
        cut = _largest(shape.difference(wall_area))
        if cut is None or cut.area < settings.min_piece_m2 * upm * upm:
            continue
        _set_outline(item, cut)
        report.setdefault("kitchen_cut_at_walls", []).append(
            {"id": item.id, "m2": round(inside / (upm * upm), 3)}
        )


def _translate_item(item: Any, dx: float, dy: float) -> None:
    """Move an item's plan geometry (footprint, parts, solids, mesh) by (dx, dy) local units."""
    def move(ring: Any) -> list[list[float]]:
        return [[float(p[0]) + dx, float(p[1]) + dy] for p in ring]

    item.footprint = move(item.footprint)
    for part in item.parts or []:
        if isinstance(part, dict) and part.get("footprint"):
            part["footprint"] = move(part["footprint"])
    for solid in item.solids or []:
        if not isinstance(solid, dict):
            continue
        if solid.get("outline"):
            solid["outline"] = move(solid["outline"])
        if solid.get("center") is not None and len(solid["center"]) >= 2:
            solid["center"] = [float(solid["center"][0]) + dx, float(solid["center"][1]) + dy, *list(solid["center"][2:])]
    mesh = item.mesh if isinstance(item.mesh, dict) else None
    if mesh and mesh.get("vertices"):
        mesh["vertices"] = [[float(v[0]) + dx, float(v[1]) + dy, *list(v[2:])] for v in mesh["vertices"]]


def _wall_escape(shape: Polygon, wall_area: Any, max_shift: float, directions: int = 24) -> tuple[float, float] | None:
    """Shortest translation (<= ``max_shift``) that takes ``shape`` out of ``wall_area`` (24 directions, bisection)."""
    from shapely.affinity import translate

    tolerance = 1e-4 * max(shape.area, 1e-12)
    best: tuple[float, float, float] | None = None
    for k in range(directions):
        angle = 2.0 * np.pi * k / directions
        ux, uy = float(np.cos(angle)), float(np.sin(angle))
        if translate(shape, ux * max_shift, uy * max_shift).intersection(wall_area).area > tolerance:
            continue
        low, high = 0.0, max_shift
        for _ in range(12):
            middle = 0.5 * (low + high)
            if translate(shape, ux * middle, uy * middle).intersection(wall_area).area > tolerance:
                low = middle
            else:
                high = middle
        if best is None or high < best[0]:
            best = (high, ux, uy)
    return None if best is None else (best[1] * best[0], best[2] * best[0])


_TABLE_LABELS = {"table", "desk", "dining table", "office table", "coffee table"}


def add_table_legs(items: list[Any], floor_z: float, upm: float, settings: FurnitureTidySettings, report: dict[str, Any]) -> None:
    """Standing tables / desks whose solids all hang above the floor get four prior legs below their top."""
    if not settings.table_prior_legs:
        return
    from shapely.geometry import Polygon

    from samcloud.assistant.edits_review_structure import build_structure

    for item in items:
        label = str(item.semantic_label or "").lower()
        solids = [s for s in (item.solids or []) if isinstance(s, dict) and s.get("z_min") is not None]
        if label not in _TABLE_LABELS or not solids or str(getattr(item, "mounting", "") or "standing") != "standing":
            continue
        bottom = min(float(s["z_min"]) for s in solids)
        if bottom - floor_z < 0.20 * upm or any(s.get("role") == "leg" for s in solids):
            continue
        tops = [s for s in solids if s.get("role") == "top"] or solids
        top = max(tops, key=lambda s: float(s["z_max"]))
        outline = top.get("outline") or item.footprint
        polygon = Polygon(outline)
        if not polygon.is_valid or polygon.area <= 0:
            continue
        legs = [s for s in build_structure("table", {"top_thickness_m": (float(top["z_max"]) - float(top["z_min"])) / upm},
                                           polygon, floor_z, float(top["z_max"]), upm) if s["role"] == "leg"]
        for leg in legs:
            leg["part_source"] = "prior"
        item.solids = list(item.solids) + legs
        item.z_min = floor_z
        item.mesh = None
        report.setdefault("table_prior_legs", []).append({"id": item.id, "label": label, "gap_m": round((bottom - floor_z) / upm, 3)})


def _is_measured_table(item: Any) -> bool:
    return (item.fit or {}).get("measured_by") == "office_furniture" and str(item.semantic_label or "").lower() in ("table", "desk")


def _stop_at_storage(shape: Polygon, shift: tuple[float, float], items: list[Any], item: Any, upm: float) -> tuple[float, float] | None:
    """The longest part of ``shift`` that does not push ``shape`` further into a cabinet, shelf or built-in; None for none."""
    from shapely.affinity import translate

    from samcloud.ortho.vector.office_furniture import _STORAGE

    storage = unary_union([polygon for other in items if other is not item and (other.fit or {}).get("carried_by") != item.id
                           and (other.layer == "A-EINB" or {str(other.semantic_label or "").lower(), str(other.label or "").lower()} & _STORAGE)
                           and (polygon := _polygon(other.footprint)) is not None])
    limit = shape.intersection(storage).area + 1e-4 * upm * upm

    def free(part: float) -> bool:
        return translate(shape, part * shift[0], part * shift[1]).intersection(storage).area <= limit

    if free(1.0):
        return shift
    low, high = 0.0, 1.0
    for _ in range(12):
        middle = (low + high) / 2
        low, high = (middle, high) if free(middle) else (low, middle)
    return None if low * np.hypot(*shift) < 0.005 * upm else (low * shift[0], low * shift[1])


def move_furniture_out_of_walls(
    items: list[Any],
    wall_area: Any,
    upm: float,
    settings: FurnitureTidySettings,
    report: dict[str, Any],
) -> None:
    """Items reaching into a wall body move out of it (kitchen units excluded: :func:`cut_kitchen_at_walls`).
    A measured table goes last and stops where it touches a storage piece."""
    if not settings.furniture_wall_shift or wall_area is None or wall_area.is_empty:
        return
    max_shift = float(settings.furniture_wall_max_shift_m) * upm
    for item in sorted(items, key=_is_measured_table):
        if _kind(item) in _KITCHEN_KINDS:
            continue
        shape = _polygon(item.footprint)
        if shape is None:
            continue
        inside = shape.intersection(wall_area).area
        if inside <= 1e-4 * upm * upm:
            continue
        if inside >= settings.max_wall_share * shape.area:
            report.setdefault("furniture_in_walls_left", []).append({"id": item.id, "m2": round(inside / (upm * upm), 3)})
            continue
        shift = _wall_escape(shape, wall_area, max_shift)
        if shift is None:
            report.setdefault("furniture_in_walls_left", []).append({"id": item.id, "m2": round(inside / (upm * upm), 3)})
            continue
        if _is_measured_table(item):
            shift = _stop_at_storage(shape, shift, items, item, upm)
            if shift is None:
                report.setdefault("furniture_in_walls_left", []).append({"id": item.id, "m2": round(inside / (upm * upm), 3)})
                continue
        _translate_item(item, shift[0], shift[1])
        report.setdefault("furniture_moved_out_of_walls", []).append(
            {"id": item.id, "label": item.semantic_label or item.label, "m2": round(inside / (upm * upm), 3),
             "shift_m": round(float(np.hypot(*shift)) / upm, 3)}
        )


def _clip_to_front(
    shape: Polygon, normal: np.ndarray, back: float, front: float
) -> Polygon | None:
    """Part of ``shape`` between its wall-side edge and the measured front-line coordinate."""
    reach = max(shape.length, 1.0) * 4.0
    tangent = np.asarray((-normal[1], normal[0]))
    band = Polygon(
        [
            normal * back - tangent * reach,
            normal * front - tangent * reach,
            normal * front + tangent * reach,
            normal * back + tangent * reach,
        ]
    )
    return _largest(shape.intersection(band))


def refit_kitchen_depth_from_front_points(
    items: list[Any],
    wall_area: Any,
    upm: float,
    settings: FurnitureTidySettings,
    report: dict[str, Any],
) -> None:
    """Shrink wall-backed counter bodies to their measured front face, retaining the clipped wall-side face.

    The front points are optional fit evidence (``front_face_points`` or ``front_points``).  The rule deliberately
    does nothing without a straight, sufficiently long front, so the old outline remains the conservative fallback.
    """
    if not settings.kitchen_front_depth_enabled:
        return
    changed: set[str] = set()
    min_depth, max_depth = (
        settings.kitchen_front_depth_min_m * upm,
        settings.kitchen_front_depth_max_m * upm,
    )
    min_reduction = settings.kitchen_front_min_reduction_m * upm
    for source in items:
        if _kind(source) not in _KITCHEN_DEPTH_KINDS:
            continue
        source_shape = _polygon(source.footprint)
        line = _front_line(
            _fit_points(source, ("front_face_points", "front_points")), settings, upm
        )
        axes = None if source_shape is None else _minimum_rectangle_axes(source_shape)
        if line is None or axes is None:
            continue
        tangent, normal, front = line
        long_axis, short_axis, long_length, old_depth = axes
        if abs(float(np.dot(tangent, long_axis))) < np.cos(
            np.deg2rad(settings.kitchen_front_angle_deg)
        ):
            continue
        point_span = float(
            np.ptp(
                _fit_points(source, ("front_face_points", "front_points"))[:, :2]
                @ tangent
            )
        )
        if point_span < settings.kitchen_front_min_span_share * long_length:
            continue
        # Choose the footprint side closest to the points as the front.  Its opposite side is already on the wall
        # face after ``cut_kitchen_at_walls``; when it still intersects a wall, the opt-in rule clips it unconditionally.
        values = np.asarray(source_shape.exterior.coords, dtype=float) @ normal
        low, high = float(values.min()), float(values.max())
        front = float(np.clip(front, low, high))
        if abs(front - low) <= abs(front - high):
            back = high
        else:
            back = low
        depth = abs(front - back)
        if not min_depth <= depth <= max_depth or old_depth - depth < min_reduction:
            continue
        for target in items:
            if target.id in changed or _kind(target) not in _KITCHEN_DEPTH_KINDS:
                continue
            shape = _polygon(target.footprint)
            if shape is None or shape.intersection(source_shape).area < 0.80 * min(
                shape.area, source_shape.area
            ):
                continue
            cut = _clip_to_front(shape, normal, min(back, front), max(back, front))
            if cut is None or cut.area < settings.min_piece_m2 * upm * upm:
                continue
            wall_overlap = 0.0
            if wall_area is not None and not wall_area.is_empty:
                wall_overlap = cut.intersection(wall_area).area
                if wall_overlap > 1e-9 * upm * upm:
                    cut = _largest(cut.difference(wall_area))
                    if cut is None or cut.area < settings.min_piece_m2 * upm * upm:
                        continue
            _set_outline(target, cut)
            changed.add(target.id)
            report.setdefault("kitchen_depth_from_front_points", []).append(
                {
                    "id": target.id,
                    "source": source.id,
                    "depth_m": round(depth / upm, 3),
                    "wall_clip_m2": round(wall_overlap / (upm * upm), 3),
                }
            )


def _end_value(shape: Polygon, axis: np.ndarray, direction: float) -> float:
    values = np.asarray(shape.exterior.coords, dtype=float) @ axis
    return float(values.max() if direction > 0 else values.min())


def _grow_at_end(shape: Polygon, axis: np.ndarray, normal: np.ndarray, end: float, new_end: float, slice_width: float) -> Polygon | None:
    """``shape`` continued along ``axis`` from ``end`` to ``new_end`` with its cross section (over ``slice_width``) at that end."""
    reach = max(shape.length, 1.0) * 4.0
    inner = end - float(np.sign(new_end - end)) * slice_width
    lo, hi = sorted((inner, end))
    probe = Polygon([tuple(axis * lo - normal * reach), tuple(axis * hi - normal * reach), tuple(axis * hi + normal * reach), tuple(axis * lo + normal * reach)])
    section = shape.intersection(probe)
    if section.is_empty:
        return None
    parts = [g for g in getattr(section, "geoms", [section]) if g.geom_type == "Polygon" and not g.is_empty]
    if not parts:
        return None
    values = np.asarray([c for g in parts for c in g.exterior.coords], dtype=float) @ normal
    a, b = sorted((end, new_end))
    low, high = float(values.min()), float(values.max())
    piece = Polygon([tuple(axis * a + normal * low), tuple(axis * b + normal * low), tuple(axis * b + normal * high), tuple(axis * a + normal * high)])
    return _largest(unary_union([shape, piece]).buffer(1e-6, join_style=2).buffer(-1e-6, join_style=2))


def extend_kitchen_run_ends(
    items: list[Any],
    points: np.ndarray | None,
    wall_area: Any,
    upm: float,
    settings: FurnitureTidySettings,
    report: dict[str, Any],
) -> None:
    """Continue a kitchen base (and the worktop / bar top lying on it) to the end of its measured front.

    ``points``: local scan points of all classes, z above the floor.  For each end of a base the stations beyond the drawn end
    are read along the base's long sides (within ``kitchen_run_ends_face_m`` of either side, over the front height); the
    end moves to the last station with front points before a gap of ``kitchen_run_ends_gap_m``, at most
    ``kitchen_run_ends_max_m``.  The extension never enters a wall body or another (non-kitchen) item.
    """
    if not settings.kitchen_run_ends_enabled or points is None or not len(points):
        return
    cloud = np.asarray(points, dtype=float)
    cloud = cloud[np.isfinite(cloud[:, :3]).all(axis=1)]
    step = settings.kitchen_run_ends_station_m * upm
    gap_stations = max(1, int(round(settings.kitchen_run_ends_gap_m / settings.kitchen_run_ends_station_m)))
    limit = settings.kitchen_run_ends_max_m * upm
    face_tol = settings.kitchen_run_ends_face_m * upm
    count = max(1, int(round(limit / step)))
    blockers = [shape for item in items for shape in [_polygon(item.footprint)] if shape is not None]
    for base in [item for item in items if _kind(item) == "kitchen_base"]:
        shape = _polygon(base.footprint)
        axes = None if shape is None else _minimum_rectangle_axes(shape)
        if axes is None:
            continue
        axis, normal, _length, _depth = axes
        height = (float(base.z_max) - float(base.z_min)) if base.z_max is not None and base.z_min is not None else 0.85 * upm
        bottom = 0.15 * upm
        in_height = (cloud[:, 2] >= bottom) & (cloud[:, 2] <= max(bottom + 0.10 * upm, height - 0.05 * upm))
        a = cloud[in_height, :2] @ axis
        c = cloud[in_height, :2] @ normal
        for direction in (-1.0, 1.0):
            end = _end_value(shape, axis, direction)
            # the long sides at this end (an L or notched base: its cross section near the end)
            grown_probe = _grow_at_end(shape, axis, normal, end, end + direction * 1e-3 * upm, 0.10 * upm)
            if grown_probe is None:
                continue
            section = np.asarray(grown_probe.exterior.coords, dtype=float)
            near = np.abs(section @ axis - end) <= 0.10 * upm
            across = section[near] @ normal if near.any() else section @ normal
            sides = [float(across.min()), float(across.max())]
            if wall_area is not None and not wall_area.is_empty:
                # a side standing at a wall is the wall-backed back of the run: the wall points along it are no front
                sides = [
                    side for side in sides
                    if LineString([tuple(axis * (end - direction * 0.30 * upm) + normal * side), tuple(axis * end + normal * side)])
                    .buffer(0.05 * upm).intersection(wall_area).area <= 0.10 * 0.30 * upm * 0.10 * upm
                ]
            if not sides:
                continue
            on_side = np.zeros(len(c), dtype=bool)
            for side in sides:
                on_side |= np.abs(c - side) <= face_tol
            beyond = direction * (a - end)
            stations = np.zeros(count, dtype=int)
            selected = on_side & (beyond > 0.0) & (beyond < limit)
            np.add.at(stations, np.minimum((beyond[selected] / step).astype(int), count - 1), 1)
            last, misses = -1, 0
            for index, number in enumerate(stations):
                if number >= settings.kitchen_run_ends_min_points:
                    last, misses = index, 0
                else:
                    misses += 1
                    if misses >= gap_stations:
                        break
            if last < 0:
                continue
            new_end = end + direction * (last + 1) * step
            grown = _grow_at_end(shape, axis, normal, end, new_end, 0.10 * upm)
            if grown is None:
                continue
            extension = grown.difference(shape)
            # the run stops at the first wall body or item that is not part of it (never runs into them)
            obstacles = [other for other in blockers if other.intersection(shape).area < 0.30 * min(other.area, shape.area)]
            if wall_area is not None and not wall_area.is_empty:
                obstacles.append(wall_area)
            for obstacle in obstacles:
                hit = extension.intersection(obstacle)
                if hit.is_empty or hit.area <= 1e-6 * upm * upm:
                    continue
                hit_values = np.asarray([xy for g in getattr(hit, "geoms", [hit]) if g.geom_type == "Polygon" for xy in g.exterior.coords], dtype=float)
                if not len(hit_values):
                    continue
                near_edge = float((hit_values @ axis).min() if direction > 0 else (hit_values @ axis).max())
                if direction * (near_edge - end) < direction * (new_end - end):
                    new_end = near_edge
            if direction * (new_end - end) < settings.kitchen_run_ends_min_m * upm:
                continue
            changed = []
            for item in items:
                if _kind(item) not in ("kitchen_base", "worktop", "bar_top"):
                    continue
                own = _polygon(item.footprint)
                if own is None:
                    continue
                own_end = _end_value(own, axis, direction)
                if abs(own_end - end) > 0.08 * upm or own.intersection(shape.buffer(0.02 * upm)).area < 0.30 * min(own.area, shape.area):
                    continue
                bigger = _grow_at_end(own, axis, normal, own_end, new_end, 0.10 * upm)
                if bigger is None:
                    continue
                item.footprint = _ring(bigger)
                solids = []
                for solid in item.solids or []:
                    outline = _polygon(solid.get("outline")) if isinstance(solid, dict) and solid.get("outline") else None
                    if outline is not None:
                        solid_end = _end_value(outline, axis, direction)
                        if abs(solid_end - own_end) <= 0.08 * upm:
                            grown_solid = _grow_at_end(outline, axis, normal, solid_end, new_end, 0.10 * upm)
                            if grown_solid is not None:
                                solid = {**solid, "outline": _ring(grown_solid)}
                    solids.append(solid)
                item.solids = solids
                changed.append(item.id)
            if changed:
                shape = _polygon(base.footprint) or shape
                report.setdefault("kitchen_run_ends", []).append(
                    {"base": base.id, "items": changed, "extended_m": round(abs(new_end - end) / upm, 3)}
                )


def _remove_support_for_base(
    solids: list[dict[str, Any]], base_shape: Polygon
) -> list[dict[str, Any]]:
    """Keep supports of other bar segments, but remove the full block made from this open segment."""
    kept = []
    for solid in solids:
        outline = _polygon(solid.get("outline")) if isinstance(solid, dict) else None
        if (
            solid.get("role") == "support"
            and outline is not None
            and outline.intersection(base_shape).area >= 0.95 * outline.area
        ):
            continue
        kept.append(solid)
    return kept


def open_bar_parts(
    items: list[Any],
    floor_z: float,
    upm: float,
    settings: FurnitureTidySettings,
    report: dict[str, Any],
) -> list[Any]:
    """Replace a base without low front evidence but with a measured vertical leg by a slab and that leg."""
    if not settings.kitchen_open_bar_enabled:
        return items
    removed: set[str] = set()
    for base in [
        item
        for item in items
        if _kind(item) == "kitchen_base" and item.z_min is not None
    ]:
        base_shape = _polygon(base.footprint)
        front_points = _fit_points(
            base, ("front_face_points", "front_points"), dimensions=3
        )
        leg_points = _fit_points(base, ("leg_points", "support_points"), dimensions=3)
        if (
            base_shape is None
            or len(leg_points) < settings.kitchen_open_bar_min_leg_points
        ):
            continue
        for bar in [
            item
            for item in items
            if _kind(item) == "bar_top" and item.z_max is not None
        ]:
            board = _polygon(bar.footprint)
            if (
                board is None
                or base_shape.intersection(board).area < 0.50 * base_shape.area
            ):
                continue
            top = next(
                (solid for solid in bar.solids or [] if solid.get("role") == "top"),
                None,
            )
            top_bottom = (
                float(top["z_min"])
                if top is not None
                else float(bar.z_max) - settings.kitchen_open_bar_slab_m * upm
            )
            clearance = settings.kitchen_open_bar_panel_clearance_m * upm
            if np.any(front_points[:, 2] < top_bottom - clearance):
                continue
            if (
                float(leg_points[:, 2].min()) > float(base.z_min) + clearance
                or float(leg_points[:, 2].max()) < top_bottom - clearance
            ):
                continue
            centre = np.median(leg_points[:, :2], axis=0)
            radius = settings.kitchen_open_bar_leg_radius_m * upm
            leg_outline = _ring(
                Point(float(centre[0]), float(centre[1])).buffer(radius, quad_segs=8)
            )
            solids = _remove_support_for_base(list(bar.solids or []), base_shape)
            if top is None:
                solids.append(
                    {
                        "type": "extrusion",
                        "role": "top",
                        "part_source": "measured",
                        "outline": _ring(board),
                        "z_min": top_bottom,
                        "z_max": float(bar.z_max),
                    }
                )
            solids.append(
                {
                    "type": "cylinder",
                    "role": "leg",
                    "part_source": "measured",
                    "outline": leg_outline,
                    "center": [float(centre[0]), float(centre[1])],
                    "radius": radius,
                    "z_min": float(base.z_min),
                    "z_max": top_bottom,
                }
            )
            bar.solids = solids
            bar.shape_source = "parametric"
            bar.z_min = min(float(solid["z_min"]) for solid in solids)
            removed.add(base.id)
            report.setdefault("kitchen_open_bars", []).append(
                {"bar": bar.id, "base": base.id, "legs": 1}
            )
            break
    return [item for item in items if item.id not in removed]


def desks_under_monitors(
    items: list[Any],
    hulls: list[dict[str, Any]],
    wall_area: Any,
    floor_z: float,
    upm: float,
    settings: FurnitureTidySettings,
    report: dict[str, Any],
) -> list[Any]:
    """A desk from the scan instances under monitors that stand at table height on nothing."""
    from samcloud.bim.plan_model import PlanFurniture

    tolerance = settings.desk_top_tolerance_m * upm
    low, high = settings.monitor_bottom_m
    loose = []
    tops: dict[str, tuple[Any, list[float]]] = {}
    for item in items:
        if (
            not _is_monitor(item, settings)
            or item.z_min is None
            or str(item.mounting or "") == "wall"
        ):
            continue
        bottom = float(item.z_min)
        if not low * upm <= bottom - floor_z <= high * upm:
            continue
        shape = _polygon(item.footprint)
        if shape is None:
            continue
        carriers = [
            other
            for other in items
            if other is not item
            and not _is_monitor(other, settings)
            and other.z_max is not None
            and float(other.z_max) >= bottom - tolerance
            and (o := _polygon(other.footprint)) is not None
            and o.buffer(0.05 * upm).intersection(shape).area >= 0.3 * shape.area
        ]
        for desk in carriers:
            # a desk measured with the monitors on it (instance box) has its top at the monitor bottom
            # (a height measured on the classified points stays: it is the one the plan text shows)
            if _is_desk(desk, settings) and float(desk.z_max) > bottom + tolerance and (desk.fit or {}).get("measured_by") != "office_furniture":
                tops.setdefault(desk.id, (desk, []))[1].append(bottom)
        if not carriers:
            loose.append((item, shape, bottom))
    for desk, bottoms in tops.values():
        top = float(np.median(bottoms))
        old = (float(desk.z_max) - floor_z) / upm
        desk.z_max = top
        desk.solids = [
            solid
            for solid in desk.solids or []
            if float(solid.get("z_min", floor_z)) < top
        ]
        desk.solids = [
            {**solid, "z_max": min(float(solid["z_max"]), top)} for solid in desk.solids
        ]
        desk.default_height_m = round((top - floor_z) / upm, 3)
        if desk.mesh:  # the monitors in the mesh are not part of the desk body
            desk.mesh = {**desk.mesh, "vertices": [[x, y, min(float(z), top)] for x, y, z in desk.mesh["vertices"]]}
        report.setdefault("desk_tops_lowered", []).append(
            {
                "id": desk.id,
                "from_m": round(old, 3),
                "to_m": round((top - floor_z) / upm, 3),
            }
        )
    if not loose:
        return items
    groups = _polygons_of(
        unary_union(
            [shape.buffer(settings.desk_reach_m * upm) for _item, shape, _b in loose]
        )
    )
    numbers = [
        int(item.id[1:])
        for item in items
        if str(item.id).startswith("F") and str(item.id)[1:].isdigit()
    ]
    next_number = max(numbers, default=0) + 1
    added = list(items)
    for group in groups:
        members = [
            (item, shape, bottom)
            for item, shape, bottom in loose
            if group.intersects(shape)
        ]
        top = float(np.median([bottom for _item, _shape, bottom in members]))
        desks = [
            h
            for h in hulls
            if str(h.get("label") or "") in settings.desk_labels
            and h.get("hull") is not None
            and abs(float(h["z_max"]) - top) <= tolerance
            and h["hull"].intersects(group)
        ]
        if not desks:
            report.setdefault("monitors_without_desk_evidence", []).extend(
                item.id for item, _s, _b in members
            )
            continue
        footprint = _aligned_box(
            unary_union([h["hull"] for h in desks]), _dominant_angle(wall_area)
        )
        if wall_area is not None and not wall_area.is_empty:
            footprint = footprint.difference(wall_area)
        footprint = _largest(footprint)
        if footprint is None or footprint.area < 0.10 * upm * upm:
            continue
        ring = _ring(footprint.simplify(0.01 * upm))
        board = settings.desk_board_m * upm
        instance_ids = {int(h["id"]) for h in desks}
        replaced: list[Any] = []
        if settings.desk_merge_existing:
            for other in added:
                if not _is_desk(other, settings) or _is_monitor(other, settings):
                    continue
                shape = _polygon(other.footprint)
                if shape is None:
                    continue
                shared = shape.intersection(footprint).area
                same_instance = other.instance_id is not None and int(other.instance_id) in instance_ids
                if same_instance or shared >= settings.desk_merge_overlap * min(shape.area, footprint.area):
                    replaced.append(other)
        if replaced:
            # the new desk keeps the id of the desk it replaces (stable ids); the replaced desks go
            identifier = min(str(item.id) for item in replaced)
            added = [item for item in added if not any(item is other for other in replaced)]
            report.setdefault("desks_merged", []).append({"id": identifier, "replaced": sorted(str(item.id) for item in replaced)})
        else:
            identifier = f"F{next_number:03d}"
            next_number += 1
        added.append(
            PlanFurniture(
                id=identifier,
                instance_id=int(max(desks, key=lambda h: h["hull"].area)["id"]),
                label="Schreibtisch",
                semantic_label="desk",
                catalogue_kind=None,
                layer="A-FURN",
                footprint=ring,
                z_min=floor_z,
                z_max=top,
                z_source="points",
                confidence=max((h.get("confidence") or 0.0) for h in desks) or None,
                default_height_m=round((top - floor_z) / upm, 3),
                solids=[
                    {
                        "type": "extrusion",
                        "role": "top",
                        "part_source": "measured",
                        "outline": ring,
                        "z_min": top - board,
                        "z_max": top,
                    }
                ],
                shape_source="parametric",
                mounting="standing",
                fit={
                    "added": True,
                    "family": "desk",
                    "evidence": "desk/table instances under monitors",
                    "instances": sorted(int(h["id"]) for h in desks),
                    "monitors": sorted(item.id for item, _s, _b in members),
                },
            )
        )
        report.setdefault("desks_added", []).append(
            {
                "id": identifier,
                "monitors": sorted(item.id for item, _s, _b in members),
                "top_m": round((top - floor_z) / upm, 3),
                "area_m2": round(footprint.area / (upm * upm), 2),
            }
        )
    return added


_KITCHEN_CONTEXT_KINDS = frozenset(
    {"kitchen_base", "worktop", "bar_top", "kitchen_sink", "cooktop", "tall_unit", "oven_tower", "upper_cabinet"}
)


def _is_appliance(item: Any, settings: FurnitureTidySettings) -> bool:
    words = f"{item.label or ''} {item.semantic_label or ''}".lower()
    return any(word in words for word in settings.appliance_words)


def _recon_points(item: Any) -> int | None:
    """Scan points the 3D reconstruction found for an item; None when it was not reconstructed or was added by a rule."""
    fit = item.fit if isinstance(item.fit, dict) else None
    if not fit or fit.get("added"):
        return None
    value = fit.get("points")
    if value is None:
        before = fit.get("before")
        value = before.get("points") if isinstance(before, dict) else None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def drop_unsupported_items(items: list[Any], settings: FurnitureTidySettings, report: dict[str, Any]) -> list[Any]:
    """Free-standing furniture without measured points (``drop_unsupported``)."""
    kept: list[Any] = []
    for item in items:
        points = _recon_points(item) if str(item.layer or "") == "A-FURN" else None
        if points is not None and points < settings.unsupported_min_points:
            report.setdefault("dropped_unsupported", []).append({"id": item.id, "label": item.label, "points": points})
            continue
        kept.append(item)
    return kept


def lone_appliances(items: list[Any], upm: float, settings: FurnitureTidySettings, report: dict[str, Any]) -> list[Any]:
    """Appliances standing away from every kitchen unit (``lone_appliances``): generic cabinet with points, else dropped."""
    kitchen = [
        shape
        for item in items
        if (_kind(item) in _KITCHEN_CONTEXT_KINDS or "kitchen" in str(item.semantic_label or "").lower())
        and not _is_appliance(item, settings)
        and (shape := _polygon(item.footprint)) is not None
    ]
    reach = settings.appliance_kitchen_reach_m * upm
    kitchen_union = unary_union(kitchen) if kitchen else None
    kept: list[Any] = []
    for item in items:
        if not _is_appliance(item, settings) or str(item.layer or "") != "A-FURN":
            kept.append(item)
            continue
        shape = _polygon(item.footprint)
        if shape is None or (kitchen_union is not None and kitchen_union.distance(shape) <= reach):
            kept.append(item)
            continue
        points = _recon_points(item)
        if points is not None and points < settings.unsupported_min_points:
            report.setdefault("appliances_dropped", []).append({"id": item.id, "label": item.label})
            continue
        report.setdefault("appliances_relabelled", []).append({"id": item.id, "from": item.label, "to": "Möbel"})
        item.label = "Möbel"
        item.semantic_label = "cabinet"
        item.catalogue_kind = None
        kept.append(item)
    return kept


def _dominant_angle(wall_area: Any) -> float:
    """Length-weighted direction (radians, modulo 90 deg) of the wall outline edges; 0 without walls."""
    if wall_area is None or wall_area.is_empty:
        return 0.0
    vector = np.zeros(2)
    for polygon in _polygons_of(wall_area):
        coords = np.asarray(polygon.exterior.coords, dtype=float)
        for start, end in zip(coords[:-1], coords[1:]):
            dx, dy = end - start
            length = float(np.hypot(dx, dy))
            if length > 0.0:
                angle = 4.0 * np.arctan2(dy, dx)  # modulo 90 deg
                vector += length * np.asarray((np.cos(angle), np.sin(angle)))
    return float(np.arctan2(vector[1], vector[0]) / 4.0) if np.any(vector) else 0.0


def _aligned_box(geometry: Any, angle: float) -> Polygon:
    """Bounding rectangle of ``geometry`` in the frame rotated by ``angle`` (the walls' directions)."""
    from shapely import affinity

    rotated = affinity.rotate(geometry, -angle, origin=(0.0, 0.0), use_radians=True)
    x0, y0, x1, y1 = rotated.bounds
    return affinity.rotate(
        Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]),
        angle,
        origin=(0.0, 0.0),
        use_radians=True,
    )


def _polygons_of(geometry: Any) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    return [g for g in getattr(geometry, "geoms", []) if g.geom_type == "Polygon"]


def tidy_plan_furniture(
    items: list[Any],
    hulls: list[dict[str, Any]],
    wall_area: Any,
    floor_z: float,
    upm: float,
    settings: FurnitureTidySettings | None = None,
    point_evidence_unavailable: str | None = None,
    kitchen_points: np.ndarray | None = None,
) -> tuple[list[Any], dict[str, Any]]:
    """All three rules; returns (items, report).  Never raises (a failing rule leaves the items as they were)."""
    settings = settings or _configured_settings()
    report: dict[str, Any] = {}
    if not settings.enabled:
        return items, report
    if point_evidence_unavailable and (
        settings.kitchen_front_depth_enabled or settings.kitchen_open_bar_enabled
    ):
        report["kitchen_point_evidence_unavailable"] = point_evidence_unavailable
    for name, rule in (
        (
            "bar",
            lambda current: merge_bar_boards(current, floor_z, upm, settings, report),
        ),
        (
            "run_ends",
            lambda current: (
                extend_kitchen_run_ends(current, kitchen_points, wall_area, upm, settings, report),
                current,
            )[1],
        ),
        (
            "walls",
            lambda current: (
                cut_kitchen_at_walls(current, wall_area, upm, settings, report),
                current,
            )[1],
        ),
        (
            "furniture_walls",
            lambda current: (
                move_furniture_out_of_walls(current, wall_area, upm, settings, report),
                current,
            )[1],
        ),
        (
            "depth",
            lambda current: (
                refit_kitchen_depth_from_front_points(
                    current, wall_area, upm, settings, report
                ),
                current,
            )[1],
        ),
        (
            "open_bar",
            lambda current: open_bar_parts(current, floor_z, upm, settings, report),
        ),
        (
            "desks",
            lambda current: desks_under_monitors(
                current, hulls, wall_area, floor_z, upm, settings, report
            ),
        ),
        (
            "table_legs",
            lambda current: (add_table_legs(current, floor_z, upm, settings, report), current)[1],
        ),
        (
            "appliances",
            lambda current: lone_appliances(current, upm, settings, report)
            if settings.lone_appliances
            else current,
        ),
        (
            "evidence",
            lambda current: drop_unsupported_items(current, settings, report)
            if settings.drop_unsupported
            else current,
        ),
    ):
        try:
            items = rule(items)
        except Exception as error:  # noqa: BLE001 - a tidy rule never fails the plan
            report.setdefault("errors", []).append(
                f"{name}: {type(error).__name__}: {error}"
            )
    return items, report


__all__ = [
    "FurnitureTidySettings",
    "attach_kitchen_point_evidence",
    "cut_kitchen_at_walls",
    "desks_under_monitors",
    "drop_unsupported_items",
    "extend_kitchen_run_ends",
    "lone_appliances",
    "merge_bar_boards",
    "move_furniture_out_of_walls",
    "add_table_legs",
    "open_bar_parts",
    "refit_kitchen_depth_from_front_points",
    "tidy_plan_furniture",
]
