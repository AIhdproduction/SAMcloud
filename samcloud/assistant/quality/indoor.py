# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Indoor quality checks on one storey's ``BuildingPlan`` (plan_model.json), its IFC scene and its exports.

Everything is read-only.  Geometry is in local plan units (``units_per_metre`` per metre); every threshold is given in
metres and scaled.  The IFC scene is rebuilt in memory with :func:`samcloud.bim.scene_builder.build_scene` (well under a
second), so floor / ceiling coverage is measured on exactly what the IFC export would write.  The DXF / IFC checks read
the last export files and say so when they are older than the plan.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.assistant.quality.common import (
    Skip, cross2, finite_points, id_list, mtime, plan_modelspace, polygon_of, ratio_score, result, turn_deg,
)
from samcloud.assistant.quality.model import Check

FAR_M = 50.0  # a vertex this far outside the storey is a broken outline (the IFC viewer frames kilometres)
EXTENT_MARGIN_M = 2.0

# ------------------------------------------------------------------------------------------------- rule tables
_FURNITURE_TOKENS: dict[str, tuple[str, ...]] = {
    "stove": ("stove", "cooktop", "hob", "herd", "kochfeld", "oven", "backofen", "oven tower", "oven_tower"),
    "kitchen_sink": ("kitchen sink", "kitchen_sink", "spüle", "spuele", "spülbecken"),
    "kitchen_unit": ("kitchen cabinet", "kitchen_base", "kitchen base", "worktop", "arbeitsplatte", "küchenzeile", "unterschrank",
                     "kitchen", "küche", "bar top", "bar_top"),
    "fridge": ("refrigerator", "fridge", "kühlschrank", "kuehlschrank"),
    "toilet": ("toilet", "wc", "wc_wall", "wc_floor", "klosett"),
    "washbasin": ("washbasin", "lavabo", "waschbecken", "waschtisch", "basin", "bathroom sink"),
    "bathtub": ("bathtub", "badewanne", "bath tub", "bathtub_"),
    "shower": ("shower", "dusche", "shower enclosure", "shower tray"),
    "bed": ("bed", "bett", "bed_double", "bed_single", "doppelbett", "einzelbett"),
    "desk": ("desk", "schreibtisch", "monitor", "computer", "computer monitor", "bürostuhl", "office chair"),
    "seating": ("sofa", "couch", "armchair", "sessel", "television", "tv", "fernseher", "coffee table", "couchtisch", "tv stand"),
    "wardrobe": ("wardrobe", "kleiderschrank"),
}

# room type -> (name keywords, required furniture tokens (any of), hard requirement?)
_ROOM_TYPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "kitchen": (("küche", "kueche", "kitchen", "kochen", "kochnische", "kitchenette"),
                ("stove", "kitchen_sink", "kitchen_unit", "fridge")),
    "wc": (("wc", "toilet", "toilette", "gäste-wc", "gaeste-wc", "guest wc", "powder room"), ("toilet", "washbasin")),
    "bath": (("bad", "badezimmer", "bath", "bathroom", "dusche", "shower", "duschbad", "nasszelle"),
             ("bathtub", "shower", "washbasin", "toilet")),
    "bedroom": (("schlafen", "schlafzimmer", "bedroom", "elternschlafzimmer", "master bedroom"), ("bed", "wardrobe")),
    "office": (("büro", "buero", "office", "arbeiten", "arbeitszimmer", "study"), ("desk",)),
}
# furniture token -> room types that may contain it (a room holding it must be named like one of them)
_FURNITURE_ROOM: dict[str, tuple[str, ...]] = {
    "bathtub": ("bath",), "shower": ("bath",), "toilet": ("bath", "wc"), "stove": ("kitchen",), "kitchen_sink": ("kitchen",),
}
_GENERIC_NAMES = {"", "raum", "zimmer", "room", "space", "unbenannt", "unnamed", "objekt", "object", "bereich", "area", "neu",
                  "new", "unknown", "unbekannt", "?"}

# furniture height rules: token -> (min height m, max height m) of the object itself
_HEIGHT_RULES: tuple[tuple[tuple[str, ...], float, float], ...] = (
    (("upper_cabinet", "upper cabinet", "oberschrank", "wall cabinet", "hängeschrank"), 0.2, 1.3),
    (("tall_unit", "tall unit", "hochschrank", "oven tower", "oven_tower", "wardrobe", "kleiderschrank", "bookcase", "bücherregal"), 1.0, 3.2),
    (("worktop", "arbeitsplatte"), 0.02, 1.2),
    (("kitchen cabinet", "kitchen_base", "unterschrank"), 0.4, 1.15),
    (("coffee table", "couchtisch"), 0.2, 0.75),
    (("dining table", "esstisch", "table", "tisch"), 0.4, 1.2),
    (("desk", "schreibtisch"), 0.5, 1.25),
    (("chair", "stuhl", "stool", "hocker", "bürostuhl"), 0.35, 1.35),
    (("sofa", "couch", "armchair", "sessel"), 0.3, 1.3),
    (("bed", "bett"), 0.2, 1.45),
    (("nightstand", "nachttisch", "chest of drawers", "kommode", "sideboard", "tv stand"), 0.25, 1.6),
    (("toilet", "wc"), 0.25, 1.0),
    (("bathtub", "badewanne"), 0.25, 0.85),
    (("refrigerator", "fridge", "kühlschrank"), 0.45, 2.3),
)


def _tokens(text: str, table: dict[str, tuple[str, ...]]) -> set[str]:
    lowered = f" {str(text or '').casefold().replace('_', ' ')} "
    found: set[str] = set()
    for token, words in table.items():
        for word in words:
            pattern = r"(?<![a-zäöüß])" + re.escape(word.casefold().replace("_", " ")) + r"(?![a-zäöüß])"
            if re.search(pattern, lowered):
                found.add(token)
                break
    return found


def furniture_tokens(item: Any) -> set[str]:
    text = " ".join(str(getattr(item, name, "") or "") for name in ("semantic_label", "label", "catalogue_kind"))
    tokens = _tokens(text, _FURNITURE_TOKENS)
    if "kitchen_sink" in tokens:
        tokens.discard("washbasin")
    return tokens


def room_types(name: str) -> set[str]:
    lowered = str(name or "").casefold()
    found: set[str] = set()
    for kind, (words, _required) in _ROOM_TYPES.items():
        for word in words:
            if re.search(r"(?<![a-zäöüß])" + re.escape(word) + r"(?![a-zäöüß])", lowered):
                found.add(kind)
                break
    return found


def height_rule(item: Any) -> tuple[float, float] | None:
    text = " ".join(str(getattr(item, name, "") or "") for name in ("catalogue_kind", "semantic_label", "label")).casefold()
    text = f" {text.replace('_', ' ')} "
    for words, low, high in _HEIGHT_RULES:
        for word in words:
            if re.search(r"(?<![a-zäöüß])" + re.escape(word.replace("_", " ")) + r"(?![a-zäöüß])", text):
                return low, high
    return None


# ------------------------------------------------------------------------------------------------------- context

@dataclass
class _Wall:
    id: str
    a: np.ndarray
    b: np.ndarray
    thickness: float  # local units
    kind: str
    height_m: float | None
    height_source: str
    body: Any  # shapely polygon (faces or centreline rectangle)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.b - self.a))

    @property
    def direction(self) -> np.ndarray:
        vector = self.b - self.a
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 0 else np.array([1.0, 0.0])


@dataclass
class IndoorContext:
    plan: Any
    project: Path | None = None
    scope: str = ""
    plan_file: Path | None = None
    notes: list[str] = field(default_factory=list)
    photos: bool | None = None  # photo realism: None = use what is measured, True = measure, False = never

    @cached_property
    def upm(self) -> float:
        try:
            value = float(self.plan.units_per_metre or 1.0)
        except (TypeError, ValueError):
            value = 1.0
        return value if math.isfinite(value) and value > 0 else 1.0

    def m(self, metres: float) -> float:
        return float(metres) * self.upm

    @cached_property
    def storey_height_m(self) -> float | None:
        if self.plan.ceiling_z is None:
            return None
        height = (float(self.plan.ceiling_z) - float(self.plan.floor_z)) / self.upm
        return height if height > 0 else None

    @cached_property
    def walls(self) -> list[_Wall]:
        from shapely.geometry import LineString, Polygon

        walls: list[_Wall] = []
        for wall in self.plan.walls:
            line = finite_points(wall.centreline)
            if len(line) < 2:
                continue
            a, b = line[0], line[-1]
            thickness = max(float(wall.thickness_m or 0.0), 0.02) * self.upm
            body = None
            face_a, face_b = finite_points(wall.face_a or []), finite_points(wall.face_b or [])
            if len(face_a) >= 2 and len(face_b) >= 2:
                try:
                    candidate = Polygon(np.vstack([face_a, face_b[::-1]]))
                    if candidate.is_valid and candidate.area > 0:
                        body = candidate
                except (TypeError, ValueError):
                    body = None
            if body is None:
                body = LineString([tuple(a), tuple(b)]).buffer(thickness / 2.0, cap_style=2)
            walls.append(_Wall(str(wall.id), a, b, thickness, str(wall.kind or ""), wall.height_m, str(wall.height_source or ""), body))
        return walls

    @cached_property
    def wall_by_id(self) -> dict[str, _Wall]:
        return {wall.id: wall for wall in self.walls}

    @cached_property
    def wall_union(self) -> Any:
        from shapely.ops import unary_union

        return unary_union([wall.body for wall in self.walls]) if self.walls else None

    @cached_property
    def rooms(self) -> list[tuple[Any, Any]]:
        """(room, valid polygon) for every room with a usable outline."""
        rows = []
        for room in self.plan.rooms:
            data = room.polygon if isinstance(room.polygon, dict) else {}
            polygon = polygon_of(data.get("exterior") or [], data.get("holes") or [])
            if polygon is not None and polygon.area > 0:
                rows.append((room, polygon))
        return rows

    @cached_property
    def room_union(self) -> Any:
        from shapely.ops import unary_union

        return unary_union([polygon for _room, polygon in self.rooms]) if self.rooms else None

    @cached_property
    def bounds(self) -> tuple[float, float, float, float] | None:
        try:
            from samcloud.bim.outline_guard import plan_bounds

            value = plan_bounds(self.plan)
            if value is not None:
                return tuple(float(v) for v in value)  # type: ignore[return-value]
        except Exception:  # noqa: BLE001 - W4's guard missing: own robust box below
            pass
        points = [p for wall in self.walls for p in (wall.a, wall.b)]
        if not points:
            return None
        array = np.asarray(points)
        return (float(array[:, 0].min()), float(array[:, 1].min()), float(array[:, 0].max()), float(array[:, 1].max()))

    @cached_property
    def scene(self) -> Any:
        from samcloud.bim.scene_builder import build_scene

        return build_scene(self.plan)

    @cached_property
    def cloud(self) -> Any:
        """The classified point cloud of the level in plan metres (samcloud.assistant.pointcloud.ProjectCloud, cached per
        project / plan frame) or None (no project, no cloud): the cloud checks are skipped then."""
        if self.project is None:
            return None
        try:
            from samcloud.assistant.pointcloud import ProjectCloud

            return ProjectCloud.load(self.project, self.scope, self.plan)
        except Exception as error:  # noqa: BLE001 - no cloud: the cloud checks are skipped, the reason is noted
            self.notes.append(f"no classified point cloud ({type(error).__name__}): the point-cloud checks are skipped")
            return None

    def room_at(self, point: np.ndarray, tolerance_m: float = 0.0) -> str | None:
        from shapely.geometry import Point

        probe = Point(float(point[0]), float(point[1]))
        best: tuple[float, str] | None = None
        for room, polygon in self.rooms:
            if polygon.contains(probe):
                return str(room.id)
            if tolerance_m > 0:
                distance = polygon.distance(probe)
                if distance <= self.m(tolerance_m) and (best is None or distance < best[0]):
                    best = (distance, str(room.id))
        return None if best is None else best[1]

    def room_of_furniture(self, item: Any) -> str | None:
        points = finite_points(item.footprint)
        if len(points) == 0:
            return None
        return self.room_at(points.mean(axis=0), tolerance_m=0.1)


def _floor_m(ctx: IndoorContext, room: Any) -> float:
    floor = room.floor_z if room.floor_z is not None else ctx.plan.floor_z
    return float(floor) / ctx.upm


def _ceiling_m(ctx: IndoorContext, room: Any) -> float | None:
    ceiling = room.ceiling_z if room.ceiling_z is not None else ctx.plan.ceiling_z
    return None if ceiling is None else float(ceiling) / ctx.upm


# ----------------------------------------------------------------------------------------------------- checks

def check_extent(ctx: IndoorContext) -> Check:
    bounds = ctx.bounds
    if bounds is None:
        raise Skip("the plan has no walls or rooms")
    margin = ctx.m(EXTENT_MARGIN_M)
    lo = np.array([bounds[0] - margin, bounds[1] - margin])
    hi = np.array([bounds[2] + margin, bounds[3] + margin])
    elements: list[tuple[str, np.ndarray]] = []
    for room in ctx.plan.rooms:
        data = room.polygon if isinstance(room.polygon, dict) else {}
        rings = [data.get("exterior") or []] + list(data.get("holes") or [])
        elements.append((str(room.id), np.vstack([np.asarray(r, float).reshape(-1, 2) for r in rings if len(r)]) if any(len(r) for r in rings) else np.zeros((0, 2))))
    for wall in ctx.plan.walls:
        elements.append((str(wall.id), np.asarray(wall.centreline, float).reshape(-1, 2)))
    for opening in ctx.plan.openings:
        elements.append((str(opening.id), np.asarray(opening.center, float).reshape(-1, 2)))
    for item in ctx.plan.furniture:
        elements.append((str(item.id), np.asarray(item.footprint, float).reshape(-1, 2)))
    for item in ctx.plan.ceiling_objects or []:
        if isinstance(item, dict) and item.get("footprint"):
            elements.append((str(item.get("id", "")), np.asarray(item["footprint"], float).reshape(-1, 2)))
    offenders: list[tuple[float, str]] = []
    for element_id, points in elements:
        if len(points) == 0:
            continue
        if not np.all(np.isfinite(points)):
            offenders.append((math.inf, element_id))
            continue
        beyond = np.maximum(lo - points, 0.0).max(axis=1).max(initial=0.0)
        beyond = max(float(beyond), float(np.maximum(points - hi, 0.0).max(initial=0.0)))
        if beyond > 0.0:
            offenders.append((beyond / ctx.upm + EXTENT_MARGIN_M, element_id))
    offenders.sort(reverse=True)
    worst = offenders[0][0] if offenders else 0.0
    total = max(len(elements), 1)
    if worst >= FAR_M:
        score = 0.0
    else:
        score = ratio_score(3 * len(offenders), total)
    details = "all geometry within 2 m of the storey's walls" if not offenders else (
        f"{len(offenders)} element(s) reach outside the storey: " + "; ".join(
            f"{element_id} {'non-finite' if not math.isfinite(distance) else f'{distance:.1f} m'} beyond the walls"
            for distance, element_id in offenders[:6]) + (" -- a spike vertex from a broken edit: repair that outline" if worst >= FAR_M else ""))
    return result("indoor.extent", score, not offenders, details, [e for _d, e in offenders],
                  metrics={"offenders": len(offenders), "worst_m": None if not math.isfinite(worst) else round(worst, 1), "elements": total})


def check_outline_clean(ctx: IndoorContext) -> Check:
    if not ctx.plan.rooms:
        raise Skip("the plan has no rooms")
    try:
        from samcloud.bim.outline_guard import outline_problems
    except Exception:  # noqa: BLE001
        outline_problems = None  # type: ignore[assignment]
    bad: list[str] = []
    texts: list[str] = []
    for room in ctx.plan.rooms:
        data = room.polygon if isinstance(room.polygon, dict) else {}
        problems: list[str] = []
        if outline_problems is not None:
            problems = [p for p in outline_problems(data, None, units_per_metre=ctx.upm) if "outside" not in p]
        polygon = polygon_of(data.get("exterior") or [], data.get("holes") or [])
        if polygon is None or polygon.area <= 0:
            problems.append("empty outline")
        else:
            area_m2 = polygon.area / ctx.upm ** 2
            compact = 4.0 * math.pi * polygon.area / max(polygon.length ** 2, 1e-12)
            if area_m2 < 0.5:
                problems.append(f"sliver room ({area_m2:.2f} m2)")
            elif compact < 0.04:
                problems.append(f"sliver-shaped room (compactness {compact:.3f})")
        if problems:
            bad.append(str(room.id))
            texts.append(f"{room.id}: {problems[0]}")
    details = "all room outlines clean" if not bad else f"{len(bad)} of {len(ctx.plan.rooms)} room outline(s) not clean: " + "; ".join(texts[:6])
    return result("indoor.outline_clean", ratio_score(len(bad), len(ctx.plan.rooms)), not bad, details, bad,
                  metrics={"rooms": len(ctx.plan.rooms), "bad": len(bad)})


def _scene_rooms(ctx: IndoorContext) -> tuple[list[tuple[Any, Any]], Any]:
    """(room, polygon in metres) and the scene."""
    from shapely import affinity

    if not ctx.rooms:
        raise Skip("the plan has no usable rooms")
    scale = 1.0 / ctx.upm
    rooms = [(room, affinity.scale(polygon, xfact=scale, yfact=scale, origin=(0.0, 0.0))) for room, polygon in ctx.rooms]
    return rooms, ctx.scene


def check_floor_closed(ctx: IndoorContext) -> Check:
    from shapely.ops import unary_union

    rooms, scene = _scene_rooms(ctx)
    slabs = []
    for element in scene.elements.values():
        if element.kind.value == "slab":
            polygon = polygon_of(element.params.outline, getattr(element.params, "openings", None) or [])
            if polygon is not None:
                slabs.append(polygon)
    union = unary_union(slabs) if slabs else None
    bad: list[str] = []
    coverages: list[float] = []
    texts: list[str] = []
    for room, polygon in rooms:
        coverage = 0.0 if union is None else float(polygon.intersection(union).area / polygon.area)
        coverages.append(min(coverage, 1.0))
        if coverage < 0.98:
            bad.append(str(room.id))
            texts.append(f"{room.id} {coverage * 100:.0f} %")
    score = float(np.mean(coverages)) if coverages else 1.0
    details = "every room has a closed floor slab" if not bad else "floor slab does not cover: " + ", ".join(texts[:8])
    return result("indoor.floor_closed", score if bad else 1.0, not bad, details, bad,
                  metrics={"rooms": len(rooms), "slabs": len(slabs), "min_coverage": round(min(coverages), 3) if coverages else None})


def check_ceiling_closed(ctx: IndoorContext) -> Check:
    from shapely.ops import unary_union

    rooms, scene = _scene_rooms(ctx)
    space_room: dict[str, str] = {}
    for element in scene.elements.values():
        if element.kind.value == "space":
            prop = element.properties.get("PlanRoomId")
            if prop is not None:
                space_room[element.id] = str(prop.value)
    pieces: dict[str, list[Any]] = {}
    for element in scene.elements.values():
        if element.kind.value == "ceiling":
            polygon = polygon_of(element.params.outline)
            if polygon is None:
                continue
            for space_id in element.space_ids:
                room_id = space_room.get(space_id)
                if room_id is not None:
                    pieces.setdefault(room_id, []).append(polygon)
    bad: list[str] = []
    values: list[float] = []
    texts: list[str] = []
    all_ceilings = [polygon_of(element.params.outline) for element in scene.elements.values() if element.kind.value == "ceiling"]
    all_ceilings = [item for item in all_ceilings if item is not None]
    for room, polygon in rooms:
        cover = pieces.get(str(room.id))
        coverage = 0.0 if not cover else float(polygon.intersection(unary_union(cover)).area / polygon.area)
        value = min(coverage / 0.95, 1.0)
        floor, ceiling = _floor_m(ctx, room), _ceiling_m(ctx, room)
        height = None if ceiling is None else ceiling - floor
        problem = None
        if coverage < 0.95:
            problem = f"{room.id} ceiling covers {coverage * 100:.0f} %"
        if height is None or not 1.9 <= height <= 6.0:
            value = min(value, 0.5)
            problem = (problem + ", " if problem else f"{room.id} ") + ("no ceiling height" if height is None else f"ceiling height {height:.2f} m")
        values.append(value)
        if problem:
            bad.append(str(room.id))
            texts.append(problem)
    room_score = float(np.mean(values)) if values else 1.0
    # the storey (v2): the floor slab is covered by ceilings everywhere, also above the wall heads (a closed storey
    # ceiling as built, not one ceiling per room with open strips over the walls)
    slabs = [polygon_of(element.params.outline, getattr(element.params, "openings", None) or [])
             for element in scene.elements.values() if element.kind.value == "slab"]
    slabs = [item for item in slabs if item is not None]
    storey_open = storey_area = None
    open_walls: list[str] = []
    score = room_score
    if slabs:
        storey = unary_union(slabs)
        storey_area = float(storey.area)
        gaps = storey if not all_ceilings else storey.difference(unary_union(all_ceilings))
        storey_open = float(gaps.area)
        share = storey_open / max(storey_area, 1e-9)
        storey_score = max(0.0, min(1.0, 1.0 - (share - STOREY_OPEN_SHARE) / STOREY_ZERO_SHARE))
        score = 0.4 * room_score + 0.6 * storey_score
        if share > STOREY_OPEN_SHARE:
            scale = 1.0 / ctx.upm
            from shapely import affinity

            for wall in ctx.walls:
                body = affinity.scale(wall.body, xfact=scale, yfact=scale, origin=(0.0, 0.0))
                if body.area > 0 and float(body.intersection(gaps).area) > 0.5 * body.area:
                    open_walls.append(wall.id)
            texts.append(f"the ceilings leave {storey_open:.1f} m2 ({share * 100:.0f} %) of the storey open"
                         + (f", above the heads of {id_list(open_walls, 6)}" if open_walls else "")
                         + ": close the ceiling over the walls (one storey ceiling as built)")
    passed = not bad and (storey_open is None or storey_open / max(storey_area or 1.0, 1e-9) <= STOREY_OPEN_SHARE)
    details = "every room and the whole storey have a closed ceiling at a plausible height" if passed else "; ".join(texts[-1:] + texts[:-1][:7])
    return result("indoor.ceiling_closed", score, passed, details, bad + open_walls,
                  metrics={"rooms": len(rooms), "rooms_with_ceiling": len(pieces), "room_score": round(room_score, 3),
                           "storey_m2": None if storey_area is None else round(storey_area, 2),
                           "storey_open_m2": None if storey_open is None else round(storey_open, 2)})


STOREY_OPEN_SHARE = 0.005  # a closed storey ceiling leaves at most 0.5 % of the floor slab open
STOREY_ZERO_SHARE = 0.15  # ... the storey part scores 0 at 15.5 % open


def _local_ceiling_m(ctx: IndoorContext, wall: _Wall) -> float | None:
    """The highest ceiling (above the room floor) of the rooms next to the wall; else the storey height."""
    best = None
    probe = wall.body.buffer(ctx.m(0.2))
    for room, polygon in ctx.rooms:
        if polygon.intersects(probe):
            ceiling = _ceiling_m(ctx, room)
            if ceiling is None:
                continue
            height = ceiling - _floor_m(ctx, room)
            best = height if best is None else max(best, height)
    return best if best is not None else ctx.storey_height_m


def check_walls_to_ceiling(ctx: IndoorContext) -> Check:
    if not ctx.walls:
        raise Skip("the plan has no walls")
    bad: list[str] = []
    texts: list[str] = []
    measured_low: list[str] = []
    for wall in ctx.walls:
        if wall.height_m is None:
            continue
        ceiling = _local_ceiling_m(ctx, wall)
        if ceiling is None:
            continue
        height = float(wall.height_m)
        if height < ceiling - 0.15:
            if wall.height_source in ("points", "assistant", "user"):
                measured_low.append(wall.id)
                continue
            bad.append(wall.id)
            texts.append(f"{wall.id} {height:.2f} m < ceiling {ceiling:.2f} m")
        elif height > ceiling + 0.30:
            bad.append(wall.id)
            texts.append(f"{wall.id} {height:.2f} m above the ceiling {ceiling:.2f} m")
    details = ("all walls reach the ceiling" if not bad else "; ".join(texts[:8]))
    if measured_low:
        details += f"; measured low walls (check with photos whether they continue to the ceiling behind furniture): {id_list(measured_low)}"
    return result("indoor.walls_to_ceiling", ratio_score(len(bad), len(ctx.walls)), not bad, details, bad,
                  metrics={"walls": len(ctx.walls), "bad": len(bad), "measured_low": len(measured_low)})


WALL_MIN_M, WALL_MAX_M, EXTERIOR_MIN_M, WALL_BOW_M = 0.05, 0.80, 0.10, 0.05


def check_wall_geometry(ctx: IndoorContext) -> Check:
    walls = list(ctx.plan.walls)
    if not walls:
        raise Skip("the plan has no walls")
    bad: list[str] = []
    texts: list[str] = []
    for wall in walls:
        line = finite_points(wall.centreline)
        problem = None
        if len(line) < 2 or float(np.linalg.norm(line[-1] - line[0])) <= 0.0:
            problem = "no usable centreline"
        else:
            a, b = line[0], line[-1]
            chord = (b - a) / float(np.linalg.norm(b - a))
            bow = max((abs(cross2(chord, p - a)) for p in line[1:-1]), default=0.0) / ctx.upm
            thickness = wall.thickness_m
            try:
                thickness = None if thickness is None else float(thickness)
            except (TypeError, ValueError):
                thickness = None
            if bow > WALL_BOW_M:
                problem = f"not straight (bends {bow:.2f} m off its axis)"
            elif thickness is None or not math.isfinite(thickness) or not WALL_MIN_M <= thickness <= WALL_MAX_M:
                problem = "no thickness" if thickness is None else f"thickness {thickness:.2f} m"
            elif str(wall.kind or "") == "exterior" and thickness < EXTERIOR_MIN_M:
                problem = f"exterior wall only {thickness:.2f} m thick"
        if problem:
            bad.append(str(wall.id))
            texts.append(f"{wall.id}: {problem}")
    details = "every wall is straight with a plausible thickness" if not bad else "; ".join(texts[:8])
    return result("indoor.wall_geometry", ratio_score(len(bad), len(walls)), not bad, details, bad,
                  metrics={"walls": len(walls), "bad": len(bad)})


def _opening_span(ctx: IndoorContext, opening: Any, extra_depth_m: float = 0.0) -> Any:
    from shapely.geometry import LineString

    centre = finite_points([opening.center])
    if len(centre) == 0:
        return None
    axis = np.array([math.cos(float(opening.axis_angle or 0.0)), math.sin(float(opening.axis_angle or 0.0))])
    half = ctx.m(max(float(opening.width_m or 0.0), 0.05)) / 2.0
    line = LineString([tuple(centre[0] - axis * half), tuple(centre[0] + axis * half)])
    depth = ctx.m(max(float(opening.wall_thickness_m or 0.1), 0.05)) / 2.0 + ctx.m(extra_depth_m)
    return line.buffer(depth, cap_style=2)


def check_rooms_enclosed(ctx: IndoorContext) -> Check:
    from shapely.ops import unary_union

    if not ctx.rooms:
        raise Skip("the plan has no usable rooms")
    supports = [wall.body.buffer(ctx.m(0.12)) for wall in ctx.walls]
    for opening in ctx.plan.openings:
        span = _opening_span(ctx, opening, 0.15)
        if span is not None:
            supports.append(span.buffer(ctx.m(0.05)))
    for column in ctx.plan.columns or []:
        outline = column.get("outline") or column.get("footprint") if isinstance(column, dict) else None
        polygon = polygon_of(outline) if outline else None
        if polygon is not None:
            supports.append(polygon.buffer(ctx.m(0.12)))
    support = unary_union(supports) if supports else None
    bad: list[str] = []
    texts: list[str] = []
    values: list[float] = []
    longest_all = 0.0
    for room, polygon in ctx.rooms:
        boundary = polygon.exterior
        length = float(boundary.length)
        if length <= 0:
            continue
        gaps = boundary if support is None else boundary.difference(support)
        for other, neighbour in ctx.rooms:  # a border shared with the next room divides one open space: no missing wall
            if other is not room and not gaps.is_empty and neighbour.distance(polygon) <= ctx.m(0.05):
                gaps = gaps.difference(neighbour.buffer(ctx.m(0.05)))
        pieces = [g for g in getattr(gaps, "geoms", [gaps]) if not g.is_empty]
        gap_lengths = [float(g.length) / ctx.upm for g in pieces if g.length / ctx.upm > 0.3]
        open_m = sum(gap_lengths)
        longest = max(gap_lengths, default=0.0)
        longest_all = max(longest_all, longest)
        values.append(max(0.0, 1.0 - open_m / (length / ctx.upm)))
        if longest > 1.0:
            bad.append(str(room.id))
            texts.append(f"{room.id} open for {open_m:.1f} m (longest gap {longest:.1f} m)")
    score = float(np.mean(values)) if values else 1.0
    details = "every room outline is closed by walls or openings" if not bad else "rooms not enclosed: " + "; ".join(texts[:6])
    return result("indoor.rooms_enclosed", score, not bad, details, bad,
                  metrics={"rooms": len(values), "longest_gap_m": round(longest_all, 2)})


def _english_name(room: Any) -> str | None:
    english = str(getattr(room, "name_en", "") or "").strip()
    if english:
        return english
    name = str(room.name or "").strip()
    if not name:
        return None
    try:
        from samcloud.dxf.text_language import translate_text
    except Exception:  # noqa: BLE001
        return None
    parts = [part.strip() for part in re.split(r"\s*/\s*", name) if part.strip()]
    translated = [translate_text(part, "en") for part in parts]
    if all(t != p or _is_same_word(p) for t, p in zip(translated, parts)):
        return " / ".join(translated)
    return None


def _is_same_word(text: str) -> bool:
    """Words that are the same in German and English (a translation that returns them unchanged is fine)."""
    return text.casefold() in {"wc", "büro", "sauna", "lift", "foyer", "loggia", "atelier", "studio", "hobby", "fitness"}


def _generic(name: str) -> bool:
    text = str(name or "").strip().casefold()
    return text in _GENERIC_NAMES or bool(re.fullmatch(r"(r|raum|room|zimmer)\s*[-_ ]?\d*", text))


def check_room_names(ctx: IndoorContext) -> Check:
    if not ctx.plan.rooms:
        raise Skip("the plan has no rooms")
    values: list[float] = []
    bad: list[str] = []
    texts: list[str] = []
    for room in ctx.plan.rooms:
        name = str(room.name or "").strip()
        english = _english_name(room)
        if not name:
            values.append(0.0)
            bad.append(str(room.id))
            texts.append(f"{room.id} has no name")
        elif _generic(name) or (english is not None and _generic(english)):
            values.append(0.5)
            bad.append(str(room.id))
            texts.append(f"{room.id} '{name}' is not specific")
        elif english is None:
            values.append(0.5)
            bad.append(str(room.id))
            texts.append(f"{room.id} '{name}' has no English name")
        else:
            values.append(1.0)
    details = "every room has a specific German and English name" if not bad else "; ".join(texts[:8])
    return result("indoor.room_names", float(np.mean(values)), not bad, details, bad, metrics={"rooms": len(values)})


def check_room_name_fits(ctx: IndoorContext) -> Check:
    if not ctx.rooms:
        raise Skip("the plan has no usable rooms")
    content: dict[str, set[str]] = {str(room.id): set() for room, _polygon in ctx.rooms}
    for item in ctx.plan.furniture:
        room_id = ctx.room_of_furniture(item)
        if room_id in content:
            content[room_id] |= furniture_tokens(item)
    bad: list[str] = []
    texts: list[str] = []
    for room, _polygon in ctx.rooms:
        tokens = content[str(room.id)]
        names = f"{room.name or ''} / {getattr(room, 'name_en', '') or ''}"
        kinds = room_types(names)
        problems: list[str] = []
        for kind in sorted(kinds):
            required = _ROOM_TYPES[kind][1]
            if "wc" == kind and "bath" in kinds:
                continue
            if not tokens & set(required):
                problems.append(f"named {kind} but has none of {'/'.join(required)}")
        for token, allowed in _FURNITURE_ROOM.items():
            if token in tokens and not kinds & set(allowed):
                problems.append(f"contains a {token.replace('_', ' ')} but is not named {' or '.join(allowed)}")
        if problems:
            bad.append(str(room.id))
            texts.append(f"{room.id} '{room.name}': {problems[0]}")
    details = "every room name fits its content" if not bad else "; ".join(texts[:6])
    return result("indoor.room_name_fits", ratio_score(len(bad), len(ctx.rooms)), not bad, details, bad,
                  metrics={"rooms": len(ctx.rooms), "bad": len(bad)})


def check_openings_in_walls(ctx: IndoorContext) -> Check:
    from shapely.geometry import Point
    from shapely.ops import unary_union

    openings = list(ctx.plan.openings)
    if not openings:
        raise Skip("the plan has no openings")
    bodies = unary_union([wall.body.buffer(ctx.m(0.05)) for wall in ctx.walls]) if ctx.walls else None
    bad: list[str] = []
    texts: list[str] = []
    for opening in openings:
        host = ctx.wall_by_id.get(str(opening.host_wall_id or ""))
        centre = finite_points([opening.center])
        if host is None:
            bad.append(str(opening.id))
            texts.append(f"{opening.id} ({opening.kind}) has no host wall")
            continue
        if len(centre) == 0:
            bad.append(str(opening.id))
            texts.append(f"{opening.id} has no centre")
            continue
        offset = abs(cross2(host.direction, centre[0] - host.a))
        if offset > host.thickness / 2.0 + ctx.m(0.10):
            bad.append(str(opening.id))
            texts.append(f"{opening.id} lies {(offset - host.thickness / 2) / ctx.upm:.2f} m beside its wall {host.id}")
            continue
        # the opening fills its wall over the full width: inside a wall body, or in the gap between two wall pieces
        # (walls are split at openings) -- both jambs must touch a wall
        axis = np.array([math.cos(float(opening.axis_angle or 0.0)), math.sin(float(opening.axis_angle or 0.0))])
        half = ctx.m(max(float(opening.width_m or 0.0), 0.05)) / 2.0
        loose = [side for side, sign in (("left", -1.0), ("right", 1.0))
                 if bodies is None or Point(*(centre[0] + sign * axis * half)).distance(bodies) > ctx.m(0.2)]
        if loose:
            bad.append(str(opening.id))
            texts.append(f"{opening.id} ({opening.kind}): the {' and '.join(loose)} jamb touches no wall")
    details = "every opening sits in its wall" if not bad else "; ".join(texts[:8])
    return result("indoor.openings_in_walls", ratio_score(len(bad), len(openings)), not bad, details, bad,
                  metrics={"openings": len(openings), "bad": len(bad)})


def _sides(ctx: IndoorContext, opening: Any) -> tuple[str | None, str | None] | None:
    centre = finite_points([opening.center])
    if len(centre) == 0:
        return None
    axis = np.array([math.cos(float(opening.axis_angle or 0.0)), math.sin(float(opening.axis_angle or 0.0))])
    normal = np.array([-axis[1], axis[0]])
    host = ctx.wall_by_id.get(str(opening.host_wall_id or ""))
    thickness = host.thickness if host is not None else ctx.m(max(float(opening.wall_thickness_m or 0.15), 0.05))
    reach = thickness / 2.0 + ctx.m(0.35)
    return ctx.room_at(centre[0] + normal * reach, 0.15), ctx.room_at(centre[0] - normal * reach, 0.15)


def check_doors_connect(ctx: IndoorContext) -> Check:
    doors = [item for item in ctx.plan.openings if str(item.kind) in ("door", "passage")]
    if not doors or not ctx.rooms:
        raise Skip("no doors or no rooms")
    bad: list[str] = []
    texts: list[str] = []
    for door in doors:
        sides = _sides(ctx, door)
        if sides is None:
            continue
        first, second = sides
        if first is not None and first == second:
            bad.append(str(door.id))
            texts.append(f"{door.id} has room {first} on both sides")
        elif first is None and second is None:
            bad.append(str(door.id))
            texts.append(f"{door.id} touches no room")
    details = "every door connects two spaces" if not bad else "; ".join(texts[:8])
    return result("indoor.doors_connect", ratio_score(len(bad), len(doors)), not bad, details, bad,
                  metrics={"doors": len(doors), "bad": len(bad)})


def check_windows_exterior(ctx: IndoorContext) -> Check:
    windows = [item for item in ctx.plan.openings if str(item.kind) == "window"]
    if not windows or not ctx.rooms:
        raise Skip("no windows or no rooms")
    bad: list[str] = []
    texts: list[str] = []
    for window in windows:
        host = ctx.wall_by_id.get(str(window.host_wall_id or ""))
        if host is not None and host.kind == "exterior":
            continue
        sides = _sides(ctx, window)
        if sides is None:
            continue
        first, second = sides
        if first is not None and second is not None:
            bad.append(str(window.id))
            texts.append(f"{window.id} has rooms on both sides ({first}, {second}): interior wall")
    details = "every window sits in an exterior wall" if not bad else "; ".join(texts[:8])
    return result("indoor.windows_exterior", ratio_score(len(bad), len(windows)), not bad, details, bad,
                  metrics={"windows": len(windows), "bad": len(bad)})


def check_furniture_clear_of_walls(ctx: IndoorContext) -> Check:
    items = list(ctx.plan.furniture)
    if not items or not ctx.walls:
        raise Skip("no furniture or no walls")
    union = ctx.wall_union
    bad: list[str] = []
    texts: list[str] = []
    counted = 0
    for item in items:
        polygon = polygon_of(item.footprint)
        if polygon is None or polygon.area / ctx.upm ** 2 < 0.02:
            continue
        counted += 1
        overlap = float(polygon.intersection(union).area)
        share = overlap / polygon.area
        if share > 0.10 and overlap / ctx.upm ** 2 > 0.01:
            bad.append(str(item.id))
            texts.append(f"{item.id} ({item.semantic_label or item.label}) {share * 100:.0f} % inside a wall")
    details = "no furniture cuts into a wall" if not bad else "; ".join(texts[:8])
    return result("indoor.furniture_clear_of_walls", ratio_score(len(bad), max(counted, 1)), not bad, details, bad,
                  metrics={"furniture": counted, "bad": len(bad)})


def check_furniture_heights(ctx: IndoorContext) -> Check:
    items = list(ctx.plan.furniture)
    if not items:
        raise Skip("the plan has no furniture")
    bad: list[str] = []
    texts: list[str] = []
    counted = 0
    for item in items:
        if item.z_min is None or item.z_max is None:
            continue
        counted += 1
        room_id = ctx.room_of_furniture(item)
        room = next((r for r, _p in ctx.rooms if str(r.id) == room_id), None)
        floor = _floor_m(ctx, room) if room is not None else float(ctx.plan.floor_z) / ctx.upm
        ceiling = (_ceiling_m(ctx, room) if room is not None else None) or (
            None if ctx.plan.ceiling_z is None else float(ctx.plan.ceiling_z) / ctx.upm)
        bottom, top = float(item.z_min) / ctx.upm, float(item.z_max) / ctx.upm
        height = top - bottom
        label = item.semantic_label or item.label or item.catalogue_kind or "object"
        problem = None
        if not math.isfinite(height) or height <= 0.0:
            problem = f"height {height:.2f} m"
        elif ceiling is not None and top > ceiling + 0.10:
            problem = f"top {top - floor:.2f} m above floor reaches above the ceiling ({ceiling - floor:.2f} m)"
        else:
            rule = height_rule(item)
            if rule is not None and not rule[0] <= height <= rule[1]:
                problem = f"{height:.2f} m high (expected {rule[0]:.2f}-{rule[1]:.2f} m)"
        if problem:
            bad.append(str(item.id))
            texts.append(f"{item.id} {label}: {problem}")
    if counted == 0:
        raise Skip("no furniture with a measured height")
    details = "all furniture heights plausible" if not bad else "; ".join(texts[:8])
    return result("indoor.furniture_heights", ratio_score(len(bad), counted), not bad, details, bad,
                  metrics={"furniture": counted, "bad": len(bad)})


def check_walls_no_duplicates(ctx: IndoorContext) -> Check:
    walls = ctx.walls
    if len(walls) < 2:
        raise Skip("fewer than two walls")
    pairs: list[tuple[str, str]] = []
    for i, first in enumerate(walls):
        for second in walls[i + 1:]:
            if abs(turn_deg(first.direction, second.direction)) % 180.0 > 5.0 and abs(turn_deg(first.direction, second.direction)) % 180.0 < 175.0:
                continue
            if not first.body.buffer(ctx.m(0.05)).intersects(second.body):
                continue
            # overlap along the first wall's axis
            axis = first.direction
            s0, s1 = sorted((float((second.a - first.a) @ axis), float((second.b - first.a) @ axis)))
            overlap = min(first.length, s1) - max(0.0, s0)
            shorter = min(first.length, second.length)
            if overlap <= ctx.m(0.3) or overlap < 0.5 * shorter:
                continue
            lateral = abs(cross2(axis, (second.a + second.b) / 2.0 - first.a))
            if lateral <= (first.thickness + second.thickness) / 2.0 * 0.8 + ctx.m(0.02):
                pairs.append((first.id, second.id))
    ids = sorted({item for pair in pairs for item in pair})
    details = "no duplicate walls" if not pairs else "overlapping walls on one line: " + "; ".join(f"{a}+{b}" for a, b in pairs[:8])
    return result("indoor.walls_no_duplicates", ratio_score(len(ids), len(walls)), not pairs, details, ids,
                  metrics={"walls": len(walls), "pairs": len(pairs)})


def check_walls_no_stubs(ctx: IndoorContext) -> Check:
    walls = ctx.walls
    if not walls:
        raise Skip("the plan has no walls")
    from shapely.geometry import Point

    bad: list[str] = []
    texts: list[str] = []
    for wall in walls:
        length_m = wall.length / ctx.upm
        if length_m >= 0.6:
            continue
        if length_m < 0.25:
            bad.append(wall.id)
            texts.append(f"{wall.id} only {length_m:.2f} m long")
            continue
        others = [other.body for other in walls if other.id != wall.id]
        free = all(not any(Point(tuple(end)).distance(body) <= ctx.m(0.15) for body in others) for end in (wall.a, wall.b))
        if free:
            bad.append(wall.id)
            texts.append(f"{wall.id} {length_m:.2f} m touches no other wall")
    details = "no wall stubs" if not bad else "; ".join(texts[:8])
    return result("indoor.walls_no_stubs", ratio_score(len(bad), len(walls)), not bad, details, bad,
                  metrics={"walls": len(walls), "bad": len(bad)})


# ------------------------------------------------------------------------------------------------- export checks

def _dxf_texts(path: Path, plan: Any) -> list[tuple[str, str, np.ndarray]]:
    """(layer, text, point) of every TEXT / MTEXT and every INSERT attribute (``LABEL`` first) in model space."""
    rows: list[tuple[str, str, np.ndarray]] = []
    for entity in plan_modelspace(path, plan):
        kind = entity.dxftype()
        try:
            if kind == "TEXT":
                rows.append((entity.dxf.layer, str(entity.dxf.text), np.asarray(entity.dxf.insert, float)[:2]))
            elif kind == "MTEXT":
                rows.append((entity.dxf.layer, str(entity.plain_text()), np.asarray(entity.dxf.insert, float)[:2]))
            elif kind == "INSERT" and entity.attribs:
                texts = {a.dxf.tag: str(a.dxf.text) for a in entity.attribs}
                text = texts.get("LABEL") or next((v for v in texts.values() if v), "")
                if text:
                    rows.append((entity.dxf.layer, text, np.asarray(entity.dxf.insert, float)[:2]))
        except Exception:  # noqa: BLE001 - one odd entity does not stop the check
            continue
    return rows


def _current_language() -> str | None:
    try:
        from samcloud.dxf.text_language import current_dxf_language

        return current_dxf_language()
    except Exception:  # noqa: BLE001
        return None


def _normalized_language(value: Any) -> str | None:
    try:
        from samcloud.dxf.text_language import normalize_dxf_language

        return normalize_dxf_language(value) if value else None
    except Exception:  # noqa: BLE001
        return None


def _file_language(path: Path) -> str | None:
    try:
        from samcloud.dxf.text_language import dxf_file_language

        return dxf_file_language(path)
    except Exception:  # noqa: BLE001
        return None


def check_dxf_labels(ctx: IndoorContext) -> Check:
    if ctx.project is None:
        raise Skip("no project directory")
    export_dir = ctx.project / "products" / "dxf" / "export"
    info_path = export_dir / "last_export.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Skip("no DXF export yet") from None
    if str(info.get("level") or ctx.scope) != str(ctx.scope):
        raise Skip(f"the last DXF export is of level {info.get('level')}")
    files = [Path(item) for item in info.get("files") or []]
    files = [item if item.is_absolute() else export_dir / item for item in files]
    files = [item for item in files if item.is_file()]
    if not files:
        raise Skip("the exported DXF file is missing")
    path = next((item for item in files if item.name.endswith("_clean.dxf")), files[0])
    rows = _dxf_texts(path, ctx.plan)
    if ctx.plan_file is not None and (mtime(path) or 0.0) < (mtime(ctx.plan_file) or 0.0):
        ctx.notes.append("the DXF export is older than plan_model.json: the label check reads the last export")
    from shapely.geometry import Point

    missing: list[str] = []
    room_hits = door_hits = window_hits = 0
    for room, polygon in ctx.rooms:
        names = {str(room.name or "").strip().casefold(), str(getattr(room, "name_en", "") or "").strip().casefold()} - {""}
        zone = polygon.buffer(ctx.m(0.3))
        found = any(
            (("m²" in text or "m2" in text) or any(n and n in text.casefold() for n in names)) and zone.contains(Point(*point))
            for _layer, text, point in rows
        )
        room_hits += int(found)
        if not found:
            missing.append(str(room.id))
    doors = [item for item in ctx.plan.openings if str(item.kind) in ("door", "passage")]
    windows = [item for item in ctx.plan.openings if str(item.kind) == "window"]
    for group, layer_word in ((doors, "DOOR"), (windows, "WIND")):
        for opening in group:
            centre = finite_points([opening.center])
            reach = ctx.m(max(float(opening.width_m or 0.0), 0.5) / 2.0 + 0.8)
            found = any(
                layer_word in str(layer).upper() and re.search(r"[A-Za-zÄÖÜäöü]{2,}", text)
                and (len(centre) == 0 or float(np.linalg.norm(point - centre[0])) <= reach)
                for layer, text, point in rows
            )
            if layer_word == "DOOR":
                door_hits += int(found)
            else:
                window_hits += int(found)
            if not found:
                missing.append(str(opening.id))
    parts = [(len(ctx.rooms), room_hits, 0.5), (len(doors), door_hits, 0.25), (len(windows), window_hits, 0.25)]
    weight = sum(w for n, _h, w in parts if n)
    score = sum(w * h / n for n, h, w in parts if n) / weight if weight else 1.0
    ui_language = _current_language()
    # the language asked for this export (recorded by the export); an export without one asks for the UI language
    requested = _normalized_language(info.get("language")) or ui_language
    # the language the file holds: a relabel sidecar, else the recorded one, else the pipeline texts (German)
    exported = _file_language(path) or _normalized_language(info.get("language")) or "de"
    language_ok = requested is None or exported == requested
    if not language_ok:
        score *= 0.6
    texts = []
    if missing:
        texts.append(f"unlabelled: {id_list(missing)}")
    if not language_ok:
        texts.append(f"DXF labels are in '{exported}', the export asked for '{requested}'")
    details = "rooms, doors and windows are labelled in the requested language" if not texts else "; ".join(texts)
    return result("indoor.dxf_labels", score, not missing and language_ok, details, missing,
                  metrics={"rooms": [len(ctx.rooms), room_hits], "doors": [len(doors), door_hits], "windows": [len(windows), window_hits],
                           "language": exported, "requested_language": requested, "ui_language": ui_language,
                           "untranslated": len(info.get("untranslated") or [])})


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def check_ifc_valid(ctx: IndoorContext) -> Check:
    if ctx.project is None:
        raise Skip("no project directory")
    level_dir = ctx.project / "products" / "bim" / str(ctx.scope)
    try:
        export = json.loads((level_dir / "export.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Skip("no IFC export yet") from None
    ifc_name = str(export.get("ifc") or "")
    validation_path = level_dir / (Path(ifc_name).stem + ".validation.json") if ifc_name else None
    validation: dict[str, Any] = {}
    if validation_path is not None and validation_path.is_file():
        try:
            validation = json.loads(validation_path.read_text(encoding="utf-8"))
        except ValueError:
            validation = {}
    qa: dict[str, Any] = {}
    try:
        qa = json.loads((level_dir / "qa.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        qa = {}
    if not validation and not qa:
        raise Skip("no IFC validation report")
    express = len(validation.get("express_findings") or [])
    ids = len(validation.get("ids_failures") or [])
    mismatches: list[str] = []
    consistency = qa.get("consistency") or {}
    pairs = (("spaces", "ifc_spaces", "plan_rooms"), ("doors", "ifc", "plan_with_host"), ("windows", "ifc", "plan_with_host"),
             ("openings", "ifc_opening_elements", "plan_with_host"), ("furniture", "ifc", "plan"))
    for key, ifc_key, plan_key in pairs:
        entry = consistency.get(key)
        if isinstance(entry, dict) and ifc_key in entry and plan_key in entry and entry[ifc_key] != entry[plan_key]:
            mismatches.append(f"{key} plan {entry[plan_key]} vs IFC {entry[ifc_key]}")
    repaired = [w for w in (qa.get("warnings") or []) if isinstance(w, str) and ("outline repaired" in w or "extent_guard" in w)]
    score = max(0.0, 1.0 - 0.25 * min(express, 4) - 0.25 * min(ids, 4) - 0.1 * len(mismatches) - 0.15 * min(len(repaired), 2))
    if ctx.plan_file is not None and export.get("plan_model_sha256") and _sha256(ctx.plan_file) != export.get("plan_model_sha256"):
        ctx.notes.append("the IFC export was made from another plan_model.json than the current one")
    texts = []
    if express:
        texts.append(f"{express} EXPRESS finding(s)")
    if ids:
        texts.append(f"{ids} IDS failure(s)")
    texts.extend(mismatches[:4])
    texts.extend(f"export guard: {w[:120]}" for w in repaired[:2])
    details = "IFC valid (0 EXPRESS, 0 IDS failures, counts agree)" if not texts else "; ".join(texts)
    return result("indoor.ifc_valid", score, not texts, details, [],
                  metrics={"express": express, "ids": ids, "mismatches": len(mismatches), "repaired": len(repaired)})


FUNCTIONS = {
    "indoor.extent": check_extent,
    "indoor.outline_clean": check_outline_clean,
    "indoor.floor_closed": check_floor_closed,
    "indoor.ceiling_closed": check_ceiling_closed,
    "indoor.walls_to_ceiling": check_walls_to_ceiling,
    "indoor.wall_geometry": check_wall_geometry,
    "indoor.rooms_enclosed": check_rooms_enclosed,
    "indoor.room_names": check_room_names,
    "indoor.room_name_fits": check_room_name_fits,
    "indoor.openings_in_walls": check_openings_in_walls,
    "indoor.doors_connect": check_doors_connect,
    "indoor.windows_exterior": check_windows_exterior,
    "indoor.furniture_clear_of_walls": check_furniture_clear_of_walls,
    "indoor.furniture_heights": check_furniture_heights,
    "indoor.walls_no_duplicates": check_walls_no_duplicates,
    "indoor.walls_no_stubs": check_walls_no_stubs,
    "indoor.dxf_labels": check_dxf_labels,
    "indoor.ifc_valid": check_ifc_valid,
}


def _register_v2() -> None:
    """The v2 checks (point cloud, layout, exports) live in their own modules."""
    from samcloud.assistant.quality import indoor_fit, indoor_layout

    FUNCTIONS.update({
        "indoor.facade_alignment": indoor_fit.check_facade_alignment,
        "indoor.wall_face_fit": indoor_fit.check_wall_face_fit,
        "indoor.furniture_overlap": indoor_layout.check_furniture_overlap,
        "indoor.kitchen_plausible": indoor_layout.check_kitchen_plausible,
        "indoor.cloud_coverage": indoor_fit.check_cloud_coverage,
        "indoor.missing_furniture": indoor_fit.check_missing_furniture,
        "indoor.dxf_ifc_match": indoor_layout.check_dxf_ifc_match,
        "indoor.shape_fidelity": indoor_fit.check_shape_fidelity,
    })
    from samcloud.assistant.quality import realism_checks

    FUNCTIONS.update(realism_checks.INDOOR_FUNCTIONS)
    from samcloud.assistant.quality import indoor_closure

    FUNCTIONS["indoor.walls_closed_3d"] = indoor_closure.check_walls_closed_3d


_register_v2()


def load_plan(project: Path | None, scope: str, plan: Any = None) -> tuple[Any, Path | None]:
    """The plan to score: the given one (BuildingPlan or its dict), else ``plan_model.json`` of the level."""
    from samcloud.bim.plan_model import BuildingPlan, load_plan_model

    path: Path | None = None
    if project is not None:
        try:
            from samcloud.assistant.paths import plan_model_path

            path = plan_model_path(project, scope)
        except Exception:  # noqa: BLE001 - the ortho path rules are unavailable: the usual layout
            path = Path(project) / "products" / "dxf" / str(scope) / "ortho" / "plan_model.json"
    if plan is not None:
        return (BuildingPlan.from_dict(plan) if isinstance(plan, dict) else plan), path
    if path is None or not path.is_file():
        raise FileNotFoundError(f"no plan_model.json for level {scope}")
    return load_plan_model(path), path


__all__ = ["FUNCTIONS", "IndoorContext", "furniture_tokens", "height_rule", "load_plan", "room_types"]
