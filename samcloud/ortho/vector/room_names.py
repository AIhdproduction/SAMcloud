# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Semantic room names (Bad, Küche, Schlafen, Wohnen ...) from the fixtures inside a room."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from shapely.geometry import Point, Polygon

SANITARY_TAGS = frozenset({"toilet", "washbasin", "bathtub", "shower"})

_WORD_TAGS: dict[str, str] = {
    "wc": "toilet", "toilet": "toilet", "wc_wall": "toilet",
    "washbasin": "washbasin", "lavabo": "washbasin", "waschbecken": "washbasin",
    "bathtub": "bathtub", "badewanne": "bathtub",
    "shower": "shower", "shower tray": "shower", "dusche": "shower",
    "kitchen counter": "kitchen", "kitchen cabinet": "kitchen", "cooktop": "kitchen", "stove": "kitchen", "sink": "kitchen",
    "kitchen sink": "kitchen", "küche": "kitchen", "herd": "kitchen", "spüle": "kitchen",
    "bed": "bed", "bett": "bed", "mattress": "bed",
    "wardrobe": "wardrobe", "schrank": "wardrobe", "kleiderschrank": "wardrobe",
    "sofa": "living", "couch": "living", "tv": "living", "armchair": "living", "sessel": "living",
    "dining table": "dining", "esstisch": "dining", "table": "dining", "tisch": "dining",
    "desk": "office", "schreibtisch": "office", "monitor": "office", "computer": "office", "bildschirm": "office",
}
_BLOCK_PREFIX_TAGS = (
    ("WC_WALL", "toilet"), ("WASHBASIN", "washbasin"), ("BATHTUB", "bathtub"), ("SHOWER", "shower"),
    ("COOKTOP", "kitchen"), ("KITCHEN_", "kitchen"), ("BED_", "bed"), ("WARDROBE", "wardrobe"), ("SOFA", "living"), ("TABLE_DINING", "dining"),
)


@dataclass(frozen=True, slots=True)
class RoomNameSettings:
    """Room labelling thresholds (metric)."""

    min_room_area_m2: float = 2.0
    guest_wc_max_area_m2: float = 4.0
    bath_max_area_m2: float = 15.0  # a larger room with sanitary fixtures is named by its other contents (open plan next to a bath is no bath)
    hall_max_area_m2: float = 15.0
    hall_min_doors: int = 3
    small_hall_min_doors: int = 2  # a floor cell below min_room_area_m2 that two doors open into (a cell between doors) is a hall, never lost floor
    min_hall_area_m2: float = 0.5  # a smaller room than min_room_area_m2 is kept when it is a hall (corridor between doors)
    office_min_items: int = 2  # desks / monitors needed before a room is named "Büro"
    kitchen_min_items: int = 2  # kitchen items (sink, hob, counter ...) needed before a room is named "Küche" (one upper cabinet at a door of a room with a bed is no kitchen)


@dataclass(frozen=True, slots=True)
class RoomName:
    """Name decision for one room polygon."""

    name: str | None
    area_m2: float
    keep: bool
    tags: frozenset[str]


def tag_for_name(name: str) -> str | None:
    """Map a block name, German display name or English fine label to a semantic tag."""
    text = str(name or "").strip()
    upper = text.upper()
    for prefix, tag in _BLOCK_PREFIX_TAGS:
        if upper.startswith(prefix):
            return tag
    key = text.lower().split(" h=")[0].strip()
    return _WORD_TAGS.get(key)


USE_TAGS = ("kitchen", "bed", "office", "living")  # fixtures of different room uses: two of them in one room = ambiguous


def classify_room(tags: Iterable[str], area_m2: float, settings: RoomNameSettings = RoomNameSettings(), advisor=None) -> str | None:
    """Return the semantic room name for a set of fixture tags, or None without evidence.

    Fixtures of two uses (``USE_TAGS``) without sanitary evidence (e.g. a bed and a desk: "Schlafen" or "Büro") go to the run's AI advisor
    (``advisor`` or :func:`samcloud.assistant.advisor.current`); without an answer the fixed order below decides."""
    found = set(tags)
    name = _classify_rule(found, area_m2, settings)
    if name is None or found & SANITARY_TAGS:
        return name
    from samcloud.assistant.advisor import resolve

    uses = [tag for tag in USE_TAGS if tag in found and not (tag == "living" and "kitchen" in found)]  # kitchen + living is one name
    ai = resolve(advisor) if len(uses) >= 2 else None
    if ai is None:
        return name
    options = sorted({_classify_rule({tag}, area_m2, settings) for tag in uses} | {name})
    choice = ai.ask("room_type", "Which room type fits this room best? Fixtures found in it: " + ", ".join(sorted(found)) + ".",
                    options, default=name, context={"area_m2": round(float(area_m2), 1), "fixtures": sorted(found)})
    return choice or name


def _classify_rule(found: set[str], area_m2: float, settings: RoomNameSettings) -> str | None:
    """The fixed-order rule of :func:`classify_room` (no AI)."""
    if found & SANITARY_TAGS and area_m2 <= settings.bath_max_area_m2:
        if found & {"bathtub", "shower"}:
            return "Bad"
        if "toilet" in found and area_m2 < settings.guest_wc_max_area_m2:
            return "Gäste-WC"
        return "Bad"
    if "kitchen" in found:
        if "living" in found:
            return "Wohnen / Küche"
        return "Küche / Essen" if "dining" in found else "Küche"
    if "bed" in found:
        return "Schlafen"
    if "office" in found:
        return "Büro"
    if "wardrobe" in found:
        return "Zimmer"
    if "living" in found:
        return "Wohnen"
    if "dining" in found:
        return "Essen"
    return None


def room_label_text(name: str, area_m2: float) -> str:
    """Room text format, e.g. ``Küche  12.4 m²`` (two spaces before the area)."""
    return f"{name}  {area_m2:.1f} m²"


def name_rooms(
    rooms: list[Polygon],
    tagged_points: Iterable[tuple[tuple[float, float], str]],
    units_per_metre: float,
    settings: RoomNameSettings = RoomNameSettings(),
) -> list[RoomName]:
    """Name every room from the tagged fixture points inside it.

    A room below ``min_room_area_m2`` without sanitary evidence is not a real
    room (for example the inside of a wardrobe niche): ``keep`` is False.
    """
    upm = max(float(units_per_metre), 1e-9)
    points = [(Point(float(x), float(y)), tag) for (x, y), tag in tagged_points]
    result: list[RoomName] = []
    for polygon in rooms:
        area = polygon.area / (upm * upm)
        zone = polygon.buffer(0.05 * upm)
        inside = [tag for point, tag in points if zone.contains(point)]
        tags = frozenset(tag for tag in inside if (tag != "office" or inside.count("office") >= settings.office_min_items) and (tag != "kitchen" or "bed" not in inside or inside.count("kitchen") >= settings.kitchen_min_items))
        keep = area >= settings.min_room_area_m2 or bool(tags & SANITARY_TAGS)
        result.append(RoomName(classify_room(tags, area, settings), area, keep, tags))
    return result


def fixtures_in_one_room(
    rooms: list[Polygon], tagged_points: Iterable[tuple[tuple[float, float], str]], footprints: dict[int, Polygon], units_per_metre: float,
) -> list[tuple[tuple[float, float], str]]:
    """``tagged_points`` with each sanitary fixture that reaches into two rooms (a washbasin on a thin partition, measured with what is
    behind it) in the one that has another sanitary fixture; ``footprints`` by the index of the point."""
    points, reach = list(tagged_points), 0.05 * max(float(units_per_metre), 1e-9)
    result = list(points)
    for index, footprint in footprints.items():
        reached = [room for room in rooms if room.distance(footprint) <= reach] if points[index][1] in SANITARY_TAGS else []
        baths = [room for room in reached if any(other != index and tag in SANITARY_TAGS and room.covers(Point(point)) for other, (point, tag) in enumerate(points))]
        if len(reached) > 1 and len(baths) == 1:
            place = baths[0].intersection(footprint.buffer(4 * reach)).representative_point()
            result[index] = (float(place.x), float(place.y)), points[index][1]
    return result


def kitchens_are_no_bathrooms(
    rooms: list[Polygon], tagged_points: Iterable[tuple[tuple[float, float], str]], units_per_metre: float, settings: RoomNameSettings = RoomNameSettings(),
) -> list[tuple[tuple[float, float], str]]:
    """``tagged_points`` without the shower and washbasin of a room with a kitchen unit and neither toilet nor bathtub."""
    points = list(tagged_points)
    dropped: set[int] = set()
    for polygon in rooms:
        zone = polygon.buffer(0.05 * max(float(units_per_metre), 1e-9))
        inside = [index for index, ((x, y), _tag) in enumerate(points) if zone.contains(Point(float(x), float(y)))]
        tags = [points[index][1] for index in inside]
        if tags.count("kitchen") >= settings.kitchen_min_items and not {"toilet", "bathtub"} & set(tags):
            dropped |= {index for index in inside if points[index][1] in SANITARY_TAGS}
    return [point for index, point in enumerate(points) if index not in dropped]


def name_halls(
    rooms: list[Polygon],
    decisions: list[RoomName],
    doors: Iterable[tuple[tuple[float, float], float]],
    units_per_metre: float,
    settings: RoomNameSettings = RoomNameSettings(),
) -> list[RoomName]:
    """Name an unnamed circulation room "Flur" (hall / corridor).

    A room without fixture evidence is a hall when it holds the entrance door (a
    door with a room on one side and no room on the other) and at least one more
    door, or when at least ``hall_min_doors`` doors open into it; it must not be
    larger than ``hall_max_area_m2``.  A room named only by weak evidence ("Zimmer" from a wardrobe,
    "Büro") is still a hall, and a corridor below ``min_room_area_m2`` is kept as "Flur" from
    ``min_hall_area_m2``.  ``doors`` are (centre, axis angle) pairs.
    """
    upm = max(float(units_per_metre), 1e-9)
    door_list = [((float(centre[0]), float(centre[1])), float(angle)) for centre, angle in doors]
    reach = 0.45 * upm
    probe = 0.60 * upm

    def in_room(x: float, y: float) -> bool:
        point = Point(x, y)
        return any(room.covers(point) for room in rooms)

    entrance: list[bool] = []
    for (x, y), angle in door_list:
        nx, ny = -math.sin(angle), math.cos(angle)
        sides = [in_room(x + sign * nx * probe, y + sign * ny * probe) for sign in (1.0, -1.0)]
        entrance.append(sides[0] != sides[1])
    output: list[RoomName] = []
    for polygon, decision in zip(rooms, decisions, strict=True):
        small = not decision.keep and decision.area_m2 >= settings.min_hall_area_m2
        if decision.name not in (None, "Zimmer", "Büro") or not (decision.keep or small) or decision.area_m2 > settings.hall_max_area_m2 or decision.tags - {"wardrobe", "office"}:
            output.append(decision)
            continue
        touching = [index for index, ((x, y), _angle) in enumerate(door_list) if polygon.distance(Point(x, y)) <= reach]
        has_entrance = any(entrance[index] for index in touching)
        if (has_entrance and len(touching) >= 2) or len(touching) >= settings.hall_min_doors or (small and len(touching) >= settings.small_hall_min_doors):
            output.append(RoomName("Flur", decision.area_m2, True, decision.tags))
        else:
            output.append(decision)
    return output
