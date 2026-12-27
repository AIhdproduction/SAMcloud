# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Storey names of a scan and storeys too small for the area threshold, both from the scanner stations."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from samcloud.dxf.las_source import Frame
from samcloud.scan_cad.project import is_combined, stations

STOREY_NAME = re.compile(r"(?<![A-Za-z0-9])(\d{1,2}\.?\s?(?:UG|OG)|(?:UG|OG)\d{1,2}|UG|OG|EG|DG|KG|ZG)(?![A-Za-z0-9])", re.IGNORECASE)
SCANNER_HEIGHT_M = (0.8, 2.3)  # tripod range; outside it a station stands on another storey, a landing or a table
SEARCH_M = 0.35  # a floor missed by the area threshold lies this close to scanner height below its stations
MIN_STOREY_M = 2.0
ROOF_CELL_M = 0.25
CEILING_REACH_M = 9.0  # above a station: halls
OPEN_AIR_SHARE = 0.15  # of the 2 x 2 m above a station; rooms measure 0.5 to 1, a porch 0.25, a terrace 0 to 0.02
ROOFED_SHARE = 0.25  # of a storey's floor; storeys measure 0.56 (attic with sloped walls) to 1, a terrace 0.1
LANDING_LIMIT_M2 = 3.0  # combined photo captures: the level part of a landing measures under 2 m2, the smallest storey of a narrow house 5
STOREY_SHARE, SMALLEST_STOREY_M2 = 0.25, 2.0  # least floor of a storey against the largest one; a landing has less


def storey_token(station_name: str) -> str | None:
    """``05_1OG 096`` -> ``1OG``; the ordering prefix and the running number are no part of the storey name."""
    match = STOREY_NAME.search(re.sub(r"^\d+[_-]+", "", str(station_name)).replace("_", " "))
    return re.sub(r"[\s.]", "", match.group(1)).upper() if match else None


def complete_levels(
    levels: list[dict[str, Any]], scans: list[dict[str, Any]], xyz: np.ndarray, classes: np.ndarray, *,
    terrain_z: float | None = None, max_floor_to_ceiling: float = 6.0,
) -> list[dict[str, Any]]:
    """Name the detected storeys and add the ones only the stations show.

    ``scans``: ``name`` and ``position`` (local plan frame) of the indoor stations. Names: station names, else the terrain
    height (UG / EG / OG), else the neutral numbers of the detector."""
    floors = [float(level["floor_z"]) for level in levels]
    named = [(storey_token(item["name"]), float(item["position"][2])) for item in scans]

    def below(z: float) -> int | None:
        hits = [i for i, floor in enumerate(floors) if SCANNER_HEIGHT_M[0] <= z - floor <= SCANNER_HEIGHT_M[1]]
        return min(hits, key=lambda i: z - floors[i]) if hits else None

    offsets = [z - floors[i] for _, z in named if (i := below(z)) is not None]
    result = [dict(level) for level in levels]
    if offsets:
        height = float(np.median(offsets))
        missing: dict[str, list[float]] = {}
        for token, z in named:
            if token and below(z) is None:
                missing.setdefault(token, []).append(z - height)
        seen = {token for token, z in named if token and below(z) is not None}
        for token, values in missing.items():
            if token in seen:
                continue  # a few stations of a known storey on a landing or a ramp
            free = [value for value in values if all(abs(value - floor) >= MIN_STOREY_M for floor in floors)]
            if not free:
                continue
            surface = np.isin(classes, (102, 1, 105))
            # one of its stations may stand on a landing: the storey keeps the rhythm of the others, else it is the highest
            rhythm = float(np.median(np.diff(sorted(floors)))) if len(floors) >= 3 else None
            expected = max(free) if rhythm is None else min(
                free, key=lambda value: min(abs(abs(value - floor) - rhythm) for floor in floors))
            hits = xyz[surface & (np.abs(xyz[:, 2] - expected) <= SEARCH_M), 2]
            floor = expected
            if len(hits):
                counts, edges = np.histogram(hits, bins=np.arange(expected - SEARCH_M, expected + SEARCH_M + 0.02, 0.02))
                mode = float(edges[int(np.argmax(counts))] + 0.01)
                floor = float(np.median(hits[np.abs(hits - mode) <= 0.02]))
            above = xyz[(classes == 101) & (xyz[:, 2] > floor + MIN_STOREY_M) & (xyz[:, 2] < floor + max_floor_to_ceiling), 2]
            ceiling = None
            if len(above):
                counts, edges = np.histogram(above, bins=np.arange(floor + MIN_STOREY_M, floor + max_floor_to_ceiling + 0.05, 0.05))
                ceiling = float(edges[int(np.argmax(counts))] + 0.025)
            result.append({"id": "", "name": "", "floor_z": floor, "ceiling_z": ceiling, "checked": True, "source": "stations"})
            floors.append(floor)
    order = np.argsort(floors)
    result, floors = [result[i] for i in order], [floors[i] for i in order]

    votes: list[Counter[str]] = [Counter() for _ in result]
    for token, z in named:
        index = below(z)
        if token and index is not None:
            votes[index][token] += 1
    names = [vote.most_common(1)[0][0] if vote else None for vote in votes]
    names = [name if name and names.count(name) == 1 else None for name in names]  # one name for two floors names neither
    if not any(names) and terrain_z is not None and floors:
        ground = int(np.argmin([abs(floor - terrain_z) for floor in floors]))
        names = ["EG" if i == ground else f"UG{ground - i}" if i < ground else f"{i - ground}OG" for i in range(len(floors))]
    for index, level in enumerate(result):
        level["id"], level["name"] = f"level_{index + 1}", names[index] or str(index + 1)
    return result


def roofed_share(floor_z: float, xyz: np.ndarray, classes: np.ndarray, reach: float) -> float:
    """Share of the floor at ``floor_z`` with a ceiling over it.  A terrace, a yard or a flat roof has none, a split level its own."""
    def cells(mask: np.ndarray) -> np.ndarray:
        return np.unique(np.floor(xyz[mask, :2] / ROOF_CELL_M).astype(np.int64) @ np.array([1 << 32, 1]))

    height = xyz[:, 2] - floor_z
    floor = cells((classes == 102) & (np.abs(height) <= 0.15))
    return float(np.isin(floor, cells((classes == 101) & (height > MIN_STOREY_M) & (height < reach))).mean()) if len(floor) else 1.0


def open_air_stations(project: Path | str) -> list[int]:
    """Indoor stations with no ceiling above them: a terrace or a yard the scene detection of the import took for a room.

    A station whose name gives its storey is never doubted."""
    preview = Path(project) / "products" / "dxf" / "preview.npz"
    items = [item for item in stations(project, as_scanned=True) if item.get("scene") != "outdoor" and item.get("index") is not None and not storey_token(item.get("name") or "")
             and (item.get("scanner_position") or item.get("camera_position"))]
    if not items or not preview.is_file():
        return []
    with np.load(preview) as data:
        above = np.isin(data["cls"], (101, 102))
        xyz, origin, scale = data["xyz"][above], np.asarray(data["origin"], dtype=np.float64), float(data["scale_factor"])
    result = []
    for item in items:
        place = (np.asarray(item.get("scanner_position") or item["camera_position"], dtype=np.float64) - origin) * scale
        off = xyz - place
        over = off[(np.abs(off[:, :2]) < 1.0).all(axis=1) & (off[:, 2] > 0.3) & (off[:, 2] < CEILING_REACH_M), :2]
        if len(np.unique(np.floor(over / ROOF_CELL_M).astype(np.int64), axis=0)) * ROOF_CELL_M**2 / 4.0 < OPEN_AIR_SHARE:
            result.append(int(item["index"]))
    return result


def storey_area(floor_z: np.ndarray, voxel: float, bin_size: float, limit_m2: float) -> float:
    """Least floor area of a storey: a share of the largest floor, at most the limit of the profile (one flat, one room)."""
    if not len(floor_z):
        return limit_m2
    largest = np.bincount(np.floor((floor_z - floor_z.min()) / bin_size).astype(np.int64)).max() * voxel**2
    return min(limit_m2, max(SMALLEST_STOREY_M2, STOREY_SHARE * float(largest)))


def detect_scan_levels(project: Path, state: Any, xyz: np.ndarray, classes: np.ndarray, *, progress: Any = None, cancel: Any = None) -> list[dict[str, Any]]:
    """Storeys of the scan preview (its voxel gives the floor area of a peak), completed and named from the stations."""
    from samcloud.dxf.config import load_dxf_config
    from samcloud.dxf.jobs import _detect_state_levels

    settings = load_dxf_config().levels
    with np.load(Path(project) / "products" / "dxf" / "preview.npz") as data:
        voxel, origin = float(data["voxel_size"]), np.asarray(data["origin"], dtype=np.float64)
    smallest = settings.min_floor_area_m2 or (LANDING_LIMIT_M2 if is_combined(project) else 0.0)  # photo projects have no such limit
    if smallest > 0:
        turned = np.asarray((state.alignment or {}).get("rotation", np.eye(3)), dtype=np.float64)
        floor_z = (np.asarray(xyz, dtype=np.float64) @ turned.T)[classes == 102, 2]
        count = max(1, int(storey_area(floor_z, voxel, settings.bin_size, smallest) / voxel**2))
        settings = replace(settings, min_point_count=count, min_prominence=count / 2.0)
    detected = _detect_state_levels(state, xyz, classes, config=settings, progress=progress, cancel=cancel)
    if is_combined(project) and any(level["ceiling_z"] is None for level in detected):  # the area is asked of floors: few pictures look up
        ceilings = {level["floor_z"]: level["ceiling_z"] for level in _detect_state_levels(state, xyz, classes, config=load_dxf_config().levels, cancel=cancel)}
        for level in detected:
            near = min(ceilings, key=lambda floor: abs(floor - level["floor_z"]), default=None)
            if level["ceiling_z"] is None and near is not None and abs(near - level["floor_z"]) <= SEARCH_M:
                level["ceiling_z"] = ceilings[near]
    upright = np.asarray(xyz, dtype=np.float64) @ np.asarray((state.alignment or {}).get("rotation", np.eye(3)), dtype=np.float64).T
    detected = [level for level in detected if roofed_share(float(level["floor_z"]), upright, classes, settings.max_floor_to_ceiling) >= ROOFED_SHARE]
    frame = Frame(origin, float(state.scale.get("factor", 1.0)), np.asarray((state.alignment or {}).get("rotation", np.eye(3))))
    open_air = set(open_air_stations(project))
    indoor = [{"name": item.get("label") or item.get("name") or "", "position": frame.to_local(np.asarray([item["scanner_position"]], dtype=np.float64))[0]}
              for item in stations(project, as_scanned=True)
              if item.get("scene") != "outdoor" and item.get("scanner_position") and item.get("index") not in open_air]
    local = np.asarray(xyz, dtype=np.float64) @ frame.rotation.T
    return complete_levels(detected, indoor, local, classes, terrain_z=terrain_height(local, classes), max_floor_to_ceiling=settings.max_floor_to_ceiling)


def terrain_height(xyz: np.ndarray, classes: np.ndarray) -> float | None:
    """Median height of the outdoor ground, None with fewer than 100 points of it."""
    ground = np.isin(classes, (2, 11, 73))
    return float(np.median(xyz[ground, 2])) if int(ground.sum()) >= 100 else None


def wall_yaw(walls_xy: np.ndarray) -> float:
    """Rotation (radians) that brings most walls onto the axes: the angle with the sharpest x / y histograms.

    A long building needs hundredths of a degree (0.02 degrees = 2 cm over 60 m), so the search refines to 0.002 degrees."""
    if len(walls_xy) < 100:
        return 0.0
    points = walls_xy - walls_xy.mean(axis=0)
    if len(points) > 300_000:
        points = points[np.random.default_rng(0).choice(len(points), 300_000, replace=False)]

    def sharpness(angle: float, cell: float) -> float:
        cos, sin = np.cos(angle), np.sin(angle)
        total = 0.0
        for values in (points[:, 0] * cos - points[:, 1] * sin, points[:, 0] * sin + points[:, 1] * cos):
            cells = np.floor((values - values.min()) / cell).astype(np.int64)
            total += float((np.bincount(cells).astype(np.float64) ** 2).sum()) * cell
        return total

    best, reach = np.radians(22.5), np.radians(45.0)
    for step, cell in ((0.5, 0.20), (0.05, 0.05), (0.01, 0.02), (0.002, 0.01)):
        angles = np.arange(best - reach, best + reach + 1e-12, np.radians(step))
        best, reach = float(angles[int(np.argmax([sharpness(a, cell) for a in angles]))]), np.radians(2.0 * step)
    return float((best + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def height_to_next_floor(project: Path | str, level: Any) -> float:
    """From the floor of ``level`` to the floor of the storey above, for the top storey to its ceiling (plan units)."""
    from samcloud.dxf.state import load_state

    floor = float(level.floor_z)
    above = [float(item["floor_z"]) - floor for item in load_state(project).levels if float(item["floor_z"]) - floor > 0.5 * MIN_STOREY_M]
    return min(above) if above else (float(level.ceiling_z) - floor if level.ceiling_z is not None else 3.0)


SHADOW_MAX_M = 2.5  # largest radius of the unseen floor under a scanner


def scanner_shadows(project: Path | str, frame: Frame, floor_z: float, floor: np.ndarray, grid: Any) -> np.ndarray:
    """The round hole every scanner leaves in the floor it stands on: a disc up to the nearest measured floor (mask of ``grid``)."""
    mask = np.zeros_like(floor, dtype=bool)
    rows, columns = np.nonzero(floor)
    for item in stations(project):
        if item.get("scene") == "outdoor" or not item.get("scanner_position"):
            continue
        x, y, z = frame.to_local(np.asarray([item["scanner_position"]], dtype=np.float64))[0]
        if not SCANNER_HEIGHT_M[0] <= z - floor_z <= SCANNER_HEIGHT_M[1]:
            continue
        row, column = grid.local_to_pixel(x, y)
        near = (np.abs(rows - row) * grid.pixel_size <= SHADOW_MAX_M) & (np.abs(columns - column) * grid.pixel_size <= SHADOW_MAX_M)
        if not near.any():
            continue
        # a few floor pixels may lie inside: strays
        radius = float(np.quantile(np.hypot(rows[near] - row, columns[near] - column), 0.02)) + 2.0
        if radius * grid.pixel_size > SHADOW_MAX_M:
            continue
        r0, r1 = max(int(row - radius), 0), min(int(row + radius) + 2, mask.shape[0])
        c0, c1 = max(int(column - radius), 0), min(int(column + radius) + 2, mask.shape[1])
        if r0 < r1 and c0 < c1:
            mask[r0:r1, c0:c1] |= np.hypot(np.arange(r0, r1)[:, None] - row, np.arange(c0, c1)[None] - column) <= radius
    return mask


def seen_from_outside(project: Path | str, frame: Frame, floor_z: float, grid: Any) -> np.ndarray:
    """Mask of ``grid``: ground at floor height that the outdoor scans show better than the scans of the storey.  On a covered
    terrace with a station of its own they do so in spots all over it, behind a glass front or an open gate at most along it."""
    import laspy
    from scipy import ndimage

    from samcloud.scan_cad.project import OUTDOOR, clouds_dir, read_manifest

    cell = 0.20
    shape = (int(grid.height * grid.pixel_size / cell) + 1, int(grid.width * grid.pixel_size / cell) + 1)

    def counts(path: Path) -> np.ndarray:
        total = np.zeros(shape[0] * shape[1], dtype=np.int64)
        if path.is_file():
            with laspy.open(path) as reader:
                for chunk in reader.chunk_iterator(5_000_000):
                    xyz = frame.to_local(np.column_stack((chunk.x, chunk.y, chunk.z)))
                    xyz = xyz[(xyz[:, 2] >= floor_z - 0.6) & (xyz[:, 2] <= floor_z + 0.3)]
                    rows, columns = np.floor((grid.max_y - xyz[:, 1]) / cell).astype(np.int64), np.floor((xyz[:, 0] - grid.min_x) / cell).astype(np.int64)
                    inside = (rows >= 0) & (rows < shape[0]) & (columns >= 0) & (columns < shape[1])
                    total += np.bincount(rows[inside] * shape[1] + columns[inside], minlength=len(total))
        return total.reshape(shape)

    folder = clouds_dir(project)
    own = next((entry["file"] for entry in (read_manifest(project).get("levels") or {}).values() if abs(float(entry["floor_z"]) - floor_z) <= 0.01), None)
    if own is None:
        return np.zeros((grid.height, grid.width), dtype=bool)
    outdoor, indoor = counts(folder / f"{OUTDOOR}.las"), counts(folder / own)
    seen = outdoor >= 3
    broad = ndimage.binary_opening(ndimage.binary_closing(seen, np.ones((3, 3))), np.ones((5, 5)))  # 1 m
    wins = seen & (outdoor > indoor)
    outside = wins | broad & ndimage.maximum_filter(ndimage.binary_opening(wins, np.ones((2, 2))), 7)  # within 0.6 m of such a spot
    rows = np.minimum((np.arange(grid.height) + 0.5) * grid.pixel_size / cell, shape[0] - 1).astype(int)
    columns = np.minimum((np.arange(grid.width) + 0.5) * grid.pixel_size / cell, shape[1] - 1).astype(int)
    return outside[rows[:, None], columns[None]]


def on_mask(mask: np.ndarray, grid: Any, place: np.ndarray, upm: float) -> bool:
    """``place`` (metres) lies in ``mask``."""
    row, column = int((grid.max_y - place[1] * upm) // grid.pixel_size), int((place[0] * upm - grid.min_x) // grid.pixel_size)
    return 0 <= row < mask.shape[0] and 0 <= column < mask.shape[1] and bool(mask[row, column])


NECK_M = 0.60  # narrower than any door
OUTSIDE_SHARE = 0.50  # of a floor: a covered terrace reaches 0.8, a real room 0.2
OUTDOOR_SIDE = 0.70  # of what is seen from a door: a terrace and a canopy reach 0.87, a room that stays has at most OUTSIDE_SHARE
SIGHT_M = 5.0


def without_outdoor_doors(openings: list[Any], faces: list[Any], outside: np.ndarray, inside: np.ndarray, grid: Any, upm: float) -> list[Any]:
    """Without the doors and passages that lead from outdoors to outdoors (under a canopy, between two screens of a terrace).

    Each side is judged by all that is seen from the door up to the walls and the other openings: through an entrance that stands
    open the outdoor scans see a strip of the room, on a terrace nearly all of it.  ``inside``: floor of the storey or a ceiling
    above; ground neither scan shows has no say."""
    from shapely import get_coordinates
    from shapely.geometry import LineString, box
    from shapely.ops import unary_union

    def across(opening: Any) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(opening.center, dtype=float), np.array([math.cos(opening.axis_angle), math.sin(opening.axis_angle)])

    edge = box(grid.min_x, grid.max_y - grid.height * grid.pixel_size, grid.min_x + grid.width * grid.pixel_size, grid.max_y).exterior  # nothing is known beyond
    walls = [edge, *(face.line for face in faces if face.line is not None)]
    lines = [LineString([centre - axis * opening.width / 2, centre + axis * opening.width / 2]) for opening in openings for centre, axis in [across(opening)]]

    def leads_out(index: int) -> bool:
        opening = openings[index]
        blocking = unary_union(walls + lines[:index] + lines[index + 1:])
        centre, axis = across(opening)
        for normal in (np.array([-axis[1], axis[0]]), np.array([axis[1], -axis[0]])):
            foot = centre + normal * (float(opening.wall_thickness) / 2 + 0.05 * upm)
            out = known = 0.0
            for angle in np.radians(np.arange(-80, 81, 5)):
                way = normal * math.cos(angle) + axis * math.sin(angle)
                hits = get_coordinates(LineString([foot, foot + way * SIGHT_M * upm]).intersection(blocking))
                free = min(((hit - foot) @ way for hit in hits), default=SIGHT_M * upm) / upm
                for step in np.arange(0.1, free, 0.1):  # a ray stands for the more ground the farther it is
                    place = (foot + way * step * upm) / upm
                    seen_out = on_mask(outside, grid, place, upm)
                    out += step * seen_out
                    known += step * (seen_out or on_mask(inside, grid, place, upm))
            if out <= OUTDOOR_SIDE * known:
                return False
        return True

    return [opening for index, opening in enumerate(openings) if opening.kind == "WINDOW" or not leads_out(index)]


def without_outdoor_ground(rooms: list[Any], outside: np.ndarray, grid: Any, upm: float) -> list[Any]:
    """Rooms without the ground outdoors, also where one hangs on a room by the gap beside an entrance door."""
    from samcloud.ortho.vector.plan_polish import mask_share

    result = []
    for room in rooms:
        if mask_share(room, outside, grid) > 0.02:
            wide = room.buffer(-NECK_M / 2 * upm, join_style="mitre").buffer(NECK_M / 2 * upm, join_style="mitre")
            for part in getattr(wide, "geoms", [wide]):
                if mask_share(part, outside, grid) > OUTSIDE_SHARE:
                    room = room.difference(part.buffer(0.02 * upm, join_style="mitre"))
            room = max(getattr(room, "geoms", [room]), key=lambda part: part.area, default=room)
        if not room.is_empty and mask_share(room, outside, grid) <= OUTSIDE_SHARE:
            result.append(room)
    return with_narrow_strips(result, upm)


def with_narrow_strips(rooms: list[Any], upm: float) -> list[Any]:
    """A strip too narrow to walk through that is open to a room over most of its length (cut off along a wall end) is part of it."""
    from shapely.ops import unary_union

    rooms, gap = list(rooms), 0.03 * upm
    for strip in sorted(rooms, key=lambda room: room.area):
        if not strip.buffer(-NECK_M / 2 * upm, join_style="mitre").is_empty:
            continue
        near, others = strip.buffer(gap, join_style="mitre"), [room for room in rooms if room is not strip]
        contact = [near.intersection(room).area / gap for room in others]
        if contact and max(contact) >= 0.6 * strip.length / 2:
            best = int(np.argmax(contact))
            joined = others[best].union(strip).buffer(gap, join_style="mitre").buffer(-gap, join_style="mitre")
            joined = joined.difference(unary_union([room for at, room in enumerate(others) if at != best]))
            others[best] = max(getattr(joined, "geoms", [joined]), key=lambda part: part.area)
            rooms = others
    return rooms
