# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""An automatic edit never takes away what the scan shows: not by deleting, and not by shrinking, moving or covering it.

Every edit is measured before it is stored, against the model the run started from (``start``).  For each element of that
model which is gone or has another shape: the cloud points inside its first shape that the model explains no longer.  Enough
of them, spread over what was lost, and the edit is refused with the hint to correct the element instead.

What explains points: every unchanged element; the element's own new shape; a new or changed other element only when it has
evidence of its own (its points reach over its whole size) or takes only space that was modelled before.  So a proven
duplicate, a merge, a split and a conversion pass without any special case, and a block put over a table does not make the
table superfluous.  Two exceptions have to be named in ``because`` and are measured too: ``reflection`` (the points are the
mirror image of points in front of a wall) and ``person_or_movable`` (the points carry such a class).

Curbs, pavements, manholes and markings lie flush with the ground, points neither prove nor disprove them: an automatic edit
only removes a duplicate of them and never moves or shrinks them beyond recognition (:func:`_check_ground`).

Without a readable cloud nothing can be measured: edits that take away most of an element are then refused.

The domains switch the check on for every proposal (``protect_visible``); only the chat, where the user decides, switches it
off.  The edit history measures every automatic edit again whenever it is applied again (a new computation, an undo, a plan
that changed meanwhile) and marks it as no longer valid when the check refuses it (``history.user_owned``: the user's own
edits are not measured).

An edit that was only allowed because of another one (the better element that replaces the deleted one) is linked to it
(``visible_links`` of the proposal): whoever sorts edits out afterwards keeps or drops both (:func:`bundles`), and
:func:`unexplained_edits` finds the edits of a finished run whose replacement is gone."""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Iterable

import numpy as np

LOGGER = logging.getLogger(__name__)

KEY = "assistant.edit.visible"
EXCEPTIONS = ("reflection", "person_or_movable")
BECAUSE = {
    "type": "string", "enum": list(EXCEPTIONS),
    "description": "Only when the scan shows points here that are no real, fixed object: reflection (mirror image behind a "
                   "window / mirror / shiny surface) or person_or_movable (a person, a vehicle, a loose item). It is measured.",
}
MIN_POINTS = 40
CELL_M = 0.10
OUTDOOR_CELL_M = 0.25
MARGIN_M = 0.06  # an element explains points this close to it (noise, a slightly wrong size)
MIN_COVER = 0.25  # share of the element's cells with unexplained points
MIN_LOST = 0.1  # a changed element: smaller parts of it may lose their points (a better fit)
SHIFT_M, SHIFT_SHARE = 0.35, 0.4  # a shift (also at most this share of the depth) is judged by the score and photo checks
NO_CLOUD_LOST = 0.5  # without a cloud: share of an element that may not disappear
SETTLED_MORE = 0.1  # an accepted step measured again on the same object: this much more may be unexplained
SAME_PLACE_M, SAME_SIZE = 0.05, 0.05  # ... the same object
CONTAINED = 0.8  # a new shape with this share in space that was modelled before invents nothing
MIN_EXTENT = 0.7  # own evidence: the points reach over this share of the size
HIDDEN_DEPTH_M = 1.0  # a body may be seen from the front only, when it is not deeper than this
UPRIGHT = ("wall", "opening", "fence", "site_wall")
KEY_NO_CLOUD = "assistant.edit.visible_no_cloud"
KEY_HOLE = "assistant.edit.visible_hole"
MIRROR_REACH_M = 6.0
MIRROR_MATCH_M = 0.06
MIRROR_SHARE = 0.6
MOVABLE_WORDS = ("person", "people", "vehicle", "car", "bicycle", "loose item")
MOVABLE_SHARE = 0.5
GROUND_KINDS = ("curb", "pavement", "manhole", "marking")  # flush with the ground: points there prove nothing
KEY_GROUND = "assistant.edit.visible_ground"
CURB_TWIN_M = 0.15  # two curbs this close are the same one
WINDOW_COVERAGE_TOLERANCE_M = 0.05
TRIMMED_SHARE = 0.3  # like the share of an opening a new size may leave uncovered
CLOSED_WINDOW_MIN_COVER = 0.85
CLOSED_WINDOW_MAX_OFFSET_M = 0.015
CLOSED_WINDOW_MAX_STEP_M = 0.02
CLOSED_WINDOW_REF_REACH_M = 0.50
CLOSED_WINDOW_EDGE_INNER_M = 0.20
CLOSED_WINDOW_EDGE_OUTER_M = 0.30
CLOSED_WINDOW_MIN_SIDE_POINTS = 10
CLOSED_WINDOW_MIN_EDGE_POINTS = 8


def _inside(polygon: Any, xy: np.ndarray) -> np.ndarray:
    import shapely

    if polygon is None or polygon.is_empty or not len(xy):
        return np.zeros(len(xy), dtype=bool)
    x0, y0, x1, y1 = polygon.bounds
    mask = (xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1)
    index = np.flatnonzero(mask)
    mask[index] = shapely.contains_xy(polygon, xy[index, 0], xy[index, 1])
    return mask


# --------------------------------------------------------------------------------------- volumes: (polygon in metres, z0, z1)

def _indoor_volume(plan: Any, kind: str, element: Any) -> tuple[Any, float, float] | None:
    from shapely.geometry import LineString

    from samcloud.assistant.edits import _shape_m, _storey_height_m, wall_band
    from shapely import affinity

    upm = float(plan.units_per_metre or 1.0)
    storey = float(_storey_height_m(plan))
    floor = float(plan.floor_z)
    if kind == "wall":
        band = affinity.scale(wall_band(element, upm), 1.0 / upm, 1.0 / upm, origin=(0, 0))
        base = float(getattr(element, "base_offset_m", 0.0) or 0.0)
        return band, base, base + float(getattr(element, "height_m", None) or storey)
    if kind == "opening":
        line = _shape_m(plan, element.id)
        half = max(float(getattr(element, "wall_thickness_m", 0.0) or 0.0), 0.1) / 2.0
        return LineString(line.coords).buffer(half, cap_style=2), float(element.sill_m), float(element.head_m)
    if kind in ("furniture", "ceiling_object", "stair"):
        shape = _shape_m(plan, element.get("id") if isinstance(element, dict) else element.id)
        if shape is None:
            return None
        if kind == "furniture":
            low, high = element.z_min, element.z_max
            if low is None or high is None:
                low, high = floor, floor + float(getattr(element, "default_height_m", None) or 1.0) * upm
        elif kind == "stair":
            low, high = element.get("from_z"), element.get("to_z")
        else:
            from samcloud.assistant.edits_full import _ceiling_z

            low, high = _ceiling_z(element)
        if low is None or high is None:
            return None
        return shape, (float(low) - floor) / upm, (float(high) - floor) / upm
    return None


def _indoor_elements(plan: Any, kinds: Iterable[str]) -> list[tuple[str, str, Any]]:
    from samcloud.assistant.edits import _collection, _element_id

    return [(str(_element_id(item)), kind, item) for kind in kinds for item in _collection(plan, kind)]


def _outdoor_volume(scene: Any, element: Any) -> tuple[Any, float, float] | None:
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from samcloud.assistant.domains.outdoor_selection import element_rings, element_z_range, origin_offset

    p = element.params
    if getattr(p, "outline", None) and getattr(p, "height", None) and getattr(p, "base_z", None) is not None:  # a shrub, a hedge
        return Polygon([point[:2] for point in p.outline]).buffer(0), float(p.base_z), float(p.base_z) + float(p.height)
    rings = [ring for ring in element_rings(element) if len(ring) >= 3]
    heights = element_z_range(scene, element)
    if not rings or heights is None:
        return None
    dz = float(origin_offset(scene)[2])
    return unary_union([Polygon(ring).buffer(0) for ring in rings]), heights[0] - dz, heights[1] - dz


# ------------------------------------------------------------------------------------------------------------- measuring

def _unexplained(xyz: np.ndarray, others: list[tuple[Any, float, float]], margin: float) -> np.ndarray:
    keep = np.ones(len(xyz), dtype=bool)
    for polygon, low, high in others:
        index = np.flatnonzero(keep & (xyz[:, 2] >= low - margin) & (xyz[:, 2] <= high + margin))
        if len(index):
            keep[index[_inside(polygon.buffer(margin, join_style=2), xyz[index, :2])]] = False
    return keep


def _grid(polygon: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """(corner, long direction, cross direction, length, depth) of the box around a footprint."""
    box = polygon.minimum_rotated_rectangle
    if box.geom_type != "Polygon":
        return None
    corners = np.asarray(box.exterior.coords)[:-1]
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    along = sides[int(np.argmax(lengths))] / max(float(lengths.max()), 1e-9)
    across = np.asarray((-along[1], along[0]))
    corner = np.asarray((float((corners @ along).min()), float((corners @ across).min())))
    return corner, along, across, float(np.ptp(corners @ along)), float(np.ptp(corners @ across))


def _samples(volume: tuple[Any, float, float], cell: float) -> np.ndarray:
    """Points spread over a volume, also on its faces."""
    polygon, low, high = volume
    grid = _grid(polygon)
    if grid is None or high <= low:
        return np.zeros((0, 3))
    corner, along, across, length, depth = grid

    def steps(size: float) -> np.ndarray:
        return np.linspace(0.0, size, min(60, max(2, math.ceil(size / cell) + 1)))

    u, v = (item.ravel() for item in np.meshgrid(steps(length), steps(depth), indexing="ij"))
    xy = (corner[0] + u)[:, None] * along + (corner[1] + v)[:, None] * across
    xy = xy[_inside(polygon.buffer(1e-3), xy)]
    z = steps(high - low) + low
    return np.column_stack((np.repeat(xy, len(z), axis=0), np.tile(z, len(xy))))


def _views(kind: str, volume: tuple[Any, float, float], xyz: np.ndarray, cell: float) -> list[set[tuple[int, int]]]:
    """The cells of an element that hold ``xyz``: seen from the front and, unless it stands upright, from above."""
    corner, along, across, length, depth = _grid(volume[0])  # type: ignore[misc]
    u = np.clip(xyz[:, :2] @ along - corner[0], 0.0, max(length - 1e-6, 0.0))
    v = np.clip(xyz[:, :2] @ across - corner[1], 0.0, max(depth - 1e-6, 0.0))
    z = np.clip(xyz[:, 2] - volume[1], 0.0, max(volume[2] - volume[1] - 1e-6, 0.0))
    pairs = [(u, z)] if kind in UPRIGHT else [(u, z), (u, v)]
    return [set(map(tuple, np.unique(np.floor(np.column_stack(pair) / cell).astype(int), axis=0))) for pair in pairs]


def _cover(volume: tuple[Any, float, float], xyz: np.ndarray, cell: float, along: np.ndarray) -> float:
    """Share of the cells of an upright piece (length x height) with a point."""
    polygon, low, high = volume
    corners = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:-1]
    start, length = float((corners @ along).min()), float(np.ptp(corners @ along))
    cells = max(1, math.ceil(length / cell)) * max(1, math.ceil((high - low) / cell))
    seen = np.unique(np.floor(np.column_stack((xyz[:, :2] @ along - start, xyz[:, 2] - low)) / cell).astype(int), axis=0)
    return min(1.0, len(seen) / cells)


def _is_reflection(points: np.ndarray, surfaces: list[tuple[np.ndarray, np.ndarray]], near: Callable[[Any], np.ndarray]) -> bool:
    """The points are the mirror image of other points: mirrored at a wall face they fall on scanned surfaces in front."""
    from scipy.spatial import cKDTree

    sample = points[:: max(1, len(points) // 400)]
    centre = sample[:, :2].mean(axis=0)
    for a, b in surfaces:
        direction = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
        normal = np.asarray((-direction[1], direction[0]))
        side = (sample[:, :2] - a) @ normal
        foot = (centre - a) @ direction
        if abs(side.mean()) > MIRROR_REACH_M or not -0.5 <= foot <= np.linalg.norm(b - a) + 0.5 or np.ptp(np.sign(side)) > 0:
            continue
        mirrored = sample.copy()
        mirrored[:, :2] -= 2.0 * side[:, None] * normal
        original = near((mirrored.min(axis=0) - 0.2, mirrored.max(axis=0) + 0.2))
        if len(original) < MIN_POINTS:
            continue
        distance, _index = cKDTree(original).query(mirrored, distance_upper_bound=MIRROR_MATCH_M)
        if float(np.isfinite(distance).mean()) >= MIRROR_SHARE:
            return True
    return False


def _same(a: tuple[Any, float, float], b: tuple[Any, float, float]) -> bool:
    if a is b:
        return True
    if abs(a[1] - b[1]) > 1e-3 or abs(a[2] - b[2]) > 1e-3 or not np.allclose(a[0].bounds, b[0].bounds, atol=1e-3):
        return False
    return a[0].symmetric_difference(b[0]).area < 1e-3 * max(a[0].area, 1e-6)


def _shifted(a: tuple[Any, float, float], b: tuple[Any, float, float]) -> bool:
    """The same body a little beside its first place: still the same object, whose exact place the other checks judge."""
    grid = _grid(a[0])
    if grid is None or abs(a[1] - b[1]) > 0.05 or abs(a[2] - b[2]) > 0.05 or abs(a[0].area - b[0].area) > 0.05 * a[0].area:
        return False
    reach = min(SHIFT_M, SHIFT_SHARE * grid[4])
    return a[0].centroid.distance(b[0].centroid) <= reach and a[0].difference(b[0].buffer(reach + 0.02, join_style=2)).area < 0.01 * a[0].area


def _meets(volume: tuple[Any, float, float], box: tuple[float, float, float, float], reach: float) -> bool:
    x0, y0, x1, y1 = volume[0].bounds
    return x0 <= box[2] + reach and x1 >= box[0] - reach and y0 <= box[3] + reach and y1 >= box[1] - reach


class _Scan:
    """What the guard asks of a cloud; ``None`` as cloud: nothing can be measured."""

    cell = CELL_M

    def __init__(self, cloud: Any) -> None:
        self.cloud = cloud

    def clip(self, kind: str, volume: tuple[Any, float, float]) -> tuple[float, float]:
        """Without the floor and the ceiling themselves; a spot or grille hangs only centimetres below the ceiling."""
        gap = 0.02 if kind == "ceiling_object" else 0.05
        storey = (self.cloud.storey_height_m() if self.cloud is not None else None) or 2.5
        low, high = max(volume[1], 0.08), min(volume[2], storey - gap)
        return (low, high) if high - low >= 0.02 - 1e-9 else (low, low)

    def pick(self, polygon: Any, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = polygon.bounds
        index = self.cloud.select({"x": [x0, x1], "y": [y0, y1], "z": [low, high]})
        index = index[_inside(polygon, self.cloud.xy_m(index))]
        return self.cloud.xyz_m(index), index

    def counts(self, tags: np.ndarray) -> dict[str, int]:
        return self.cloud.class_counts(tags)

    def margin(self, kind: str) -> float:
        return 0.0 if kind == "furniture" else MARGIN_M


class _OutdoorScan(_Scan):
    cell = OUTDOOR_CELL_M

    def clip(self, kind: str, volume: tuple[Any, float, float]) -> tuple[float, float]:
        return volume[1] + min(0.4, 0.4 * (volume[2] - volume[1])), volume[2] + 0.05  # above the ground and the grass

    def pick(self, polygon: Any, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
        from samcloud.assistant.domains.outdoor_cloud import Region

        x0, y0, x1, y1 = polygon.bounds
        points, classes = self.cloud.select(Region(box=(x0, x1, y0, y1), z=(low, high)))
        inside = _inside(polygon, points[:, :2])
        return points[inside], classes[inside]

    def counts(self, tags: np.ndarray) -> dict[str, int]:
        from samcloud.assistant.domains.outdoor_cloud import class_name

        codes, numbers = np.unique(tags, return_counts=True)
        return {class_name(int(code)): int(number) for code, number in zip(codes, numbers)}

    def margin(self, kind: str) -> float:
        return 0.15 if kind in ("fence", "site_wall") else 0.0


State = dict[str, tuple[str, Any, tuple[Any, float, float]]]  # element id -> (kind, element, volume)


def _backed(scan: _Scan, kind: str, volume: tuple[Any, float, float], known: list[tuple[Any, float, float]]) -> bool:
    """A new shape has evidence of its own: its points (without those other elements explain) reach over its size."""
    if scan.cloud is None:
        return False
    grid = _grid(volume[0])
    low, high = scan.clip(kind, volume)
    if grid is None or high <= low:
        return False
    points, _tags = scan.pick(volume[0].buffer(MARGIN_M, join_style=2), low, high)
    points = points[_unexplained(points, known, MARGIN_M)]
    if len(points) < MIN_POINTS:
        return False
    corner, along, across, length, depth = grid

    def reach(values: np.ndarray, size: float) -> float:
        return 1.0 if size < 0.3 else float(np.ptp(np.percentile(values, (1, 99)))) / size

    deep = reach(points[:, :2] @ across, depth) >= MIN_EXTENT or depth <= HIDDEN_DEPTH_M
    if not deep or reach(points[:, :2] @ along, length) < MIN_EXTENT or reach(points[:, 2], high - low) < MIN_EXTENT:
        return False
    body = (volume[0], low, high)
    return any(len(seen) >= MIN_COVER * max(1, len(cells)) for seen, cells in
               zip(_views(kind, body, points, scan.cell), _views(kind, body, _samples(body, scan.cell), scan.cell)))


def _lost(scan: _Scan, start: State, now: State, element_id: str, *, trusted: Callable[[Any], bool],
          partners: set[str] | None = None, alone: bool = False, measured: dict[str, float] | None = None) -> dict[str, Any] | None:
    """What the model ``now`` no longer explains of an element of ``start``; None when nothing worth keeping is lost.
    ``partners`` receives the new / changed elements that explain a part of it; ``alone``: without those; ``measured`` the
    unexplained share of its points (``left``) and cells (``cover``), also when that is little enough."""
    kind, _element, volume = start[element_id]
    low, high = scan.clip(kind, volume)
    if high <= low or (element_id in now and _shifted(volume, now[element_id][2])):
        return None
    body = (volume[0], low, high)
    box = volume[0].bounds
    near = {key: row for key, row in now.items() if _meets(row[2], box, 0.5)}
    known = [row[2] for key, row in near.items() if key != element_id and trusted(row[1]) and key in start and _same(start[key][2], row[2])]
    explained = list(known)
    if element_id in now:
        explained.append(now[element_id][2])
    modelled = [row[2] for row in start.values() if trusted(row[1]) and _meets(row[2], box, 3.0)]
    for key, (other_kind, element, other) in near.items():
        if alone or key == element_id or (key in start and trusted(element) and _same(start[key][2], other)):
            continue
        inside = _samples(other, scan.cell)
        if len(inside) and float(_unexplained(inside, modelled, MARGIN_M).mean()) <= 1.0 - CONTAINED and trusted(element):
            pass
        elif not _backed(scan, other_kind, other, known):
            continue
        explained.append(other)
        if partners is not None and _meets(other, box, MARGIN_M):
            partners.add(key)
    samples = _samples(body, scan.cell)
    gone = samples[_unexplained(samples, explained, MARGIN_M)]
    if not len(gone) and (element_id in now or scan.cloud is None):
        return None
    if scan.cloud is None:
        share = len(gone) / len(samples)
        return {"kind": kind, "points": np.zeros((0, 3)), "tags": None, "cover": share} if share >= NO_CLOUD_LOST else None
    points, tags = scan.pick(volume[0].buffer(scan.margin(kind), join_style=2), low, high)
    free = _unexplained(points, explained, MARGIN_M)
    left = float(free.mean()) if len(free) else 0.0
    points, tags = points[free], tags[free]
    if len(points) < MIN_POINTS:
        return None
    cover = 0.0
    for every, lost, seen in zip(*(_views(kind, body, item, scan.cell) for item in (samples, gone, points))):
        share = len(seen) / max(1, len(every))
        if element_id in now:
            share = len(seen & lost) / max(1, len(lost)) if len(seen & lost) >= MIN_LOST * len(every) else 0.0
        cover = max(cover, min(1.0, share))
    if measured is not None:
        measured.update(left=left, cover=cover)
    return {"kind": kind, "points": points, "tags": tags, "cover": cover} if cover >= MIN_COVER else None


def _refuse(kind: str, element_id: str, count: int, cover: float, because: str, *, removed: bool = True, measured: bool = True,
            hole: bool = False) -> None:
    from samcloud.assistant.edits import EditError

    if not measured:
        raise EditError(
            f"The point cloud cannot be read, so nobody can check whether {element_id} is visible in the scan. Removing it (or "
            "most of it) is refused; report it instead.", key=KEY_NO_CLOUD, params={"id": element_id})
    tail = f" '{because}' is not confirmed by the measurement." if because else ""
    done = "Do not remove it." if removed else "This change takes the element away from its points."
    seen = (f"the wall around it is scanned and {cover:.0%} of the {kind} is an open hole that no other opening explains." if hole else
            f"{count} points inside it cover {cover:.0%} of the {kind} and no other element with evidence of its own explains them.")
    raise EditError(
        f"{element_id} is visible in the scan: {seen}{tail} {done} Correct it instead: another class or name (set_furniture_class, "
        "rename_element, a convert_* tool), its size, height, position or shape so that it fits the points (first move it onto them, then resize it). To replace it, add "
        "the better element (measured from the points) first and remove this one afterwards.",
        key=KEY_HOLE if hole else KEY, params={"id": element_id, "points": count, "cover": round(100 * cover)})


def _place_of(volume: tuple[Any, float, float]) -> dict[str, Any]:
    centre = volume[0].centroid
    return {"center": [round(centre.x, 3), round(centre.y, 3)], "area_m2": round(volume[0].area, 3), "z": [round(volume[1], 3), round(volume[2], 3)]}


WINDOW_SCAN_CLASSES = ("window", "door", "glass", "light", "sky", "outside", "exterior")


def _settled(entries: Iterable[dict[str, Any]], kind: str, volume: tuple[Any, float, float], now: dict[str, float]) -> dict[str, Any] | None:
    """The earlier measurement of the same step on the same object, when no more of it is lost now than was accepted then.  A share
    beside the limit must not turn a decision round because the model beside it was drawn a little differently."""
    here = _place_of(volume)
    for entry in entries:
        if (entry.get("kind") == kind and math.dist(entry["center"], here["center"]) <= SAME_PLACE_M
                and abs(entry["area_m2"] - here["area_m2"]) <= SAME_SIZE * max(entry["area_m2"], here["area_m2"])
                and all(abs(a - b) <= SAME_PLACE_M for a, b in zip(entry["z"], here["z"]))
                and bool(now) and all(name in entry and now[name] <= entry[name] + SETTLED_MORE for name in now)):
            return entry
    return None


def _changed(old: State, new: State) -> list[str]:
    return [key for key, row in old.items() if key not in new or not _same(row[2], new[key][2])]


def _check(scan: _Scan, start: State, before: State, after: State, params: dict[str, Any], *, trusted: Callable[[Any], bool],
           skip: Callable[[str], bool] = lambda _key: False, mirror: Callable[[np.ndarray], bool] | None = None,
           settled: Iterable[dict[str, Any]] = (), passed: list[dict[str, Any]] | None = None) -> set[str]:
    """Refuse the step from ``before`` to ``after`` when it takes the points of an element of ``start`` away.  Returns the
    elements it was only allowed for (a replacement and what it replaces).  ``passed`` receives what was measured and accepted,
    ``settled`` is that of the same step when it was accepted (:func:`_settled`)."""
    links: set[str] = set()
    touched = _changed(before, after)
    if not touched:
        return links
    boxes = [row[2][0].bounds for key in touched for state in (before, after) if (row := state.get(key)) is not None]
    because = str(params.get("because") or (params.get("params") or {}).get("because") or "")
    for element_id in _changed(start, after):
        if skip(element_id) or not any(_meets(start[element_id][2], box, 0.5) for box in boxes):
            continue
        partners: set[str] = set()
        measured: dict[str, float] = {}
        found = _lost(scan, start, after, element_id, trusted=trusted, partners=partners, measured=measured)
        kind, _element, volume = start[element_id]
        before_now = _settled(settled, kind, volume, measured) if found is not None and measured else None
        if before_now is not None:
            found = None
        if found is None and passed is not None and measured:
            # the first measurement is kept: small changes never add up
            passed.append(before_now or {"kind": kind, **_place_of(volume), **{name: round(value, 3) for name, value in measured.items()}})
        if found is None:
            if partners and element_id in touched and _lost(scan, start, after, element_id, trusted=trusted, alone=True) is not None:
                links |= {element_id, *partners}
            continue
        if element_id not in touched and _lost(scan, start, before, element_id, trusted=trusted) is not None:
            continue  # lost before this step already (an accepted exception, a decision of the user)
        if scan.cloud is not None and because == "person_or_movable" and _movable(scan.counts(found["tags"])):
            continue
        if scan.cloud is not None and because == "reflection" and mirror is not None and mirror(found["points"]):
            continue
        _refuse(found["kind"].replace("_", " "), element_id, len(found["points"]), found["cover"], because,
                removed=element_id not in after, measured=scan.cloud is not None)
    return links


def _indoor_state(plan: Any) -> State:
    from samcloud.assistant.edits import ELEMENT_KINDS

    kinds = [kind for kind in ELEMENT_KINDS if kind not in ("room", "opening")]
    return {key: (kind, item, volume) for key, kind, item in _indoor_elements(plan, kinds)
            if (volume := _safe(_indoor_volume, plan, kind, item)) is not None}


def _from_pipeline(element: Any) -> bool:
    """Measured by the pipeline; an element of the assistant needs evidence of its own to explain points."""
    fit = element.get("evidence") if isinstance(element, dict) else getattr(element, "fit", None)
    if isinstance(fit, dict):
        return not (fit.get("assistant") or fit.get("added") == "assistant")
    return getattr(element, "evidence", None) != "assistant"


def _glazing(item: Any) -> bool:
    return item.kind == "window" or bool(getattr(item, "glazed", False))


def _closed_window_status(plan: Any, opening: Any, cloud: Any) -> tuple[bool, str]:
    """Require a dense, continuous, flush wall across the opening, with no glazing or view outside."""
    from shapely.geometry import LineString

    from samcloud.assistant.edits_review_rooms import ADD_OPENING_MAX_WALL_POINTS_M2
    from samcloud.assistant.review_tools import _opening_fit

    if cloud is None or opening.kind != "window" or opening.glazed:
        return False, ""
    fit = _opening_fit(cloud, plan, opening)
    if fit["wall_points_per_m2"] <= ADD_OPENING_MAX_WALL_POINTS_M2:
        return False, ""
    volume = _indoor_volume(plan, "opening", opening)
    if volume is None:
        return False, ""
    points, tags = _Scan(cloud).pick(volume[0].buffer(MARGIN_M, join_style=2), *volume[1:])
    counts = cloud.class_counts(tags)
    if any(counts.get(name) for name in WINDOW_SCAN_CLASSES):
        return False, ""
    if any(word in (opening.evidence or "").lower() for word in ("glazing", "glass", "light", "outside", "exterior", "sky")):
        return False, ""
    upm = float(plan.units_per_metre or 1.0)
    centre = np.asarray(opening.center, dtype=float)[:2] / upm
    axis = np.asarray((math.cos(opening.axis_angle), math.sin(opening.axis_angle)), dtype=float)
    normal = np.asarray((-axis[1], axis[0]), dtype=float)
    half_w = float(opening.width_m) / 2.0
    sill, head = float(opening.sill_m), float(opening.head_m)
    half_t = max(float(getattr(opening, "wall_thickness_m", 0.0) or 0.0), 0.1) / 2.0
    storey = cloud.storey_height_m() or 2.5
    ref_high = min(storey - 0.05, head + CLOSED_WINDOW_REF_REACH_M)
    ref_poly = LineString([
        tuple(centre - axis * (half_w + CLOSED_WINDOW_REF_REACH_M)),
        tuple(centre + axis * (half_w + CLOSED_WINDOW_REF_REACH_M)),
    ]).buffer(half_t + MARGIN_M, cap_style=2)
    host = next((w for w in plan.walls if w.id == opening.host_wall_id), None)
    if host is not None and (host_vol := _safe(_indoor_volume, plan, "wall", host)) is not None:
        ref_poly = ref_poly.intersection(host_vol[0].buffer(MARGIN_M, join_style=2))
    for other in plan.walls:
        if host is not None and other.id == host.id or len(other.centreline) < 2:
            continue
        p0, p1 = np.asarray(other.centreline[0][:2], float), np.asarray(other.centreline[-1][:2], float)
        length = float(np.linalg.norm(p1 - p0))
        if length <= 1e-6 or abs(float(axis @ ((p1 - p0) / length))) >= 0.9:
            continue
        if (other_vol := _safe(_indoor_volume, plan, "wall", other)) is not None:
            ref_poly = ref_poly.difference(other_vol[0].buffer(0.03, join_style=2).difference(volume[0].buffer(0.03, join_style=2)))
    all_pts, all_tags = _Scan(cloud).pick(ref_poly, sill, max(head, ref_high))
    wall_pts = all_pts[cloud.cls[all_tags] == 2]
    if not len(wall_pts):
        return False, ""
    rel = wall_pts[:, :2] - centre
    u, n, z = rel @ axis, rel @ normal, wall_pts[:, 2]
    open_mask = (np.abs(u) <= half_w) & (np.abs(n) <= half_t + 0.03) & (z >= sill) & (z <= head)
    if int(open_mask.sum()) < MIN_POINTS:
        return False, ""
    nu = max(1, math.ceil(float(opening.width_m) / CELL_M))
    nz = max(1, math.ceil(max(head - sill, 1e-6) / CELL_M))
    cu = np.clip(np.floor((u[open_mask] + half_w) / CELL_M).astype(int), 0, nu - 1)
    cz = np.clip(np.floor((z[open_mask] - sill) / CELL_M).astype(int), 0, nz - 1)
    cover = len(np.unique(np.column_stack((cu, cz)), axis=0)) / float(nu * nz)
    if cover < CLOSED_WINDOW_MIN_COVER:
        return False, f"only {cover:.0%} of the opening is covered in 0.10 m cells (need 85%)"
    ref_low = max(0.08, sill)
    left_ref = (u < -half_w - 0.02) & (u >= -half_w - CLOSED_WINDOW_REF_REACH_M) & (z >= ref_low) & (z <= head)
    right_ref = (u > half_w + 0.02) & (u <= half_w + CLOSED_WINDOW_REF_REACH_M) & (z >= ref_low) & (z <= head)
    top_ref = (np.abs(u) <= half_w) & (z > head + 0.02) & (z <= ref_high)
    ref_mask = left_ref | right_ref | top_ref
    edges = (
        (open_mask & (u <= -half_w + CLOSED_WINDOW_EDGE_INNER_M), left_ref & (u >= -half_w - CLOSED_WINDOW_EDGE_OUTER_M)),
        (open_mask & (u >= half_w - CLOSED_WINDOW_EDGE_INNER_M), right_ref & (u <= half_w + CLOSED_WINDOW_EDGE_OUTER_M)),
        (open_mask & (z >= head - CLOSED_WINDOW_EDGE_INNER_M), top_ref & (z <= head + CLOSED_WINDOW_EDGE_OUTER_M)),
    )
    compared = 0
    for sign in (1.0, -1.0):
        side_mask = (n >= 0.0) if sign > 0 else (n < 0.0)
        open_side = n[open_mask & side_mask]
        if len(open_side) < CLOSED_WINDOW_MIN_SIDE_POINTS:
            continue
        ref_side = n[ref_mask & side_mask]
        if len(ref_side) < CLOSED_WINDOW_MIN_SIDE_POINTS:
            return False, "surface is offset or unverified on one wall side: blinds or curtain possible"
        if abs(float(np.median(open_side)) - float(np.median(ref_side))) > CLOSED_WINDOW_MAX_OFFSET_M:
            return False, "surface is offset from the wall: blinds or curtain possible"
        for inner_mask, outer_mask in edges:
            inner_side, outer_side = n[inner_mask & side_mask], n[outer_mask & side_mask]
            if len(inner_side) >= CLOSED_WINDOW_MIN_EDGE_POINTS and len(outer_side) >= CLOSED_WINDOW_MIN_EDGE_POINTS:
                if abs(float(np.median(inner_side)) - float(np.median(outer_side))) > CLOSED_WINDOW_MAX_STEP_M:
                    return False, "step at opening edge: blinds or curtain possible"
        compared += 1
    if compared == 0:
        return False, "surface is offset or unverified against the wall: blinds or curtain possible"
    return True, ""


def _closed_window(plan: Any, opening: Any, cloud: Any) -> bool:
    """Require a dense, continuous, flush wall across the opening, with no evidence of glazing or a view outside."""
    return _closed_window_status(plan, opening, cloud)[0]


def window_losses(before: Any, after: Any, cloud: Any, *, only: set[str] | None = None, last: Any = None) -> dict[str, float]:
    """Lost metres per wall plane. Project both plans onto the same axis, including nearly coincident hosts.

    ``last``: the plan right before this change.  An edge accepted changes trimmed off a window earlier (less than
    ``TRIMMED_SHARE`` of it) is not lost once more; of a window they moved or cut further, all counts."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    remaining = {item.id: item for item in after.openings if _glazing(item)}
    original = [item for item in before.openings if _glazing(item)]
    if all(item == remaining.get(item.id) for item in original):
        return {}
    losses = {}
    while original:
        anchor = max(original, key=lambda item: item.width_m)
        origin = np.asarray(anchor.center, float) / (before.units_per_metre or 1.0)
        axis = np.asarray((math.cos(anchor.axis_angle), math.sin(anchor.axis_angle)))
        normal = np.asarray((-axis[1], axis[0]))

        def span(plan: Any, item: Any) -> Any:
            delta = np.asarray(item.center, float) / (plan.units_per_metre or 1.0) - origin
            angle = item.axis_angle - anchor.axis_angle
            centre, half = float(delta @ axis), abs(math.cos(angle)) * item.width_m / 2
            if item is not anchor and (abs(centre) > anchor.width_m / 2 + half or abs(delta @ normal) > 0.15
                                       or abs(math.sin(angle)) > math.sin(math.radians(12))
                                       or min(anchor.head_m, item.head_m) <= max(anchor.sill_m, item.sill_m)):
                return None
            return LineString([(centre - half, 0), (centre + half, 0)])

        old = {item.id: line for item in original if (line := span(before, item)) is not None}
        group = [item for item in original if item.id in old]
        original = [item for item in original if item.id not in old]
        if only is not None:
            old = {key: line for key, line in old.items() if key in only}
        if not old:
            continue
        new = unary_union([line for item in remaining.values() if (line := span(after, item)) is not None])
        for item in group:
            if item.id in old and item.id not in remaining and not new.covers(old[item.id]) and _safe(_closed_window, before, item, cloud):
                old.pop(item.id)
        if last is not None:
            seen = unary_union([line for item in last.openings if _glazing(item) and (line := span(last, item)) is not None])
            for key, line in old.items():
                if 0.0 < line.difference(seen).length < TRIMMED_SHARE * line.length:
                    old[key] = line.intersection(seen)
        covered = unary_union(list(old.values()))
        lost = covered.difference(new)
        # A position correction can move an edge without reducing the union length.
        # A deletion, however, cannot be paid for by widening a different window.
        reduction = max(0.0, covered.length - new.length)
        for key, line in sorted(old.items(), key=lambda pair: pair[0] in remaining):
            length = line.intersection(lost).length
            if key in remaining:
                length = min(length, reduction)
            if length:
                losses[key] = length
                reduction = max(0.0, reduction - length)
                lost = lost.difference(line)
    return losses


def window_gone_with_wall(before: Any, after: Any, opening: Any, cloud: Any, *,
                          before_walls: Iterable[str] | None = None,
                          after_walls: Iterable[str] | None = None) -> bool:
    """True when ``opening`` disappears together with its host wall and fewer than ``MIN_POINTS`` window/glazing points lie in its area."""
    before_set = set(before_walls) if before_walls is not None else {wall.id for wall in getattr(before, "walls", ())}
    after_set = set(after_walls) if after_walls is not None else {wall.id for wall in getattr(after, "walls", ())}
    after_openings = {item.id for item in getattr(after, "openings", ())}
    if not (
        opening.host_wall_id in before_set
        and opening.host_wall_id not in after_set
        and opening.id not in after_openings
    ):
        return False
    if cloud is None:
        return True
    volume = _safe(_indoor_volume, before, "opening", opening)
    if volume is None:
        return True
    _points, tags = _Scan(cloud).pick(volume[0].buffer(MARGIN_M, join_style=2), *volume[1:])
    counts = cloud.class_counts(tags)
    return sum(int(counts.get(name) or 0) for name in WINDOW_SCAN_CLASSES) < MIN_POINTS


def check_indoor(before: Any, after: Any, changes: list[Any], params: dict[str, Any], cloud: Any, start: Any = None, *,
                 settled: Iterable[dict[str, Any]] = (), passed: list[dict[str, Any]] | None = None) -> set[str]:
    """Raise :class:`EditError` when ``changes`` take an element away that the cloud still shows (``start``: the model the
    run started from).  Returns the elements the edit depends on (:func:`_check`)."""
    if not any(change.change != "added" and change.kind != "room" for change in changes):
        return set()
    start = before if start is None else start
    scan, old, last, new = _Scan(cloud), _indoor_state(start), _indoor_state(before), _indoor_state(after)

    def mirror(points: np.ndarray) -> bool:
        upm = float(start.units_per_metre or 1.0)
        faces = [(np.asarray(wall.centreline[0][:2], float) / upm, np.asarray(wall.centreline[-1][:2], float) / upm) for wall in after.walls]

        def near(box: Any) -> np.ndarray:
            (ax, ay, az), (bx, by, bz) = box
            return cloud.xyz_m(cloud.select({"x": [ax, bx], "y": [ay, by], "z": [az, bz]}))

        return _is_reflection(points, faces, near)

    links = _check(scan, old, last, new, params, trusted=_from_pipeline, mirror=mirror, settled=settled, passed=passed)
    openings = {change.element_id for change in changes if change.kind == "opening" and change.change != "added"}
    for opening in start.openings:
        if opening.id not in openings:
            continue
        there = any(item.id == opening.id for item in after.openings)
        if not there and opening.host_wall_id in old and opening.host_wall_id not in new:
            continue  # judged with its wall
        volume = _safe(_indoor_volume, start, "opening", opening)
        if volume is not None:
            links |= _check_opening(start, after, opening, volume, scan, params, removed=not there)
    with_wall = {
        item.id
        for item in start.openings
        if window_gone_with_wall(start, after, item, cloud, before_walls=old, after_walls=new)
    }
    removed = openings - {item.id for item in after.openings if _glazing(item)} - with_wall
    if any(item.id in removed and _glazing(item) for item in start.openings):
        losses = window_losses(start, after, cloud, only=removed, last=before)
        unsettled = dict(losses)
        recorded: list[dict[str, Any]] = []
        for item in start.openings:
            if item.id not in removed or not _glazing(item):
                continue
            volume = _safe(_indoor_volume, start, "opening", item)
            if volume is None:
                continue
            loss = float(losses.get(item.id, 0.0))
            before_now = _settled(settled, item.kind, volume, {"loss": loss})
            if before_now is not None:
                unsettled.pop(item.id, None)
            if passed is not None:
                recorded.append(before_now or {"kind": item.kind, **_place_of(volume), "loss": round(loss, 3)})
        if sum(unsettled.values()) > WINDOW_COVERAGE_TOLERANCE_M:
            from samcloud.assistant.edits import EditError

            key = next(iter(unsettled))
            item = next((opening for opening in start.openings if opening.id == key), None)
            why = _safe(_closed_window_status, start, item, cloud) if item is not None else None
            detail = f" ({why[1]})" if isinstance(why, tuple) and why[1] else ""
            raise EditError(f"{key}: no other window covers this span and the points do not prove a closed wall{detail}. "
                            "Keep the window or correct its size and position.", key=KEY, params={"id": key})
        if passed is not None:
            passed.extend(recorded)
    return links


def _opening_share(volume: tuple[Any, float, float], other: tuple[Any, float, float], axis: np.ndarray) -> tuple[float, float, float, float] | None:
    """The part (u0, u1, z0, z1; u along the wall from the middle of ``volume``) another opening covers."""
    if volume[0].buffer(0.3, join_style=2).intersection(other[0]).area < 0.3 * min(volume[0].area, other[0].area):
        return None  # in another wall
    centre = np.asarray(volume[0].centroid.coords[0])
    u = (np.asarray(other[0].exterior.coords)[:, :2] - centre) @ axis
    return float(u.min()), float(u.max()), other[1], other[2]


def _check_opening(start: Any, after: Any, opening: Any, volume: tuple[Any, float, float], scan: _Scan, params: dict[str, Any],
                   *, removed: bool) -> set[str]:
    """A door or window is seen as a hole in a scanned wall or as door / window points; what another opening (or its own new
    size) still covers is not lost."""
    because = str(params.get("because") or (params.get("params") or {}).get("because") or "")
    polygon, low, high = volume
    low = max(low, 0.08)
    axis = np.asarray((math.cos(opening.axis_angle), math.sin(opening.axis_angle)))  # a short piece is wider than long
    half = float(opening.width_m) / 2.0
    parts = {item.id: part for item in after.openings if (own := _safe(_indoor_volume, after, "opening", item)) is not None
             and (part := _opening_share(volume, own, axis)) is not None}
    covers = list(parts.values())
    known = {item.id: item for item in start.openings}
    partners = {key for key in parts if key != opening.id and (key not in known or _safe(_indoor_volume, start, "opening", known[key])
                != next(_safe(_indoor_volume, after, "opening", item) for item in after.openings if item.id == key))}
    links = {opening.id, *partners} if partners else set()
    grid_u, grid_z = (item.ravel() for item in np.meshgrid(np.linspace(-half, half, 41), np.linspace(low, max(high, low + 0.01), 41)))

    def lost(u: np.ndarray, z: np.ndarray) -> np.ndarray:
        keep = np.ones(len(u), dtype=bool)
        for u0, u1, z0, z1 in covers:
            keep &= ~((u >= u0 - 0.03) & (u <= u1 + 0.03) & (z >= z0 - 0.03) & (z <= z1 + 0.03))
        return keep

    share = float(lost(grid_u, grid_z).mean())
    if share < 0.3:
        return links
    if scan.cloud is None:
        if share >= NO_CLOUD_LOST:
            _refuse(opening.kind, opening.id, 0, share, because, removed=removed, measured=False)
        return links
    centre = np.asarray(polygon.centroid.coords[0])
    points, tags = scan.pick(polygon.buffer(MARGIN_M, join_style=2), low, high)
    u = (points[:, :2] - centre) @ axis
    free = lost(u, points[:, 2])
    points, tags, u = points[free], tags[free], u[free]
    leaf = sum(count for name, count in scan.counts(tags).items() if name in ("door", "window"))
    if len(points) >= MIN_POINTS and leaf >= 0.3 * len(points):
        _refuse(opening.kind, opening.id, leaf, leaf / len(points), because, removed=removed)
    walls = [(item.id, wall) for item in after.walls if (wall := _safe(_indoor_volume, after, "wall", item)) is not None]
    whole = max(walls, key=lambda row: (row[0] == opening.host_wall_id, row[1][0].buffer(MARGIN_M).intersection(polygon).area),
                default=(None, None))[1]  # the host; after a merge the wall that took its place
    if whole is None or whole[0].distance(polygon) > 0.5:
        return links
    # the ring around the opening: a hole only counts where the wall beside it is scanned
    around = polygon.buffer(0.4, cap_style=2, join_style=2).intersection(whole[0].buffer(MARGIN_M, join_style=2))
    sides = around.difference(polygon.buffer(0.1, cap_style=2, join_style=2))  # wider than the margin: only left and right
    points = points[np.abs(u) < half - CELL_M]  # without the reveals
    inner = _cover((polygon, low, high), points, CELL_M, axis) / share if len(points) else 0.0
    seen = []
    for part in getattr(sides, "geoms", [sides]):
        if part.area > 0.01:
            beside, _tags = scan.pick(part, low, high)
            seen.append(_cover((part, low, high), beside, CELL_M, axis) if len(beside) else 0.0)
    if seen and min(seen) >= 0.5 and inner < 0.2:
        _refuse(opening.kind, opening.id, len(points), 1.0 - inner, because, removed=removed, hole=True)
    return links


_VOLUMES: dict[int, tuple[Any, Any, float]] = {}  # outdoor elements are shared between the copies of a scene


def _outdoor_state(scene: Any, *, ground: bool = False) -> State:
    from samcloud.assistant.domains.outdoor_selection import kind_of, origin_offset

    dz = float(origin_offset(scene)[2])
    if len(_VOLUMES) > 20000:
        _VOLUMES.clear()
    state: State = {}
    for element in scene.elements.values():
        kind = kind_of(element)
        if (kind in GROUND_KINDS) is not ground:
            continue
        hit = _VOLUMES.get(id(element))
        if hit is None or hit[0] is not element or hit[2] != dz:
            hit = _VOLUMES[id(element)] = (element, _safe(_outdoor_volume, scene, element), dz)
        if hit[1] is not None:
            state[element.id] = (kind, element, hit[1])
    return state


def _check_ground(start: State, before: State, after: State) -> set[str]:
    """Refuse the step when an element flush with the ground is gone or no longer recognisable and no other one of its kind
    stands for it.  Returns the elements it was only allowed for."""
    from shapely.ops import unary_union

    def others(state: State, element_id: str) -> tuple[Any, set[str]]:
        """What stands for the element: unchanged ones of its kind, and changed ones that only take their former space."""
        kind, _element, (shape, *_z) = start[element_id]
        reach = CURB_TWIN_M if kind == "curb" else MARGIN_M
        twins, partners = [], set()
        for key, (other_kind, _other, volume) in state.items():
            if key == element_id or other_kind != kind or not _meets(volume, shape.bounds, reach):
                continue
            if key not in start or not _same(start[key][2], volume):
                former = unary_union([row[2][0] for row in start.values() if row[0] == kind and _meets(row[2], volume[0].bounds, reach)])
                if volume[0].intersection(former.buffer(MARGIN_M, join_style=2)).area < CONTAINED * volume[0].area:
                    continue
                partners.add(key)
            twins.append(volume[0].buffer(reach, join_style=2))
        return unary_union(twins), partners

    def lost(state: State, element_id: str) -> bool:
        kind, _element, (shape, *_z) = start[element_id]
        rest = shape.difference(others(state, element_id)[0])
        if rest.area <= (1.0 - CONTAINED) * shape.area:
            return False
        if element_id not in state:
            return True
        own, grid = state[element_id][2][0], _grid(shape)
        reach = SHIFT_M if kind == "curb" or grid is None else min(SHIFT_M, SHIFT_SHARE * grid[4])
        return max(1.0 - own.area / shape.area, rest.difference(own.buffer(reach, join_style=2)).area / shape.area) > NO_CLOUD_LOST

    links: set[str] = set()
    touched = _changed(before, after)
    boxes = [row[2][0].bounds for key in touched for state in (before, after) if (row := state.get(key)) is not None]
    for element_id in _changed(start, after) if touched else []:
        if start[element_id][2][0].area <= 0 or not any(_meets(start[element_id][2], box, 0.5) for box in boxes):
            continue
        if not lost(after, element_id):
            if element_id in touched and element_id not in after:
                links |= {element_id, *partners} if (partners := others(after, element_id)[1]) else set()
        elif element_id in touched or not lost(before, element_id):
            _refuse_ground(start[element_id][0], element_id)
    return links


def _refuse_ground(kind: str, element_id: str) -> None:
    from samcloud.assistant.edits import EditError

    raise EditError(f"{element_id} ({kind}) lies flush with the ground, so the points cannot show that it is wrong. Automatically only a "
                    "duplicate is removed, and nothing is moved or shrunk beyond recognition. Report it instead; the user can do it in the chat.",
                    key=KEY_GROUND, params={"id": element_id})


def check_outdoor(before: Any, after: Any, changes: list[Any], params: dict[str, Any], cloud: Any, start: Any = None) -> set[str]:
    if all(change.change == "added" for change in changes):
        return set()
    start = before if start is None else start
    unmeasured = {change.element_id for change in changes if change.kind in GROUND_KINDS and change.change != "added"}
    links: set[str] = set()
    if unmeasured:
        first, now = _outdoor_state(start, ground=True), _outdoor_state(after, ground=True)
        links = _check_ground(first, _outdoor_state(before, ground=True), now)
        for change in changes:  # without a usable shape nothing can show that it is a duplicate
            if change.element_id in unmeasured and change.change == "removed" and change.element_id in start.elements and change.element_id not in first:
                _refuse_ground(change.kind, change.element_id)
    old = _outdoor_state(start)
    last, new = _outdoor_state(before), _outdoor_state(after)

    def with_building(element_id: str) -> bool:  # judged with its building
        home = getattr(old[element_id][1], "building_id", None)
        return home is not None and home != element_id and home in old and home not in new

    return links | _check(_OutdoorScan(cloud), old, last, new, params, trusted=lambda _element: True, skip=with_building)


def _op_field(op: Any, name: str) -> Any:
    return op.get(name) if isinstance(op, dict) else getattr(op, name, None)


def bundles(ops: list[Any], links: dict[int, set[str]] | None, keys: list[str] | None = None) -> list[list[int]]:
    """The indices of ``ops`` that only make sense together, in order: an edit and what it depends on (``links``: the
    ``visible_links`` of the proposal that applied them), and the ops with the same ``keys``."""
    root = list(range(len(ops)))

    def find(index: int) -> int:
        while root[index] != index:
            index = root[index]
        return index

    names = [{str(item) for item in (_op_field(op, "target"), *((_op_field(op, "params") or {}).get("_created_ids") or [])) if item}
             for op in ops]
    for index in range(len(ops)):
        linked = (links or {}).get(index) or set()
        for other in range(index):
            if names[other] & linked or (keys is not None and keys[other] == keys[index]):
                a, b = find(other), find(index)
                root[max(a, b)] = min(a, b)
    groups: dict[int, list[int]] = {}
    for index in range(len(ops)):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())


def unexplained_edits(proposal: Any, records: list[dict[str, Any]]) -> list[str]:
    """The ids of the stored edits (oldest first) that take something visible away in the model as it is now: they were
    allowed for a replacement that was taken back since.  ``proposal``: a new, protected one on the run's first model."""
    from samcloud.assistant.edits import EditError

    bad = []
    for record in records:
        for op in record.get("ops") or []:
            try:
                proposal.apply(op, replay=True)
            except EditError as error:
                if error.key in (KEY, KEY_HOLE, KEY_NO_CLOUD, KEY_GROUND):
                    bad.append(str(record.get("id")))
                    break
            except Exception as error:  # noqa: BLE001 - an op that needs more than the model: not judged here
                LOGGER.info("visible guard: op not replayed (%s)", type(error).__name__)
    return bad


def _movable(counts: dict[str, int]) -> bool:
    total = sum(counts.values())
    movable = sum(count for name, count in counts.items() if any(word in name.lower() for word in MOVABLE_WORDS))
    return total > 0 and movable >= MOVABLE_SHARE * total


def _safe(function: Callable[..., Any], *arguments: Any) -> Any:
    try:
        return function(*arguments)
    except Exception as error:  # noqa: BLE001 - an element without a usable shape cannot be measured
        LOGGER.debug("visible guard: no volume (%s)", type(error).__name__)
        return None


__all__ = ["BECAUSE", "EXCEPTIONS", "KEY", "KEY_GROUND", "KEY_HOLE", "KEY_NO_CLOUD", "bundles", "check_indoor", "check_outdoor", "unexplained_edits", "window_gone_with_wall"]
