# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Wardrobe fronts: a tall furniture front standing in front of a measured wall becomes one built-in unit.

A floor-to-ceiling wardrobe hides the wall behind it.  When the wall stage already found that wall (seen from the
other room, or above / beside the unit), the scan still shows the unit only as its FRONT: a vertical surface of
furniture-class points running from near the floor to near the ceiling, parallel to the wall face, 0.25-1.0 m in
front of it.  Nothing between the wall face and that front is observed (closed doors), so neither the footprint
tracing nor the built-in front detection (which needs a measured wall line at the front) finds the unit; the plan
then shows an empty strip of room and the IFC has no wardrobe.

This stage runs after the double-line walls: for every room-side wall face it looks for such a front in the points of
the classified cloud and adds the unit as an A-EINB built-in strip (wall face -> front, measured top height).  The
wall stays where it is (its measured position); furniture outlines inside the strip are absorbed.  Only general
evidence is used (heights, depths and coverages in metres times ``units_per_metre``), no project constants.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any, Iterable

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .raster_grid import RasterGrid

WARDROBE_ID_BASE = 3_000_000


@dataclass(frozen=True, slots=True)
class WardrobeFrontSettings:
    """``indoor_wardrobe_fronts`` in config/ortho_plan.yaml (metres)."""

    enabled: bool = True
    min_depth_m: float = 0.25          # front at least this far in front of the wall face ...
    max_depth_m: float = 1.00          # ... and at most this far (deeper is free-standing furniture)
    min_length_m: float = 0.60         # a unit spans at least this along the wall
    bottom_max_m: float = 0.60         # the front reaches down to at least this height above the floor ...
    top_min_m: float = 1.70            # ... and up to at least this height (a tall unit, not a sideboard)
    height_cover: float = 0.55         # share of the 0.1 m height bins between bottom and top that hold front points
    along_bin_m: float = 0.10
    depth_bin_m: float = 0.03
    min_points_per_cell: int = 4
    depth_tolerance_m: float = 0.06    # the front of one unit is straight: bins within this of the run's median depth
    run_gap_m: float = 0.30            # bins without a front up to this gap stay in one run
    chain_gap_m: float = 0.60          # collinear wall faces with along-gaps up to this are scanned as one line
    max_free_floor: float = 0.30       # a strip that is mostly measured free floor is walkable space, not a unit
    max_inside_points: float = 0.65    # share of strip cells (mid height, behind the front) holding points: an open room, not a closed unit
    min_cover_existing: float = 0.40   # a strip already covered this much by a built-in / furniture outline is left alone
    classes: tuple[int, ...] = (17, 1)  # furniture and loose items (clothes behind mirror doors) of the classified cloud; kitchen units have their own stage

    @classmethod
    def from_mapping(cls, data: Any) -> "WardrobeFrontSettings":
        if isinstance(data, bool):
            return cls(enabled=data)
        if not isinstance(data, dict):
            return cls()
        known = {item.name for item in fields(cls)}
        values = {key: (tuple(value) if key == "classes" else value) for key, value in data.items() if key in known}
        return cls(**values)


def _faces_of_pieces(pieces: Iterable[dict[str, Any]], upm: float, settings: "WardrobeFrontSettings") -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(start, end, room normal) of the wall faces of the double-line pieces, collinear faces of one line chained.

    Both faces of a piece are used (the wall between two rooms has a unit on either side); faces of one wall line that
    look the same way (offset within ``depth_tolerance_m``, along-gap up to ``chain_gap_m``) form one chain, so a unit is
    measured along the whole line even where the wall stage split it into pieces.
    """
    raw = []
    for piece in pieces or ():
        solid = piece.get("solid_normal")
        if solid is None:
            continue
        solid = np.asarray(solid, dtype=float)
        for key, normal in (("face", -solid), ("face_b", solid)):
            face = piece.get(key)
            if not face or len(face) < 2:
                continue
            start, end = np.asarray(face[0], dtype=float), np.asarray(face[-1], dtype=float)
            if float(np.linalg.norm(end - start)) <= 1e-9:
                continue
            raw.append((start, end, normal / max(float(np.linalg.norm(normal)), 1e-12)))
    chains: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    tolerance, gap = settings.depth_tolerance_m * upm, settings.chain_gap_m * upm
    for item in sorted(raw, key=lambda value: -float(np.linalg.norm(value[1] - value[0]))):
        start, end, normal = item
        placed = False
        for chain in chains:
            s0, e0, n0 = chain[0]
            if float(np.dot(normal, n0)) < math.cos(math.radians(3.0)):
                continue
            direction = np.asarray((n0[1], -n0[0]))
            offsets = [float(np.dot(point - s0, n0)) for point in (start, end)]
            if max(abs(value) for value in offsets) > tolerance:
                continue
            spans = [sorted((float(np.dot(a - s0, direction)), float(np.dot(b - s0, direction)))) for a, b, _ in chain]
            lo, hi = sorted((float(np.dot(start - s0, direction)), float(np.dot(end - s0, direction))))
            if min(max(lo - span[1], span[0] - hi, 0.0) for span in spans) > gap:
                continue
            chain.append(item)
            placed = True
            break
        if not placed:
            chains.append([item])
    faces = []
    for chain in chains:
        s0, _, n0 = chain[0]
        direction = np.asarray((n0[1], -n0[0]))
        positions = [float(np.dot(point - s0, direction)) for a, b, _ in chain for point in (a, b)]
        offset = float(np.median([float(np.dot(point - s0, n0)) for a, b, _ in chain for point in (a, b)]))
        base = s0 + n0 * offset
        faces.append((base + direction * min(positions), base + direction * max(positions), n0))
    return faces


def _lookup(mask: np.ndarray, grid: RasterGrid, points: np.ndarray) -> np.ndarray:
    cols = np.floor((points[:, 0] - grid.min_x) / grid.pixel_size).astype(np.int64)
    rows = np.floor((grid.max_y - points[:, 1]) / grid.pixel_size).astype(np.int64)
    inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
    values = np.zeros(len(points), dtype=bool)
    values[inside] = mask[rows[inside], cols[inside]]
    return values


def _front_bins(
    along: np.ndarray, depth: np.ndarray, z: np.ndarray, length: float, upm: float, settings: WardrobeFrontSettings,
) -> np.ndarray:
    """Per along-bin the depth (wall face -> front) of a tall vertical front, NaN where there is none."""
    abin, dbin, zbin = settings.along_bin_m * upm, settings.depth_bin_m * upm, 0.10 * upm
    n_along = max(1, int(math.ceil(length / abin)))
    n_depth = int(math.ceil((settings.max_depth_m - settings.min_depth_m) / settings.depth_bin_m)) + 1
    result = np.full(n_along, np.nan)
    if not len(along):
        return result
    ia = np.clip((along / abin).astype(int), 0, n_along - 1)
    idp = np.clip(((depth - settings.min_depth_m * upm) / dbin).astype(int), 0, n_depth - 1)
    iz = np.clip((z / zbin).astype(np.int64), 0, 62)
    count = np.zeros((n_along, n_depth), dtype=np.int64)
    zmask = np.zeros((n_along, n_depth), dtype=np.int64)
    np.add.at(count, (ia, idp), 1)
    np.bitwise_or.at(zmask, (ia, idp), np.left_shift(np.int64(1), iz))
    # a front with its neighbour in depth (a 3 cm bin may split the surface)
    pair_mask = zmask.copy()
    pair_mask[:, :-1] |= zmask[:, 1:]
    pair_count = count.copy()
    pair_count[:, :-1] += count[:, 1:]
    bottom_bin = int(settings.bottom_max_m / 0.10)
    top_bin = int(settings.top_min_m / 0.10)
    for index in range(n_along):
        for column in range(n_depth - 1, -1, -1):  # the front of a unit is the surface farthest from the wall (its inside is never seen)
            if pair_count[index, column] < settings.min_points_per_cell or count[index, column] == 0:
                continue
            bits = int(pair_mask[index, column])
            occupied = [level for level in range(63) if bits >> level & 1]
            low, high = occupied[0], occupied[-1]
            if low > bottom_bin or high < top_bin:
                continue
            if len(occupied) / max(high - low + 1, 1) < settings.height_cover:
                continue
            result[index] = settings.min_depth_m * upm + (column + 0.5) * dbin
            break
    return result


def _runs(fronts: np.ndarray, upm: float, settings: WardrobeFrontSettings) -> list[tuple[int, int, float]]:
    """(first bin, last bin, depth) of straight front runs."""
    runs: list[tuple[int, int, float]] = []
    gap = max(1, int(round(settings.run_gap_m / settings.along_bin_m)))
    valid = np.flatnonzero(~np.isnan(fronts))
    if not len(valid):
        return runs
    groups: list[list[int]] = [[int(valid[0])]]
    for index in valid[1:]:
        current = groups[-1]
        depth = float(np.median(fronts[current]))
        if int(index) - current[-1] <= gap + 1 and abs(float(fronts[index]) - depth) <= settings.depth_tolerance_m * upm:
            current.append(int(index))
        else:
            groups.append([int(index)])
    for group in groups:
        depth = float(np.median(fronts[group]))
        members = [index for index in group if abs(float(fronts[index]) - depth) <= settings.depth_tolerance_m * upm]
        if not members:
            continue
        runs.append((members[0], members[-1], float(np.median(fronts[members]))))
    return runs


def add_wardrobe_fronts(
    layers: dict[str, list[dict[str, Any]]],
    wall_pieces: Iterable[dict[str, Any]] | None,
    points: np.ndarray,
    classes: np.ndarray,
    free_floor: np.ndarray,
    grid: RasterGrid,
    units_per_metre: float,
    ceiling_height: float,
    *,
    label_of: Any = None,
    settings: WardrobeFrontSettings = WardrobeFrontSettings(),
) -> dict[str, Any]:
    """Add A-EINB built-in units for tall furniture fronts in front of wall faces; returns statistics.

    ``points`` are cloud points in plan units with z above the floor, ``classes`` their class codes; ``free_floor`` the
    measured free floor raster.  ``label_of(strip)`` names a unit (e.g. from the fine labels); default "Schrank".
    """
    stats: dict[str, Any] = {"wardrobe_fronts": 0, "wardrobe_fronts_m": 0.0, "wardrobe_fronts_skipped": {}, "wardrobe_front_units": []}
    if not settings.enabled or points is None or not len(points):
        return stats
    upm = max(float(units_per_metre), 1e-9)
    from .builtin_fronts import _absorb_furniture, _absorb_einb

    def skip(reason: str) -> None:
        stats["wardrobe_fronts_skipped"][reason] = stats["wardrobe_fronts_skipped"].get(reason, 0) + 1

    selected = np.isin(np.asarray(classes), np.asarray(settings.classes)) & (points[:, 2] > 0.0) & (points[:, 2] < ceiling_height)
    tall_points = np.asarray(points, dtype=float)[selected]
    all_points = np.asarray(points, dtype=float)
    if not len(tall_points):
        return stats
    existing = [
        Polygon(entity["points"]).buffer(0) for name in ("A-EINB", "A-FURN") for entity in layers.get(name, [])
        if entity.get("type") == "polyline" and entity.get("closed") and len(entity.get("points", [])) >= 3
    ]
    accepted: list[Polygon] = []
    free = np.asarray(free_floor, dtype=bool)
    for start, end, normal in _faces_of_pieces(wall_pieces, upm, settings):
        length = float(np.linalg.norm(end - start))
        if length < settings.min_length_m * upm:
            continue
        direction = (end - start) / length
        relative = tall_points[:, :2] - start
        along, depth = relative @ direction, relative @ normal
        member = (along >= 0.0) & (along <= length) & (depth >= settings.min_depth_m * upm) & (depth <= settings.max_depth_m * upm)
        if int(member.sum()) < settings.min_points_per_cell:
            continue
        fronts = _front_bins(along[member], depth[member], tall_points[member, 2], length, upm, settings)
        for first, last, front_depth in _runs(fronts, upm, settings):
            a, b = first * settings.along_bin_m * upm, min((last + 1) * settings.along_bin_m * upm, length)
            if b - a < settings.min_length_m * upm:
                skip("short")
                continue
            corners = [start + direction * a, start + direction * b, start + direction * b + normal * front_depth, start + direction * a + normal * front_depth]
            strip = Polygon([tuple(point) for point in corners])
            if not strip.is_valid or strip.area <= 0.0:
                continue
            inner = strip.buffer(-0.05 * upm)
            if inner.is_empty:
                skip("thin")
                continue
            # walkable: the strip floor was measured free
            samples = _strip_samples(start, direction, normal, a, b, 0.05 * upm, front_depth - 0.05 * upm, 0.05 * upm)
            if len(samples) and float(np.mean(_lookup(free, grid, samples))) > settings.max_free_floor:
                skip("free_floor")
                continue
            # a closed unit hides its inside: points at mid height behind the front fill only a small share of the strip
            if _inside_share(all_points, start, direction, normal, a, b, front_depth, upm) > settings.max_inside_points:
                skip("open_inside")
                continue
            covered = max((strip.intersection(other).area for other in existing + accepted if other.intersects(strip)), default=0.0)
            if covered >= settings.min_cover_existing * strip.area:
                skip("covered")
                continue
            near = (np.abs(relative @ normal - front_depth) <= settings.depth_tolerance_m * upm) & (relative @ direction >= a) & (relative @ direction <= b)
            top = float(np.percentile(tall_points[near, 2], 98.0)) if int(near.sum()) else settings.top_min_m * upm
            top = min(top, ceiling_height)
            identifier = WARDROBE_ID_BASE + int(stats["wardrobe_fronts"])
            label = (label_of(strip) if label_of is not None else None) or "Schrank"
            layers["A-EINB"], _ = _absorb_einb(layers.get("A-EINB", []), strip)
            _absorb_furniture(layers, strip, strip.buffer(0.10 * upm))
            layers.setdefault("A-EINB", []).append({
                "type": "polyline", "points": [[float(x), float(y)] for x, y in strip.exterior.coords[:-1]], "closed": True, "holes": [],
                "_einb_kind": "builtin_front", "_einb_id": identifier, "_height_m": top / upm, "_wardrobe_front": True,
            })
            layers["A-EINB"].append({"type": "text", "_einb_owner": identifier, "text": label, "point": list(strip.representative_point().coords[0]), "height": 0.10 * upm, "rotation": 0.0})
            accepted.append(strip)
            stats["wardrobe_fronts"] += 1
            stats["wardrobe_fronts_m"] = round(stats["wardrobe_fronts_m"] + (b - a) / upm, 3)
            stats["wardrobe_front_units"].append({
                "length_m": round((b - a) / upm, 3), "depth_m": round(front_depth / upm, 3), "top_m": round(top / upm, 3),
                "bounds": [round(float(value) / upm, 3) for value in strip.bounds], "label": label,
            })
    return stats


def _strip_samples(start: np.ndarray, direction: np.ndarray, normal: np.ndarray, a: float, b: float, d0: float, d1: float, step: float) -> np.ndarray:
    if b <= a or d1 <= d0:
        return np.empty((0, 2))
    along = np.arange(a + step / 2.0, b, step)
    depth = np.arange(d0, d1 + 1e-9, step)
    grid_a, grid_d = np.meshgrid(along, depth)
    return start[None, :] + grid_a.reshape(-1, 1) * direction[None, :] + grid_d.reshape(-1, 1) * normal[None, :]


def _inside_share(points: np.ndarray, start: np.ndarray, direction: np.ndarray, normal: np.ndarray, a: float, b: float, front: float, upm: float) -> float:
    """Share of 0.1 m cells of the strip (between the wall face and 0.10 m behind the front) holding points at 0.6-1.6 m."""
    inner_far = front - 0.10 * upm
    if inner_far <= 0.05 * upm:
        return 0.0
    relative = points[:, :2] - start
    along, depth = relative @ direction, relative @ normal
    member = (along >= a) & (along <= b) & (depth >= 0.05 * upm) & (depth <= inner_far) & (points[:, 2] >= 0.6 * upm) & (points[:, 2] <= 1.6 * upm)
    cell = 0.10 * upm
    n_along, n_depth = max(1, int(math.ceil((b - a) / cell))), max(1, int(math.ceil((inner_far - 0.05 * upm) / cell)))
    if not member.any():
        return 0.0
    ia = np.clip(((along[member] - a) / cell).astype(int), 0, n_along - 1)
    idp = np.clip(((depth[member] - 0.05 * upm) / cell).astype(int), 0, n_depth - 1)
    return float(len(np.unique(ia * n_depth + idp))) / float(n_along * n_depth)


def strip_union(entities: Iterable[dict[str, Any]]) -> Any:
    """Union of the wardrobe strips of a layer (tests / reports)."""
    shapes = [Polygon(entity["points"]) for entity in entities if entity.get("_wardrobe_front")]
    return unary_union(shapes) if shapes else Polygon()
