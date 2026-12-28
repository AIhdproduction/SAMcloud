# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Furniture the plan lost: scan instances that no plan item represents become plan items.

The 2D plan forms its furniture from the orthophoto; a chair standing close to a table, or a hob inside a kitchen run,
can end up without an item of its own.  The classified cloud still knows them as separate instances (instance id +
label).  An instance is added only with strong evidence and only for classes whose shape the reconstruction handles:

* standing furniture (chairs, armchairs, tables, single cabinets / sideboards / chests of drawers / bookcases): enough
  points, standing on the floor (a thin flat table top and low storage need no floor points), a class-plausible height
  and size, and (almost) none of its points inside another item's outline;
* kitchen inserts (hob, sink): lying on a kitchen base run at worktop height, with no item of the same kind on that run.

All thresholds are metric class priors (furniture dimensions), nothing is project specific.  Added items carry
``fit["added"] = "instance"`` so the 2D DXF can draw them and reviewers can find them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely.geometry import MultiPoint, Polygon


@dataclass(frozen=True, slots=True)
class _Rule:
    label: str  # German display label
    semantic: str  # canonical English label
    catalogue_kind: str | None
    area_m2: tuple[float, float]
    top_m: tuple[float, float]
    min_points: int
    kitchen_insert: bool = False
    # a table whose legs and the floor under it are not furniture-class points is still a table: a thin flat top (seen
    # only from above) is accepted without floor points
    flat_top: bool = False
    # low storage (chest of drawers, sideboard) stands on the floor even when only its upper part is furniture class
    floor_optional: bool = False
    # a storage piece is at least this long on its long side (a 0.3 m stump with a "sideboard" label is a fragment)
    min_length_m: float = 0.0


# low storage without floor points is carried down to the floor only up to this top height (a piece seen only from 1.0 m
# up is a shelf unit's upper part or hangs on a wall, not a sideboard)
_FLOOR_OPTIONAL_MAX_TOP_M = 1.0
# ... and only when its lower edge (2 % height percentile) is this close to the floor: a board hanging higher stays out
_FLOOR_OPTIONAL_MAX_LOW_M = 0.45
# a table / desk top above this height counts only as a flat top (a stand-up or bar table), never from a tall stacked instance
_TABLE_TOP_NON_FLAT_MAX_M = 0.95
# a flat top: its 2..98 % height spread is at most this (a tilted or stacked instance is not one table top)
_FLAT_TOP_SPREAD_M = 0.25
# a flat top this high or lower is a stool or a step, not a table
_FLAT_TOP_MIN_M = 0.55

_RULES: dict[str, _Rule] = {
    "chair": _Rule("Stuhl", "chair", None, (0.08, 0.60), (0.55, 1.25), 600),
    "stool": _Rule("Hocker", "stool", None, (0.06, 0.35), (0.40, 0.90), 500),
    "armchair": _Rule("Sessel", "armchair", None, (0.25, 1.30), (0.50, 1.15), 1200),
    # top up to 1.25 m: high / standing tables (bar table, stand-up desk) are common in offices
    "table": _Rule("Tisch", "table", None, (0.20, 3.50), (0.35, 1.25), 1000, flat_top=True),
    "dining table": _Rule("Esstisch", "dining table", None, (0.40, 3.50), (0.60, 0.95), 1000, flat_top=True),
    "coffee table": _Rule("Couchtisch", "coffee table", None, (0.15, 1.80), (0.25, 0.60), 800),
    "desk": _Rule("Schreibtisch", "desk", None, (0.40, 2.50), (0.60, 1.25), 1000, flat_top=True),
    # storage: a single cabinet / sideboard / chest of drawers the plan lost (area >= 0.08 m2: a thin front seen from one side;
    # at least 0.45 m long and high: a lower or shorter "piece" is a fragment of a neighbouring unit)
    "chest of drawers": _Rule("Kommode", "chest of drawers", None, (0.08, 2.00), (0.45, 1.30), 300, floor_optional=True, min_length_m=0.45),
    "sideboard": _Rule("Sideboard", "sideboard", None, (0.08, 3.00), (0.45, 1.30), 300, floor_optional=True, min_length_m=0.45),
    "tv stand": _Rule("Sideboard", "tv stand", None, (0.08, 2.50), (0.45, 1.30), 300, floor_optional=True, min_length_m=0.45),
    "nightstand": _Rule("Nachttisch", "nightstand", None, (0.06, 0.60), (0.30, 0.85), 300, floor_optional=True),
    "cabinet": _Rule("Schrank", "cabinet", None, (0.10, 3.00), (0.45, 2.40), 400, min_length_m=0.45),
    "bookcase": _Rule("Bücherregal", "bookcase", None, (0.12, 3.50), (0.40, 2.50), 500, min_length_m=0.45),
    "stove": _Rule("Herd", "stove", "COOKTOP", (0.10, 1.20), (0.80, 1.10), 300, kitchen_insert=True),
    "kitchen sink": _Rule("Spüle", "kitchen sink", "KITCHEN_SINK", (0.10, 1.20), (0.80, 1.10), 300, kitchen_insert=True),
}
_SAME_KIND = {"COOKTOP": ("cooktop", "herd", "stove", "hob"), "KITCHEN_SINK": ("kitchen_sink", "spüle", "kitchen sink", "sink")}


def load_instance_labels(instances_path: Path | str | None) -> dict[int, str]:
    if instances_path is None or not Path(instances_path).is_file():
        return {}
    try:
        payload = json.loads(Path(instances_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {int(item["id"]): str(item.get("label") or "").strip().lower() for item in payload.get("instances", []) if "id" in item}


def _polygon(points: list[list[float]]) -> Polygon | None:
    try:
        polygon = Polygon(points)
        polygon = polygon if polygon.is_valid else polygon.buffer(0)
    except (TypeError, ValueError):
        return None
    return polygon if isinstance(polygon, Polygon) and not polygon.is_empty else None


def _trimmed_rectangle(xy: np.ndarray) -> Polygon | None:
    """Minimum rotated rectangle of the instance's points without stray points (p2..p98 in the rectangle frame)."""
    hull = MultiPoint([tuple(p) for p in np.unique(np.round(xy, 3), axis=0)]).convex_hull
    if not isinstance(hull, Polygon):
        return None
    rectangle = hull.minimum_rotated_rectangle
    corners = np.asarray(rectangle.exterior.coords, dtype=float)[:4]
    u = corners[1] - corners[0]
    if float(np.hypot(*u)) < 1e-9:
        return None
    u = u / np.hypot(*u)
    v = np.asarray((-u[1], u[0]))
    a, b = xy @ u, xy @ v
    a0, a1 = np.percentile(a, [2, 98])
    b0, b1 = np.percentile(b, [2, 98])
    ring = [a0 * u + b0 * v, a1 * u + b0 * v, a1 * u + b1 * v, a0 * u + b1 * v]
    polygon = Polygon(ring)
    return polygon if polygon.is_valid and polygon.area > 0 else None


def discover_missing_items(
    items: list[Any], cloud: Any, instance_labels: dict[int, str], *, units_per_metre: float, floor_z: float, item_factory: Any,
    skipped: list[dict[str, Any]] | None = None,
) -> list[Any]:
    """New plan items for well-evidenced scan instances no item represents (appended to ``items``); returns the new items.

    ``skipped`` (optional) collects ``{"instance", "label", "reason"}`` of every ruled class instance that was not added."""

    def skip(identifier: int, label: str, reason: str) -> None:
        if skipped is not None:
            skipped.append({"instance": int(identifier), "label": label, "reason": reason})

    if cloud is None or not len(cloud.xyz) or not instance_labels:
        return []
    upm = max(float(units_per_metre), 1e-9)
    represented = {int(item.instance_id) for item in items if item.instance_id is not None}
    outlines = [(item, polygon) for item in items if (polygon := _polygon(item.footprint)) is not None]
    kitchen_runs = [polygon for item, polygon in outlines if str(item.catalogue_kind or "").lower() == "kitchen_base"]
    numbers = [int(item.id[1:]) for item in items if str(item.id)[1:].isdigit()]
    next_number = max(numbers or [0]) + 1
    order = np.argsort(cloud.instance, kind="stable")
    sorted_ids = cloud.instance[order]
    added: list[Any] = []
    for identifier, label in sorted(instance_labels.items()):
        rule = _RULES.get(label)
        if rule is None or identifier in represented:
            continue
        start, stop = np.searchsorted(sorted_ids, identifier, side="left"), np.searchsorted(sorted_ids, identifier, side="right")
        if stop - start < rule.min_points:
            skip(identifier, label, "too few points")
            continue
        member = cloud.xyz[order[start:stop]]
        z = (member[:, 2] - floor_z) / upm
        z_top = float(np.percentile(z, 98))
        rectangle = _trimmed_rectangle(member[:, :2])
        if rectangle is None:
            skip(identifier, label, "no outline")
            continue
        area = rectangle.area / (upm * upm)
        z_low = float(np.percentile(z, 2))
        flat = bool(rule.flat_top and z_top >= _FLAT_TOP_MIN_M and z_top - z_low <= _FLAT_TOP_SPREAD_M)
        too_high_unflat = rule.flat_top and z_top > _TABLE_TOP_NON_FLAT_MAX_M and not flat
        corners = np.asarray(rectangle.exterior.coords, dtype=float)[:4]
        long_side = float(max(np.hypot(*(corners[1] - corners[0])), np.hypot(*(corners[2] - corners[1])))) / upm
        if not rule.area_m2[0] <= area <= rule.area_m2[1] or not rule.top_m[0] <= z_top <= rule.top_m[1] or too_high_unflat or long_side < rule.min_length_m:
            skip(identifier, label, f"size/height outside the class prior (area {area:.2f} m2, top {z_top:.2f} m, long side {long_side:.2f} m)")
            continue
        if rule.kitchen_insert:
            run = max(kitchen_runs, key=lambda polygon: polygon.intersection(rectangle).area, default=None)
            if run is None or rectangle.intersection(run).area < 0.5 * rectangle.area:
                skip(identifier, label, "not on a kitchen run")
                continue
            same = _SAME_KIND.get(rule.catalogue_kind or "", ())
            if any(
                polygon.distance(rectangle) <= 2.5 * upm and any(str(text or "").strip().lower() in same for text in (item.catalogue_kind, item.semantic_label, item.label))
                for item, polygon in outlines
            ):
                skip(identifier, label, "kitchen already has one")  # a kitchen has one hob / sink; a second one needs a plan item
                continue
            footprint = rectangle.intersection(run)
            if not isinstance(footprint, Polygon) or footprint.is_empty:
                skip(identifier, label, "no footprint on the run")
                continue
            z_range = None
        else:
            near_floor = int(np.count_nonzero(z < 0.12))
            low_storage = rule.floor_optional and z_top <= _FLOOR_OPTIONAL_MAX_TOP_M and z_low <= _FLOOR_OPTIONAL_MAX_LOW_M
            if near_floor < max(5, int(0.005 * len(z))) and not flat and not low_storage:
                skip(identifier, label, "not standing on the floor")  # a fragment seen only at seat / top height; thin legs give few points
                continue
            inside = np.zeros(len(member), dtype=bool)
            for _item, polygon in outlines:
                inside |= shapely.contains_xy(polygon, member[:, 0], member[:, 1])
            # the measured seat of a chair is smaller than the chair: most points of the instance lie beside it
            seated = rule.semantic == "chair" and any(
                str(item.semantic_label or "").lower() == "chair" and polygon.intersection(rectangle).area >= 0.8 * polygon.area for item, polygon in outlines)
            if float(inside.mean()) > 0.15 or seated:
                skip(identifier, label, "inside an existing item")  # that item represents it
                continue
            footprint = rectangle
            z_range = (floor_z, floor_z + z_top * upm)
            if rule.semantic == "chair":
                from samcloud.ortho.vector.office_furniture import disproven_chair, proven_new_chair

                tables = [polygon for item, polygon in outlines if str(item.semantic_label or "").lower() in _TABLE_LABELS]
                fine = np.array(["", *cloud.fine_names])[cloud.fine[order[start:stop]]]
                if disproven_chair(member, fine, rectangle, tables, floor_z, upm):
                    skip(identifier, label, "labelled as something else and no table near")
                    continue
                if not proven_new_chair(member, fine, rectangle, floor_z, upm):
                    skip(identifier, label, "no seat label, legs or seat with room under it")
                    continue
        ring = [[float(x), float(y)] for x, y in list(footprint.exterior.coords)[:-1]]
        item = item_factory(
            id=f"F{next_number:03d}", instance_id=int(identifier), label=rule.label, semantic_label=rule.semantic,
            catalogue_kind=rule.catalogue_kind, layer="A-EINB" if rule.kitchen_insert else "A-FURN", footprint=ring,
            z_min=None if z_range is None else z_range[0], z_max=None if z_range is None else z_range[1],
            z_source="default" if z_range is None else "points", default_height_m=None if rule.kitchen_insert else rule.top_m[1],
            default_z_m=[0.86, 0.90] if rule.kitchen_insert else None,
            fit={"added": "instance", "instance_label": label, "instance_points": int(stop - start)},
        )
        next_number += 1
        items.append(item)
        added.append(item)
        outlines.append((item, footprint))
    return added


def load_instance_confidences(instances_path: Path | str | None) -> dict[int, float]:
    """``confidence`` per instance id of ``instances.json`` (the classifier's score of the instance's label vote)."""
    if instances_path is None or not Path(instances_path).is_file():
        return {}
    try:
        payload = json.loads(Path(instances_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {int(item["id"]): float(item["confidence"]) for item in payload.get("instances", []) if "id" in item and item.get("confidence") is not None}


# plan labels (table family) that a storage instance label corrects; display name and class prior of the storage kind
_TABLE_LABELS = frozenset({"table", "desk", "dining table", "coffee table", "tisch", "schreibtisch", "esstisch", "couchtisch"})
# instance label -> (display name, key of the class rule in _RULES that its size / height / low edge must satisfy)
_RELABEL: dict[str, tuple[str, str]] = {
    "chest of drawers": ("Kommode", "chest of drawers"), "nightstand": ("Nachttisch", "nightstand"), "sideboard": ("Sideboard", "sideboard"),
    "tv stand": ("Sideboard", "tv stand"), "cabinet": ("Schrank", "cabinet"), "shelf": ("Regal", "bookcase"),
}
# confidence source: the instance's own label score in instances.json; below this the plan's (orthophoto) label stays
_RELABEL_MIN_CONFIDENCE = 0.70
# the item's outline is dominated by its own instance: at least this share of the furniture points inside it belong to that instance
# (an outline that also holds another table's top is not simply a storage piece)
_RELABEL_MIN_OWN_SHARE = 0.60
# a table top is a dense point band this thick at table height (0.55 .. 1.25 m); with this share of the points the item is a table
_TABLE_BAND_THICKNESS_M = 0.10
_TABLE_BAND_SHARE = 0.30


def relabel_storage_items(
    items: list[Any], cloud: Any, instance_labels: dict[int, str], confidences: dict[int, float], *, units_per_metre: float, floor_z: float,
) -> list[dict[str, Any]]:
    """Plan items labelled table / desk whose own instance is confidently a storage piece become that piece (box model, low-piece rules).

    Evidence: instance label with ``confidence >= _RELABEL_MIN_CONFIDENCE`` (instances.json), the target class rule of ``_RULES``
    (outline area, top (98 %), long side of the instance, lower edge for floor-optional storage: the same limits as a discovered
    piece), an outline dominated by this instance (``_RELABEL_MIN_OWN_SHARE``) and no flat table-height top (no
    ``_TABLE_BAND_SHARE`` of its points in one ``_TABLE_BAND_THICKNESS_M`` band between 0.55 and 1.25 m).  Returns what was relabelled."""
    if cloud is None or not len(cloud.xyz) or not instance_labels:
        return []
    upm = max(float(units_per_metre), 1e-9)
    order = np.argsort(cloud.instance, kind="stable")
    sorted_ids = cloud.instance[order]
    changed: list[dict[str, Any]] = []
    for item in items:
        kind = instance_labels.get(int(item.instance_id)) if item.instance_id is not None and int(item.instance_id) > 0 else None
        target = _RELABEL.get(kind or "")
        rule = _RULES.get(target[1]) if target is not None else None
        if target is None or rule is None or item.layer != "A-FURN" or item.catalogue_kind or str(item.semantic_label or "").strip().lower() not in _TABLE_LABELS:
            continue
        confidence = confidences.get(int(item.instance_id))
        if confidence is None or confidence < _RELABEL_MIN_CONFIDENCE:
            continue
        start, stop = np.searchsorted(sorted_ids, int(item.instance_id), side="left"), np.searchsorted(sorted_ids, int(item.instance_id), side="right")
        if stop - start < 300:
            continue
        polygon = _polygon(item.footprint)
        if polygon is None:
            continue
        x0, y0, x1, y1 = polygon.bounds
        near = (cloud.xyz[:, 0] >= x0) & (cloud.xyz[:, 0] <= x1) & (cloud.xyz[:, 1] >= y0) & (cloud.xyz[:, 1] <= y1)
        near[near] = shapely.contains_xy(polygon, cloud.xyz[near, 0], cloud.xyz[near, 1])
        if not near.any() or float(np.mean(cloud.instance[near] == int(item.instance_id))) < _RELABEL_MIN_OWN_SHARE:
            continue
        z = (cloud.xyz[order[start:stop], 2] - floor_z) / upm
        top = float(np.percentile(z, 98))
        edges = np.arange(0.55, 1.25 + _TABLE_BAND_THICKNESS_M, _TABLE_BAND_THICKNESS_M / 2)
        counts, _ = np.histogram(z, bins=edges)
        band = float((counts[:-1] + counts[1:]).max()) / len(z)  # two half-width bins = one band
        if not rule.top_m[0] <= top <= rule.top_m[1] or band >= _TABLE_BAND_SHARE:
            continue
        if not rule.area_m2[0] <= polygon.area / (upm * upm) <= rule.area_m2[1]:
            continue
        if rule.floor_optional and float(np.percentile(z, 2)) > _FLOOR_OPTIONAL_MAX_LOW_M:
            continue  # a board hanging above the floor is not a chest / nightstand / sideboard
        rectangle = _trimmed_rectangle(cloud.xyz[order[start:stop], :2])
        corners = None if rectangle is None else np.asarray(rectangle.exterior.coords, dtype=float)[:4]
        if corners is None or float(max(np.hypot(*(corners[1] - corners[0])), np.hypot(*(corners[2] - corners[1])))) / upm < rule.min_length_m:
            continue
        changed.append({"id": item.id, "from": item.label, "to": target[0], "instance": int(item.instance_id), "confidence": round(confidence, 2), "top_m": round(top, 2)})
        item.label, item.semantic_label = target[0], kind
    return changed


# canonical English semantic labels of catalogue inserts (the plan stores the German display name there)
_CANONICAL_SEMANTIC = {
    "KITCHEN_SINK": "kitchen sink", "COOKTOP": "stove", "WC_WALL": "toilet", "WC_FLOOR": "toilet", "WC": "toilet",
    "WASHBASIN": "washbasin", "BATHTUB": "bathtub", "SHOWER": "shower tray", "BED_DOUBLE": "bed", "BED_SINGLE": "bed",
}


def canonical_semantic_labels(items: list[Any]) -> int:
    """Catalogue inserts get their canonical English semantic label (the display ``label`` stays German); returns the count."""
    changed = 0
    for item in items:
        canonical = _CANONICAL_SEMANTIC.get(str(item.catalogue_kind or ""))
        if canonical and item.semantic_label != canonical:
            item.semantic_label = canonical
            changed += 1
    return changed


_APPLIANCE_NAMES = frozenset({"refrigerator", "fridge", "kühlschrank", "kuehlschrank", "dishwasher", "washing machine", "oven"})
_ROW_UNITS = frozenset({"tall_unit", "oven_tower", "builtin_front"})


def same_piece(piece: Any, other: Any, units_per_metre: float) -> bool:
    """Do two pieces of furniture stand for one thing: ``piece`` lies at least half in ``other`` at the same height and is of its kind,
    or both have the same place and size whatever they are called?  Neighbours, stacked pieces and a chair under a table do not."""
    a, b = _polygon(piece.footprint), _polygon(other.footprint)
    if a is None or b is None or None in (piece.z_min, piece.z_max, other.z_min, other.z_max):
        return False
    height = min(piece.z_max, other.z_max) - max(piece.z_min, other.z_min)
    if height < 0.5 * min(piece.z_max - piece.z_min, other.z_max - other.z_min) or height <= 0.02 * units_per_metre:
        return False
    shared = a.intersection(b).area
    kinds = {"table" if (name := str(item.semantic_label or item.label or "").strip().lower()) in _TABLE_LABELS else name for item in (piece, other)}
    alike = height >= 0.5 * (max(piece.z_max, other.z_max) - min(piece.z_min, other.z_min))
    return shared >= 0.5 * (a.area if len(kinds) == 1 else a.union(b).area) and (len(kinds) == 1 or alike)


def drop_doubles(items: list[Any], units_per_metre: float, cloud: Any = None) -> list[dict[str, Any]]:
    """Remove from ``items`` each piece that a larger one of its kind already stands for; returns what was removed."""
    areas = {id(item): 0.0 if (polygon := _polygon(item.footprint)) is None else polygon.area for item in items}
    kept: list[Any] = []
    dropped = []
    for item in sorted(items, key=lambda item: -areas[id(item)]):
        kind = str(item.semantic_label or item.label or "").strip().lower()
        whole = next((other for other in kept if str(other.semantic_label or other.label or "").strip().lower() == kind and same_piece(item, other, units_per_metre)), None)
        if whole is None:
            kept.append(item)
        else:
            dropped.append({"id": item.id, "label": item.label, "same_as": whole.id})
    if cloud is not None:
        from samcloud.bim.furniture_recon.cloud import select_indices

        plants = [other for other in kept if other.instance_id and other.semantic_label in ("plant", "potted plant")]
        for item in kept:
            if item.instance_id or item.semantic_label != "chair" or (item.fit or {}).get("measured_by") != "office_furniture":
                continue
            chair = _polygon(item.footprint)
            if chair is None:
                continue
            for plant in plants:
                leaves = _polygon(plant.footprint)
                if leaves is None or chair.intersection(leaves).area < 0.45 * chair.area:
                    continue
                ids = select_indices(cloud, chair, 0.0)
                if len(ids) >= 50 and np.mean(cloud.instance[ids] == plant.instance_id) > 0.6:
                    dropped.append({"id": item.id, "label": item.label, "same_as": plant.id})
                    break
    gone = {entry["id"] for entry in dropped}
    items[:] = [item for item in items if item.id not in gone]
    return dropped


def merge_split_appliances(items: list[Any], cloud: Any, *, units_per_metre: float, cell_m: float = 0.05, min_cover: float = 0.6) -> list[dict[str, Any]]:
    """A kitchen row unit without instance (tall unit) that is really the rest of an appliance the row split cut off.

    When the appliance's own instance points cover most of the neighbouring row unit seen from above, the unit is
    removed and the appliance takes the union of both outlines (its minimum rotated rectangle).  Returns what was merged."""
    if cloud is None or not len(cloud.xyz):
        return []
    upm = max(float(units_per_metre), 1e-9)
    cell = cell_m * upm
    merged: list[dict[str, Any]] = []
    for appliance in [item for item in items if item.instance_id is not None and int(item.instance_id) > 0]:
        if not any(str(text or "").strip().lower() in _APPLIANCE_NAMES for text in (appliance.label, appliance.semantic_label, appliance.catalogue_kind)):
            continue
        own = _polygon(appliance.footprint)
        member = cloud.xyz[cloud.instance == int(appliance.instance_id)]
        if own is None or len(member) < 200:
            continue
        occupied = {(int(a), int(b)) for a, b in np.floor(member[:, :2] / cell).astype(np.int64)}
        for unit in [item for item in items if item is not appliance and item.instance_id is None and str(item.catalogue_kind or "") in _ROW_UNITS]:
            polygon = _polygon(unit.footprint)
            if polygon is None or polygon.distance(own) > 0.03 * upm:
                continue
            x0, y0, x1, y1 = polygon.bounds
            xs, ys = np.arange(x0 + cell / 2, x1, cell), np.arange(y0 + cell / 2, y1, cell)
            if not len(xs) or not len(ys):
                continue
            gx, gy = np.meshgrid(xs, ys)
            centres = np.column_stack((gx.ravel(), gy.ravel()))
            centres = centres[shapely.contains_xy(polygon, centres[:, 0], centres[:, 1])]
            if not len(centres):
                continue
            keys = np.floor(centres / cell).astype(np.int64)
            cover = float(np.mean([(int(a), int(b)) in occupied for a, b in keys]))
            if cover < min_cover:
                continue
            union = own.union(polygon).minimum_rotated_rectangle
            if not isinstance(union, Polygon) or union.area > 1.15 * (own.area + polygon.area):
                continue
            appliance.footprint = [[float(x), float(y)] for x, y in list(union.exterior.coords)[:-1]]
            if unit.z_max is not None and (appliance.z_max is None or unit.z_max > appliance.z_max):
                appliance.z_max = unit.z_max
            items.remove(unit)
            own = union
            merged.append({"appliance": appliance.id, "removed": unit.id, "label": unit.label, "cover": round(cover, 3)})
    return merged
