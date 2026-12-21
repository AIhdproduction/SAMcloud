# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Export safety net: no element of a storey scene may reach far outside the storey's plan bounds.

Called at the end of :func:`samcloud.bim.scene_builder.build_scene`, i.e. before the IFC (and the viewer GLB made from it)
is written.  Every element's plan extent (all plan coordinates of its parameters) is compared with the plan bounding box of
the storey plus a generous margin (default 5 m):

* an outline element (space, floor slab, ceiling) that leaves the box is repaired: far vertices and needle spikes are removed
  (:func:`samcloud.bim.outline_guard.clean_outline`) and the element keeps the repaired outline when that lies inside;
* any other element that leaves the box, or an outline that cannot be repaired, is dropped (with the joins, openings, doors
  and windows that depend on it) and reported.

The result dict goes into the build report (``qa.json`` ``build.extent_guard``) and one warning per element into the
warnings of ``qa.json`` and ``export.json``.  Kilometre-size geometry can therefore never reach the IFC.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from shapely.geometry import Polygon

from samcloud.bim.core.model import (
    CeilingElement,
    DoorElement,
    OpeningElement,
    Scene,
    SlabElement,
    SpaceElement,
    WallJoinElement,
    WindowElement,
)
from samcloud.bim.outline_guard import EXPORT_MARGIN_M, Bounds, clean_outline

COORDINATE_KEYS = frozenset({
    "outline", "openings", "holes", "start", "end", "center", "vertices", "landing_outline", "trunk_xy", "footprint", "seed",
    "region_seed", "points", "polygon", "position",
})
"""Parameter keys whose values are plan coordinates (a point, a ring or a list of rings / parts; 3D points use x, y)."""


def _points(value: Any) -> Iterable[tuple[float, float]]:
    """All (x, y) pairs in a nested list value (a point is a list of 2 or 3 numbers)."""
    if isinstance(value, (list, tuple)):
        if value and len(value) in (2, 3) and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
            yield float(value[0]), float(value[1])
            return
        for item in value:
            yield from _points(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in COORDINATE_KEYS or isinstance(item, (dict, list, tuple)):
                yield from _points_in(item, key)


def _points_in(value: Any, key: str) -> Iterable[tuple[float, float]]:
    if isinstance(value, dict):
        yield from _points(value)
    elif key in COORDINATE_KEYS:
        yield from _points(value)
    elif isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, dict):
                yield from _points(item)


def element_points(element: Any) -> list[tuple[float, float]]:
    """Plan coordinates (metres) of an element's parameters: outlines, axis points, centres, mesh vertices, solids."""
    try:
        data = element.params.model_dump()
    except Exception:  # noqa: BLE001 - an element without dumpable parameters has no extent to check
        return []
    return list(_points(data))


def _extent(points: list[tuple[float, float]]) -> list[float] | None:
    if not points:
        return None
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def _outside(points: list[tuple[float, float]], limit: Bounds) -> bool:
    return any(not (math.isfinite(x) and math.isfinite(y)) or x < limit[0] or x > limit[2] or y < limit[1] or y > limit[3] for x, y in points)


def _beyond_m(extent: list[float] | None, bounds: Bounds) -> float:
    if extent is None:
        return 0.0
    return max(bounds[0] - extent[0], bounds[1] - extent[1], extent[2] - bounds[2], extent[3] - bounds[3], 0.0)


def _repair_outline(element: Any, bounds: Bounds, limit: Bounds, margin_m: float) -> list[str] | None:
    """Repair the outline of a space / slab / ceiling in place; the list of fixes, None when it cannot be repaired."""
    params = element.params
    if isinstance(element, SlabElement):
        ring, holes, hole_key = params.outline, params.openings, "openings"
    elif isinstance(element, SpaceElement):
        if not params.outline:
            return None
        ring, holes, hole_key = params.outline, params.holes, "holes"
    elif isinstance(element, CeilingElement):
        ring, holes, hole_key = params.outline, [], None
    else:
        return None
    try:
        polygon = Polygon(ring, holes)
    except (TypeError, ValueError):
        return None
    cleaned, fixes = clean_outline(polygon, bounds, margin=margin_m)
    if cleaned is None or cleaned.is_empty:
        return None
    exterior = [(float(x), float(y)) for x, y in list(cleaned.exterior.coords)[:-1]]
    interiors = [[(float(x), float(y)) for x, y in list(r.coords)[:-1]] for r in cleaned.interiors]
    if _outside(exterior + [p for r in interiors for p in r], limit):
        return None
    update: dict[str, Any] = {"outline": exterior}
    if hole_key is not None:
        update[hole_key] = interiors
    elif interiors:
        fixes = fixes + ["holes dropped"]
    try:
        element.params = type(params).model_validate({**params.model_dump(), **update})
    except Exception:  # noqa: BLE001 - the repaired outline fails the element's own validation: drop the element instead
        return None
    return fixes or ["outline clipped to the plan bounds"]


def _drop_dependents(scene: Scene, dropped: dict[str, dict[str, Any]]) -> None:
    """Remove the joins, openings, doors and windows of dropped elements and dangling space references."""
    changed = True
    while changed:
        changed = False
        for key, element in list(scene.elements.items()):
            reason = None
            if isinstance(element, WallJoinElement) and (element.params.wall_a not in scene.elements or element.params.wall_b not in scene.elements):
                reason = "joined wall dropped"
            elif isinstance(element, OpeningElement) and element.params.host_wall_id not in scene.elements:
                reason = "host wall dropped"
            elif isinstance(element, (DoorElement, WindowElement)) and element.params.opening_id not in scene.elements:
                reason = "opening dropped"
            if reason is not None:
                scene.elements.pop(key)
                dropped[key] = {"element": key, "kind": element.kind.value, "name": element.name, "tag": element.tag, "reason": reason}
                changed = True
    for element in scene.elements.values():
        if element.space_ids and any(space not in scene.elements for space in element.space_ids):
            element.space_ids = [space for space in element.space_ids if space in scene.elements]


def guard_scene_extents(scene: Scene, bounds_m: Bounds | None, *, margin_m: float = EXPORT_MARGIN_M) -> dict[str, Any]:
    """Check (and repair / drop, in place) every element against the plan bounds (metres) + ``margin_m``.

    Returns ``{"ok", "bounds_m", "margin_m", "checked", "repaired": [...], "dropped": [...], "warnings": [...]}``; ``ok`` is
    True when nothing had to be changed.  Without bounds nothing is checked.
    """
    result: dict[str, Any] = {"ok": True, "bounds_m": None, "margin_m": float(margin_m), "checked": 0, "repaired": [], "dropped": [], "warnings": []}
    if bounds_m is None or not all(math.isfinite(v) for v in bounds_m):
        return result
    bounds = tuple(float(v) for v in bounds_m)
    result["bounds_m"] = [round(v, 3) for v in bounds]
    limit = (bounds[0] - margin_m, bounds[1] - margin_m, bounds[2] + margin_m, bounds[3] + margin_m)
    dropped: dict[str, dict[str, Any]] = {}
    for key, element in list(scene.elements.items()):
        points = element_points(element)
        result["checked"] += 1
        if not points or not _outside(points, limit):
            continue
        extent = _extent([p for p in points if math.isfinite(p[0]) and math.isfinite(p[1])])
        beyond = _beyond_m(extent, bounds)
        label = f"{element.kind.value} {element.tag or key} {element.name!r}"
        fixes = _repair_outline(element, bounds, limit, margin_m)
        if fixes is not None:
            after = _extent(element_points(element))
            result["repaired"].append({"element": key, "kind": element.kind.value, "name": element.name, "tag": element.tag, "fixes": fixes,
                                       "extent_before_m": None if extent is None else [round(v, 3) for v in extent],
                                       "extent_after_m": None if after is None else [round(v, 3) for v in after]})
            result["warnings"].append(f"extent_guard: {label} reached {beyond:.1f} m outside the plan bounds; outline repaired ({'; '.join(fixes)})")
            continue
        scene.elements.pop(key)
        dropped[key] = {"element": key, "kind": element.kind.value, "name": element.name, "tag": element.tag, "reason": f"{beyond:.1f} m outside the plan bounds",
                        "extent_m": None if extent is None else [round(v, 3) for v in extent]}
        result["warnings"].append(f"extent_guard: {label} reached {beyond:.1f} m outside the plan bounds; dropped")
    if dropped:
        before = set(dropped)
        _drop_dependents(scene, dropped)
        for key in sorted(set(dropped) - before):
            item = dropped[key]
            result["warnings"].append(f"extent_guard: {item['kind']} {item['tag'] or key} {item['name']!r} dropped ({item['reason']})")
    result["dropped"] = list(dropped.values())
    result["ok"] = not result["repaired"] and not result["dropped"]
    return result


__all__ = ["COORDINATE_KEYS", "element_points", "guard_scene_extents"]
