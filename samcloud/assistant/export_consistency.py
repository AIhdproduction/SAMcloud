# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""DXF = IFC = plan model: the exports of one plan agree element by element within tolerance.

Two levels:

* :func:`model_consistency` (in memory, no files, every turn of the score guard, every export): what was measured and
  edited (the plan model) against what is built, the IFC scene
  the exporter builds from it (:func:`samcloud.bim.scene_builder.build_scene`, the source of the IFC file and of the
  DXF furniture outlines): the same walls (matched geometrically: the exporter merges and splits pieces; axis ends,
  thickness), openings (global position, width), rooms (area, centre), furniture, custom elements and ceiling objects
  (centre, oriented size, angle, bottom / top), the same counts and
  one storey per level.  The guard takes back an edit that creates a NEW deviation (a deviation that exists before the
  review is reported, not blamed on an edit).  A deviation: an element that is not built or any
  size more than 2 cm off; only thicknesses, openings and rooms as measured may be adapted by up to 5 cm
  (:data:`BUILT_TOL_M`, never a size set by an edit), which is listed with its reason (``adapted``).
* :func:`files_consistency` (after the re-export, ``samcloud/dxf/ai_review.refresh_exports``): the DXF file
  (``ezdxf``: furniture outlines with their element id in XDATA, door / window symbols) and the IFC file
  (``ifcopenshell``: products by ``Tag``, storeys, furniture size properties) against the plan model, and directly
  against each other (:func:`drawn_against_built`: outlines of walls, openings and rooms within 2 cm, no plan involved).

Tolerances: ``review_dxf_ifc_tol_m`` (0.02 m) for positions / sizes, ``review_dxf_ifc_tol_deg`` (0.5 deg) for angles.
Result: ``{"ok", "checked", "mismatches": [{"element", "kind", "what", "a", "b", "delta", "source"}], "counts"}``.
Read only; never raises (an unreadable export is reported as a mismatch of kind ``file``).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

TOL_M = 0.02
TOL_DEG = 0.5
BUILT_TOL_M = 0.05  # built against measured, only for ADAPTED_SIZES: up to here an adaptation (listed), beyond a deviation
BODY_SHARE = 2.0 / 3.0  # less of a measured wall built: its body is lost (mostly) to a neighbour or a join cut
ADAPTED_SIZES = {("wall", "thickness"), ("opening", "position"), ("opening", "width"), ("room", "centre")}  # all else and edited sizes: TOL_M
MAX_MISMATCHES = 60


def _rect(ring: Any) -> dict[str, Any] | None:
    """Centre, oriented size [long, short] and angle (deg, 0..180) of a footprint ring (minimum rotated rectangle)."""
    from shapely.geometry import Polygon

    try:
        polygon = Polygon([(float(p[0]), float(p[1])) for p in ring]).buffer(0)
    except (TypeError, ValueError, IndexError):
        return None
    if polygon.is_empty or polygon.area <= 0:
        return None
    corners = np.asarray(polygon.minimum_rotated_rectangle.exterior.coords)[:4]
    edges = [corners[(i + 1) % 4] - corners[i] for i in range(2)]
    lengths = [float(np.linalg.norm(edge)) for edge in edges]
    long_edge = edges[int(np.argmax(lengths))]
    angle = math.degrees(math.atan2(long_edge[1], long_edge[0])) % 180.0
    centre = polygon.centroid
    return {"centre": [float(centre.x), float(centre.y)], "size": [max(lengths), min(lengths)], "angle": angle,
            "area": float(polygon.area), "ring": [[float(x), float(y)] for x, y in polygon.exterior.coords]}


def plan_rows(plan: Any) -> dict[str, dict[str, Any]]:
    """The comparable elements of a plan model (plan metres, heights above the floor)."""
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    floor = float(getattr(plan, "floor_z", 0.0) or 0.0)
    rows: dict[str, dict[str, Any]] = {}
    for wall in getattr(plan, "walls", None) or []:
        a, b = (np.asarray(wall.centreline[0], float)[:2] / upm, np.asarray(wall.centreline[-1], float)[:2] / upm)
        rows[str(wall.id)] = {"kind": "wall", "a": a.tolist(), "b": b.tolist(), "thickness": float(wall.thickness_m),
                              "edited": list(getattr(wall, "edited_sizes", None) or [])}
    walls = {str(wall.id): wall for wall in getattr(plan, "walls", None) or []}
    for opening in getattr(plan, "openings", None) or []:
        host = walls.get(str(getattr(opening, "host_wall_id", "") or ""))
        station = None
        if host is not None:
            p0 = np.asarray(host.centreline[0], float)[:2] / upm
            p1 = np.asarray(host.centreline[-1], float)[:2] / upm
            axis = (p1 - p0) / (np.linalg.norm(p1 - p0) or 1.0)
            station = float((np.asarray(opening.center, float)[:2] / upm - p0) @ axis)
        rows[str(opening.id)] = {"kind": "opening", "host": str(getattr(opening, "host_wall_id", "") or ""),
                                 "station": station, "width": float(opening.width_m),
                                 "centre": (np.asarray(opening.center, float)[:2] / upm).tolist()}
        rows[str(opening.id)]["edited"] = list(opening.edited_sizes)
        # only heights set by an edit: the exporter gives detected ones standard sizes, and a passage is open to the ceiling
        if opening.kind != "passage":
            rows[str(opening.id)] |= {key[:-2]: float(getattr(opening, key)) for key in ("sill_m", "head_m") if key in opening.edited_sizes}
    for room in getattr(plan, "rooms", None) or []:
        outline = (room.polygon or {}).get("exterior") if isinstance(getattr(room, "polygon", None), dict) else None
        rect = _rect([[x / upm, y / upm] for x, y in outline]) if outline else None
        if rect is not None:
            rows[str(room.id)] = {"kind": "room", "centre": rect["centre"], "area": rect["area"]}
    for item in getattr(plan, "furniture", None) or []:
        rect = _rect([[x / upm, y / upm] for x, y in item.footprint or []])
        if rect is None:
            continue
        bottom = None if item.z_min is None else (float(item.z_min) - floor) / upm
        top = None if item.z_max is None else (float(item.z_max) - floor) / upm
        rows[str(item.id)] = {"kind": "custom" if "custom" in (item.fit or {}) else "furniture", **rect,
                              "bottom": bottom, "top": top}
    for entry in getattr(plan, "ceiling_objects", None) or []:  # the exporter writes them as IFC furniture by their id
        try:
            rect = _rect([[float(x) / upm, float(y) / upm] for x, y in entry["footprint"]])
            if entry.get("mesh"):
                heights = np.asarray(entry["mesh"]["vertices"], float)[:, 2] / upm
            else:  # built of solids: the measured lower and upper edge
                heights = np.asarray([entry["z_min"], entry["z_max"]], float) / upm
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if rect is not None and heights.size and np.isfinite(heights).all():
            rows[str(entry.get("id"))] = {"kind": "ceiling", **rect, "bottom": float(heights.min()) - floor / upm,
                                          "top": float(heights.max()) - floor / upm}
    return rows


def scene_rows(scene: Any, plan: Any) -> dict[str, dict[str, Any]]:
    """The same rows from the IFC scene of the exporter (elements by ``tag`` = plan id)."""
    elevation = float(getattr(plan, "floor_z", 0.0) or 0.0) / float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    rows: dict[str, dict[str, Any]] = {}
    walls_by_uid: dict[str, Any] = {}
    for element in scene.elements.values():
        kind = element.kind.value
        params = element.params
        tag = str(element.tag or element.id)
        if kind == "wall":
            walls_by_uid[str(element.id)] = element
            rows[tag] = {"kind": "wall", "a": [float(v) for v in params.start], "b": [float(v) for v in params.end],
                         "thickness": float(params.thickness)}
    for element in scene.elements.values():
        kind = element.kind.value
        params = element.params
        tag = str(element.tag or element.id)
        if kind == "opening":
            host = walls_by_uid.get(str(params.host_wall_id))
            centre = None
            if host is not None:  # the opening centre in plan metres: host axis start + position along the axis
                start, end = np.asarray(host.params.start, float), np.asarray(host.params.end, float)
                axis = (end - start) / (np.linalg.norm(end - start) or 1.0)
                centre = (start + axis * float(params.position_along_axis)).tolist()
            rows[tag] = {"kind": "opening", "host": str(host.tag) if host is not None else "",
                         "station": float(params.position_along_axis), "width": float(params.width), "centre": centre,
                         "sill": float(params.sill_height), "head": float(params.sill_height) + float(params.height)}
        elif kind == "space":
            rect = _rect(params.outline)
            if rect is not None:
                rows[tag] = {"kind": "room", "centre": rect["centre"], "area": rect["area"]}
        elif kind == "furniture":
            extra = getattr(params, "model_extra", None) or {}
            rect = _rect(extra.get("footprint") or getattr(params, "footprint", None) or [])
            if rect is None:
                continue
            bottom, top = extra.get("z_bottom"), extra.get("z_top")
            rows[tag] = {"kind": "furniture", **rect,
                         "bottom": None if bottom is None else float(bottom) - elevation,
                         "top": None if top is None else float(top) - elevation,
                         # stood on the floor by the exporter (every object that is not wall-mounted, by design)
                         "grounded": extra.get("mounting") == "grounded" and bottom is not None
                         and abs(float(bottom) - elevation) < 1e-6}
    return rows


def _segment(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, float]:
    a, b = np.asarray(row["a"], float), np.asarray(row["b"], float)
    length = float(np.linalg.norm(b - a))
    return a, (b - a) / (length or 1.0), length


def match_walls(plan_walls: dict[str, dict[str, Any]], scene_walls: dict[str, dict[str, Any]], *,
                tol_m: float = TOL_M, max_angle_deg: float = 3.5) -> dict[str, list[str]]:
    """Plan wall id -> the scene walls that carry it.  The exporter merges collinear plan pieces into one wall (keeping
    one axis; a piece may sit up to half a thickness beside it) and splits a wall at an X crossing (``W021a`` /
    ``W021b``), so walls are matched geometrically: nearly parallel, within half a thickness of the axis, overlapping."""
    found: dict[str, list[str]] = {}
    for wall_id, row in plan_walls.items():
        a, axis, length = _segment(row)
        mid = a + axis * length / 2.0
        hits = []
        for tag, other in scene_walls.items():
            b, other_axis, other_length = _segment(other)
            if other_length <= 0 or math.degrees(math.acos(min(1.0, abs(float(axis @ other_axis))))) > max_angle_deg:
                continue
            other_normal = np.array([-other_axis[1], other_axis[0]])
            if abs(float((mid - b) @ other_normal)) > 0.5 * max(row["thickness"], other["thickness"]) + tol_m:
                continue
            lo, hi = sorted((float((b - a) @ axis), float((b + other_axis * other_length - a) @ axis)))
            if min(hi, length) - max(lo, 0.0) > tol_m or tag == wall_id:
                hits.append(tag)
        found[wall_id] = hits
    return found


def _is_lintel(tag: str, plan_ids: Any) -> bool:
    """The exporter's own wall over an opening that no plan wall can host (``L_<opening>``): no element of the plan."""
    return tag.startswith("L_") and tag[2:] in plan_ids


def _body_height(item: Any, upm: float) -> float | None:
    """Height of the measured body of a furniture item (its solids or stepped parts; None = one box over the footprint)."""
    bodies = [body for body in (getattr(item, "solids", None) or getattr(item, "parts", None) or [])
              if body.get("z_min") is not None and body.get("z_max") is not None]
    return (max(body["z_max"] for body in bodies) - min(body["z_min"] for body in bodies)) / upm if bodies else None


def _wall_mismatches(plan_walls: dict[str, dict[str, Any]], scene_walls: dict[str, dict[str, Any]], *, tol_m: float,
                     source: str) -> list[dict[str, Any]]:
    """Wall deviations through :func:`match_walls`: a plan wall no scene wall carries is missing, a plan axis end
    that no carrying scene wall reaches (along the axis) or that lies beside it is an axis-end deviation, the thickness
    is compared with the wall that carries most of it; a scene wall that carries no plan wall is missing in the plan.
    A wall that kept its own id is held to the 2 cm tolerance; a merged piece may sit beside the kept axis as far as
    the exporter's merge allows (half a thickness)."""
    found: list[dict[str, Any]] = []
    end, side = source.split("/")[0], source.split("/")[-1]

    def add(element: str, what: str, left: Any, right: Any, delta: float | None = None) -> None:
        found.append({"element": element, "kind": "wall", "what": what, "a": left, "b": right,
                      "delta": None if delta is None else round(float(delta), 4), "source": source})

    matches = match_walls(plan_walls, scene_walls, tol_m=tol_m)
    carried = {tag for tags in matches.values() for tag in tags}
    for wall_id in sorted(plan_walls):
        row, tags = plan_walls[wall_id], matches.get(wall_id) or []
        if not tags:
            add(wall_id, f"missing in {side}", True, False)
            continue
        a, axis, length = _segment(row)
        overlaps = []
        for key, point in (("a", a), ("b", a + axis * length)):
            best = None
            for tag in tags:
                start, other_axis, other_length = _segment(scene_walls[tag])
                along = float((point - start) @ other_axis)
                gap = max(0.0, -along, along - other_length)
                offset = abs(float((point - start) @ np.array([-other_axis[1], other_axis[0]])))
                allowed = tol_m + abs(row["thickness"] - scene_walls[tag]["thickness"]) / 2.0
                if tag != wall_id:  # a merged piece: the exporter keeps the axis of the wall it merged into
                    allowed = max(allowed, 0.5 * max(row["thickness"], scene_walls[tag]["thickness"]) + tol_m)
                score = (gap > tol_m or offset > allowed, gap + offset)
                if best is None or score < best[0]:
                    best = (score, gap, offset, tag)
            assert best is not None
            if best[0][0]:
                add(wall_id, f"axis end {key}", row[key], scene_walls[best[3]][key], max(best[1], best[2]))
        for tag in tags:
            start, other_axis, other_length = _segment(scene_walls[tag])
            lo, hi = sorted((float((start - a) @ axis), float((start + other_axis * other_length - a) @ axis)))
            overlaps.append((min(hi, length) - max(lo, 0.0), tag))
        main = scene_walls[wall_id if wall_id in tags else max(overlaps)[1]]  # its own body, not a neighbour along it
        if abs(row["thickness"] - main["thickness"]) > tol_m:
            add(wall_id, "thickness", row["thickness"], main["thickness"], row["thickness"] - main["thickness"])
    for tag in sorted(set(scene_walls) - carried):
        add(tag, f"missing in {end}", False, True)
    return found


def _angle_delta(a: float, b: float) -> float:
    delta = abs(float(a) - float(b)) % 180.0
    return min(delta, 180.0 - delta)


def _outlines_differ(left: dict[str, Any], right: dict[str, Any], tol_m: float) -> bool:
    """True unless both outlines are known and lie within ``tol_m`` of each other (Hausdorff).  The angle of the
    minimum rotated rectangle of an irregular measured outline jumps by degrees when the exporter simplifies it by
    1 cm; the drawn outline is what has to agree."""
    if not left.get("ring") or not right.get("ring"):
        return True
    from shapely.geometry import Polygon

    try:
        return Polygon(left["ring"]).exterior.hausdorff_distance(Polygon(right["ring"]).exterior) > tol_m
    except (TypeError, ValueError):
        return True


def compare_rows(a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]], *, tol_m: float = TOL_M,
                 tol_deg: float = TOL_DEG, source: str = "plan/ifc") -> list[dict[str, Any]]:
    """Element-wise differences beyond tolerance (missing on either side, positions, sizes, angles, heights)."""
    found: list[dict[str, Any]] = []

    def add(element: str, kind: str, what: str, left: Any, right: Any, delta: float | None = None) -> None:
        found.append({"element": element, "kind": kind, "what": what, "a": left, "b": right,
                      "delta": None if delta is None else round(float(delta), 4), "source": source})

    for element in sorted(set(a) | set(b)):
        left, right = a.get(element), b.get(element)
        if left is None or right is None:
            row = left or right
            add(element, str(row.get("kind")), "missing in " + (source.split("/")[0] if left is None else
                                                                source.split("/")[-1]), left is not None,
                right is not None)
            continue
        kind = str(left.get("kind"))
        if kind == "wall":
            for key in ("a", "b"):
                distance = float(np.linalg.norm(np.asarray(left[key]) - np.asarray(right[key])))
                if distance > tol_m:
                    add(element, kind, f"axis end {key}", left[key], right[key], distance)
            if abs(left["thickness"] - right["thickness"]) > tol_m:
                add(element, kind, "thickness", left["thickness"], right["thickness"],
                    left["thickness"] - right["thickness"])
        elif kind == "opening":
            if left.get("centre") is not None and right.get("centre") is not None:
                # by the global position: the exporter re-hosts openings on merged / split walls
                distance = float(np.linalg.norm(np.asarray(left["centre"]) - np.asarray(right["centre"])))
                if distance > tol_m:
                    add(element, kind, "position", left["centre"], right["centre"], distance)
            elif left.get("host") and right.get("host") and left["host"] != right["host"]:
                add(element, kind, "host wall", left["host"], right["host"])
            elif left.get("station") is not None and right.get("station") is not None and abs(
                    left["station"] - right["station"]) > tol_m:
                add(element, kind, "position along the wall", left["station"], right["station"],
                    left["station"] - right["station"])
            if abs(left["width"] - right["width"]) > tol_m:
                add(element, kind, "width", left["width"], right["width"], left["width"] - right["width"])
            for key in ("sill", "head"):
                if left.get(key) is not None and right.get(key) is not None and abs(left[key] - right[key]) > tol_m:
                    add(element, kind, key, left[key], right[key], left[key] - right[key])
        elif kind == "room":
            distance = float(np.linalg.norm(np.asarray(left["centre"]) - np.asarray(right["centre"])))
            if distance > tol_m:
                add(element, kind, "centre", left["centre"], right["centre"], distance)
            if abs(left["area"] - right["area"]) > tol_m * max(1.0, math.sqrt(left["area"])) * 4:
                add(element, kind, "area", left["area"], right["area"], left["area"] - right["area"])
        else:
            distance = float(np.linalg.norm(np.asarray(left["centre"]) - np.asarray(right["centre"])))
            if distance > tol_m:
                add(element, kind, "position", left["centre"], right["centre"], distance)
            for index, name in ((0, "length"), (1, "width")):
                if abs(left["size"][index] - right["size"][index]) > tol_m:
                    add(element, kind, name, left["size"][index], right["size"][index],
                        left["size"][index] - right["size"][index])
            if min(left["size"]) > 0 and left["size"][0] - left["size"][1] > tol_m and _angle_delta(
                    left["angle"], right["angle"]) > tol_deg and _outlines_differ(left, right, tol_m):
                add(element, kind, "angle", left["angle"], right["angle"], _angle_delta(left["angle"], right["angle"]))
            elif min(left["size"]) > 0 and left["size"][0] - left["size"][1] <= tol_m and left.get("ring") and right.get(
                    "ring") and _outlines_differ(left, right, tol_m):
                # nearly square: the long edge (and so the angle) is ambiguous; the outlines decide (90 deg symmetry)
                delta = _angle_delta(left["angle"], right["angle"]) % 90.0
                add(element, kind, "angle", left["angle"], right["angle"], min(delta, 90.0 - delta))
            for key in ("bottom", "top"):
                if key == "bottom" and (left.get("grounded") or right.get("grounded")):
                    continue  # stood on the floor by the exporter: the measured bottom is not its bottom
                if left.get(key) is not None and right.get(key) is not None and abs(left[key] - right[key]) > tol_m:
                    add(element, kind, key, left[key], right[key], left[key] - right[key])
    return found


def _settings_tol(settings: Any) -> tuple[float, float]:
    try:
        tol_m = float(getattr(settings, "review_dxf_ifc_tol_m", TOL_M) or TOL_M)
        tol_deg = float(getattr(settings, "review_dxf_ifc_tol_deg", TOL_DEG) or TOL_DEG)
    except (TypeError, ValueError):
        return TOL_M, TOL_DEG
    return tol_m, tol_deg


def _result(mismatches: list[dict[str, Any]], checked: int, counts: dict[str, Any]) -> dict[str, Any]:
    """``mismatches`` lists at most :data:`MAX_MISMATCHES` examples; ``mismatch_count`` and ``keys`` cover all."""
    return {"ok": not mismatches, "checked": checked, "mismatches": mismatches[:MAX_MISMATCHES],
            "mismatch_count": len(mismatches), "keys": sorted({(str(row.get("element")), str(row.get("what")))
                                                               for row in mismatches}), "counts": counts}


def _plan_covers(wall_id: str, walls: dict[str, dict[str, Any]], share: float = 0.95) -> bool:
    """The band of a plan wall lies inside the bands of other plan walls: measured twice, one body is built."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    def band(row: dict[str, Any]) -> Any:
        return LineString([row["a"], row["b"]]).buffer(max(float(row["thickness"]), 1e-3) / 2.0, cap_style=2)

    own = band(walls[wall_id])
    rest = unary_union([band(row) for key, row in walls.items() if key != wall_id])
    return own.area > 0 and own.intersection(rest).area >= share * own.area


def lost_bodies(walls: dict[str, dict[str, Any]], carriers: dict[str, list[str]], shapes: dict[str, Any], source: str = "plan/ifc") -> list[dict[str, Any]]:
    """Plan walls whose built (or drawn) body is much smaller than length x thickness: less than :data:`BODY_SHARE` of the part
    no other plan wall covers.  ``shapes``: {scene wall: plan outline in metres, openings not cut out}.  A wall can keep its
    axis and thickness and still be cut down to a triangle by its joins, which the comparison of sizes does not see."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    bands = {key: LineString([row["a"], row["b"]]).buffer(max(float(row["thickness"]), 1e-3) / 2.0, cap_style=2) for key, row in walls.items()}
    found = []
    for key, band in bands.items():
        others = [other for name, other in bands.items() if name != key and other.intersects(band)]
        own = band.difference(unary_union(others).buffer(1e-3)) if others else band
        if not carriers.get(key) or own.area < 0.2 * band.area or own.area < 0.02:  # not built at all, or measured twice
            continue
        built = own.intersection(unary_union([shapes[tag] for tag in carriers[key] if tag in shapes])).area
        if built < BODY_SHARE * own.area:
            found.append({"element": key, "kind": "wall", "what": "body", "a": round(own.area, 3), "b": round(built, 3), "delta": round(own.area - built, 4), "source": source})
    return found


def grade_built(rows: list[dict[str, Any]], plan_side: dict[str, dict[str, Any]], scene: Any,
                edited: Any = ()) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(deviations, adaptations) of what is built from what was measured or edited (rows of the 2 cm comparison).

    A deviation is every such row but these: a thickness, an opening or a room up to :data:`BUILT_TOL_M` off, unless the size
    was set on purpose by an edit (``edited_sizes`` of openings and walls; objects in ``edited``).  The rest are adaptations with a
    reason: small closings of the shell, a piece measured twice, the exporter's own pieces, parts of a divided room."""
    build = (getattr(scene, "derived", None) or {}).get("samcloud_build") or {}
    fills = {str(name) for name in build.get("facade_slits_closed") or []}
    under_stairs = {str(name) for name in build.get("walls_under_stairs") or []}
    walls = {key: row for key, row in plan_side.items() if row["kind"] == "wall"}
    edited = {str(name) for name in edited or ()}
    sizes = {"thickness": "thickness_m", "width": "width_m", "sill": "sill_m", "head": "head_m", "position": "center"}
    hard: list[dict[str, Any]] = []
    soft: list[dict[str, Any]] = []
    for row in rows:
        element, what, delta = str(row["element"]), str(row["what"]), row.get("delta")
        own = plan_side.get(element) or {}
        deliberate = (element in edited and row["kind"] in ("furniture", "custom")) or sizes.get(what, what) in (own.get("edited") or ())
        reason = None
        if what == "missing in plan" and element in fills:
            reason = "slit of the facade closed"
        elif what == "missing in plan" and row["kind"] == "room" and element.rsplit(".", 1)[0] in plan_side:
            reason = "part of a room divided by a wall"
        elif row["kind"] == "wall" and element in walls and not deliberate and (what == "missing in ifc" or what == "thickness") \
                and _plan_covers(element, walls):
            reason = "measured twice"
        elif what == "body" and element in under_stairs:
            reason = "ends under a flight of stairs"
        elif delta is not None and (str(row["kind"]), what) in ADAPTED_SIZES and not deliberate and abs(float(delta)) <= BUILT_TOL_M:
            reason = f"within {BUILT_TOL_M:.2f} m"
        elif delta is not None and what == "area" and not deliberate \
                and abs(float(delta)) <= BUILT_TOL_M * max(1.0, math.sqrt(float(row["a"]))) * 4:
            reason = f"within {BUILT_TOL_M:.2f} m along the outline"
        if reason:
            soft.append({**row, "reason": reason})
        else:
            hard.append({**row, "edited": True} if deliberate else row)
    return hard, soft


def deviation_texts(result: dict[str, Any], limit: int = 20) -> list[str]:
    """One line per deviation of :func:`model_consistency` for the warnings of an export."""
    texts = []
    for row in (result.get("mismatches") or [])[:limit]:
        a, b = (f"{value:.3f}" if isinstance(value, float) else str([round(v, 2) for v in value]) if isinstance(value, list) else None
                for value in (row.get("a"), row.get("b")))
        source = "set by an edit" if row.get("edited") else "measured"
        texts.append(f"{row['kind']} {row['element']}: {row['what']}" + (f", {source} {a}, built {b}" if a and b else "")
                     + (f" ({abs(float(row['delta'])):.2f} {'m2' if row['what'] in ('area', 'body') else 'm'} off)" if row.get("delta") is not None and row["what"] != "angle" else ""))
    more = int(result.get("mismatch_count") or 0) - len(texts)
    return texts + ([f"{more} more deviations of the export from the plan"] if more > 0 else [])


def _scene_bodies(scene: Any) -> dict[str, Any]:
    """{wall: plan outline (metres) of its finished body} as both files get it."""
    from samcloud.dxf.plan_sync import _standing, _wall_geometries

    geometries = _wall_geometries(scene)
    return {str(element.tag or element.id): _standing(geometries[key]).buffer(0) for key, element in scene.elements.items()
            if key in geometries and geometries[key].footprint}


def model_consistency(plan: Any, settings: Any = None, *, scene: Any = None, edited: Any = ()) -> dict[str, Any]:
    """Plan model (measured + edits) against the exporter's IFC scene (in memory): ``mismatches`` = deviations,
    ``adapted`` = the smaller adaptations with their reason (:func:`grade_built`)."""
    tol_m, tol_deg = _settings_tol(settings)
    try:
        if scene is None:
            from samcloud.bim.scene_builder import build_scene

            scene = build_scene(plan)
    except Exception as error:  # noqa: BLE001 - the exporter failed: that is a deviation of its own
        return _result([{"element": "-", "kind": "file", "what": f"IFC scene not built ({type(error).__name__})",
                         "a": None, "b": None, "delta": None, "source": "plan/ifc"}], 0, {})
    left, right = plan_rows(plan), scene_rows(scene, plan)
    walls = ({k: v for k, v in left.items() if v["kind"] == "wall"}, {k: v for k, v in right.items() if v["kind"] == "wall"})
    mismatches = [row for row in _wall_mismatches(*walls, tol_m=tol_m, source="plan/ifc")
                  if not (row["what"] == "missing in plan" and _is_lintel(row["element"], left))]
    mismatches += compare_rows({k: v for k, v in left.items() if k not in walls[0]},
                               {k: v for k, v in right.items() if k not in walls[1]},
                               tol_m=tol_m, tol_deg=tol_deg, source="plan/ifc")
    mismatches += lost_bodies(walls[0], match_walls(*walls, tol_m=tol_m), _scene_bodies(scene))
    mismatches, adapted = grade_built(mismatches, left, scene, edited)
    storeys = len(getattr(scene, "storeys", {}) or {})
    if storeys != 1:
        mismatches.append({"element": "-", "kind": "storey", "what": f"{storeys} storeys in the IFC scene of one level",
                           "a": 1, "b": storeys, "delta": None, "source": "plan/ifc"})
    counts = {"plan": _count(left), "ifc": _count(right), "storeys": storeys}
    return {**_result(mismatches, len(left), counts), "adapted": adapted[:MAX_MISMATCHES], "adapted_count": len(adapted)}


def _count(rows: dict[str, dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows.values():
        out[str(row.get("kind"))] = out.get(str(row.get("kind")), 0) + 1
    return out


def mismatch_keys(result: dict[str, Any]) -> set[tuple[str, str]]:
    """(element, what) of every deviation (also those beyond the listed examples)."""
    keys = {(str(row.get("element")), str(row.get("what"))) for row in result.get("mismatches") or []}
    return keys | {(str(key[0]), str(key[1])) for key in result.get("keys") or [] if len(key) == 2}


def merge_results(*results: dict[str, Any] | None) -> dict[str, Any]:
    """One deviation list of several checks of the same export (model and files): a deviation (element, what) found
    by both counts once; ``mismatch_count`` is the number of distinct deviations, the list a capped set of examples."""
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    keys: set[tuple[str, str]] = set()
    for result in results:
        if not isinstance(result, dict):
            continue
        keys |= mismatch_keys(result)
        for row in result.get("mismatches") or []:
            rows.setdefault((str(row.get("element")), str(row.get("what"))), row)
    return {"mismatches": list(rows.values())[:MAX_MISMATCHES], "mismatch_count": len(keys), "keys": sorted(keys)}


# ------------------------------------------------------------------------------------------------------ files
def ifc_rows(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    """(rows by Tag, storeys) of an IFC file: furniture size from its property set, the other kinds by presence."""
    import ifcopenshell
    import ifcopenshell.util.element as element_util
    import ifcopenshell.util.placement as placement_util

    model = ifcopenshell.open(str(path))
    rows: dict[str, dict[str, Any]] = {}
    for space in model.by_type("IfcSpace"):  # a space has no Tag: matched by its name
        rows[f"room:{space.LongName or space.Name}"] = {"kind": "room"}
    for product in model.by_type("IfcProduct"):
        tag = str(getattr(product, "Tag", "") or "") if hasattr(product, "Tag") else ""
        if not tag:
            continue
        name = product.is_a()
        if name in ("IfcWall", "IfcWallStandardCase"):
            rows[tag] = {"kind": "wall"}
        elif name in ("IfcDoor", "IfcWindow"):
            rows[tag] = {"kind": "opening"}
        elif name == "IfcOpeningElement" and not product.HasFillings:
            rows[tag] = {"kind": "passage"}  # an opening without door or window
        elif name == "IfcSpace":
            rows[tag] = {"kind": "room"}
        elif name in ("IfcFurniture", "IfcBuildingElementProxy", "IfcFurnishingElement", "IfcSanitaryTerminal",
                      "IfcElectricAppliance", "IfcLightFixture", "IfcAudioVisualAppliance", "IfcSpaceHeater",
                      "IfcAirTerminal", "IfcSensor", "IfcFireSuppressionTerminal"):
            props: dict[str, Any] = {}
            for values in (element_util.get_psets(product) or {}).values():
                props.update(values)
            try:
                origin = placement_util.get_local_placement(product.ObjectPlacement)[:3, 3]
            except Exception:  # noqa: BLE001 - no placement
                origin = None
            rows[tag] = {"kind": "furniture", "length": props.get("Length"), "width": props.get("Width"),
                         "height": props.get("Height"), "origin": None if origin is None else origin.tolist()}
    return rows, len(model.by_type("IfcBuildingStorey"))


def _insert_points(path: Path, plan: Any) -> dict[str, list[float]]:
    """Element id (XDATA) -> insert point of the block references of a DXF."""
    from samcloud.assistant.quality.common import plan_modelspace
    from samcloud.assistant.quality.indoor_layout import _xdata_id

    points: dict[str, list[float]] = {}
    for entity in plan_modelspace(path, plan).query("INSERT"):
        element = _xdata_id(entity)
        if element:
            points.setdefault(element, [float(v) for v in tuple(entity.dxf.insert)[:2]])
    return points


def files_consistency(project: Path | str, scope: str, plan: Any, settings: Any = None, *,
                      dxf_path: Path | None = None, ifc_path: Path | None = None) -> dict[str, Any]:
    """The exported DXF and IFC files against the plan model and each other (after the re-export)."""
    tol_m, _tol_deg = _settings_tol(settings)
    project = Path(project)
    mismatches: list[dict[str, Any]] = []
    expected = plan_rows(plan)
    counts: dict[str, Any] = {"plan": _count(expected)}
    if ifc_path is None:
        candidates = sorted((project / "products" / "bim" / str(scope)).glob("*.ifc"))
        # the newest IFC of the level (a copied project can still hold the IFC of its source under the old name)
        ifc_path = max(candidates, key=lambda item: item.stat().st_mtime_ns) if candidates else None
    ifc: dict[str, dict[str, Any]] = {}
    scene_walls: dict[str, dict[str, Any]] = {}
    grounded: set[str] = set()
    own_pieces: set[str] = set()
    under_stairs: set[str] = set()
    built: dict[str, dict[str, Any]] = {}
    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    items = {str(item.id): item for item in getattr(plan, "furniture", None) or []}
    passages = {str(item.id) for item in getattr(plan, "openings", None) or [] if str(item.kind).lower() == "passage"}
    if ifc_path is None or not Path(ifc_path).is_file():
        mismatches.append({"element": "-", "kind": "file", "what": "no IFC file", "a": None, "b": None, "delta": None,
                           "source": "ifc"})
    else:
        try:
            ifc, storeys = ifc_rows(Path(ifc_path))
            try:  # the IFC Tag is the scene id of the exporter: back to the plan ids
                from samcloud.bim.scene_builder import build_scene

                scene = build_scene(plan)
                under_stairs = {str(name) for name in scene.derived["samcloud_build"].get("walls_under_stairs") or []}
                own_pieces = {str(name) for name in scene.derived["samcloud_build"].get("facade_slits_closed") or []}
                tags = {str(element.id): str(element.tag or element.id) for element in scene.elements.values()}
                ifc = {tags.get(key, key): row for key, row in ifc.items()}
                built = scene_rows(scene, plan)
                scene_walls = {key: row for key, row in built.items() if row["kind"] == "wall"}
                grounded = {key for key, row in built.items() if row.get("grounded")}
            except Exception as error:  # noqa: BLE001 - compared by the raw tags
                LOGGER.info("export consistency: scene ids unavailable (%s)", type(error).__name__)
            counts["ifc"] = _count(ifc)
            counts["storeys"] = storeys
            if storeys != 1:
                mismatches.append({"element": "-", "kind": "storey", "what": f"{storeys} storeys in the IFC of one "
                                   "level", "a": 1, "b": storeys, "delta": None, "source": "plan/ifc"})
        except Exception as error:  # noqa: BLE001 - an unreadable IFC is a deviation
            mismatches.append({"element": "-", "kind": "file", "what": f"IFC unreadable ({type(error).__name__})",
                               "a": None, "b": None, "delta": None, "source": "ifc"})
    names = {str(room.id): f"room:{room.name}" for room in getattr(plan, "rooms", None) or []}
    # walls: a plan wall is in the IFC through the scene walls that carry it (merged / split by the exporter)
    carriers = match_walls({k: v for k, v in expected.items() if v["kind"] == "wall"}, scene_walls, tol_m=tol_m)
    carried = {tag for tags in carriers.values() for tag in tags}
    for element, row in expected.items():
        kind = "furniture" if row["kind"] in ("furniture", "custom", "ceiling") else row["kind"]
        if kind == "wall" and ifc and scene_walls:
            if not any(tag in ifc for tag in carriers.get(element) or []) and not _plan_covers(
                    element, {key: item for key, item in expected.items() if item["kind"] == "wall"}):
                mismatches.append({"element": element, "kind": "wall", "what": "missing in ifc", "a": True, "b": False,
                                   "delta": None, "source": "plan/ifc"})
            continue
        if kind == "room":
            if ifc and names.get(element) not in ifc:
                mismatches.append({"element": element, "kind": "room", "what": "missing in ifc", "a": True,
                                   "b": False, "delta": None, "source": "plan/ifc"})
            continue
        present = element in ifc and (ifc[element]["kind"] != "passage" or element in passages)
        if ifc and not present and kind in ("wall", "opening", "furniture"):
            mismatches.append({"element": element, "kind": row["kind"], "what": "missing in ifc", "a": True, "b": False,
                               "delta": None, "source": "plan/ifc"})
        found = ifc.get(element)
        if found and kind == "furniture" and found.get("height") is not None and row.get("top") is not None:
            height = float(row["top"]) - (0.0 if element in grounded else float(row.get("bottom") or 0.0))
            body = _body_height(items.get(element), upm)
            # the box over the footprint reaches the measured top; a measured body is as high as it was measured
            if min(abs(float(found["height"]) - value) for value in (height, body) if value is not None) > tol_m:
                mismatches.append({"element": element, "kind": row["kind"], "what": "height", "a": height,
                                   "b": float(found["height"]), "delta": round(height - float(found["height"]), 4),
                                   "source": "plan/ifc"})
    for element, row in ifc.items():
        if element not in expected and row["kind"] in ("wall", "opening", "furniture") and element not in carried \
                and element not in own_pieces and not _is_lintel(element, expected):
            mismatches.append({"element": element, "kind": row["kind"], "what": "missing in plan", "a": False,
                               "b": True, "delta": None, "source": "plan/ifc"})
    if dxf_path is not None and Path(dxf_path).is_file():
        try:
            from shapely.geometry import Polygon

            from samcloud.assistant.quality.indoor_layout import read_dxf_objects

            dxf = read_dxf_objects(Path(dxf_path), plan)
            inserts = _insert_points(Path(dxf_path), plan)
            drawn: dict[str, dict[str, Any]] = {}
            for shape in dxf["shapes"]:  # per element its outline: a closed polygon before lines and block symbols
                rank = (shape["type"] != "INSERT", shape["geometry"].geom_type == "Polygon", shape["geometry"].area)
                if shape.get("id") and (shape["id"] not in drawn or rank > drawn[shape["id"]]["_rank"]):
                    drawn[shape["id"]] = {**shape, "_rank": rank}
            counts["dxf_furniture"] = len(drawn)
            for element, row in expected.items():
                if row["kind"] not in ("furniture", "custom"):
                    continue
                shape = drawn.get(element)
                if shape is None:
                    mismatches.append({"element": element, "kind": row["kind"], "what": "missing in dxf", "a": True,
                                       "b": False, "delta": None, "source": "plan/dxf"})
                    continue
                if shape["type"] == "INSERT":
                    # a catalogue block symbol: its extents are an axis-parallel box of the symbol, not the outline; its
                    # insert point (the back edge of the object) must lie on the plan footprint (generous tolerance)
                    point = inserts.get(element)
                    if point is not None and row.get("ring"):
                        from shapely.geometry import Point

                        allowed = max(0.25, row["size"][1] / 2.0)
                        distance = float(Polygon(row["ring"]).distance(Point(point)))
                        if distance > allowed:
                            mismatches.append({"element": element, "kind": row["kind"], "what": "position",
                                               "a": row["centre"], "b": point, "delta": round(distance, 4),
                                               "source": "plan/dxf"})
                    continue
                geometry = shape["geometry"]
                ring = list(geometry.exterior.coords) if geometry.geom_type == "Polygon" else list(geometry.coords)
                rect = _rect(ring)
                if rect is not None:
                    if getattr(items.get(element), "shape_source", None) == "mesh":  # drawn as the oriented rectangle of its IFC outline
                        outline = Polygon((built.get(element) or row)["ring"])
                        row = {**row, **(_rect(outline.minimum_rotated_rectangle.exterior.coords) or {})}
                    found = compare_rows({element: row}, {element: {**row, **rect}}, tol_m=tol_m, source="plan/dxf")
                    mismatches.extend(item for item in found if item["what"] in ("position", "length", "width",
                                                                                  "angle"))
            for element in drawn:
                if element not in expected:
                    mismatches.append({"element": element, "kind": "furniture", "what": "missing in plan", "a": False,
                                       "b": True, "delta": None, "source": "plan/dxf"})
            if ifc:
                for element, row in ifc.items():
                    # ceiling objects stay in the cached drawing (no element id): not compared with the DXF
                    if row["kind"] == "furniture" and element not in drawn and expected.get(element, {}).get("kind") in (
                            "furniture", "custom"):
                        mismatches.append({"element": element, "kind": "furniture", "what": "in ifc, not in dxf",
                                           "a": True, "b": False, "delta": None, "source": "dxf/ifc"})
        except Exception as error:  # noqa: BLE001 - an unreadable DXF is a deviation
            mismatches.append({"element": "-", "kind": "file", "what": f"DXF unreadable ({type(error).__name__})",
                               "a": None, "b": None, "delta": None, "source": "dxf"})
    if dxf_path is not None and Path(dxf_path).is_file() and ifc:
        assert ifc_path is not None
        direct, counts["dxf_ifc_compared"] = drawn_against_built(Path(dxf_path), Path(ifc_path), plan, tol_m, carriers if scene_walls else None)
        mismatches += [row for row in direct if not (row["what"] == "body" and row["element"] in under_stairs)]
    return _result(mismatches, len(expected), counts)


def _wide_parts(shape: Any, tol_m: float) -> list[Any]:
    """The parts of a difference of two outlines that are wider than ``tol_m``."""
    from shapely.geometry import JOIN_STYLE

    kept = shape.buffer(-tol_m / 2.0, join_style=JOIN_STYLE.mitre)
    return [part for part in getattr(kept, "geoms", [kept]) if not part.is_empty and part.area > 1e-6]


def _drawn_areas(path: Path, plan: Any) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """({GlobalId: {"tag", "class", "shape"}}, all GlobalIds) of the DXF: walls by their hatch (else their closed outline)
    and rooms by their outline, in plan metres."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from samcloud.assistant.quality.common import plan_modelspace

    upm = float(getattr(plan, "units_per_metre", 1.0) or 1.0)
    fills: dict[str, list[Any]] = {}
    outlines: dict[str, list[Any]] = {}
    names: dict[str, tuple[str, str]] = {}

    def with_holes(rings: list[Any]) -> Any:
        shape = Polygon()
        for ring in sorted(rings, key=lambda ring: -ring.area):  # a ring inside another one is a hole
            shape = shape.symmetric_difference(ring)
        return shape

    for entity in plan_modelspace(path, plan):
        if not entity.has_xdata("SAMCLOUD"):
            continue
        values = [str(tag.value) for tag in entity.get_xdata("SAMCLOUD")]
        if len(values) < 3 or not values[2]:
            continue
        names[values[2]] = (values[0], values[1])
        if values[1] not in ("IfcWall", "IfcSpace"):
            continue
        if entity.dxftype() == "HATCH":
            rings = [Polygon([(v[0] / upm, v[1] / upm) for v in item.vertices]).buffer(0) for item in entity.paths if hasattr(item, "vertices") and len(item.vertices) >= 3]
            fills.setdefault(values[2], []).append(with_holes(rings))
        elif entity.dxftype() == "LWPOLYLINE" and entity.closed and len(entity) >= 3:
            outlines.setdefault(values[2], []).append(Polygon([(x / upm, y / upm) for x, y in entity.get_points("xy")]).buffer(0))
    areas = {guid: {"tag": names[guid][0], "class": names[guid][1], "shape": unary_union(fills[guid]) if guid in fills else with_holes(outlines[guid]),
                    "uncut": guid not in fills}  # a wall that is all opening is drawn as its outline
             for guid in {*fills, *outlines}}
    return areas, set(names)


def drawn_against_built(dxf_path: Path, ifc_path: Path, plan: Any, tol_m: float = TOL_M, carriers: dict[str, list[str]] | None = None) -> tuple[list[dict[str, Any]], int]:
    """The finished DXF against the finished IFC, element by element through the GlobalId both carry; the plan only gives the
    scale.  Walls (body minus its openings, so also the place and width of every opening) and rooms: no part of the
    difference of both outlines is wider than ``tol_m``; doors, windows and furniture: in both files.  With ``carriers``
    (:func:`match_walls`) also the plan walls either file shows with much less body than measured (:func:`lost_bodies`)."""
    import ifcopenshell
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from samcloud.drone.qa_cad import _world_mesh

    found: list[dict[str, Any]] = []

    def add(element: str, kind: str, what: str, a: Any, b: Any, delta: float | None = None) -> None:
        found.append({"element": element, "kind": kind, "what": what, "a": a, "b": b, "delta": None if delta is None else round(delta, 4), "source": "dxf/ifc"})

    def footprint(product: Any) -> Any:
        mesh = _world_mesh(product, subtract_openings=False)
        if mesh is None:
            return Polygon()
        triangles = mesh[0][mesh[1]][:, :, :2]
        edges = triangles[:, 1:] - triangles[:, :1]
        flat = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]) > 1e-9
        return unary_union([Polygon(triangle).buffer(0) for triangle in triangles[flat]])

    areas, drawn = _drawn_areas(dxf_path, plan)
    from shapely.validation import make_valid

    model = ifcopenshell.open(str(ifc_path))
    guids = {str(product.GlobalId) for product in model.by_type("IfcProduct")}
    compared = 0
    bodies: dict[str, dict[str, Any]] = {"plan/ifc": {}, "plan/dxf": {}}
    solids = {str(wall.GlobalId): footprint(wall) for wall in model.by_type("IfcWall")}
    # where two walls overlap the IFC cuts one of them: the same wall is there in both files, only counted to the other
    both = make_valid(unary_union(list(solids.values()))).intersection(
        unary_union([entry["shape"] for entry in areas.values() if entry["class"] == "IfcWall"])).buffer(0)  # areas only: walls that touch leave lines
    for product in [*model.by_type("IfcWall"), *model.by_type("IfcSpace")]:
        kind = "wall" if product.is_a("IfcWall") else "room"
        guid, name = str(product.GlobalId), str(product.Name or product.GlobalId)
        entry = areas.get(guid)
        if entry is None:
            add(name, kind, "missing in dxf", False, True)
            continue
        compared += 1
        body, voids = solids[guid] if kind == "wall" else footprint(product), []
        if kind == "wall":
            for relation in product.HasOpenings or []:
                opening = relation.RelatedOpeningElement
                fillings = [item.RelatedBuildingElement for item in opening.HasFillings or []]
                ids = {str(opening.GlobalId), *(str(item.GlobalId) for item in fillings)}
                if not ids & drawn:
                    add(str(opening.Name or opening.GlobalId), "opening", "missing in dxf", False, True)
                voids.append((str(opening.Name or opening.GlobalId).split()[-1], footprint(opening)))
            bodies["plan/ifc"][entry["tag"]] = body
            bodies["plan/dxf"][entry["tag"]] = unary_union([entry["shape"], *(shape for _name, shape in voids)])
            if voids and not entry["uncut"]:
                body = body.difference(unary_union([shape for _name, shape in voids]))
        difference = entry["shape"].symmetric_difference(body).buffer(0)
        parts = _wide_parts(difference.difference(both) if kind == "wall" else difference, tol_m)
        blamed: dict[tuple[str, str], float] = {}
        for part in parts:
            touched = [label for label, shape in voids if shape.buffer(tol_m).intersects(part)]
            corners = np.asarray(part.minimum_rotated_rectangle.exterior.coords) if part.minimum_rotated_rectangle.geom_type == "Polygon" else np.zeros((3, 2))
            width = min(float(np.linalg.norm(corners[1] - corners[0])), float(np.linalg.norm(corners[2] - corners[1]))) + tol_m
            keys = [(touched[0], "opening")] if touched else [(entry["tag"], kind)]
            near = unary_union([shape.buffer(max(shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1])) for label, shape in voids if label in touched])
            if touched and not part.difference(near).is_empty:  # it goes on well beyond the opening: the wall differs too
                keys.append((entry["tag"], kind))
            for key in keys:
                blamed[key] = max(blamed.get(key, 0.0), width)
        for (element, group), width in blamed.items():
            add(element, group, "drawn elsewhere or wider / narrower than built" if group == "opening" else "outline",
                round(float(entry["shape"].area), 3), round(float(body.area), 3), width)
    for guid in sorted(set(areas) - guids):
        add(areas[guid]["tag"], "wall" if areas[guid]["class"] == "IfcWall" else "room", "missing in ifc", True, False)
    for guid in sorted(drawn - guids - set(areas)):
        add(guid, "element", "missing in ifc", True, False)
    if carriers is not None:
        walls = {key: row for key, row in plan_rows(plan).items() if row["kind"] == "wall"}
        for source, shapes in bodies.items():
            found += lost_bodies(walls, carriers, shapes, source)
    return found, compared


# ------------------------------------------------------------------------------------------------------ outdoor
# IFC classes whose products the outdoor DXF draws as an extruded outline (custom elements / furniture): compared in
# position, size, angle, bottom and top; every other tagged product is compared by presence.
OUTDOOR_GEOMETRY_CLASSES = ("IfcBuildingElementProxy", "IfcFurniture", "IfcFurnishingElement")
# products drawn without element tags (the TIN of the terrain)
OUTDOOR_UNTAGGED_PREFIXES = ("terrain-",)
OUTDOOR_SPATIAL = ("IfcSite", "IfcBuildingStorey", "IfcSpace", "IfcOpeningElement")


def _hull_rect(points_xy: Any) -> dict[str, Any] | None:
    """:func:`_rect` of the convex hull of a point set (the same rectangle for an outline and for a body's vertices)."""
    from shapely.geometry import MultiPoint

    points = np.asarray(points_xy, dtype=float).reshape(-1, 2)
    if len(points) < 3:
        return None
    hull = MultiPoint([tuple(point) for point in points]).convex_hull
    if hull.geom_type != "Polygon":
        return None
    return _rect(list(hull.exterior.coords)[:-1])


def outdoor_dxf_rows(path: Path) -> dict[str, dict[str, Any]]:
    """{element id: {"ifc_class", "guid", "members", "points" (xy of its tagged outlines), "bottom", "top"}} of the
    entities with XDATA ``SAMCLOUD`` in an outdoor DXF (LWPOLYLINE: elevation = bottom, thickness = height)."""
    import ezdxf

    rows: dict[str, dict[str, Any]] = {}
    for entity in ezdxf.readfile(str(path)).modelspace():
        if not entity.has_xdata("SAMCLOUD"):
            continue
        values = [str(tag.value) for tag in entity.get_xdata("SAMCLOUD")]
        if not values or not values[0]:
            continue
        row = rows.setdefault(values[0], {"ifc_class": values[1] if len(values) > 1 else "",
                                          "guid": values[2] if len(values) > 2 else "", "members": set(),
                                          "points": [], "bottom": None, "top": None})
        if len(values) > 3 and values[3]:
            row["members"].update(values[3].split())
        if entity.dxftype() == "LWPOLYLINE" and entity.closed:
            elevation = float(entity.dxf.elevation if not hasattr(entity.dxf.elevation, "z") else entity.dxf.elevation.z)
            thickness = float(entity.dxf.thickness or 0.0)
            row["points"].extend([float(x), float(y)] for x, y in entity.get_points("xy"))
            row["bottom"] = elevation if row["bottom"] is None else min(row["bottom"], elevation)
            if thickness > 0:
                top = elevation + thickness
                row["top"] = top if row["top"] is None else max(row["top"], top)
    return rows


def outdoor_ifc_rows(path: Path) -> tuple[dict[str, dict[str, Any]], set[str], Any]:
    """({Tag: {"ifc_class", "guid", "product"}}, the GlobalIds of all products, the opened model) of an outdoor IFC."""
    import ifcopenshell

    model = ifcopenshell.open(str(path))
    rows: dict[str, dict[str, Any]] = {}
    guids: set[str] = set()
    for product in model.by_type("IfcProduct"):
        guids.add(str(product.GlobalId))
        tag = str(getattr(product, "Tag", "") or "") if hasattr(product, "Tag") else ""
        if not tag or any(product.is_a(name) for name in OUTDOOR_SPATIAL):
            continue
        rows[tag] = {"ifc_class": product.is_a(), "guid": str(product.GlobalId), "product": product}
    return rows, guids, model


def _covered(tag: str, dxf: dict[str, dict[str, Any]], members: set[str]) -> bool:
    """An IFC product is in the DXF by its id, as a member of a drawn element, or as a derived part of a drawn element
    (``building-1-roof-face-2`` / ``building-1-wall`` -> ``building-1``, ``curb-4-gutter`` -> ``curb-4``)."""
    if tag in dxf or tag in members:
        return True
    if "/" in tag and tag.split("/", 1)[0] in dxf:  # <stair id>/flight/<n>, <stair id>/landing/<n> are parts of the stair
        return True
    parts = tag.split("-")
    for cut in range(len(parts) - 1, 0, -1):
        parent = "-".join(parts[:cut])
        if parent in dxf and not parent.startswith("assistant"):
            return True
    return False


def outdoor_files_consistency(dxf_path: Path | str, ifc_path: Path | str, settings: Any = None) -> dict[str, Any]:
    """The outdoor DXF against the outdoor IFC element by element (2 cm / 0.5 deg): every tagged IFC product is in
    the DXF and every tagged DXF element in the IFC; custom elements / furniture (:data:`OUTDOOR_GEOMETRY_CLASSES`)
    agree in position, size, angle, bottom and top.  Never raises (an unreadable file is a mismatch of kind ``file``)."""
    tol_m, tol_deg = _settings_tol(settings)
    mismatches: list[dict[str, Any]] = []

    def add(element: str, kind: str, what: str, a: Any, b: Any, delta: Any = None) -> None:
        mismatches.append({"element": element, "kind": kind, "what": what, "a": a, "b": b,
                           "delta": None if delta is None else round(float(delta), 4), "source": "dxf/ifc"})

    try:
        dxf = outdoor_dxf_rows(Path(dxf_path))
    except Exception as error:  # noqa: BLE001 - an unreadable DXF is a deviation
        return _result([{"element": "-", "kind": "file", "what": f"DXF unreadable ({type(error).__name__})",
                         "a": None, "b": None, "delta": None, "source": "dxf"}], 0, {})
    try:
        ifc, guids, model = outdoor_ifc_rows(Path(ifc_path))
    except Exception as error:  # noqa: BLE001 - an unreadable IFC is a deviation
        return _result([{"element": "-", "kind": "file", "what": f"IFC unreadable ({type(error).__name__})",
                         "a": None, "b": None, "delta": None, "source": "ifc"}], 0, {})
    members: set[str] = set()
    for row in dxf.values():
        members |= row["members"]
    checked = 0
    geometry = 0
    for tag, row in sorted(ifc.items()):
        if tag.startswith(OUTDOOR_UNTAGGED_PREFIXES):
            continue
        checked += 1
        if not _covered(tag, dxf, members):
            add(tag, row["ifc_class"], "missing in dxf", True, False)
            continue
        if row["ifc_class"] not in OUTDOOR_GEOMETRY_CLASSES or tag not in dxf:
            continue
        geometry += 1
        mismatches.extend(_outdoor_geometry(tag, row, dxf[tag], model, tol_m, tol_deg))
    for element, row in sorted(dxf.items()):
        if element in ifc or row.get("guid") in guids:
            continue
        checked += 1
        add(element, row.get("ifc_class") or "-", "missing in ifc", True, False)
    counts = {"dxf_elements": len(dxf), "ifc_products": len(ifc), "geometry_compared": geometry}
    return _result(mismatches, checked, counts)


def _outdoor_geometry(tag: str, ifc_row: dict[str, Any], dxf_row: dict[str, Any], model: Any, tol_m: float,
                      tol_deg: float) -> list[dict[str, Any]]:
    """Position / size / angle / bottom / top of one custom element: IFC body (world mesh -> LV95) vs DXF outlines."""
    from samcloud.drone.qa_cad import _ifc_to_lv95, _world_mesh

    kind = ifc_row["ifc_class"]
    mesh = _world_mesh(ifc_row["product"], subtract_openings=False)
    if mesh is None:
        return [{"element": tag, "kind": kind, "what": "no IFC body", "a": None, "b": None, "delta": None,
                 "source": "dxf/ifc"}]
    vertices = _ifc_to_lv95(model, mesh[0])
    ifc_rect = _hull_rect(vertices[:, :2])
    dxf_rect = _hull_rect(dxf_row["points"])
    if ifc_rect is None or dxf_rect is None:
        return [{"element": tag, "kind": kind, "what": "no comparable outline", "a": ifc_rect is not None,
                 "b": dxf_rect is not None, "delta": None, "source": "dxf/ifc"}]
    left = {"kind": "custom", **dxf_rect, "bottom": dxf_row.get("bottom"), "top": dxf_row.get("top")}
    right = {"kind": "custom", **ifc_rect, "bottom": float(vertices[:, 2].min()), "top": float(vertices[:, 2].max())}
    return compare_rows({tag: left}, {tag: right}, tol_m=tol_m, tol_deg=tol_deg, source="dxf/ifc")


class _IdentityFrame:
    """A local frame whose LV95 coordinates are the scene coordinates (the in-memory check needs no georeference)."""

    @staticmethod
    def to_lv95(points: Any) -> np.ndarray:
        return np.asarray(points, dtype=float)


def outdoor_model_consistency(scene: Any, settings: Any = None) -> dict[str, Any]:
    """In memory (every turn of the score guard outdoors): the elements of an edited site scene (= the IFC
    products) against what the outdoor DXF builders draw for them.  Custom elements / furniture: the outline of the DXF
    builder (:mod:`samcloud.outdoor_model.custom`) against the element's bodies (position, size, angle, bottom, top);
    an element of a kind no DXF builder draws is ``missing in dxf``."""
    tol_m, tol_deg = _settings_tol(settings)
    drawn_kinds = {"tree", "shrub", "vegetation_area", "pavement", "terrain", "building", "wall", "window", "door",
                   "opening", "beam", "column", "site_wall", "fence", "curb", "manhole", "marking", "furniture", "stair"}
    mismatches: list[dict[str, Any]] = []
    try:
        from samcloud.outdoor_model import custom

        elements = list(getattr(scene, "elements", {}).values())
        built = custom.to_dxf_entities(elements, _IdentityFrame())
    except Exception as error:  # noqa: BLE001 - the builder failed: a deviation of its own
        return _result([{"element": "-", "kind": "file", "what": f"DXF entities not built ({type(error).__name__})",
                         "a": None, "b": None, "delta": None, "source": "scene/dxf"}], 0, {})
    drawn: dict[str, dict[str, Any]] = {}
    for layer, entities in built.items():
        if layer.endswith(custom.TEXT_SUFFIX):
            continue
        for entity in entities:
            row = drawn.setdefault(str(entity.get("_element_id")), {"points": [], "bottom": None, "top": None})
            row["points"].extend(point[:2] for point in entity["points"])
            bottom, top = float(entity["elevation"]), float(entity["elevation"]) + float(entity.get("thickness") or 0)
            row["bottom"] = bottom if row["bottom"] is None else min(row["bottom"], bottom)
            row["top"] = top if row["top"] is None else max(row["top"], top)
    checked = 0
    counts: dict[str, int] = {}
    for element in elements:
        kind = str(getattr(getattr(element, "kind", ""), "value", getattr(element, "kind", "")))
        counts[kind] = counts.get(kind, 0) + 1
        if kind not in drawn_kinds:
            checked += 1
            mismatches.append({"element": str(element.id), "kind": kind, "what": "missing in dxf (no DXF builder)",
                               "a": True, "b": False, "delta": None, "source": "scene/dxf"})
            continue
        if kind != "furniture":
            continue
        checked += 1
        row = drawn.get(str(element.id))
        if row is None:
            mismatches.append({"element": str(element.id), "kind": kind, "what": "missing in dxf", "a": True,
                               "b": False, "delta": None, "source": "scene/dxf"})
            continue
        ring, bottom, top = custom.outline(element)
        parts = [part.get("footprint") or [] for part in (custom._extra(element).get("parts") or [])
                 if isinstance(part, dict)]
        body = [point[:2] for points in [ring.tolist() if ring is not None else [], *parts] for point in points]
        scene_rect, dxf_rect = _hull_rect(body), _hull_rect(row["points"])
        if scene_rect is None or dxf_rect is None:
            continue
        mismatches.extend(compare_rows({str(element.id): {"kind": "custom", **dxf_rect, "bottom": row["bottom"],
                                                           "top": row["top"]}},
                                       {str(element.id): {"kind": "custom", **scene_rect, "bottom": bottom,
                                                          "top": top}},
                                       tol_m=tol_m, tol_deg=tol_deg, source="dxf/ifc"))
    return _result(mismatches, checked, counts)


# Exporter-side causes of a deviation, written into the report.
EXPORTER_NOTES = {
    "opening width": "samcloud.bim.scene_builder._clip_at_junctions / _clear_join_cut narrow an opening a wall ends in",
    "opening position": "samcloud.bim.scene_builder._clear_join_cut / _clip_at_junctions move an opening out of a wall join",
}

__all__ = ["EXPORTER_NOTES", "OUTDOOR_GEOMETRY_CLASSES", "compare_rows", "deviation_texts", "drawn_against_built",
           "files_consistency", "grade_built", "ifc_rows",
           "mismatch_keys", "model_consistency", "outdoor_dxf_rows", "outdoor_files_consistency", "outdoor_ifc_rows",
           "outdoor_model_consistency", "plan_rows", "scene_rows"]
