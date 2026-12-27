# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Custom elements: what fits no family or edit op - a fireplace, a stair block, a built-in shelf, a counter, a
dormer, a canopy - modelled by the AI as a composition of parametric primitives.

``add_custom_element`` (indoor plan and outdoor scene) takes a German and an English name, a category (``furniture`` | ``fixture`` |
``building_part`` | ``site``), an IFC class from :data:`IFC_CLASSES`, a placement (plan metres + rotation; outdoor LV95
``e`` / ``n``) and up to :data:`MAX_PARTS` primitives in the element's local frame (metres, z = bottom above the floor /
terrain):

* ``box``: ``size [w, d, h]``, ``at [x, y, z]`` (centre of the footprint, bottom), ``rotation_deg``;
* ``cylinder``: ``radius``, ``height``, ``at``;
* ``extrusion``: a 2D ``outline [[x, y], ...]`` with ``height`` and bottom ``z``;
* ``sweep``: a rectangular ``section [w, h]`` swept along a ``path [[x, y, z], ...]`` (one body per segment; a rising segment
  is a rising body);
* ``arc``: a ring sector ``inner_radius``, ``outer_radius``, ``from_deg``, ``to_deg``, ``height`` around ``at`` (curved wall, counter,
  railing, round landing);
* ``loft``: ``outline`` at the bottom ``z`` and ``top`` (as many points) ``height`` above it (leaning wall, slope, cone).

Indoor the element is a :class:`~samcloud.bim.plan_model.PlanFurniture` with ``shape_source: parametric`` and one entry
in ``solids`` per primitive: the existing exporters draw its outline in the DXF (the union of the parts on the layer of
its category, :data:`CATEGORY_LAYERS`) and write real bodies in the IFC (``samcloud.bim.scene_builder._furniture_shape``
-> ``samcloud.bim.core.ifc.scan.write_furniture``).  The IFC class follows the furniture mapping of the export
(``config/bim_furniture.yaml``): ``IfcBuildingElementProxy`` (the default class, ObjectType = the element's name) or
``IfcFurniture``; other classes are not supported by the plan exporter and are refused (see the report on custom elements for the
exporter proposal).  Outdoor the element is a ``FurnitureElement`` of the scene with the requested IFC class and its
bodies as footprint / parts (written by the same IFC writer).

The geometry is checked like every edit: own limits here (parts, sizes, extent, inside the storey), then the QA gate,
the hard vetoes of the score guard (overlaps, floor contact, no wall duplicates) and its photo / depth acceptance (the
depth evidence measures the surface of the composed body: :func:`custom_triangles_of`).  Undo = the edit history.
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Iterable

import numpy as np

from samcloud.assistant.edits import (
    MAX_ELEMENT_NAME_LENGTH, Change, EditError, EditOp, OpSpec, _next_furniture_id, _schema, check_not_there, snapshot)

CATEGORIES = ("furniture", "fixture", "building_part", "site")
PART_TYPES = ("box", "cylinder", "extrusion", "sweep", "arc", "loft")
# requested IFC class -> what the plan exporter can write (furniture mapping key resolution, see _ifc_resolution)
IFC_CLASSES = ("IfcBuildingElementProxy", "IfcFurniture", "IfcFurnishingElement")
DEFAULT_IFC = {"furniture": "IfcFurniture", "fixture": "IfcBuildingElementProxy",
               "building_part": "IfcBuildingElementProxy", "site": "IfcBuildingElementProxy"}
CATEGORY_LAYERS = {"furniture": "A-FURN", "fixture": "A-EINB", "building_part": "A-FURN", "site": "A-FURN"}
MAX_PARTS = 24
MIN_DIM_M = 0.02
MAX_DIM_M = 12.0  # one primitive dimension
MAX_EXTENT_M = {"indoor": 12.0, "outdoor": 40.0}  # the whole element (footprint diagonal)
MAX_HEIGHT_M = {"indoor": 6.0, "outdoor": 30.0}
MAX_PATH_POINTS = 32
CIRCLE_SEGMENTS = 16
CUSTOM_KEY = "custom"
BAD = "assistant.edit.bad_params"
_NAME = re.compile(r"[^0-9A-Za-zÀ-ÖØ-öø-ſ _\-./()]+")  # Latin letters with every accent (Cheminée)

_NUM3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
PART_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": list(PART_TYPES)},
        "size": {**_NUM3, "description": "box: [width, depth, height] m"},
        "at": {**_NUM3, "description": "local [x, y, z]: footprint centre and bottom (m)"},
        "rotation_deg": {"type": "number"},
        "radius": {"type": "number"}, "height": {"type": "number"},
        "z": {"type": "number", "description": "extrusion: bottom (m)"},
        "outline": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2,
                                               "maxItems": 2}, "minItems": 3},
        "path": {"type": "array", "items": _NUM3, "minItems": 2},
        "section": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "inner_radius": {"type": "number"}, "outer_radius": {"type": "number"},
        "from_deg": {"type": "number"}, "to_deg": {"type": "number"},
        "top": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}, "minItems": 3,
                "description": "loft: the upper outline, as many points as outline"},
    },
    "required": ["type"],
}
PROPERTIES: dict[str, Any] = {
    "name_de": {"type": "string", "maxLength": MAX_ELEMENT_NAME_LENGTH, "description": "Short German name, no numbers."},
    "name_en": {"type": "string", "maxLength": MAX_ELEMENT_NAME_LENGTH, "description": "The same name in English."},
    "name": {"type": "string", "maxLength": MAX_ELEMENT_NAME_LENGTH, "description": "Same as name_de."},
    "category": {"type": "string", "enum": list(CATEGORIES)},
    "ifc_class": {"type": "string", "enum": list(IFC_CLASSES)},
    "placement": {"type": "object", "description": "indoor {x, y, z, rotation_deg} plan m; outdoor {e, n, z, "
                  "rotation_deg} LV95, z = height above the ground there, normally left out; z_reference: 'absolute' when z is "
                  "a height of the project"},
    "parts": {"type": "array", "items": {"type": "object"}, "maxItems": MAX_PARTS,
              "description": "box {size [w,d,h], at [x,y,z], rotation_deg} | cylinder {radius, height, at} | extrusion "
                             "{outline [[x,y]..], height, z} | sweep {path [[x,y,z]..], section [w,h]}; metres"},
    "mounting": {"type": "string", "enum": ["standing", "resting", "wall"]},
    "object_type": {"type": "string"},
}
DESCRIPTION = "Add a custom element of primitives when NO other op / furniture kind fits (fireplace, stairs, counter)."
NOTE = ("Only if no add_* op / furniture kind fits. Max 24 parts, metres, local frame. Example: {name_de: 'Kamin', name_en: 'Fireplace', "
        "category: 'building_part', placement: {x: 3.1, y: 0.4}, parts: [{type: 'box', size: [1.2, 0.5, 1.1], "
        "at: [0, 0, 0]}, {type: 'box', size: [0.5, 0.4, 1.5], at: [0, 0, 1.1]}]}. Round and leaning bodies: {type: 'arc', at: [0, 0, 0], "
        "inner_radius: 1.9, outer_radius: 2.0, from_deg: 0, to_deg: 90, height: 1.0} (curved wall / railing), {type: 'loft', outline: "
        "[[0,0],[3,0],[3,0.2],[0,0.2]], top: [[0,0.6],[3,0.6],[3,0.8],[0,0.8]], z: 0, height: 2.4} (leaning wall). A stair is no custom "
        "element: add_stair / set_stair. Judged by photos AND depth maps.")


# ------------------------------------------------------------------------------------------------------- parsing
def _num(value: Any, name: str, low: float | None = None, high: float | None = None) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise EditError(f"{name} must be a number.", key=BAD, params={"param": name}) from None
    if not math.isfinite(number):
        raise EditError(f"{name} must be finite.", key=BAD, params={"param": name})
    if (low is not None and number < low) or (high is not None and number > high):
        raise EditError(f"{name} = {number:g} is outside {low:g}..{high:g}.", key=BAD, params={"param": name})
    return number


def _vec(value: Any, name: str, count: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise EditError(f"{name} must be a list of {count} numbers.", key=BAD, params={"param": name})
    return [_num(item, name) for item in value]


def _rotate(xy: np.ndarray, angle_deg: float) -> np.ndarray:
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(xy, float) @ np.asarray([[c, s], [-s, c]])


def _rect(width: float, depth: float) -> np.ndarray:
    return np.asarray([[-width / 2, -depth / 2], [width / 2, -depth / 2], [width / 2, depth / 2], [-width / 2, depth / 2]])


def _loft_ring(points: Any, name: str, rotation: float, at: list[float]) -> np.ndarray:
    from shapely.geometry import Polygon

    if not isinstance(points, list) or not 3 <= len(points) <= 64:
        raise EditError(f"{name} needs 3..64 points.", key=BAD, params={"param": "parts"})
    ring = _rotate(np.asarray([_vec(point, name, 2) for point in points]), rotation) + np.asarray(at[:2])
    polygon = Polygon(ring)
    if not polygon.is_valid or polygon.area < MIN_DIM_M ** 2 or math.dist(ring.min(axis=0), ring.max(axis=0)) > MAX_DIM_M * 1.5:
        raise EditError(f"{name} is not a valid polygon within {MAX_DIM_M:g} m.", key=BAD, params={"param": "parts"})
    return ring if polygon.exterior.is_ccw else ring[::-1]


def _leaning(low: np.ndarray, high: np.ndarray, low_z: list[float], high_z: list[float]) -> dict[str, Any]:
    """A body between two rings; ``outline`` / ``z_min`` / ``z_max`` describe the upright prism around it (plan, limits, checks)."""
    from shapely.geometry import MultiPoint, Polygon

    same = np.allclose(low, high)
    cover = Polygon(low) if same else MultiPoint(np.vstack((low, high))).convex_hull
    return {"type": "loft", "outline": [[float(x), float(y)] for x, y in list(cover.exterior.coords)[:-1]],
            "z_min": float(min(low_z)), "z_max": float(max(high_z)),
            "rings": [[[float(x), float(y), float(z)] for (x, y), z in zip(ring, heights)] for ring, heights in ((low, low_z), (high, high_z))]}


def body_mesh(solids: list[dict[str, Any]]) -> dict[str, Any] | None:
    """One closed mesh of all bodies when one of them leans (prisms alone are written as solids): ``{"vertices", "faces"}``."""
    import shapely
    from shapely.geometry import Polygon

    if not any(solid.get("rings") for solid in solids):
        return None
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    for solid in solids:
        rings = solid.get("rings") or [[[x, y, solid[key]] for x, y in solid["outline"]] for key in ("z_min", "z_max")]
        low, high = (np.asarray(ring, dtype=float) for ring in rings)
        if not Polygon(low[:, :2]).exterior.is_ccw:
            low, high = low[::-1], high[::-1]
        start, count = len(vertices), len(low)
        vertices += [*low.tolist(), *high.tolist()]
        for index in range(count):
            after = (index + 1) % count
            faces += [[start + index, start + after, start + count + after], [start + index, start + count + after, start + count + index]]
        for ring, offset, flip in ((low, start, True), (high, start + count, False)):
            places = {(round(x, 9), round(y, 9)): index for index, (x, y) in enumerate(ring[:, :2])}
            for triangle in shapely.constrained_delaunay_triangles(Polygon(ring[:, :2])).geoms:
                corner = [places[(round(x, 9), round(y, 9))] + offset for x, y in list(triangle.exterior.coords)[:3]]
                faces.append(corner if triangle.exterior.is_ccw != flip else corner[::-1])
    return {"vertices": vertices, "faces": faces}


def compose(params: dict[str, Any], *, domain: str = "indoor") -> list[dict[str, Any]]:
    """The primitives of a custom element as vertical prisms in the element's local frame (metres):
    ``[{"type", "outline" (ring), "z_min", "z_max", "center"?, "radius"?}]``.  Raises :class:`EditError` for a part
    outside the limits."""
    parts = params.get("parts")
    if not isinstance(parts, list) or not parts:
        raise EditError("parts must be a non-empty list of primitives.", key=BAD, params={"param": "parts"})
    if len(parts) > MAX_PARTS:
        raise EditError(f"At most {MAX_PARTS} primitives (got {len(parts)}).", key=BAD, params={"param": "parts"})
    max_height = MAX_HEIGHT_M["outdoor" if domain == "outdoor" else "indoor"]
    solids: list[dict[str, Any]] = []
    for index, part in enumerate(parts):
        if not isinstance(part, dict) or part.get("type") not in PART_TYPES:
            raise EditError(f"parts[{index}].type must be one of {', '.join(PART_TYPES)}.", key=BAD,
                            params={"param": "parts"})
        kind = part["type"]
        at = _vec(part.get("at", [0.0, 0.0, 0.0]), f"parts[{index}].at", 3)
        rotation = _num(part.get("rotation_deg", 0.0), f"parts[{index}].rotation_deg", -360.0, 360.0)
        if kind == "box":
            w, d, h = (_num(v, f"parts[{index}].size", MIN_DIM_M, MAX_DIM_M) for v in _vec(part.get("size"),
                                                                                         f"parts[{index}].size", 3))
            ring = _rotate(_rect(w, d), rotation) + np.asarray(at[:2])
            solids.append({"type": "box", "outline": ring.tolist(), "z_min": at[2], "z_max": at[2] + h})
        elif kind == "cylinder":
            radius = _num(part.get("radius"), f"parts[{index}].radius", MIN_DIM_M / 2, MAX_DIM_M / 2)
            height = _num(part.get("height"), f"parts[{index}].height", MIN_DIM_M, MAX_DIM_M)
            angles = np.linspace(0.0, 2.0 * math.pi, CIRCLE_SEGMENTS, endpoint=False)
            ring = np.column_stack((np.cos(angles), np.sin(angles))) * radius + np.asarray(at[:2])
            solids.append({"type": "cylinder", "outline": ring.tolist(), "z_min": at[2], "z_max": at[2] + height,
                           "center": at[:2], "radius": radius})
        elif kind == "extrusion":
            outline = part.get("outline")
            if not isinstance(outline, list) or len(outline) < 3 or len(outline) > 64:
                raise EditError(f"parts[{index}].outline needs 3..64 points.", key=BAD, params={"param": "parts"})
            ring = np.asarray([_vec(point, f"parts[{index}].outline", 2) for point in outline])
            ring = _rotate(ring, rotation) + np.asarray(at[:2])
            height = _num(part.get("height"), f"parts[{index}].height", MIN_DIM_M, MAX_DIM_M)
            bottom = _num(part.get("z", at[2]), f"parts[{index}].z", -1.0, max_height)
            from shapely.geometry import Polygon

            polygon = Polygon(ring)
            if not polygon.is_valid or polygon.area < MIN_DIM_M ** 2:
                raise EditError(f"parts[{index}].outline is not a valid polygon.", key=BAD, params={"param": "parts"})
            if math.dist(ring.min(axis=0), ring.max(axis=0)) > MAX_DIM_M * 1.5:
                raise EditError(f"parts[{index}].outline is larger than {MAX_DIM_M:g} m.", key=BAD,
                                params={"param": "parts"})
            solids.append({"type": "extrusion", "outline": ring.tolist(), "z_min": bottom, "z_max": bottom + height})
        elif kind == "arc":
            from samcloud.assistant.edits_stairs import sector

            inner = _num(part.get("inner_radius", 0.0), f"parts[{index}].inner_radius", 0.0, MAX_DIM_M * 4)
            outer = _num(part.get("outer_radius"), f"parts[{index}].outer_radius", inner + MIN_DIM_M, MAX_DIM_M * 4)
            first, last = (_num(part.get(key), f"parts[{index}].{key}", -720.0, 720.0) for key in ("from_deg", "to_deg"))
            if not 1.0 <= abs(last - first) <= 350.0:
                raise EditError(f"parts[{index}]: an arc spans 1..350 degrees (a full disc: cylinder).", key=BAD, params={"param": "parts"})
            height = _num(part.get("height"), f"parts[{index}].height", MIN_DIM_M, MAX_DIM_M)
            ring = _rotate(np.asarray(sector((0.0, 0.0), inner, outer, first, last - first)), rotation) + np.asarray(at[:2])
            solids.append({"type": "extrusion", "outline": ring.tolist(), "z_min": at[2], "z_max": at[2] + height})
        elif kind == "loft":
            rings = [_loft_ring(part.get(key), f"parts[{index}].{key}", rotation, at) for key in ("outline", "top")]
            if len(rings[0]) != len(rings[1]):
                raise EditError(f"parts[{index}]: outline and top need the same number of points.", key=BAD, params={"param": "parts"})
            height = _num(part.get("height"), f"parts[{index}].height", MIN_DIM_M, MAX_DIM_M)
            bottom = _num(part.get("z", at[2]), f"parts[{index}].z", -1.0, max_height)
            solids.append(_leaning(rings[0], rings[1], [bottom] * len(rings[0]), [bottom + height] * len(rings[0])))
        else:  # sweep: one body per path segment
            path = part.get("path")
            if not isinstance(path, list) or not 2 <= len(path) <= MAX_PATH_POINTS:
                raise EditError(f"parts[{index}].path needs 2..{MAX_PATH_POINTS} points.", key=BAD,
                                params={"param": "parts"})
            points = np.asarray([_vec(point, f"parts[{index}].path", 3) for point in path]) + np.asarray(at)
            w, h = (_num(v, f"parts[{index}].section", MIN_DIM_M, MAX_DIM_M) for v in
                    _vec(part.get("section"), f"parts[{index}].section", 2))
            for a, b in zip(points[:-1], points[1:]):
                length = float(np.linalg.norm(b[:2] - a[:2]))
                if length < MIN_DIM_M:
                    continue
                angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                ring = _rotate(_rect(length, w), angle) + (a[:2] + b[:2]) / 2.0
                if abs(b[2] - a[2]) > 0.01:
                    lows = [float(z) for z in (a[2], b[2], b[2], a[2])]  # the corners of _rect: start, end, end, start
                    solids.append(_leaning(ring, ring, lows, [z + h for z in lows]))
                    continue
                solids.append({"type": "box", "outline": ring.tolist(), "z_min": float(min(a[2], b[2])),
                               "z_max": float(max(a[2], b[2]) + h)})
        if len(solids) > MAX_PARTS * 4:
            raise EditError("The sweeps make too many bodies.", key=BAD, params={"param": "parts"})
    low = min(solid["z_min"] for solid in solids)
    high = max(solid["z_max"] for solid in solids)
    if high - low > max_height:
        raise EditError(f"The element is {high - low:.2f} m high (at most {max_height:g} m).", key=BAD,
                        params={"param": "parts"})
    xy = np.concatenate([np.asarray(solid["outline"]) for solid in solids])
    extent = math.dist(xy.min(axis=0), xy.max(axis=0))
    limit = MAX_EXTENT_M["outdoor" if domain == "outdoor" else "indoor"]
    if extent > limit:
        raise EditError(f"The element spans {extent:.1f} m (at most {limit:g} m).", key=BAD, params={"param": "parts"})
    return solids


def placed(solids: list[dict[str, Any]], origin_xy: Iterable[float], rotation_deg: float, z0: float, scale: float = 1.0
           ) -> list[dict[str, Any]]:
    """The local prisms rotated, moved to ``origin_xy`` and lifted by ``z0`` (then scaled to native units)."""
    origin = np.asarray(list(origin_xy)[:2], float)
    out = []
    for solid in solids:
        ring = (_rotate(np.asarray(solid["outline"]), rotation_deg) + origin) * scale
        row = {"type": solid["type"], "role": CUSTOM_KEY, "part_source": "prior",
               "outline": [[float(x), float(y)] for x, y in ring],
               "z_min": float((z0 + solid["z_min"]) * scale), "z_max": float((z0 + solid["z_max"]) * scale)}
        if solid.get("center") is not None:
            centre = (_rotate(np.asarray([solid["center"]]), rotation_deg)[0] + origin) * scale
            row["center"] = [float(centre[0]), float(centre[1])]
            row["radius"] = float(solid["radius"]) * scale
        if solid.get("rings"):
            row["rings"] = [np.column_stack(((_rotate(np.asarray(ring)[:, :2], rotation_deg) + origin) * scale, (np.asarray(ring)[:, 2] + z0) * scale)).tolist()
                            for ring in solid["rings"]]
        out.append(row)
    return out


def footprint_of(solids: list[dict[str, Any]]) -> list[list[float]]:
    """The DXF outline: the union of the parts' outlines (its convex hull when they do not touch)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    union = unary_union([Polygon(solid["outline"]).buffer(0) for solid in solids])
    if union.geom_type != "Polygon":
        union = union.convex_hull
    union = union.simplify(0.002)
    return [[float(x), float(y)] for x, y in list(union.exterior.coords)[:-1]]


def _clean_name(value: Any) -> str:
    name = _NAME.sub("", str(value or "")).strip()[:40]
    if not name:
        raise EditError("A custom element needs a name.", key=BAD, params={"param": "name"})
    return name


def _ifc_resolution(ifc_class: str) -> tuple[str, str | None]:
    """(semantic label, catalogue kind) that make the plan exporter's furniture mapping resolve to ``ifc_class``:
    the generic proxy (default class, ObjectType = the label) or a user-defined IfcFurniture."""
    if ifc_class in ("IfcFurniture", "IfcFurnishingElement"):
        return "cabinet", None
    return "custom element", None


def custom_spec(params: dict[str, Any], *, domain: str) -> dict[str, Any]:
    """Validated name / category / IFC class / mounting of a custom element op."""
    name = _clean_name(params.get("name_de") or params.get("name"))
    name_en = _clean_name(params["name_en"]) if params.get("name_en") else None
    category = str(params.get("category") or "fixture")
    if category not in CATEGORIES:
        raise EditError(f"category must be one of {', '.join(CATEGORIES)}.", key=BAD, params={"param": "category"})
    ifc_class = str(params.get("ifc_class") or DEFAULT_IFC[category])
    if ifc_class not in IFC_CLASSES:
        raise EditError(f"ifc_class must be one of {', '.join(IFC_CLASSES)}.", key=BAD, params={"param": "ifc_class"})
    mounting = str(params.get("mounting") or "standing")
    if mounting not in ("standing", "resting", "wall"):
        raise EditError("mounting must be standing, resting or wall.", key=BAD, params={"param": "mounting"})
    return {"name": name, **({"name_en": name_en} if name_en else {}), "category": category, "ifc_class": ifc_class, "mounting": mounting,
            "object_type": str(params.get("object_type") or "")[:60]}


# --------------------------------------------------------------------------------------------------------- indoor
def _op_add_custom_element(ctx: Any, op: EditOp) -> list[Change]:
    from samcloud.bim.plan_model import PlanFurniture

    plan = ctx.plan
    stored = op.params.get("_item")
    if isinstance(stored, dict):  # replay: the element as accepted
        item = PlanFurniture.from_dict({**copy.deepcopy(stored), "id": _next_furniture_id(plan)})
    else:
        spec = custom_spec(op.params, domain="indoor")
        placement = op.params.get("placement") if isinstance(op.params.get("placement"), dict) else {}
        x = _num(placement.get("x"), "placement.x")
        y = _num(placement.get("y"), "placement.y")
        z = _num(placement.get("z", 0.0), "placement.z", -0.5, MAX_HEIGHT_M["indoor"])
        rotation = _num(placement.get("rotation_deg", 0.0), "placement.rotation_deg", -360.0, 360.0)
        local = compose(op.params, domain="indoor")
        upm = float(plan.units_per_metre or 1.0)
        floor = float(plan.floor_z)
        solids = placed(local, (x, y), rotation, z, 1.0)  # plan metres first
        low = min(solid["z_min"] for solid in solids)
        high = max(solid["z_max"] for solid in solids)
        if plan.ceiling_z is not None and plan.ceiling_z > plan.floor_z:
            storey = (float(plan.ceiling_z) - floor) / upm
            if high > storey + 0.05:
                raise EditError(f"The element reaches {high:.2f} m, above the storey height {storey:.2f} m.", key=BAD,
                                params={"param": "parts"})
        if spec["mounting"] == "standing" and low > 0.05:
            raise EditError(f"A standing element must start on the floor (bottom {low:.2f} m); use mounting resting / "
                            "wall for a raised one.", key=BAD, params={"param": "mounting"})
        if spec["mounting"] == "standing":
            from shapely.geometry import Polygon

            from samcloud.assistant.edits_stairs import inside_share

            if inside_share(ctx, Polygon(footprint_of(solids))) < 0.5:
                raise EditError("The element stands outside the building.", key=BAD, params={"param": "placement"})
        native = [{**solid, "outline": [[px * upm, py * upm] for px, py in solid["outline"]],
                   "z_min": floor + solid["z_min"] * upm, "z_max": floor + solid["z_max"] * upm,
                   **({"center": [solid["center"][0] * upm, solid["center"][1] * upm],
                       "radius": solid["radius"] * upm} if solid.get("center") is not None else {}),
                   **({"rings": [[[px * upm, py * upm, floor + pz * upm] for px, py, pz in ring] for ring in solid["rings"]]} if solid.get("rings") else {})}
                  for solid in solids]
        semantic, catalogue = _ifc_resolution(spec["ifc_class"])
        layer = CATEGORY_LAYERS[spec["category"]]
        if layer == "A-EINB" and spec["ifc_class"] == "IfcBuildingElementProxy":
            layer = "A-FURN"  # A-EINB resolves to kitchen_unit (IfcFurniture) in the furniture mapping
        item = PlanFurniture(
            id=_next_furniture_id(plan), instance_id=None, label=spec["name"], label_en=spec.get("name_en"), semantic_label=semantic,
            catalogue_kind=catalogue, layer=layer, footprint=footprint_of(native), z_min=min(s["z_min"] for s in native),
            z_max=max(s["z_max"] for s in native), z_source="assistant", default_height_m=round(high - low, 3),
            solids=[{key: value for key, value in solid.items() if key != "rings"} for solid in native],  # later moves change the mesh
            mesh=body_mesh(native), shape_source="mesh" if body_mesh(native) else "parametric",
            mounting=None if spec["mounting"] == "standing" else spec["mounting"],
            floor_contact=True if spec["mounting"] == "standing" else None,
            fit={"added": "assistant", CUSTOM_KEY: {**spec, "parts": len(local), "placement": [x, y, z, rotation],
                                                    "local": local}})
        ctx.resolved["_item"] = {key: value for key, value in item.to_dict().items() if key != "id"}
    check_not_there(ctx, op, item)
    plan.furniture.append(item)
    custom = (item.fit or {}).get(CUSTOM_KEY) or {}
    note = f"custom {custom.get('category', '')} '{item.label}' from {custom.get('parts', len(item.solids))} parts"
    return [Change(item.id, "furniture", "added", None, snapshot(plan, "furniture", item), note)]


CUSTOM_OPS: dict[str, OpSpec] = {
    "add_custom_element": OpSpec(_op_add_custom_element, _schema(copy.deepcopy(PROPERTIES), ["placement", "parts"]),
                                 DESCRIPTION, None),
}
CUSTOM_NOTES = {"add_custom_element": NOTE}


# ------------------------------------------------------------------------------------------------------- triangles
def solid_triangles(solids: Iterable[dict[str, Any]]) -> np.ndarray:
    """Triangles of vertical prisms (``outline``, ``z_min``, ``z_max``; native units); non-convex outlines are
    triangulated by shapely."""
    from samcloud.assistant.review_depth import box_triangles

    parts = []
    for solid in solids:
        if solid.get("rings"):
            mesh = body_mesh([solid])
            parts.append(np.asarray(mesh["vertices"], float)[np.asarray(mesh["faces"], int)])
            continue
        ring = solid.get("outline") or []
        if len(ring) < 3:
            continue
        z0, z1 = float(solid["z_min"]), float(solid["z_max"])
        if len(ring) <= 4 or solid.get("type") == "cylinder":
            parts.append(box_triangles(ring, z0, z1))
            continue
        from shapely.geometry import Polygon
        from shapely.ops import triangulate

        polygon = Polygon(ring)
        sides = box_triangles(ring, z0, z1)[: 2 * len(ring)]
        caps = []
        for triangle in triangulate(polygon):
            if not polygon.contains(triangle.representative_point()):
                continue
            coords = list(triangle.exterior.coords)[:3]
            for z in (z0, z1):
                caps.append([[c[0], c[1], z] for c in coords])
        parts.append(np.concatenate([sides, np.asarray(caps, float).reshape(-1, 3, 3)]))
    return np.concatenate(parts) if parts else np.zeros((0, 3, 3))


def custom_triangles_of(model: Any, element_id: str) -> np.ndarray | None:
    """The body of a custom element (plan furniture or scene element) in native units; None for any other element."""
    for item in getattr(model, "furniture", None) or []:
        if str(getattr(item, "id", "")) == str(element_id):
            if CUSTOM_KEY in (getattr(item, "fit", None) or {}) and getattr(item, "solids", None):
                if item.mesh:
                    return np.asarray(item.mesh["vertices"], float)[np.asarray(item.mesh["faces"], int)]
                return solid_triangles(item.solids)
            return None
    elements = getattr(model, "elements", None)
    if isinstance(elements, dict) and str(element_id) in elements:
        element = elements[str(element_id)]
        extra = getattr(getattr(element, "params", None), "model_extra", None) or {}
        if extra.get(CUSTOM_KEY):
            if extra.get("mesh"):
                return np.asarray(extra["mesh"]["vertices"], float)[np.asarray(extra["mesh"]["faces"], int)]
            return solid_triangles([{"outline": part["footprint"], "z_min": part["z_bottom"], "z_max": part["z_top"]}
                                    for part in extra.get("parts") or []])
    return None


# -------------------------------------------------------------------------------------------------------- outdoor
NEAREST_TERRAIN_M = (2.0, 5.0, 10.0, 20.0, 30.0)  # search rings for the terrain next to a position without terrain


def _building_below(ctx: Any, x: float, y: float) -> tuple[str, float] | None:
    """(building id, its ground height = lowest vertex, local z) of the building whose footprint holds (x, y)."""
    from shapely.geometry import Point

    from samcloud.assistant.domains import outdoor_edits as oe

    point = Point(float(x), float(y))
    for building in oe.elements_of(ctx.scene, "building"):
        try:
            footprint = oe.mesh_footprint(building)
            if footprint is not None and footprint.buffer(0.05).contains(point):
                return str(building.id), float(oe.building_heights(building)["ground"])
        except Exception:  # noqa: BLE001 - a broken building mesh is no reference
            continue
    return None


def _nearest_terrain(ctx: Any, x: float, y: float) -> float | None:
    """The median terrain height on the nearest ring around (x, y) that hits terrain (None: none within 30 m)."""
    from samcloud.assistant.domains import outdoor_edits as oe

    angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    for radius in NEAREST_TERRAIN_M:
        ring = np.column_stack((x + radius * np.cos(angles), y + radius * np.sin(angles)))
        heights = np.asarray([oe._terrain_z(ctx, float(px), float(py)) for px, py in ring], dtype=float)
        heights = heights[np.isfinite(heights)]
        if len(heights):
            return float(np.median(heights))
    return None


def outdoor_base(ctx: Any, x: float, y: float, spec: dict[str, Any], *, explicit_z: bool) -> tuple[float, str]:
    """(base height in local z, reference) of an outdoor custom element at (x, y).

    The terrain at the position, else (no terrain there, e.g. on a roof): a ``building_part`` / ``fixture`` standing or
    resting on a building -> the ground of the building under the position (``placement.z`` = height above it); any
    element with an explicit ``placement.z`` -> the building below, else the terrain next to it.  A ``site`` object
    without ``z`` still needs terrain at its position (EditError)."""
    from samcloud.assistant.domains import outdoor_edits as oe

    ground = oe._terrain_z(ctx, x, y)
    if math.isfinite(ground):
        return float(ground), "terrain"
    on_building = spec.get("category") in ("building_part", "fixture") and spec.get("mounting") in ("standing", "resting")
    if on_building or explicit_z:
        below = _building_below(ctx, x, y)
        if below is not None:
            return below[1], f"building {below[0]}"
        if explicit_z:
            near = _nearest_terrain(ctx, x, y)
            if near is not None:
                return near, "terrain next to the position"
    raise EditError("There is no terrain at this position.", key=oe.NO_TERRAIN_KEY)


SUPPORT_REACH_M = 0.3  # a surface this far above the requested height still carries the element
Z_REFERENCES = ("ground", "absolute")
RING_M = (0.1, 0.75)  # the scan around an element shows what it stands on; under it the scan mostly shows the object itself
RING_CELL_M = 0.25
RING_LAYER_M = 0.1
RING_SHARE = 0.4  # of the ring: a wall beside the element covers less
RING_PEAK = 2.0  # times the points just above and below: branches and clutter fill every height alike
VEGETATION_CODES = (3, 4, 5)


def _lift(ctx: Any, placement: dict[str, Any], ground: float) -> float:
    """Height above ``ground`` (local z) that ``placement`` asks for.

    ``z`` counts from the ground unless ``z_reference`` says "absolute": then it is a height of the project (LN02, or the
    local height the tools show).  Without the field only a ``z`` no object can have above the ground is read as absolute."""
    reference = placement.get("z_reference")
    if reference not in (None, *Z_REFERENCES):
        raise EditError(f"placement.z_reference must be one of {', '.join(Z_REFERENCES)}.", key=BAD, params={"param": "placement.z_reference"})
    limit = MAX_HEIGHT_M["outdoor"]
    if reference == "absolute" and placement.get("z") is None:
        raise EditError("An absolute height needs placement.z.", key=BAD, params={"param": "placement.z"})
    z = _num(placement.get("z", 0.0), "placement.z")
    if reference == "absolute" or reference is None and z > limit:
        for height in (z - float(ctx.offset[2]), *((z,) if reference else ())):
            if -1.0 <= height - ground <= limit:
                return height - ground
        raise EditError(f"placement.z = {z:g} is no height near the ground there ({ground + float(ctx.offset[2]):.2f}).", key=BAD,
                        params={"param": "placement.z"})
    return _num(z, "placement.z", -1.0, limit)


def _seen_surfaces(ctx: Any, footprint: Any, ground: float, top: float, *, load: bool = False) -> list[float] | None:
    """Heights (local z) of the level surfaces the scan shows around ``footprint``; None when it shows nothing there."""
    from shapely import contains_xy
    from shapely.geometry import Polygon

    from samcloud.assistant.domains.outdoor_cloud import CloudUnavailable, OutdoorCloud, Region

    cloud = getattr(ctx, "cloud", None)
    if cloud is None and load and getattr(ctx, "project", None) is not None:
        try:
            cloud = OutdoorCloud.load(ctx.project)
        except (CloudUnavailable, OSError, ValueError):
            return None
    if cloud is None or len(footprint) < 3:
        return None
    base = Polygon(footprint).buffer(0)
    ring = base.buffer(RING_M[1]).difference(base.buffer(RING_M[0]))
    x0, y0, x1, y1 = ring.bounds
    points, classes = cloud.select(Region(box=(x0, x1, y0, y1), z=(ground - 1.0, top)))
    points = points[~np.isin(classes, VEGETATION_CODES) & contains_xy(ring, points[:, 0], points[:, 1])]
    needed = RING_SHARE * ring.area / RING_CELL_M ** 2
    cells = np.floor(points[:, :2] / RING_CELL_M).astype(np.int64)
    if len(np.unique(cells, axis=0)) < needed:
        return None
    heights = np.sort(points[:, 2])

    def count(low: float) -> int:
        return int(np.diff(np.searchsorted(heights, (low, low + RING_LAYER_M)))[0])

    found = []
    for low in np.unique(np.floor(heights / (RING_LAYER_M / 2.0))) * (RING_LAYER_M / 2.0):  # half steps: a surface may lie on an edge
        here = (points[:, 2] >= low) & (points[:, 2] < low + RING_LAYER_M)
        if here.sum() >= RING_PEAK * max(count(low - 2.0 * RING_LAYER_M), count(low + 2.0 * RING_LAYER_M)) and (
            len(np.unique(cells[here], axis=0)) >= needed
        ):
            found.append(float(np.median(points[here, 2])))
    return found


def _supports(ctx: Any, x: float, y: float, ignore: str | None = None) -> list[float]:
    """Heights (local z) of the modelled surfaces that can carry an object at (x, y): buildings and custom elements."""
    from shapely.geometry import Point, Polygon

    from samcloud.assistant.domains import outdoor_edits as oe

    heights: list[float] = []
    for building in oe.elements_of(ctx.scene, "building"):
        corners = np.asarray(building.params.vertices, dtype=float)[np.asarray(building.params.triangles, dtype=int).reshape(-1, 3)]
        a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        flat = np.abs(area) > 1e-9  # a wall face has no plan area
        a, b, c, area = a[flat], b[flat], c[flat], area[flat]
        u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / area
        v = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / area
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        heights += (a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2]))[inside].tolist()
    for other in oe.elements_of(ctx.scene, "furniture"):
        if str(other.id) == ignore:
            continue
        for part in (getattr(other.params, "model_extra", None) or {}).get("parts") or []:
            if len(part["footprint"]) >= 3 and Polygon(part["footprint"]).buffer(0).contains(Point(x, y)):
                heights.append(float(part["z_top"]))
    return heights


def standing_base(ctx: Any, x: float, y: float, ground: float, lift: float, ignore: str | None = None,
                  footprint: Any = (), *, load: bool = False) -> float:
    """Base height of an object that stands: the highest surface at or below the requested height.

    Surfaces are the ground, the model and what the scan shows around ``footprint`` (a balcony nobody modelled).  Where the
    scan shows nothing and no surface is near, the requested height stays: it may be right.  With no surface near it, but
    one at exactly that height of the project, the height was meant absolute."""
    wanted = ground + lift
    known = max([ground, *(height for height in _supports(ctx, x, y, ignore) if height <= wanted + SUPPORT_REACH_M)])
    if wanted - known <= SUPPORT_REACH_M:
        return known
    seen = _seen_surfaces(ctx, footprint, ground, wanted + SUPPORT_REACH_M, load=load)
    if seen is None:
        return wanted
    surfaces = [known, *(height for height in seen if height > known + SUPPORT_REACH_M)]
    absolute = [height for height in surfaces if abs(height - lift) <= SUPPORT_REACH_M]
    return absolute[0] if absolute and wanted - max(surfaces) > SUPPORT_REACH_M else max(surfaces)


def _settle(ctx: Any, element: Any) -> float:
    """Put the stored custom ``element`` of an edit made before heights were checked on what the scan shows to carry it;
    returns how far it moved (m).  An element placed by the present rules (``placed``) keeps its height."""
    extra = element.params.model_extra or {}
    spec = extra.get(CUSTOM_KEY) or {}
    if spec.get("placed") or spec.get("mounting") != "standing" or spec.get("category") == "building_part" or not extra.get("parts") or not spec.get("local"):
        return 0.0
    x, y = np.asarray(extra["footprint"], dtype=float).mean(axis=0)
    try:
        ground, _reference = outdoor_base(ctx, x, y, spec, explicit_z=True)
    except EditError:
        return 0.0
    base = float(extra["z_bottom"]) - min(float(part["z_min"]) for part in spec["local"])
    move = standing_base(ctx, x, y, ground, base - ground, str(element.id), extra["footprint"], load=True) - base
    if move > -SUPPORT_REACH_M:  # only what hangs in the air: the terrain may have changed by centimetres since the edit
        return 0.0
    for part in extra["parts"]:
        part["z_bottom"], part["z_top"] = float(part["z_bottom"]) + move, float(part["z_top"]) + move
    element.params.z_bottom, element.params.z_top = float(extra["z_bottom"]) + move, float(extra["z_top"]) + move
    return move


def _op_add_custom_element_outdoor(ctx: Any, op: EditOp) -> list[Change]:
    from samcloud.assistant.domains import outdoor_edits as oe
    from samcloud.bim.core.model import FurnitureElement, OpaqueParams, PropertyValue

    replayed = oe._replay_added(ctx, op, FurnitureElement, "furniture", 0.0) if ctx.replay else None
    if replayed is not None:
        element = ctx.scene.elements[replayed[0].element_id]
        if move := _settle(ctx, element):
            ctx.notes.append(f"custom element '{element.name}': stood {-move:.2f} m in the air, now on the surface below")
            replayed = [Change(element.id, "furniture", "added", None, oe.snapshot(ctx.scene, element))]
        return replayed
    spec = custom_spec(op.params, domain="outdoor")
    placement = op.params.get("placement") if isinstance(op.params.get("placement"), dict) else {}
    if placement.get("e") is None or placement.get("n") is None:
        raise EditError("Outdoor placement needs LV95 e / n.", key=BAD, params={"param": "placement"})
    x, y = ctx.local_xy(_num(placement["e"], "placement.e"), _num(placement["n"], "placement.n"))
    rotation = _num(placement.get("rotation_deg", 0.0), "placement.rotation_deg", -360.0, 360.0)
    ground, reference = outdoor_base(ctx, x, y, spec, explicit_z=placement.get("z") is not None)
    lift = _lift(ctx, placement, ground)
    if reference != "terrain":
        ctx.notes.append(f"custom element '{spec['name']}': no terrain at its position, height from {reference}")
    local = compose(op.params, domain="outdoor")
    base = ground + lift
    if spec["mounting"] == "standing" and spec["category"] != "building_part":
        base = standing_base(ctx, x, y, ground, lift, footprint=footprint_of(placed(local, (x, y), rotation, 0.0, 1.0)), load=True)
        if abs(base - ground - lift) > 0.05:
            ctx.notes.append(f"custom element '{spec['name']}': stands on the surface {base - ground:.2f} m above the ground, not at {lift:.2f} m")
    solids = placed(local, (x, y), rotation, base, 1.0)
    if spec["category"] == "building_part":  # A roof is never a proxy body
        redirected = _roof_redirect(ctx, op, solids, spec)
        if redirected is not None:
            return redirected
    element_id = oe._new_id("custom")
    parts = [{"footprint": solid["outline"], "z_bottom": solid["z_min"], "z_top": solid["z_max"]} for solid in solids]
    params = OpaqueParams(footprint=footprint_of(solids), z_bottom=min(p["z_bottom"] for p in parts),
                          z_top=max(p["z_top"] for p in parts), parts=parts, label=spec["name"],
                          object_type=spec["name"], layer="A-FURN" if spec["category"] != "site" else "SITE-CUSTOM",
                          mounting="grounded" if spec["mounting"] == "standing" else spec["mounting"],
                          **({"mesh": body_mesh(solids)} if body_mesh(solids) else {}),
                          **({"label_en": spec["name_en"]} if spec.get("name_en") else {}),
                          **{CUSTOM_KEY: {**spec, "parts": len(local), "local": local, "reference": reference, "placed": True}})
    names = {"NameDE": spec["name"], "NameEN": spec["name_en"]} if spec.get("name_en") else {}
    element = FurnitureElement(id=element_id, tag=element_id.rsplit("-", 1)[-1][:6], name=spec["name"],
                               ifc_class="IfcFurniture" if spec["ifc_class"] == "IfcFurnishingElement" else
                               spec["ifc_class"], params=params,
                               properties={key: PropertyValue(value=text, value_type="text") for key, text in names.items()})
    ctx.add(element)
    ctx.resolved["_element"] = element.model_dump(mode="json")
    return [Change(element.id, "furniture", "added", None, oe.snapshot(ctx.scene, element),
                   f"custom {spec['category']} '{spec['name']}' from {len(local)} parts")]


def _roof_redirect(ctx: Any, op: EditOp, solids: list[dict], spec: dict) -> list[Change] | None:
    """A building part on a roof or in a roof hole is no proxy body.  In a roof hole it becomes ``close_roof`` (the
    hole joins the roof at the part's top height); on a closed roof it is refused with the hint to use the roof ops."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from samcloud.assistant.domains import outdoor_edits_roof as roof_ops

    plan = unary_union([Polygon(solid["outline"]) for solid in solids if len(solid.get("outline") or []) >= 3])
    if plan.is_empty:
        return None
    z_top = max(float(solid["z_max"]) for solid in solids)
    hit = roof_ops.roof_hole_of_proxy(ctx.scene, plan, z_top)
    if hit is None:
        return None
    building, hole = hit
    if hole is None:
        # a superstructure resting on a closed roof (stair head, dormer box, plant room: bottom at the roof, a real height)
        # stays a custom building part; a plate on the roof or a body sunk into the building would duplicate the roof
        from samcloud.assistant.quality.outdoor_geometry import _roof_sampler

        roof = _roof_sampler(*roof_ops._arrays(building))(np.asarray(plan.representative_point().coords)[:, :2])
        z_bottom = min(float(solid["z_min"]) for solid in solids)
        roof_z = float(roof[0]) if len(roof) and np.isfinite(roof[0]) else None
        if roof_z is not None and z_bottom >= roof_z - 0.2 and z_top - z_bottom >= 0.3:
            return None
        raise EditError(f"'{spec['name']}' would be a proxy body on the roof of {building.id}: roofs, roof parts and parapets are "
                        "modelled with close_roof / set_parapet / set_building, not with add_custom_element.",
                        key=roof_ops.USE_CLOSE_ROOF_KEY, params={"id": building.id})
    region = hole.intersection(plan.buffer(0.5, join_style=2)) if hole.intersects(plan) else hole
    region = max(getattr(region, "geoms", [region]), key=lambda item: item.area)
    offset = ctx.offset
    ring = [[float(px) + float(offset[0]), float(py) + float(offset[1])] for px, py in list(region.exterior.coords)[:-1]]
    redirected = EditOp("close_roof", building.id, {"polygon": ring, "top_z": z_top + float(offset[2]),
                                                     "evidence": (op.params.get("evidence") or op.evidence) or "assumed"})
    ctx.notes.append(f"add_custom_element building_part '{spec['name']}' redirected to close_roof on {building.id} "
                     "(a roof hole is closed as roof, never with a proxy)")
    ctx.resolved["_redirected"] = "close_roof"
    return roof_ops._op_close_roof(ctx, redirected)


def outdoor_spec() -> Any:
    """The outdoor ``add_custom_element`` op (full tier)."""
    from samcloud.assistant.domains import outdoor_edits as oe

    properties = copy.deepcopy(PROPERTIES)
    return oe._spec("add_custom_element", None, oe.TIER_FULL, _op_add_custom_element_outdoor, f"{DESCRIPTION} {NOTE}",
                    properties, ("placement", "parts"))


__all__ = ["CATEGORIES", "CATEGORY_LAYERS", "CUSTOM_KEY", "CUSTOM_NOTES", "CUSTOM_OPS", "IFC_CLASSES", "MAX_PARTS",
           "compose", "custom_spec", "custom_triangles_of", "footprint_of", "outdoor_base", "outdoor_spec", "placed",
           "solid_triangles"]
